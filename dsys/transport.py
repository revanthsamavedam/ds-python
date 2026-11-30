"""Real networking layer: HTTP/HTTPS JSON transport with Bearer auth and TLS.

Stdlib only. This is the foundation the networked nodes in the tutorial
build on: real processes talking over real HTTP, with a shared token for
authentication and TLS certificates generated with the openssl CLI.

Public API:
    TransportError, generate_certs, Server, Client, make_token
"""

from __future__ import annotations

import hmac
import json
import os
import secrets
import shutil
import ssl
import subprocess
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

__all__ = ["TransportError", "generate_certs", "Server", "Client", "make_token"]


class TransportError(Exception):
    """Raised by the client on any failure: connection, timeout, bad status.

    Attributes: status (int or None), message (str).
    """

    def __init__(self, message, status=None):
        super().__init__(message)
        self.status = status
        self.message = message


def make_token(nbytes=32) -> str:
    """Return a fresh URL-safe random token for Bearer auth."""
    return secrets.token_urlsafe(nbytes)


def _san_entries(hosts):
    """Build the subjectAltName list for the server cert."""
    entries = []
    seen = set()

    def add(entry):
        if entry not in seen:
            seen.add(entry)
            entries.append(entry)

    for host in hosts:
        if host.replace(".", "").replace(":", "").isdigit():
            add(f"IP:{host}")
        else:
            add(f"DNS:{host}")
    add("DNS:localhost")
    add("IP:127.0.0.1")
    return entries


def generate_certs(directory, hosts=("localhost",)) -> dict:
    """Create a self-signed CA plus a server cert for localhost.

    Writes ca.crt, server.crt, server.key (0600) into directory, using the
    openssl CLI. Safe to run twice: existing files are overwritten.
    Returns {"cafile": ..., "certfile": ..., "keyfile": ...}.
    Raises RuntimeError when the openssl CLI is not available.
    """
    if shutil.which("openssl") is None:
        raise RuntimeError(
            "openssl CLI not found on PATH; it is required to generate "
            "test certificates (try: apt install openssl / brew install openssl)"
        )
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    ca_crt = directory / "ca.crt"
    ca_key = directory / "ca.key"
    server_crt = directory / "server.crt"
    server_key = directory / "server.key"
    san_cnf = directory / "san.cnf"
    server_csr = directory / "server.csr"

    def run(args):
        subprocess.run(
            ["openssl", *args],
            check=True,
            capture_output=True,
            text=True,
        )

    # --- self-signed CA (private key kept next to the cert, 0600) ---
    run([
        "req", "-x509", "-newkey", "rsa:2048",
        "-keyout", str(ca_key), "-out", str(ca_crt),
        "-days", "365", "-nodes", "-subj", "/CN=dsys-test-ca",
    ])
    os.chmod(ca_key, 0o600)

    # --- server key + CSR, then sign it with the CA, with a SAN ---
    san = ",".join(_san_entries(hosts))
    san_cnf.write_text(f"subjectAltName={san}\n")
    run([
        "req", "-newkey", "rsa:2048",
        "-keyout", str(server_key), "-out", str(server_csr),
        "-nodes", "-subj", "/CN=localhost",
    ])
    os.chmod(server_key, 0o600)
    run([
        "x509", "-req", "-in", str(server_csr),
        "-CA", str(ca_crt), "-CAkey", str(ca_key),
        "-CAcreateserial", "-out", str(server_crt),
        "-days", "365", "-extfile", str(san_cnf),
    ])

    # --- tidy up intermediates ---
    for p in (server_csr, san_cnf, directory / "ca.srl"):
        try:
            p.unlink()
        except FileNotFoundError:
            pass

    return {
        "cafile": str(ca_crt),
        "certfile": str(server_crt),
        "keyfile": str(server_key),
    }


def _make_handler_class(server):
    """Build the BaseHTTPRequestHandler subclass bound to one Server."""

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):  # keep test output clean
            pass

        def _send_json(self, status, payload):
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            # Auth first: no token, no handler call, no body parsing.
            auth = self.headers.get("Authorization", "")
            if not hmac.compare_digest(auth, f"Bearer {server.token}"):
                self._send_json(401, {"error": "unauthorized"})
                return
            path = urlsplit(self.path).path
            fn = server._handlers.get(path)
            if fn is None:
                self._send_json(404, {"error": "not found"})
                return
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                self._send_json(400, {"error": "bad content-length"})
                return
            raw = self.rfile.read(length) if length > 0 else b""
            try:
                payload = json.loads(raw.decode("utf-8"))
            except (ValueError, UnicodeDecodeError):
                self._send_json(400, {"error": "malformed JSON"})
                return
            if not isinstance(payload, dict):
                self._send_json(400, {"error": "payload must be a JSON object"})
                return
            try:
                result = fn(payload)
            except Exception as exc:  # handler failure -> 500, never a crash
                self._send_json(500, {"error": str(exc)})
                return
            if (isinstance(result, tuple) and len(result) == 2
                    and isinstance(result[0], int)
                    and isinstance(result[1], dict)):
                self._send_json(result[0], result[1])
                return
            self._send_json(200, result)

    return Handler


class Server:
    """A tiny authenticated JSON-over-HTTP(S) server.

    Handlers are registered with add_handler(path, fn) where
    fn(payload: dict) -> dict. Every request must carry
    Authorization: Bearer <token> or it is answered 401 and the handler
    is never called. Pass certfile/keyfile to serve HTTPS (TLS 1.2+).
    """

    def __init__(self, host, port, token, certfile=None, keyfile=None,
                 cafile=None):
        self.host = host
        self.port = port
        self.token = token
        self.certfile = certfile
        self.keyfile = keyfile
        self.cafile = cafile  # accepted for symmetry; clients are not verified
        self._handlers = {}
        self._httpd = ThreadingHTTPServer(
            (host, port), _make_handler_class(self))
        self._httpd.daemon_threads = True
        if certfile is not None and keyfile is not None:
            ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            ctx.minimum_version = ssl.TLSVersion.TLSv1_2
            ctx.load_cert_chain(certfile, keyfile)
            self._httpd.socket = ctx.wrap_socket(
                self._httpd.socket, server_side=True)
        self._thread = None

    @property
    def url(self):
        """Base URL of this server, e.g. http://127.0.0.1:8123."""
        scheme = "https" if self.certfile else "http"
        host, port = self._httpd.server_address[:2]
        return f"{scheme}://{host}:{port}"

    def add_handler(self, path: str, fn):
        """Register fn(payload: dict) -> dict for POST requests to path."""
        self._handlers[path] = fn

    def start(self):
        """Serve in a daemon thread; returns self."""
        if self._thread is not None and self._thread.is_alive():
            return self
        self._thread = threading.Thread(
            target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self):
        """Shut down cleanly and close the listening socket."""
        self._httpd.shutdown()
        self._httpd.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None


class Client:
    """JSON client for a Server: Bearer auth, TLS verification, retries.

    Retries happen only on connection errors and timeouts, never on
    HTTP error statuses. HTTPS without a cafile is refused outright:
    verification is never silently skipped.
    """

    def __init__(self, base_url, token, cafile=None, timeout=5.0, retries=2):
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.cafile = cafile
        self.timeout = timeout
        self.retries = retries

    def post(self, path, payload: dict) -> dict:
        if not path.startswith("/"):
            path = "/" + path
        url = self.base_url + path
        scheme = urlsplit(url).scheme
        if scheme == "https" and not self.cafile:
            raise TransportError(
                "refusing https without a cafile: server certificate "
                "verification would be skipped", status=None)
        context = None
        if scheme == "https":
            context = ssl.create_default_context(cafile=self.cafile)
        data = json.dumps(payload).encode("utf-8")
        last_error = None
        for attempt in range(self.retries + 1):
            req = urllib.request.Request(
                url, data=data, method="POST",
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.token}",
                })
            try:
                with urllib.request.urlopen(
                        req, timeout=self.timeout, context=context) as resp:
                    body = resp.read()
            except urllib.error.HTTPError as exc:
                try:
                    detail = json.loads(exc.read().decode("utf-8"))
                    message = detail.get("error", exc.reason)
                except (ValueError, UnicodeDecodeError):
                    message = str(exc.reason)
                raise TransportError(message, status=exc.code) from exc
            except (urllib.error.URLError, TimeoutError, ConnectionError,
                    OSError) as exc:
                last_error = exc
                if attempt < self.retries:
                    time.sleep(0.1 * (2 ** attempt))  # 0.1s, 0.2s, ...
                    continue
                raise TransportError(
                    f"request to {url} failed after "
                    f"{self.retries + 1} attempt(s): {exc}",
                    status=None) from exc
            try:
                return json.loads(body.decode("utf-8"))
            except (ValueError, UnicodeDecodeError) as exc:
                raise TransportError(
                    f"invalid JSON in response from {url}: {exc}",
                    status=None) from exc
        raise TransportError(str(last_error), status=None)
