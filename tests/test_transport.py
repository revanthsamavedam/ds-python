"""Tests for dsys.transport: auth, TLS, errors, retries."""

import json
import os
import socket
import urllib.error
import urllib.request

import pytest

from dsys.transport import Client, Server, TransportError, generate_certs, make_token

HOST = "127.0.0.1"


def _echo(payload):
    return {"ok": True, "got": payload}


def _boom(payload):
    raise ValueError("boom")


def _raw_post(url, data=b"{}", headers=None):
    req = urllib.request.Request(
        url, data=data, method="POST", headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


@pytest.fixture()
def http_server():
    token = make_token()
    server = Server(HOST, 0, token)
    server.add_handler("/echo", _echo)
    server.add_handler("/boom", _boom)
    server.start()
    try:
        yield server, token
    finally:
        server.stop()


@pytest.fixture(scope="session")
def certs(tmp_path_factory):
    directory = tmp_path_factory.mktemp("certs")
    return generate_certs(directory)


@pytest.fixture()
def https_server(certs):
    token = make_token()
    server = Server(HOST, 0, token,
                    certfile=certs["certfile"], keyfile=certs["keyfile"])
    server.add_handler("/echo", _echo)
    server.add_handler("/boom", _boom)
    server.start()
    try:
        yield server, token, certs
    finally:
        server.stop()


# --- auth -----------------------------------------------------------------

def test_unauthenticated_request_rejected(http_server):
    server, _token = http_server
    status, body = _raw_post(server.url + "/echo")
    assert status == 401
    assert body == {"error": "unauthorized"}


def test_wrong_token_rejected(http_server):
    server, token = http_server
    client = Client(server.url, token="definitely-not-the-token")
    with pytest.raises(TransportError) as excinfo:
        client.post("/echo", {"x": 1})
    assert excinfo.value.status == 401


def test_correct_token_reaches_handler(http_server):
    server, token = http_server
    client = Client(server.url, token)
    assert client.post("/echo", {"x": 1}) == {"ok": True, "got": {"x": 1}}


# --- error mapping ---------------------------------------------------------

def test_malformed_json_400(http_server):
    server, token = http_server
    status, body = _raw_post(
        server.url + "/echo", data=b"{not json",
        headers={"Authorization": f"Bearer {token}",
                 "Content-Type": "application/json"})
    assert status == 400
    assert "error" in body


def test_handler_exception_500(http_server):
    server, token = http_server
    client = Client(server.url, token)
    with pytest.raises(TransportError) as excinfo:
        client.post("/boom", {})
    assert excinfo.value.status == 500
    assert "boom" in excinfo.value.message


def test_unknown_path_404(http_server):
    server, token = http_server
    client = Client(server.url, token)
    with pytest.raises(TransportError) as excinfo:
        client.post("/nope", {})
    assert excinfo.value.status == 404


# --- plain HTTP ------------------------------------------------------------

def test_plain_http_round_trip(http_server):
    server, token = http_server
    assert server.url.startswith("http://")
    client = Client(server.url, token)
    assert client.post("/echo", {"hello": "world"})["got"] == {"hello": "world"}


def test_server_binds_free_port(http_server):
    server, _token = http_server
    assert urlsplit_port(server.url) != 0


def urlsplit_port(url):
    from urllib.parse import urlsplit
    return urlsplit(url).port


# --- HTTPS -----------------------------------------------------------------

def test_generate_certs_twice(tmp_path):
    first = generate_certs(tmp_path)
    second = generate_certs(tmp_path)
    assert first == second
    for key in ("cafile", "certfile", "keyfile"):
        assert os.path.exists(first[key])
    assert os.stat(first["keyfile"]).st_mode & 0o777 == 0o600


def test_https_round_trip(https_server):
    server, token, certs = https_server
    assert server.url.startswith("https://")
    client = Client(server.url, token, cafile=certs["cafile"])
    assert client.post("/echo", {"secure": True}) == {
        "ok": True, "got": {"secure": True}}


def test_https_without_cafile_raises(https_server):
    server, token, _certs = https_server
    client = Client(server.url, token)  # no cafile: fail closed
    with pytest.raises(TransportError) as excinfo:
        client.post("/echo", {})
    assert excinfo.value.status is None
    assert "cafile" in excinfo.value.message


def test_https_wrong_ca_rejected(https_server, tmp_path):
    server, token, _certs = https_server
    other = generate_certs(tmp_path / "other")
    client = Client(server.url, token, cafile=other["cafile"])
    with pytest.raises(TransportError):
        client.post("/echo", {})


# --- client behaviour ------------------------------------------------------

def test_client_retry_on_refused_connection_raises():
    with socket.socket() as sock:
        sock.bind((HOST, 0))
        free_port = sock.getsockname()[1]
    # nothing is listening on free_port any more
    client = Client(f"http://{HOST}:{free_port}", make_token(),
                    timeout=1.0, retries=2)
    with pytest.raises(TransportError) as excinfo:
        client.post("/echo", {})
    assert excinfo.value.status is None


def test_make_token():
    a, b = make_token(), make_token()
    assert isinstance(a, str) and a
    assert a != b
    assert len(make_token(nbytes=16)) >= 16


def test_handler_tuple_status(http_server):
    """A handler returning (status, payload) sets the HTTP status."""
    server, token = http_server
    server.add_handler("/created", lambda payload: (201, {"id": 7}))
    client = Client(server.url, token)
    assert client.post("/created", {}) == {"id": 7}
    status, body = _raw_post(
        server.url + "/created", headers={"Authorization": f"Bearer {token}"})
    assert status == 201 and body == {"id": 7}
