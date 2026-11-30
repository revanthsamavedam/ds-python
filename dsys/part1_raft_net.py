"""Chapter 4, networked — a real Raft cluster over real HTTP.

This wraps the pure state machine from part1_raft.py (Member) in a node
that runs in its own OS process: a background thread ticks the member on
a real clock (every 50 ms) and delivers each outgoing message to its peer
over HTTP via dsys.transport; incoming messages arrive on POST /raft.

How the pieces fit together:

- ``Member`` still owns all Raft logic: roles, terms, voting, log
  matching, commit. It never touches the network. This module is only
  the driver: clock + delivery + HTTP endpoints.
- A message sent to a peer is POSTed to that peer's /raft endpoint. The
  peer runs it through ``member.handle`` and returns the messages it
  produced as ``{"replies": [...]}``. The *sender* delivers those
  replies: a reply addressed to the sender is fed straight into its own
  member, a reply addressed to a third node is POSTed on to that node.
  Replies to replies are pumped the same way, up to 5 rounds per tick.
  Raft re-sends everything every tick anyway, so a dropped or cut-off
  round is harmless: the next tick retries.
- Crash safety comes free from the WAL: the log and the vote state live
  in ``directory``, so a node restarted with the same directory rejoins
  and the leader replicates the entries it missed.

Transport limits worth knowing: a handler may return a ``(status, payload)``
tuple to choose its HTTP status (``/propose`` and ``/get`` answer 503
when the node cannot serve), otherwise a plain dict is 200 and a handler
exception is 500. Authentication is enforced by the transport before any
handler runs: a missing or wrong Bearer token is 401.
"""

from __future__ import annotations

import base64
import threading
import time
from pathlib import Path

from .part1_kv import StoreError
from .part1_raft import (
    AppendAnswer,
    AppendRequest,
    Member,
    Outgoing,
    VoteAnswer,
    VoteRequest,
)
from .part1_wal import Change, Record
from .transport import Client, Server, TransportError

__all__ = [
    "RaftNode",
    "encode_message",
    "decode_message",
    "encode_outgoing",
    "decode_outgoing",
    "encode_change",
    "decode_change",
]

# How often the background thread ticks the member (50 ms). Election
# timeouts are 10-19 ticks, so a leader normally appears within ~1 s.
TICK_SECONDS = 0.05
# One slow or dead peer must never stall the tick loop: a failed peer is
# skipped for this long, and each delivery attempt gets one short shot.
PEER_TIMEOUT = 1.0
PEER_COOLDOWN = 1.0
# Cap on reply-pump rounds per tick (see module docstring).
MAX_ROUNDS = 5


# -- JSON encoding ------------------------------------------------------------
# Messages travel as plain dicts; values are bytes, so they go base64.

def encode_change(change: Change) -> dict:
    """Encode a Change as a dict (value as base64)."""
    return {
        "kind": change.kind,
        "key": change.key,
        "value_b64": base64.b64encode(change.value).decode("ascii"),
    }


def decode_change(data: dict) -> Change:
    """Decode a Change dict; raises KeyError/ValueError on bad input."""
    return Change(
        kind=data["kind"],
        key=data["key"],
        value=base64.b64decode(data["value_b64"]),
    )


def _encode_record(record: Record) -> dict:
    return {"sequence": record.sequence, "change": encode_change(record.change)}


def _decode_record(data: dict) -> Record:
    return Record(sequence=data["sequence"], change=decode_change(data["change"]))


def encode_message(message: tuple) -> dict:
    """Encode a (kind, dataclass) Raft message as a dict."""
    kind, payload = message
    if kind == "vote":
        return {"kind": "vote", "term": payload.term,
                "candidate": payload.candidate,
                "last_sequence": payload.last_sequence,
                "last_term": payload.last_term}
    if kind == "voted":
        return {"kind": "voted", "term": payload.term,
                "sender": payload.sender, "granted": payload.granted}
    if kind == "append":
        return {"kind": "append", "term": payload.term,
                "leader": payload.leader,
                "previous_sequence": payload.previous_sequence,
                "previous_term": payload.previous_term,
                "records": [_encode_record(r) for r in payload.records],
                "committed_sequence": payload.committed_sequence}
    if kind == "appended":
        return {"kind": "appended", "term": payload.term,
                "sender": payload.sender, "appended": payload.appended,
                "last_sequence": payload.last_sequence}
    raise ValueError(f"unknown message kind {kind!r}")


def decode_message(data: dict) -> tuple:
    """Decode a message dict to (kind, dataclass); raises on bad input."""
    kind = data["kind"]
    if kind == "vote":
        return ("vote", VoteRequest(term=data["term"],
                                    candidate=data["candidate"],
                                    last_sequence=data["last_sequence"],
                                    last_term=data["last_term"]))
    if kind == "voted":
        return ("voted", VoteAnswer(term=data["term"], sender=data["sender"],
                                    granted=data["granted"]))
    if kind == "append":
        return ("append", AppendRequest(
            term=data["term"], leader=data["leader"],
            previous_sequence=data["previous_sequence"],
            previous_term=data["previous_term"],
            records=[_decode_record(r) for r in data["records"]],
            committed_sequence=data["committed_sequence"]))
    if kind == "appended":
        return ("appended", AppendAnswer(
            term=data["term"], sender=data["sender"],
            appended=data["appended"], last_sequence=data["last_sequence"]))
    raise ValueError(f"unknown message kind {kind!r}")


def encode_outgoing(outgoing: Outgoing) -> dict:
    """Encode an Outgoing as {"to": id, "message": {...}}."""
    return {"to": outgoing.to, "message": encode_message(outgoing.message)}


def decode_outgoing(data: dict) -> Outgoing:
    """Decode an Outgoing dict; raises on bad input."""
    return Outgoing(to=data["to"], message=decode_message(data["message"]))


# -- the node -----------------------------------------------------------------

class RaftNode:
    """One Raft member speaking real HTTP.

    ``peers`` maps node id -> base URL (``http://127.0.0.1:9001``).
    The dict is read live on every delivery, so it may be filled in
    after construction: build all nodes first, then set each one's URL.
    The node's own id may be present in the dict; it is ignored.
    """

    def __init__(self, node_id: int, peers: dict, directory,
                 token: str, port: int = 0, certfile=None, keyfile=None,
                 cafile=None, tick_seconds: float = TICK_SECONDS,
                 sync: bool = True):
        self.id = node_id
        self.peers = peers  # live dict: id -> base URL
        self.directory = Path(directory)
        self.token = token
        self._cafile = cafile
        self._tick_seconds = tick_seconds
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._clients: dict = {}  # peer id -> (url, Client)
        self._peer_down_until: dict = {}  # peer id -> monotonic deadline
        peer_ids = [i for i in self.peers if i != node_id]
        self.member = Member(directory, node_id, peer_ids, sync=sync)
        self._server = Server("127.0.0.1", port, token,
                              certfile=certfile, keyfile=keyfile,
                              cafile=cafile)
        self._server.add_handler("/raft", self._on_raft)
        self._server.add_handler("/propose", self._on_propose)
        self._server.add_handler("/get", self._on_get)
        self._server.add_handler("/status", self._on_status)

    # -- lifecycle ------------------------------------------------------------
    @property
    def url(self) -> str:
        """Base URL of this node's server, e.g. http://127.0.0.1:9001."""
        return self._server.url

    def start(self):
        """Start the HTTP server and the tick thread; returns self."""
        self._server.start()
        if self._thread is None:
            self._stop.clear()
            self._thread = threading.Thread(
                target=self._run, daemon=True, name=f"raft-tick-{self.id}")
            self._thread.start()
        return self

    def stop(self):
        """Stop the tick thread and the server, then close the WAL."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None
        self._server.stop()
        with self._lock:
            self.member.close()

    def status(self) -> dict:
        """Current state: id, term, role, leader, committed, last_sequence."""
        with self._lock:
            m = self.member
            return {"id": m.id, "term": m.term, "role": m.role,
                    "leader": m.leader, "committed": m.committed,
                    "last_sequence": m.last_sequence()}

    # -- the clock ------------------------------------------------------------
    def _run(self):
        """Tick the member every tick_seconds and deliver what it emits."""
        while not self._stop.wait(self._tick_seconds):
            try:
                with self._lock:
                    outgoing = self.member.tick()
                self._pump(outgoing)
            except Exception as exc:  # never let the tick thread die
                print(f"[node {self.id}] tick error: {exc}", flush=True)

    # -- delivery -------------------------------------------------------------
    def _pump(self, outgoing):
        """Deliver outgoing messages, feeding replies back in.

        A reply addressed to this node is handled locally; a reply to
        another node is POSTed on to it. Up to MAX_ROUNDS rounds: Raft
        re-sends everything on the next tick anyway, so cutting a long
        chain short loses nothing.
        """
        pending = list(outgoing)
        for _ in range(MAX_ROUNDS):
            if not pending:
                return
            nxt = []
            for out in pending:
                if out.to == self.id:
                    with self._lock:
                        nxt.extend(self.member.handle(out.message))
                else:
                    nxt.extend(self._post_to_peer(out.to, out.message))
            pending = nxt

    def _client_for(self, peer_id: int):
        """Client for a peer, built lazily from the live peers dict."""
        url = self.peers.get(peer_id)
        if not url:
            return None
        cached = self._clients.get(peer_id)
        if cached is not None and cached[0] == url:
            return cached[1]
        client = Client(url, self.token, cafile=self._cafile,
                        timeout=PEER_TIMEOUT, retries=0)
        self._clients[peer_id] = (url, client)
        return client

    def _post_to_peer(self, peer_id: int, message: tuple) -> list:
        """POST one message to a peer's /raft; return its decoded replies.

        A dead peer is skipped for PEER_COOLDOWN afterwards, so one
        slow socket can never stall the tick loop.
        """
        now = time.monotonic()
        if now < self._peer_down_until.get(peer_id, 0):
            return []
        client = self._client_for(peer_id)
        if client is None:
            return []
        try:
            resp = client.post("/raft", {"message": encode_message(message)})
        except TransportError:
            self._peer_down_until[peer_id] = now + PEER_COOLDOWN
            return []
        replies = []
        for raw in resp.get("replies", []) or []:
            try:
                replies.append(decode_outgoing(raw))
            except (KeyError, TypeError, ValueError):
                continue
        return replies

    # -- HTTP handlers (all run under the transport's Bearer check) -----------
    def _on_raft(self, payload: dict) -> dict:
        """Run one peer message through the member; return its replies."""
        try:
            message = decode_message(payload["message"])
        except (KeyError, TypeError, ValueError) as exc:
            return {"error": f"bad raft message: {exc}"}
        with self._lock:
            outgoing = self.member.handle(message)
        return {"replies": [encode_outgoing(o) for o in outgoing]}

    def _on_propose(self, payload: dict) -> dict:
        """Append a client write; leader only. Returns {"sequence": n}."""
        key = payload.get("key")
        if not isinstance(key, str) or not key:
            return {"error": "propose needs a non-empty string key"}
        if "value_b64" in payload:
            try:
                raw = base64.b64decode(payload["value_b64"])
            except (TypeError, ValueError):
                return {"error": "value_b64 is not valid base64"}
        elif isinstance(payload.get("value"), str):
            raw = payload["value"].encode("utf-8")
        else:
            return {"error": "propose needs a string value or value_b64"}
        with self._lock:
            if self.member.role != "leader":
                return 503, {"error": "not leader", "leader": self.member.leader}
            try:
                sequence = self.member.propose(Change.put(key, raw))
            except StoreError as exc:
                return {"error": str(exc)}
        return {"sequence": sequence}

    def _on_get(self, payload: dict) -> dict:
        """Read a committed value; leader only, and only when it can_read().

        Returns {"value_b64": ...} or {"value_b64": null} when absent.
        """
        key = payload.get("key")
        if not isinstance(key, str) or not key:
            return {"error": "get needs a non-empty string key"}
        with self._lock:
            if self.member.role != "leader" or not self.member.can_read():
                return 503, {"error": "not readable", "leader": self.member.leader}
            entry = self.member.get(key)
        if entry is None:
            return {"value_b64": None}
        return {"value_b64": base64.b64encode(entry.value).decode("ascii")}

    def _on_status(self, payload: dict) -> dict:
        """Return the node's current state (see status())."""
        return self.status()
