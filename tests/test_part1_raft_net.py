"""Tests for the networked Raft cluster (part1_raft_net).

Three RaftNodes in one process, talking over real HTTP on ephemeral
ports, plus a TLS variant. Polling with deadlines throughout: no fixed
sleeps longer than a tick.
"""

import base64
import shutil
import time
from pathlib import Path

import pytest

from dsys.part1_raft import AppendRequest, VoteRequest
from dsys.part1_raft_net import (
    RaftNode,
    decode_message,
    encode_message,
)
from dsys.part1_wal import Change, Record
from dsys.transport import Client, TransportError, generate_certs, make_token

LEADER_WAIT = 15.0
COMMIT_WAIT = 10.0


def wait_until(fn, timeout, what):
    """Poll fn() until truthy; return its value or raise on timeout."""
    deadline = time.monotonic() + timeout
    while True:
        try:
            got = fn()
        except TransportError:
            got = None
        if got:
            return got
        if time.monotonic() > deadline:
            raise TimeoutError(f"timed out waiting for {what}")
        time.sleep(0.05)


def free_port() -> int:
    """Return a currently free localhost port."""
    import socket
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def make_nodes(tmp_path, token, tls=None):
    """Build 3 nodes on fixed ports (so a restart reuses its address).

    Ports are fixed up front, so the peers dict is complete before any
    node starts: a restarted node comes back on the same URL and the
    leader finds it without any re-registration.
    """
    tls = tls or {}
    scheme = "https" if tls else "http"
    ports = {i: free_port() for i in (1, 2, 3)}
    peers = {i: f"{scheme}://127.0.0.1:{ports[i]}" for i in (1, 2, 3)}
    nodes = []
    for node_id in (1, 2, 3):
        nodes.append(RaftNode(node_id, peers, tmp_path / f"node{node_id}",
                              token, port=ports[node_id], **tls))
    for node in nodes:
        node.start()
    return nodes, ports


def wait_leader(nodes, timeout=LEADER_WAIT):
    """Return the node that is currently leader, or raise on timeout."""
    return wait_until(
        lambda: next((n for n in nodes if n.status()["role"] == "leader"),
                     None),
        timeout, "a leader")


def wait_committed(node, sequence, timeout=COMMIT_WAIT):
    wait_until(lambda: node.status()["committed"] >= sequence or None,
               timeout, f"commit of sequence {sequence}")


def client_for(node, token, tls=None):
    return Client(node.url, token, cafile=(tls or {}).get("cafile"),
                  timeout=5.0, retries=1)


def propose(client, key, value):
    """Propose one key; return its sequence (raises on an error reply)."""
    resp = client.post("/propose", {"key": key, "value": value})
    assert "sequence" in resp, f"propose failed: {resp}"
    return resp["sequence"]


def read(client, key):
    """Read one key from the leader; return the string value."""
    resp = client.post("/get", {"key": key})
    assert resp.get("value_b64") is not None, f"read failed: {resp}"
    return base64.b64decode(resp["value_b64"]).decode("utf-8")


# -- encoding ---------------------------------------------------------------

def test_message_roundtrip():
    """Every message kind survives JSON encode/decode, bytes included."""
    cases = [
        ("vote", VoteRequest(term=3, candidate=2, last_sequence=7,
                             last_term=2)),
        ("append", AppendRequest(
            term=3, leader=1, previous_sequence=7, previous_term=2,
            records=[Record(8, Change.put("k", b"\x00\xff"))],
            committed_sequence=5)),
    ]
    for message in cases:
        assert decode_message(encode_message(message)) == message


# -- the cluster ------------------------------------------------------------

def test_elect_propose_read(tmp_path):
    """Three nodes elect a leader; writes through it read back."""
    token = make_token()
    nodes, _ports = make_nodes(tmp_path, token)
    try:
        leader = wait_leader(nodes)
        client = client_for(leader, token)
        seqs = [propose(client, f"key{n}", f"value{n}") for n in range(3)]
        for seq in seqs:
            wait_committed(leader, seq)
        for n in range(3):
            assert read(client, f"key{n}") == f"value{n}"
        # A follower refuses client writes with a 503 and names the leader.
        follower = next(n for n in nodes if n is not leader)
        with pytest.raises(TransportError) as excinfo:
            client_for(follower, token).post(
                "/propose", {"key": "nope", "value": "nope"})
        assert excinfo.value.status == 503
    finally:
        for node in nodes:
            node.stop()


def test_follower_restart_catches_up(tmp_path):
    """A stopped follower restarts on the same dir and catches up."""
    token = make_token()
    nodes, _ports = make_nodes(tmp_path, token)
    try:
        leader = wait_leader(nodes)
        client = client_for(leader, token)
        seq = propose(client, "before", "1")
        wait_committed(leader, seq)

        follower = next(n for n in nodes if n is not leader)
        follower.stop()
        seq = propose(client, "during", "2")
        wait_committed(leader, seq)

        restarted = RaftNode(follower.id, follower.peers,
                             tmp_path / f"node{follower.id}", token,
                             port=_ports[follower.id])
        restarted.start()
        try:
            wait_until(
                lambda: restarted.status()["committed"] >= seq or None,
                COMMIT_WAIT, "restarted follower to catch up")
            # It rejoined: a write after the restart still commits.
            seq = propose(client, "after", "3")
            wait_committed(leader, seq)
            wait_committed(restarted, seq)
            assert read(client, "before") == "1"
            assert read(client, "during") == "2"
            assert read(client, "after") == "3"
        finally:
            restarted.stop()
    finally:
        for node in nodes:
            if node is not follower:
                node.stop()


def test_unauthenticated_rejected(tmp_path):
    """A wrong Bearer token is 401, before any handler runs."""
    token = make_token()
    nodes, _ports = make_nodes(tmp_path, token)
    try:
        leader = wait_leader(nodes)
        bad = Client(leader.url, "wrong-token", timeout=2.0, retries=0)
        with pytest.raises(TransportError) as excinfo:
            bad.post("/propose", {"key": "k", "value": "v"})
        assert excinfo.value.status == 401
    finally:
        for node in nodes:
            node.stop()


def test_tls_cluster(tmp_path):
    """Same as elect/propose/read, over HTTPS with generated certs."""
    if shutil.which("openssl") is None:
        pytest.skip("openssl CLI not available; cannot generate TLS certs")
    token = make_token()
    tls = generate_certs(str(tmp_path / "certs"))
    nodes, _ports = make_nodes(tmp_path, token, tls=tls)
    try:
        leader = wait_leader(nodes)
        client = client_for(leader, token, tls=tls)
        seq = propose(client, "secure", "yes")
        wait_committed(leader, seq)
        assert read(client, "secure") == "yes"
    finally:
        for node in nodes:
            node.stop()
