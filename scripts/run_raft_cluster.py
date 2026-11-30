#!/usr/bin/env python3
"""End-to-end demo: three real Raft processes, a leader kill, a restart.

Spawns three `python3 -m dsys.raft_node` subprocesses (fresh token +
TLS certs from generate_certs), waits for a leader, writes 5 keys,
SIGKILLs the leader, waits for a new leader, writes 3 more keys,
restarts the killed node on its same data dir, waits for it to catch
up, then reads all 8 keys from the leader. Prints PASS/FAIL plus
timings; exits 0 only on PASS. Node logs go to <workdir>/node<N>.log.

Usage: python3 scripts/run_raft_cluster.py
"""

import base64
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dsys.transport import Client, TransportError, generate_certs, make_token  # noqa: E402

IDS = (1, 2, 3)
DEADLINE = 20.0  # seconds for each wait


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def wait_until(what, fn, deadline=DEADLINE):
    """Poll fn() until truthy; return (value, seconds) or raise on timeout."""
    start = time.monotonic()
    while True:
        try:
            got = fn()
        except TransportError:
            got = None
        if got:
            return got, time.monotonic() - start
        if time.monotonic() - start > deadline:
            raise TimeoutError(f"timed out waiting for {what}")
        time.sleep(0.05)


class Cluster:
    """Three raft_node subprocesses plus a client per node."""

    def __init__(self, workdir):
        self.workdir = workdir
        self.token = make_token()
        self.certs = generate_certs(str(workdir / "certs"))
        self.ports = {i: free_port() for i in IDS}
        self.urls = {i: f"https://127.0.0.1:{self.ports[i]}" for i in IDS}
        peers = ",".join(f"{i}={self.urls[i]}" for i in IDS)
        self.procs, self.clients, self.logs = {}, {}, {}
        for i in IDS:
            log = open(workdir / f"node{i}.log", "w")
            self.logs[i] = log
            self.procs[i] = self._spawn(i, peers, log)
            self.clients[i] = Client(self.urls[i], self.token,
                                     cafile=self.certs["cafile"],
                                     timeout=2.0, retries=1)

    def _spawn(self, node_id, peers, log):
        return subprocess.Popen(
            [sys.executable, "-m", "dsys.raft_node",
             "--id", str(node_id), "--port", str(self.ports[node_id]),
             "--peers", peers, "--dir", str(self.workdir / f"node{node_id}"),
             "--token", self.token,
             "--cafile", self.certs["cafile"],
             "--certfile", self.certs["certfile"],
             "--keyfile", self.certs["keyfile"]],
            cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT)

    def status(self, node_id):
        return self.clients[node_id].post("/status", {})

    def leader(self, among=IDS):
        for i in among:
            try:
                if self.status(i)["role"] == "leader":
                    return i
            except TransportError:
                continue
        return None

    def propose(self, leader_id, key, value):
        """Propose one key and wait until it is committed."""
        resp = self.clients[leader_id].post(
            "/propose", {"key": key, "value": value})
        if "sequence" not in resp:
            raise RuntimeError(f"propose failed: {resp}")
        wait_until(f"commit of {key}",
                   lambda: self.status(leader_id)["committed"] >= resp["sequence"])

    def read(self, leader_id, key):
        resp = self.clients[leader_id].post("/get", {"key": key})
        if resp.get("value_b64") is None:
            raise RuntimeError(f"read of {key} failed: {resp}")
        return base64.b64decode(resp["value_b64"]).decode("utf-8")

    def shutdown(self):
        for proc in self.procs.values():
            if proc.poll() is None:
                proc.terminate()
        for proc in self.procs.values():
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
        for log in self.logs.values():
            log.close()


def main() -> int:
    workdir = Path(tempfile.mkdtemp(prefix="raft-cluster-"))
    cluster = Cluster(workdir)
    timings = {}
    try:
        _, timings["first leader"] = wait_until(
            "first leader", lambda: cluster.leader())
        leader = cluster.leader()
        print(f"leader elected: node {leader} "
              f"({timings['first leader']:.1f}s)")

        written = {}
        for n in range(1, 6):
            cluster.propose(leader, f"key{n}", f"value{n}")
            written[f"key{n}"] = f"value{n}"
        print("proposed 5 keys through the leader")

        cluster.procs[leader].kill()  # SIGKILL: no graceful shutdown
        cluster.procs[leader].wait()
        print(f"killed leader (node {leader})")
        survivors = [i for i in IDS if i != leader]
        _, timings["new leader"] = wait_until(
            "new leader", lambda: cluster.leader(survivors))
        leader = cluster.leader(survivors)
        print(f"new leader: node {leader} ({timings['new leader']:.1f}s)")

        for n in range(6, 9):
            cluster.propose(leader, f"key{n}", f"value{n}")
            written[f"key{n}"] = f"value{n}"
        print("proposed 3 more keys through the new leader")

        peers = ",".join(f"{i}={cluster.urls[i]}" for i in IDS)
        dead = [i for i in IDS if i not in survivors][0]
        log = open(workdir / "restart.log", "w")
        cluster.procs[dead] = cluster._spawn(dead, peers, log)
        cluster.logs[dead] = log
        target = cluster.status(leader)["committed"]
        _, timings["catch-up"] = wait_until(
            "catch-up",
            lambda: cluster.status(dead)["committed"] >= target)
        print(f"restarted node {dead} caught up "
              f"({timings['catch-up']:.1f}s)")

        for key, value in written.items():
            if cluster.read(leader, key) != value:
                raise RuntimeError(f"{key} came back wrong")
        print("all 8 keys read back correctly from the leader")
    except Exception as exc:
        print(f"FAIL: {exc}")
        for i in IDS:
            try:
                print(f"--- node{i}.log (tail) ---")
                print((workdir / f"node{i}.log").read_text()[-2000:])
            except OSError:
                pass
        return 1
    finally:
        cluster.shutdown()
        shutil.rmtree(workdir, ignore_errors=True)
    print("PASS  " + "  ".join(f"{k}: {v:.1f}s" for k, v in timings.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
