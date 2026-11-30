#!/usr/bin/env python3
"""Measure real performance numbers for the Distributed Systems Python repo.

Runs on this machine, with real wall-clock time: in-process KV put/get,
WAL append with and without fsync, and the networked 3-node Raft cluster
(propose throughput and read latency through the leader, plus time to
first leader). Prints a table and writes JSON to scripts/benchmark-results.json.

Usage: python3 scripts/benchmark.py [--out FILE]
Stdlib only. Numbers are measurements on this machine, not guarantees.
"""

import argparse
import json
import os
import platform
import shutil
import socket
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dsys.part1_kv import KVStore  # noqa: E402
from dsys.part1_wal import Change, Log  # noqa: E402
from dsys.part1_raft_net import RaftNode  # noqa: E402
from dsys.transport import Client, TransportError, make_token  # noqa: E402

# Each measurement runs until it has done at least this much work, so the
# numbers are stable rather than one lucky (or unlucky) millisecond.
MIN_SECONDS = 1.0
BATCH = 5000


def percentile(sorted_values, pct):
    """Nearest-rank percentile of an already-sorted list (ms)."""
    if not sorted_values:
        return None
    index = min(len(sorted_values) - 1, int(pct / 100.0 * len(sorted_values)))
    return sorted_values[index]


def ms(seconds):
    """Seconds -> milliseconds, rounded to 3 decimals."""
    return round(seconds * 1000, 3)


def bench_kv():
    """Sequential put/get on the in-memory KVStore."""
    store = KVStore()
    value = b"x" * 16

    # Put: keep appending batches until >= 1 s of work. Latencies come
    # from the last batch only, so the list stays small.
    version = 0
    total_ops, total_time = 0, 0.0
    latencies = []
    while total_time < MIN_SECONDS:
        start = time.perf_counter()
        batch_lat = []
        for i in range(BATCH):
            key = f"key{version:08d}"
            t0 = time.perf_counter()
            store.put(key, value, version)
            batch_lat.append(time.perf_counter() - t0)
            version += 1
        elapsed = time.perf_counter() - start
        total_ops += BATCH
        total_time += elapsed
        latencies = batch_lat
    latencies.sort()
    put = {
        "ops_per_sec": round(total_ops / total_time),
        "p50_ms": ms(percentile(latencies, 50)),
        "p95_ms": ms(percentile(latencies, 95)),
        "ops": total_ops,
        "seconds": round(total_time, 3),
    }

    # Get: read back keys that exist, same batching approach.
    total_ops, total_time = 0, 0.0
    latencies = []
    while total_time < MIN_SECONDS:
        start = time.perf_counter()
        batch_lat = []
        for i in range(BATCH):
            t0 = time.perf_counter()
            entry = store.get(f"key{i:08d}")
            assert entry is not None
            batch_lat.append(time.perf_counter() - t0)
        elapsed = time.perf_counter() - start
        total_ops += BATCH
        total_time += elapsed
        latencies = batch_lat
    latencies.sort()
    get = {
        "ops_per_sec": round(total_ops / total_time),
        "p50_ms": ms(percentile(latencies, 50)),
        "p95_ms": ms(percentile(latencies, 95)),
        "ops": total_ops,
        "seconds": round(total_time, 3),
    }
    return {"kv_put": put, "kv_get": get}


def bench_wal(sync):
    """Append throughput for the WAL, with or without fsync per append.

    The temp dir is under the repo root (real disk), not /tmp: /tmp on
    this machine is tmpfs, where fsync is a no-op and the sync number
    would be a lie.
    """
    tmp = tempfile.mkdtemp(prefix=".bench-wal-", dir=ROOT)
    try:
        log, _recovery = Log.open(tmp, sync=sync)
        try:
            # Small batches for the sync case: one fsync costs ~19 ms on
            # this disk, so a 5000-append batch would take minutes. Run
            # 3 s there so the number rests on ~150 appends.
            batch = 100 if sync else BATCH
            min_seconds = 3.0 if sync else MIN_SECONDS
            total_ops, total_time = 0, 0.0
            while total_time < min_seconds:
                start = time.perf_counter()
                for i in range(batch):
                    log.append(Change.put(f"k{i % 1000}", b"v" * 16))
                total_time += time.perf_counter() - start
                total_ops += batch
                if total_ops >= 200000:  # safety cap for the no-sync case
                    break
            return {
                "ops_per_sec": round(total_ops / total_time),
                "ops": total_ops,
                "seconds": round(total_time, 3),
            }
        finally:
            log.close()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def free_port():
    """Return a currently free localhost port."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def wait_until(fn, timeout, what):
    """Poll fn() until truthy; return (value, seconds) or raise."""
    deadline = time.monotonic() + timeout
    start = time.monotonic()
    while True:
        try:
            got = fn()
        except TransportError:
            got = None
        if got:
            return got, time.monotonic() - start
        if time.monotonic() > deadline:
            raise TimeoutError(f"timed out waiting for {what}")
        time.sleep(0.02)


def bench_raft():
    """3 in-process RaftNodes over plain HTTP: election, propose, read.

    Node data dirs are under the repo root (real disk), not /tmp: /tmp
    on this machine is tmpfs, where the WAL fsync is a no-op.
    """
    tmp = Path(tempfile.mkdtemp(prefix=".bench-raft-", dir=ROOT))
    token = make_token()
    ports = {i: free_port() for i in (1, 2, 3)}
    peers = {i: f"http://127.0.0.1:{ports[i]}" for i in (1, 2, 3)}
    nodes = [RaftNode(i, peers, tmp / f"node{i}", token, port=ports[i])
             for i in (1, 2, 3)]
    result = {}
    try:
        t0 = time.monotonic()
        for node in nodes:
            node.start()
        leader, first_leader_s = wait_until(
            lambda: next((n for n in nodes
                          if n.status()["role"] == "leader"), None),
            15.0, "a leader")
        result["time_to_first_leader_s"] = round(first_leader_s, 3)
        client = Client(leader.url, token, timeout=5.0, retries=1)

        def propose(key, value):
            """Propose once, re-finding the leader if it moved."""
            nonlocal client, leader
            try:
                resp = client.post("/propose", {"key": key, "value": value})
            except TransportError:
                leader, _ = wait_until(
                    lambda: next((n for n in nodes
                                  if n.status()["role"] == "leader"), None),
                    10.0, "a leader")
                client = Client(leader.url, token, timeout=5.0, retries=1)
                resp = client.post("/propose", {"key": key, "value": value})
            assert "sequence" in resp, f"propose failed: {resp}"
            return resp["sequence"]

        # Sequential proposes until >= 1 s of work and at least 200 keys
        # proposed (the read step below reads 200 keys back). Then wait
        # for the last one to commit so every write is really replicated.
        total_ops, total_time = 0, 0.0
        last_seq = 0
        n = 0
        while total_time < MIN_SECONDS or n < 200:
            start = time.perf_counter()
            for _ in range(50):
                last_seq = propose(f"bench{n}", f"value{n}")
                n += 1
            total_time += time.perf_counter() - start
            total_ops += 50
        wait_until(lambda: leader.status()["committed"] >= last_seq or None,
                   10.0, "last propose to commit")
        result["propose_ops_per_sec"] = round(total_ops / total_time)
        result["propose_ops"] = total_ops
        result["propose_seconds"] = round(total_time, 3)

        # Reads through the leader, after everything is committed.
        latencies = []
        t0 = time.monotonic()
        for i in range(200):
            t1 = time.perf_counter()
            resp = client.post("/get", {"key": f"bench{i}"})
            assert resp.get("value_b64") is not None, f"read failed: {resp}"
            latencies.append(time.perf_counter() - t1)
        latencies.sort()
        result["read_ops_per_sec"] = round(200 / (time.monotonic() - t0))
        result["read_p50_ms"] = ms(percentile(latencies, 50))
        result["read_p95_ms"] = ms(percentile(latencies, 95))
        result["read_ops"] = 200
        result["note"] = ("propose returns after the leader appends locally; "
                          "commit and replication finish in the background, "
                          "so propose ops/s is not commit ops/s")
        return result
    finally:
        for node in nodes:
            try:
                node.stop()
            except Exception:
                pass
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser(description="Benchmark the DS Python repo.")
    parser.add_argument("--out", default=str(ROOT / "scripts" / "benchmark-results.json"))
    args = parser.parse_args()

    machine = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpus": os.cpu_count(),
    }
    print(f"machine: {machine['platform']}, "
          f"Python {machine['python']}, {machine['cpus']} CPUs")
    print("measuring (each step runs at least 1 s of work)...")

    measurements = {}
    measurements.update(bench_kv())
    print("kv done")
    measurements["wal_append_no_sync"] = bench_wal(sync=False)
    print("wal (no sync) done")
    measurements["wal_append_sync"] = bench_wal(sync=True)
    print("wal (sync) done")
    measurements["raft"] = bench_raft()
    print("raft done")

    results = {
        "machine": machine,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "notes": ("WAL and Raft data dirs are under the repo root (real disk). "
                  "/tmp on this machine is tmpfs, where fsync is free, so "
                  "numbers measured there would be lies."),
        "measurements": measurements,
    }
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nwrote {args.out}\n")

    def row(name, value, unit=""):
        print(f"{name:<28} {value:>12} {unit}")

    print("== in-process KV (KVStore, 16-byte values) ==")
    row("put throughput", f"{measurements['kv_put']['ops_per_sec']:,}", "ops/s")
    row("put latency p50", measurements["kv_put"]["p50_ms"], "ms")
    row("put latency p95", measurements["kv_put"]["p95_ms"], "ms")
    row("get throughput", f"{measurements['kv_get']['ops_per_sec']:,}", "ops/s")
    row("get latency p50", measurements["kv_get"]["p50_ms"], "ms")
    row("get latency p95", measurements["kv_get"]["p95_ms"], "ms")
    print("== WAL append (16-byte values, one record per append) ==")
    row("append, no fsync", f"{measurements['wal_append_no_sync']['ops_per_sec']:,}", "ops/s")
    row("append, fsync each", f"{measurements['wal_append_sync']['ops_per_sec']:,}", "ops/s")
    print("== networked Raft (3 nodes, plain HTTP, localhost) ==")
    row("time to first leader", measurements["raft"]["time_to_first_leader_s"], "s")
    row("propose throughput", f"{measurements['raft']['propose_ops_per_sec']:,}", "ops/s")
    row("read throughput", f"{measurements['raft']['read_ops_per_sec']:,}", "ops/s")
    row("read latency p50", measurements["raft"]["read_p50_ms"], "ms")
    row("read latency p95", measurements["raft"]["read_p95_ms"], "ms")
    print("\nThese are measurements on this machine, not guarantees.")
    print("Raft propose returns after the leader appends locally; "
          "commit finishes in the background.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
