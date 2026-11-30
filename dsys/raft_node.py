"""Run one networked Raft node as its own OS process.

Usage:
    python3 -m dsys.raft_node --id 1 --port 9001 \\
        --peers 1=http://127.0.0.1:9001,2=http://127.0.0.1:9002,3=http://127.0.0.1:9003 \\
        --dir /tmp/raft1 --token $RAFT_TOKEN [--tls-dir DIR]

The token comes from --token or the RAFT_TOKEN environment variable.
With --tls-dir, the node serves HTTPS using <dir>/ca.crt (to verify
peers), <dir>/server.crt and <dir>/server.key; the same three files can
also be passed individually with --cafile/--certfile/--keyfile.

The node logs leader changes and commit progress to stdout, and shuts
down cleanly (closing the WAL) on SIGINT or SIGTERM.
"""

from __future__ import annotations

import argparse
import os
import signal
import sys
import threading
from pathlib import Path

from .part1_raft_net import RaftNode


def parse_peers(spec: str) -> dict:
    """Parse "1=http://127.0.0.1:9001,2=http://..." into {1: url, ...}."""
    peers = {}
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        node_id, url = part.split("=", 1)
        peers[int(node_id)] = url.strip()
    return peers


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run one networked Raft node.")
    parser.add_argument("--id", type=int, required=True,
                        help="this node's id, e.g. 1")
    parser.add_argument("--port", type=int, required=True,
                        help="port to listen on, e.g. 9001")
    parser.add_argument("--peers", required=True,
                        help="id=url pairs, e.g. "
                             "1=http://127.0.0.1:9001,2=http://127.0.0.1:9002")
    parser.add_argument("--dir", required=True,
                        help="data directory (WAL + vote state live here)")
    parser.add_argument("--token", default=None,
                        help="Bearer token (or set RAFT_TOKEN)")
    parser.add_argument("--tls-dir", default=None,
                        help="directory holding ca.crt, server.crt, server.key")
    parser.add_argument("--cafile", default=None)
    parser.add_argument("--certfile", default=None)
    parser.add_argument("--keyfile", default=None)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    token = args.token or os.environ.get("RAFT_TOKEN")
    if not token:
        print("error: no token: pass --token or set RAFT_TOKEN",
              file=sys.stderr)
        return 2
    cafile, certfile, keyfile = args.cafile, args.certfile, args.keyfile
    if args.tls_dir:
        tls_dir = Path(args.tls_dir)
        cafile = cafile or str(tls_dir / "ca.crt")
        certfile = certfile or str(tls_dir / "server.crt")
        keyfile = keyfile or str(tls_dir / "server.key")
    node = RaftNode(args.id, parse_peers(args.peers), args.dir, token,
                    port=args.port, certfile=certfile, keyfile=keyfile,
                    cafile=cafile)
    node.start()
    print(f"[node {args.id}] listening on {node.url} "
          f"(dir {args.dir})", flush=True)

    stop = threading.Event()

    def _halt(signum, _frame):
        stop.set()

    signal.signal(signal.SIGINT, _halt)
    signal.signal(signal.SIGTERM, _halt)

    last_leader, last_committed = None, -1
    while not stop.wait(0.5):
        st = node.status()
        if st["leader"] != last_leader:
            print(f"[node {args.id}] leader is now {st['leader']} "
                  f"(term {st['term']}, I am {st['role']})", flush=True)
            last_leader = st["leader"]
        if st["committed"] != last_committed:
            print(f"[node {args.id}] committed up to sequence "
                  f"{st['committed']} of {st['last_sequence']}", flush=True)
            last_committed = st["committed"]
    print(f"[node {args.id}] shutting down", flush=True)
    node.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
