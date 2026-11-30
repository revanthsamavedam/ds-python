# Distributed Systems in Python

A chapter-by-chapter Python rebuild of **_Distributed Systems from the Ground Up_** by Arpan Pathak (first edition, 2026; 653 pages, 28 chapters, 6 parts). The book's implementations are in Rust; this repo translates every system to Python, standard library only, with tests and a runnable demo per part.

The companion site explains the book's ideas in plain words, in detail; nothing is quoted from the book. The Python code here is an original translation.

## Layout

| Part | Chapters | Modules | Tests |
| --- | --- | --- | --- |
| I — Distributed Key-Value Store | 1–6 | `dsys/part1_kv.py`, `part1_wal.py`, `part1_replication.py`, `part1_raft.py`, `part1_router.py`, `part1_group_commit.py` | 32 |
| II — Core Infrastructure Primitives | 7–13 | `dsys/part2_rate_limiter.py`, `part2_id_generator.py`, `part2_cache.py`, `part2_lock.py`, `part2_queue.py`, `part2_scheduler.py`, `part2_notification.py` | 40 |
| III — Content, Media, and Communication | 14–18 | `dsys/part3_url_shortener.py`, `part3_news_feed.py`, `part3_object_store.py`, `part3_video.py`, `part3_chat.py` | 21 |
| IV — Transactional and Marketplace Systems | 19–21 | `dsys/part4_payment.py`, `part4_ticket.py`, `part4_ride.py` | 15 |
| V — Search, Indexing, and Observability | 22–24 | `dsys/part5_autocomplete.py`, `part5_crawler.py`, `part5_metrics.py` | 19 |
| VI — Collaboration and Low-Latency Streaming | 25–28 | `dsys/part6_filesync.py`, `part6_collab.py`, `part6_exchange.py`, `part6_clicks.py` | 30 |

Total: **177 tests, all passing.**

## Run it

```bash
python3 -m pytest tests/ -q          # 177 passed
python3 run_all.py                    # all 6 part demos + tests
python3 -m dsys.part1_demo            # 3-node replicated KV: write, kill leader, elect, read
python3 -m dsys.part4_demo            # charge once on retry, book a seat, dispatch a ride
```

Python 3.12, no dependencies for the code itself. Pytest is only needed to run the tests.

## Companion site

`~/workspace/distributed-systems-website/` — `build.py` regenerates the static site from `content/chNN.html` (one fragment per chapter: plain-words intro, animated diagram, detailed plain-words explanation, Python project, try-it, checks) and `deploy.py` deploys it to Vercel.

## Almost real

Chapter 4 Raft also runs as a real cluster: three separate processes
over real HTTP (`dsys/part1_raft_net.py`, `dsys/raft_node.py`), with a
bearer token checked on every request and optional TLS from
openssl-generated certificates (`dsys/transport.py`).

```bash
python3 scripts/run_raft_cluster.py   # elect, write 5, SIGKILL leader,
                                      # elect again, write 3, restart, read 8
python3 scripts/benchmark.py          # real numbers -> scripts/benchmark-results.json
```

Measured on this dev VM, 4 cores: first leader ~0.8s, new leader after
kill ~0.4s, catch-up ~0.8s; writes through the leader ~32/s (each waits
for a ~21ms disk fsync), reads ~900/s, p50 ~1.0ms, p95 ~1.8ms.
Measurements, not guarantees. The other 24 chapters are still
single-process models.

## Honest limits

Learning models, not production systems. Everything except the Chapter 4 Raft cluster runs in one process, with no real network, no TLS, no auth, and simplified failure handling. The Raft cluster is real processes over HTTP, but on one machine only, with self-signed certificates, and it has survived a kill and restart, not a real network split. Where Python's stdlib differs from the book's Rust crates, the code says so: the WAL uses IEEE CRC-32 (`zlib.crc32`) instead of CRC-32C, and the hash ring uses SHA-256 truncated to 64 bits.
