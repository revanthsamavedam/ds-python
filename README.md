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

Total: **157 tests, all passing.**

## Run it

```bash
python3 -m pytest tests/ -q          # 157 passed
python3 run_all.py                    # all 6 part demos + tests
python3 -m dsys.part1_demo            # 3-node replicated KV: write, kill leader, elect, read
python3 -m dsys.part4_demo            # charge once on retry, book a seat, dispatch a ride
```

Python 3.12, no dependencies for the code itself. Pytest is only needed to run the tests.

## Companion site

`~/workspace/distributed-systems-website/` — `build.py` regenerates the static site from `content/chNN.html` (one fragment per chapter: plain-words intro, animated diagram, detailed plain-words explanation, Python project, try-it, checks) and `deploy.py` deploys it to Vercel.

## Honest limits

Learning models, not production systems. Single process, no real network, no TLS, no auth, simplified failure handling. Raft is a pure state machine driven by ticks. Where Python's stdlib differs from the book's Rust crates, the code says so: the WAL uses IEEE CRC-32 (`zlib.crc32`) instead of CRC-32C, and the hash ring uses SHA-256 truncated to 64 bits.
