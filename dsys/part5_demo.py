"""Part V demo: type a prefix, crawl a tiny fake web, watch latencies and an alert.

Run: python3 -m dsys.part5_demo
"""

from __future__ import annotations

from dsys.part5_autocomplete import AutocompleteTrie
from dsys.part5_crawler import Crawler, RobotsRules
from dsys.part5_metrics import AlertRule, Counter, Gauge, Histogram, SlidingWindow, slo_check


def fake_web():
    """A tiny in-memory web: pages map to (links, content hash)."""
    return {
        "https://news.example/": (["https://news.example/a", "https://news.example/b",
                                   "https://shop.example/item-1"], "hash-root"),
        "https://news.example/a": (["https://news.example/b"], "hash-a"),
        "https://news.example/b": ([], "hash-b"),
        "https://shop.example/item-1": (["https://shop.example/item-2"], "hash-i1"),
        "https://shop.example/item-2": ([], "hash-i2"),
    }


def main() -> None:
    print("== 1. Search autocomplete (Chapter 22) ==")
    trie = AutocompleteTrie(k=3)
    for term, score in [("kafka", 900), ("karaoke near me", 800), ("kayak", 450),
                        ("kubernetes", 950), ("kafka vs rabbitmq", 300),
                        ("raft", 600), ("rate limiter", 500)]:
        trie.insert(term, score)
    for prefix in ("k", "ka", "kaf", "x"):
        print(f"  {prefix!r} -> {trie.suggest(prefix)}")

    print("== 2. Web crawler (Chapter 23) ==")
    web = fake_web()
    clock = [0.0]

    def fetcher(url):
        return web.get(url, ([], None))

    robots = RobotsRules()
    robots.add_disallow("shop.example", "/admin")
    crawler = Crawler(fetcher, crawl_delay=1.0, max_depth=3, max_pages_per_host=10,
                      robots=robots, now_fn=lambda: clock[0],
                      sleep_fn=lambda s: clock.__setitem__(0, clock[0] + s))
    crawler.add_seed("https://news.example/")
    pages = crawler.crawl(max_pages=10)
    print(f"  fetched {len(pages)} pages: {pages}")
    print(f"  stats: {crawler.stats} (seen-set size: {crawler.seen_count})")

    print("== 3. Metrics and monitoring (Chapter 24) ==")
    requests = Counter("http_requests_total")
    queue = Gauge("queue_depth")
    lat = Histogram("http_request_duration_seconds")
    window = SlidingWindow(window_seconds=60.0)
    samples = [0.040] * 57 + [0.900] * 3  # minute 20 from the book: 57s at 40ms, 3s at 900ms
    for i, s in enumerate(samples):
        requests.inc()
        lat.observe(s)
        window.add(s, timestamp=float(i))
    queue.set(12)
    print(f"  requests: {requests.value:.0f}, queue depth: {queue.value:.0f}")
    print(f"  latency p50={lat.p50():.3f}s p95={lat.p95():.3f}s p99={lat.p99():.3f}s")
    rollup = window.rollup()
    print(f"  60s rollup: min={rollup['min']:.3f} max={rollup['max']:.3f} "
          f"mean={rollup['mean']:.3f} (mean hides the 900ms spike; max keeps it)")
    alert = AlertRule("high-p99", threshold=0.5, for_seconds=5.0)
    for t in range(8):
        state = alert.evaluate(lat.p99(), now=float(t))
        print(f"  t={t}s p99=0.900s -> alert {state}")
    print(f"  alert firing: {alert.is_firing()}")
    print(f"  SLO check (57 good of 60, target 0.95): {slo_check(57, 60, 0.95)}")
    print("Demo done.")


if __name__ == "__main__":
    main()
