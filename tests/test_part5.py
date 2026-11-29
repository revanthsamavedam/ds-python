"""Tests for Part V: autocomplete (ch22), crawler (ch23), metrics (ch24).

In-memory only; the crawler uses a fake fetcher, never the real network.
"""

import math

import pytest

from dsys.part5_autocomplete import AutocompleteTrie, decayed_score
from dsys.part5_crawler import Crawler, RobotsRules, canonicalize
from dsys.part5_metrics import (
    AlertRule,
    Counter,
    Gauge,
    Histogram,
    SlidingWindow,
    percentile,
    slo_check,
)


# --- Chapter 22: autocomplete -------------------------------------------------

def _sample_trie():
    trie = AutocompleteTrie(k=3)
    for term, score in [("kafka", 900), ("karaoke near me", 800), ("kayak", 450),
                        ("kubernetes", 950), ("kafka vs rabbitmq", 300)]:
        trie.insert(term, score)
    return trie


def test_trie_top_k_ordering():
    """Top-K completions come back strictly by descending score."""
    trie = _sample_trie()
    assert trie.suggest("k") == [("kubernetes", 950), ("kafka", 900), ("karaoke near me", 800)]
    assert trie.suggest("ka") == [("kafka", 900), ("karaoke near me", 800), ("kayak", 450)]
    assert trie.suggest("kaf") == [("kafka", 900), ("kafka vs rabbitmq", 300)]


def test_trie_unknown_prefix_is_empty():
    """An unmatched prefix returns an explicit empty result."""
    assert _sample_trie().suggest("x") == []
    assert _sample_trie().suggest("kafz") == []


def test_trie_updates_reorder_rankings():
    """Re-scoring a term reorders the precomputed top-K lists."""
    trie = _sample_trie()
    trie.record("kayak", 600)  # 450 -> 1050, now the top completion for "ka"
    assert trie.suggest("ka")[0] == ("kayak", 1050)
    trie.insert("kafka", 100)  # demote kafka below karaoke and "kafka vs rabbitmq"
    assert trie.suggest("ka")[0] == ("kayak", 1050)
    assert [t for t, _ in trie.suggest("ka")] == ["kayak", "karaoke near me", "kafka vs rabbitmq"]


def test_trie_decay_and_blocklist():
    """Exponential decay lowers scores; the blocklist suppresses terms."""
    assert decayed_score(100.0, 100.0, alpha=0.35) == pytest.approx(100.0)
    assert decayed_score(0.0, 100.0, alpha=0.35) == pytest.approx(35.0)
    trie = _sample_trie()
    trie.decay(alpha=0.5)
    assert trie.suggest("k")[0] == ("kubernetes", 475.0)
    trie.block("kubernetes")
    assert "kubernetes" not in [t for t, _ in trie.suggest("k")]
    trie.unblock("kubernetes")
    assert trie.suggest("k")[0][0] == "kubernetes"


def test_trie_prefix_narrowing_prunes():
    """Narrowing k -> ka -> kaf prunes candidates at each step."""
    trie = _sample_trie()
    assert len(trie.suggest("k")) == 3
    assert len(trie.suggest("ka")) == 3
    assert len(trie.suggest("kaf")) == 2


# --- Chapter 23: crawler ------------------------------------------------------

def _fake_web():
    return {
        "https://news.example/": (["https://news.example/a", "https://news.example/b"], "h-root"),
        "https://news.example/a": (["https://news.example/b", "https://news.example/"], "h-a"),
        "https://news.example/b": ([], "h-b"),
        "https://shop.example/item-1": (["https://shop.example/item-2"], "h-i1"),
        "https://shop.example/item-2": ([], "h-i2"),
        "https://cal.example/day-1": (["https://cal.example/day-2"], "h-d1"),
        "https://cal.example/day-2": (["https://cal.example/day-3"], "h-d2"),
        "https://cal.example/day-3": (["https://cal.example/day-4"], "h-d3"),
        "https://cal.example/day-4": (["https://cal.example/day-5"], "h-d4"),
        "https://cal.example/day-5": (["https://cal.example/day-6"], "h-d5"),
    }


class FakeClock:
    """Deterministic clock: sleep just advances virtual time."""

    def __init__(self):
        self.now = 0.0
        self.sleeps: list[float] = []

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


def _crawler(web, **kw):
    clock = FakeClock()
    fetcher = lambda url: web.get(url, ([], None))  # noqa: E731
    c = Crawler(fetcher, now_fn=lambda: clock.now, sleep_fn=clock.sleep, **kw)
    return c, clock


def test_crawler_dedupe():
    """Links to already-seen URLs are filtered before re-entering the frontier."""
    web = _fake_web()
    crawler, _ = _crawler(web, crawl_delay=0.0)
    crawler.add_seed("https://news.example/")
    pages = crawler.crawl(max_pages=10)
    assert sorted(pages) == ["https://news.example/", "https://news.example/a",
                             "https://news.example/b"]
    assert crawler.stats["duplicates_skipped"] >= 2  # /b twice, / once


def test_crawler_politeness():
    """No host is fetched twice within the crawl delay."""
    web = _fake_web()
    crawler, clock = _crawler(web, crawl_delay=2.0)
    crawler.add_seed("https://news.example/")
    crawler.add_seed("https://shop.example/item-1")
    fetch_times: dict[str, list[float]] = {}
    orig = crawler.fetcher

    def tracking(url):
        from urllib.parse import urlparse
        fetch_times.setdefault(urlparse(url).hostname, []).append(clock.now)
        return orig(url)

    crawler.fetcher = tracking
    crawler.crawl(max_pages=10)
    assert crawler.stats["politeness_waits"] >= 1
    for host, times in fetch_times.items():
        for a, b in zip(times, times[1:]):
            assert b - a >= 2.0 - 1e-9, f"{host} fetched {b - a}s apart"


def test_crawler_depth_limit():
    """Links deeper than max_depth are never fetched."""
    web = _fake_web()
    crawler, _ = _crawler(web, crawl_delay=0.0, max_depth=1)
    crawler.add_seed("https://news.example/")
    pages = crawler.crawl(max_pages=10)
    assert pages == ["https://news.example/", "https://news.example/a",
                     "https://news.example/b"]
    assert crawler.stats["depth_blocked"] == 1  # /a's link to /b is depth 2; its link to / hits the seen set first
    crawler2, _ = _crawler(web, crawl_delay=0.0, max_depth=0)
    crawler2.add_seed("https://news.example/")
    assert crawler2.crawl(max_pages=10) == ["https://news.example/"]
    assert crawler2.stats["depth_blocked"] == 2


def test_crawler_spider_trap_budget_and_robots():
    """An infinite calendar chain stops at the per-host page budget; robots rules are obeyed."""
    web = _fake_web()
    crawler, _ = _crawler(web, crawl_delay=0.0, max_pages_per_host=4)
    crawler.add_seed("https://cal.example/day-1")
    pages = crawler.crawl(max_pages=20)
    assert pages == ["https://cal.example/day-1", "https://cal.example/day-2",
                     "https://cal.example/day-3", "https://cal.example/day-4"]
    assert crawler.stats["budget_blocked"] == 1  # day-5 dropped by the cap

    robots = RobotsRules()
    robots.add_disallow("shop.example", "/item-")
    crawler2, _ = _crawler(web, crawl_delay=0.0, robots=robots)
    crawler2.add_seed("https://shop.example/item-1")
    assert crawler2.crawl(max_pages=10) == []
    assert crawler2.stats["robots_blocked"] == 1


def test_canonicalize_dedupe_keys():
    """Equivalent URLs map to one canonical key (fragment dropped, query sorted)."""
    assert canonicalize("https://EXAMPLE.com/a?b=2&a=1#frag") == \
        canonicalize("https://example.com/a?a=1&b=2")
    assert canonicalize("http://example.com:80/a") == "http://example.com/a"


def test_crawler_content_duplicate():
    """Two URLs with the same content hash count as one unique page."""
    web = {"https://a.example/": (["https://b.example/"], "same"),
           "https://b.example/": ([], "same")}
    crawler, _ = _crawler(web, crawl_delay=0.0)
    crawler.add_seed("https://a.example/")
    assert crawler.crawl(max_pages=10) == ["https://a.example/"]
    assert crawler.stats["content_duplicates"] == 1


# --- Chapter 24: metrics ------------------------------------------------------

def test_histogram_percentiles():
    """p50/p95/p99 come from the observed distribution."""
    h = Histogram("lat")
    for v in [0.040] * 57 + [0.900] * 3:
        h.observe(v)
    assert h.count == 60
    assert h.p50() == pytest.approx(0.040)
    assert h.p95() == pytest.approx(0.040)
    assert h.p99() == pytest.approx(0.900)
    assert h.sum == pytest.approx(57 * 0.040 + 3 * 0.900)


def test_histogram_merge_sums_buckets():
    """Merging two hosts' histograms sums bucket counts before quantiles."""
    h1, h2 = Histogram("lat"), Histogram("lat")
    for v in [0.04] * 50:
        h1.observe(v)
    for v in [0.9] * 50:
        h2.observe(v)
    h1.merge(h2)
    assert h1.count == 100
    assert h1.p50() == pytest.approx(0.04)
    assert h1.p99() == pytest.approx(0.9)


def test_counter_and_gauge():
    """Counters only increase; gauges move both ways."""
    c = Counter("req")
    c.inc()
    c.inc(41)
    assert c.value == 42
    assert c.rate(0.0, 60.0) == pytest.approx(0.7)
    with pytest.raises(ValueError):
        c.inc(-1)
    g = Gauge("depth")
    g.set(12)
    g.inc(3)
    g.dec(5)
    assert g.value == 10


def test_sliding_window_rollup_preserves_spike():
    """A rollup's max keeps the spike the mean hides."""
    w = SlidingWindow(window_seconds=60.0)
    for i in range(57):
        w.add(0.040, timestamp=float(i))
    for i in range(57, 60):
        w.add(0.900, timestamp=float(i))
    r = w.rollup()
    assert r["count"] == 60
    assert r["mean"] == pytest.approx(0.083)
    assert r["max"] == pytest.approx(0.900)
    assert r["min"] == pytest.approx(0.040)
    w.add(1.0, timestamp=200.0)  # everything older than the window evicts
    assert w.rollup()["count"] == 1


def test_alert_fires_only_after_for_duration():
    """Alert stays PENDING until the breach holds for the full for: window."""
    alert = AlertRule("high-error", threshold=0.01, for_seconds=300.0)
    assert alert.evaluate(0.05, now=0.0) == "pending"
    assert alert.evaluate(0.05, now=299.0) == "pending"
    assert not alert.is_firing()
    assert alert.evaluate(0.05, now=300.0) == "firing"
    assert alert.is_firing()


def test_alert_recovers_and_hysteresis():
    """A brief dip below threshold resets PENDING; keep-firing holds FIRING."""
    alert = AlertRule("flappy", threshold=0.5, for_seconds=5.0, keep_firing_seconds=10.0)
    alert.evaluate(0.9, now=0.0)
    alert.evaluate(0.1, now=1.0)  # transient dip before for: elapses
    assert alert.state == "inactive"
    alert.evaluate(0.9, now=2.0)
    assert alert.evaluate(0.9, now=7.0) == "firing"
    assert alert.evaluate(0.1, now=8.0) == "firing"  # keep-firing cooldown
    assert alert.evaluate(0.1, now=20.0) == "inactive"


def test_slo_check_error_budget():
    """SLO check reports the SLI, the target, and remaining error budget."""
    ok = slo_check(990, 1000, 0.99)
    assert ok["sli"] == pytest.approx(0.99)
    assert not ok["breaching"]
    assert ok["error_budget_remaining"] == pytest.approx(0.0)
    bad = slo_check(56, 60, 0.95)
    assert bad["breaching"]
    assert bad["error_budget_remaining"] == pytest.approx(0.0)


def test_percentile_empty_is_nan():
    """Percentiles of no data are NaN, not a crash."""
    assert math.isnan(percentile([], 0.95))
    assert math.isnan(Histogram("empty").p99())
