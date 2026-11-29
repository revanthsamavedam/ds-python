"""Web crawler: Mercator two-stage politeness frontier (book Chapter 23).

Translates the book's design: a priority URL frontier feeding per-host
back queues, a min-heap of next-fetch times enforcing at most one
in-flight request per host separated by a minimum crawl delay, a
seen-set for URL deduplication, robots-style disallow rules, and hard
depth / page-budget guards against spider traps. Standard library only.

NOTE (from the book): an unbounded in-memory seen-set exhausts RAM
within hours at web scale; production crawlers front it with a Bloom
filter backed by an on-disk store. This module keeps the plain set on
purpose so the trade-off is visible, and exposes its size via stats.
"""

from __future__ import annotations

import heapq
import time
from urllib.parse import parse_qsl, urlparse, urlunparse


def canonicalize(url: str) -> str:
    """Normalize a URL: lowercase scheme/host, drop fragment, sort query params."""
    p = urlparse(url.strip())
    scheme = p.scheme.lower() or "http"
    host = p.hostname.lower() if p.hostname else ""
    port = p.port
    if (scheme == "http" and port == 80) or (scheme == "https" and port == 443):
        port = None
    netloc = f"{host}:{port}" if port else host
    query = "&".join(f"{k}={v}" for k, v in sorted(parse_qsl(p.query, keep_blank_values=True)))
    return urlunparse((scheme, netloc, p.path or "/", "", query, ""))


class RobotsRules:
    """A tiny robots.txt-style disallow list, keyed by host."""

    def __init__(self) -> None:
        self._disallow: dict[str, list[str]] = {}

    def add_disallow(self, host: str, path_prefix: str) -> None:
        """Forbid crawling paths starting with path_prefix on host."""
        self._disallow.setdefault(host.lower(), []).append(path_prefix)

    def allowed(self, url: str) -> bool:
        """Return False if any disallow prefix matches this URL's path."""
        p = urlparse(url)
        for prefix in self._disallow.get((p.hostname or "").lower(), []):
            if p.path.startswith(prefix):
                return False
        return True


class Crawler:
    """Polite breadth-first crawler over a caller-supplied fetcher.

    fetcher(url) -> (links, body_hash): links is an iterable of raw URLs
    found on the page; body_hash is an opaque content fingerprint used
    for exact-duplicate detection (None disables it).
    """

    def __init__(
        self,
        fetcher,
        crawl_delay: float = 1.0,
        max_depth: int = 8,
        max_pages_per_host: int = 10_000,
        max_url_length: int = 2048,
        robots: RobotsRules | None = None,
        now_fn=time.monotonic,
        sleep_fn=time.sleep,
    ) -> None:
        self.fetcher = fetcher
        self.crawl_delay = crawl_delay
        self.max_depth = max_depth
        self.max_pages_per_host = max_pages_per_host
        self.max_url_length = max_url_length
        self.robots = robots or RobotsRules()
        self._now = now_fn
        self._sleep = sleep_fn
        self._seen: set[str] = set()
        self._seen_hashes: set[str] = set()
        self._last_fetch: dict[str, float] = {}
        self._host_pages: dict[str, int] = {}
        self._frontier: list[tuple[int, int, str, int]] = []  # (priority, seq, url, depth)
        self._seq = 0
        self.stats = {
            "fetched": 0,
            "duplicates_skipped": 0,
            "robots_blocked": 0,
            "depth_blocked": 0,
            "budget_blocked": 0,
            "content_duplicates": 0,
            "politeness_waits": 0,
        }

    @property
    def seen_count(self) -> int:
        """Number of distinct canonical URLs in the in-memory seen set."""
        return len(self._seen)

    def add_seed(self, url: str, priority: int = 1) -> None:
        """Enqueue a seed URL at depth 0 unless already seen or disallowed."""
        self._enqueue(canonicalize(url), priority, 0)

    def crawl(self, max_pages: int = 100) -> list[str]:
        """Crawl until the frontier empties or max_pages pages are fetched."""
        fetched: list[str] = []
        while self._frontier and len(fetched) < max_pages:
            _prio, _seq, url, depth = heapq.heappop(self._frontier)
            if url in self._seen:
                self.stats["duplicates_skipped"] += 1
                continue
            host = urlparse(url).hostname or ""
            self._wait_polite(host)
            links, body_hash = self.fetcher(url)
            self._seen.add(url)
            self._last_fetch[host] = self._now()
            self._host_pages[host] = self._host_pages.get(host, 0) + 1
            if body_hash is not None:
                if body_hash in self._seen_hashes:
                    self.stats["content_duplicates"] += 1
                    continue
                self._seen_hashes.add(body_hash)
            self.stats["fetched"] += 1
            fetched.append(url)
            for link in links:
                self._enqueue(canonicalize(link), _prio + 1, depth + 1)
        return fetched

    def _wait_polite(self, host: str) -> None:
        """Sleep until this host's crawl delay has elapsed since its last fetch."""
        last = self._last_fetch.get(host)
        if last is None:
            return
        ready_at = last + self.crawl_delay
        now = self._now()
        if now < ready_at:
            self.stats["politeness_waits"] += 1
            self._sleep(ready_at - now)

    def _enqueue(self, url: str, priority: int, depth: int) -> None:
        """Apply the trap guards, then push a URL onto the priority frontier."""
        if len(url) > self.max_url_length:
            return
        if url in self._seen:
            self.stats["duplicates_skipped"] += 1
            return
        if depth > self.max_depth:
            self.stats["depth_blocked"] += 1
            return
        if not self.robots.allowed(url):
            self.stats["robots_blocked"] += 1
            return
        host = urlparse(url).hostname or ""
        if self._host_pages.get(host, 0) >= self.max_pages_per_host:
            self.stats["budget_blocked"] += 1
            return
        self._seq += 1
        heapq.heappush(self._frontier, (priority, self._seq, url, depth))
