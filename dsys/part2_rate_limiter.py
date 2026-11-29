"""Rate limiter — Python translation of Chapter 7, "Rate Limiter".

The book's chosen algorithm is GCRA (Generic Cell Rate Algorithm): one
8-byte Theoretical Arrival Time (TAT) per key, mathematically isomorphic to a
continuous-refill token bucket. Token bucket and fixed window are included
for comparison, exactly as the book's simulation compares them.

Stdlib only. Clocks are injectable (a ``now`` callable returning seconds) so
tests can drive time deterministically.
"""

import math
import random
import threading
import time
from dataclasses import dataclass


@dataclass
class Verdict:
    """Result of one rate-limit check."""

    allowed: bool
    remaining: int
    retry_after: float  # seconds to wait before retrying (0 when allowed)
    limit: int          # configured sustained rate (requests/second)
    burst: int          # configured burst allowance


class GCRALimiter:
    """GCRA limiter: one TAT timestamp per key (book section 7.4).

    tau = 1 / rate is the emission interval, T = (burst - 1) * tau is the
    burst tolerance. Admit iff ``now >= new_tat - T`` where
    ``new_tat = max(now, tat) + cost * tau``. On refusal TAT is unchanged.
    """

    def __init__(self, rate_per_second, burst, clock=None):
        """Create a GCRA limiter for rate R req/s with burst allowance B.

        tau = 1 / R is the emission interval; T = B * tau is the burst
        tolerance (the book's "deducting cost prior to admission" form:
        admit iff now >= new_tat - T). On refusal TAT is unchanged.
        """
        if rate_per_second <= 0:
            raise ValueError("rate_per_second must be positive")
        if burst < 1:
            raise ValueError("burst must be >= 1")
        self.rate = float(rate_per_second)
        self.burst = int(burst)
        self.tau = 1.0 / self.rate
        self.tolerance = self.burst * self.tau
        self._clock = clock or time.monotonic
        self._tat = {}  # key -> theoretical arrival time (seconds)
        self._lock = threading.Lock()

    def allow(self, key, cost=1, now=None):
        """Check one request of ``cost`` against ``key``'s quota."""
        now = self._clock() if now is None else now
        incr = cost * self.tau
        with self._lock:
            tat = self._tat.get(key, now)
            new_tat = max(now, tat) + incr
            allow_at = new_tat - self.tolerance
            if now < allow_at:
                return Verdict(False, 0, allow_at - now, int(self.rate), self.burst)
            self._tat[key] = new_tat
            remaining = int(math.floor((now - (new_tat - self.tolerance)) / self.tau))
            return Verdict(True, max(0, remaining), 0.0, int(self.rate), self.burst)

    def remaining(self, key, now=None):
        """Return whole request slots currently available for ``key``."""
        now = self._clock() if now is None else now
        with self._lock:
            tat = self._tat.get(key)
            if tat is None:
                return self.burst
            return max(0, int(math.floor((now - (tat - self.tolerance)) / self.tau)))

    def reset(self, key):
        """Forget ``key``'s TAT (idle keys expire on their own in production)."""
        with self._lock:
            self._tat.pop(key, None)


class TokenBucketLimiter:
    """Classic token bucket: burst tokens up front, refill at rate R (7.4)."""

    def __init__(self, rate_per_second, burst, clock=None):
        """Create a token bucket refilling at R tokens/s, capacity B."""
        if rate_per_second <= 0:
            raise ValueError("rate_per_second must be positive")
        if burst < 1:
            raise ValueError("burst must be >= 1")
        self.rate = float(rate_per_second)
        self.burst = float(burst)
        self._clock = clock or time.monotonic
        self._buckets = {}  # key -> (tokens, last_refill_time)
        self._lock = threading.Lock()

    def allow(self, key, cost=1, now=None):
        """Check one request of ``cost`` against ``key``'s bucket."""
        now = self._clock() if now is None else now
        with self._lock:
            tokens, last = self._buckets.get(key, (self.burst, now))
            tokens = min(self.burst, tokens + (now - last) * self.rate)
            if tokens < cost:
                deficit = cost - tokens
                self._buckets[key] = (tokens, now)
                return Verdict(False, 0, deficit / self.rate, int(self.rate), int(self.burst))
            tokens -= cost
            self._buckets[key] = (tokens, now)
            return Verdict(True, int(tokens), 0.0, int(self.rate), int(self.burst))


class FixedWindowLimiter:
    """Fixed window counter: resets at clock boundaries (7.4).

    Included for comparison only. The book rejects it for strict protection:
    it admits up to 2x the limit across a window boundary.
    """

    def __init__(self, rate_per_second, window_seconds=1.0, clock=None):
        """Create a fixed-window counter allowing R requests per window."""
        if rate_per_second <= 0:
            raise ValueError("rate_per_second must be positive")
        self.rate = int(rate_per_second)
        self.window = float(window_seconds)
        self._clock = clock or time.monotonic
        self._counts = {}  # key -> (window_start, count)
        self._lock = threading.Lock()

    def allow(self, key, cost=1, now=None):
        """Check one request against ``key``'s current fixed window."""
        now = self._clock() if now is None else now
        window_start = math.floor(now / self.window) * self.window
        with self._lock:
            start, count = self._counts.get(key, (window_start, 0))
            if start != window_start:
                start, count = window_start, 0
            if count + cost > self.rate:
                retry = (start + self.window) - now
                self._counts[key] = (start, count)
                return Verdict(False, 0, retry, self.rate, self.rate)
            count += cost
            self._counts[key] = (start, count)
            return Verdict(True, self.rate - count, 0.0, self.rate, self.rate)


def jittered_retry_after(retry_after, max_jitter_ms=250):
    """Add 0-250 ms jitter so thousands of callers do not retry in sync (7.2)."""
    return retry_after + random.uniform(0, max_jitter_ms / 1000.0)


def rate_limit_headers(verdict):
    """Build the IETF RateLimit-* response headers for a verdict (7.2)."""
    return {
        "RateLimit-Limit": str(verdict.limit),
        "RateLimit-Remaining": str(verdict.remaining),
        "RateLimit-Reset": str(max(0, int(math.ceil(verdict.retry_after))) or 1),
        "Retry-After": str(max(0, int(math.ceil(verdict.retry_after)))),
    }


class RateLimiter:
    """Per-key limiter with a declared counter-store failure policy (7.6).

    ``fail_open=True`` (general APIs): when the counter store is down, allow
    traffic guarded by a local fallback bucket. ``fail_open=False``
    (auth/billing): reject with a 503-style refusal instead.
    """

    def __init__(self, rate_per_second, burst, fail_open=True, clock=None):
        """Create a limiter; ``fail_open`` selects the failure policy (7.6)."""
        self._gcra = GCRALimiter(rate_per_second, burst, clock=clock)
        self._fallback = TokenBucketLimiter(
            max(1, rate_per_second), burst, clock=clock)
        self.fail_open = fail_open
        self._store_down = False

    def set_store_down(self, down):
        """Simulate the counter store being unreachable (for tests/failover)."""
        self._store_down = bool(down)

    def check(self, key, cost=1, now=None):
        """Admit or refuse one request, honouring the failure policy."""
        if self._store_down:
            if self.fail_open:
                return self._fallback.allow(key, cost=cost, now=now)
            return Verdict(False, 0, 1.0, self._gcra.rate and int(self._gcra.rate),
                           self._gcra.burst)
        return self._gcra.allow(key, cost=cost, now=now)
