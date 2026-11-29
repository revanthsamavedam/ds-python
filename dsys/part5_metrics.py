"""Metrics and monitoring: counters, gauges, histograms, alerts (book Chapter 24).

Translates the book's design: three metric primitives (counters,
gauges, mergeable histograms whose bucket counts sum across hosts
before percentiles are computed), sliding-window aggregation, spike-
preserving rollups (min, max, sum, count), Pending -> Firing alert
evaluation with hysteresis, and SLI/SLO error-budget checks.
Standard library only.
"""

from __future__ import annotations

import bisect
import math
import time
from collections import deque

DEFAULT_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0)


def percentile(values: list[float], q: float) -> float:
    """Nearest-rank percentile of values (q in 0..1); NaN when empty."""
    if not values:
        return math.nan
    ordered = sorted(values)
    rank = max(1, math.ceil(q * len(ordered)))
    return ordered[rank - 1]


class Counter:
    """A monotonically increasing total; rates are derived from deltas."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.value = 0.0

    def inc(self, amount: float = 1.0) -> None:
        """Add amount to the counter (must not decrease)."""
        if amount < 0:
            raise ValueError("counters only increase")
        self.value += amount

    def rate(self, previous: float, elapsed_seconds: float) -> float:
        """Events per second since a previous reading."""
        return (self.value - previous) / elapsed_seconds


class Gauge:
    """An instantaneous point-in-time reading (queue depth, memory, ...)."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.value = 0.0

    def set(self, value: float) -> None:
        """Set the gauge to its current reading."""
        self.value = value

    def inc(self, amount: float = 1.0) -> None:
        """Adjust the gauge up by amount."""
        self.value += amount

    def dec(self, amount: float = 1.0) -> None:
        """Adjust the gauge down by amount."""
        self.value -= amount


class Histogram:
    """Mergeable latency histogram: cumulative bucket counts plus raw samples."""

    def __init__(self, name: str, buckets: tuple[float, ...] = DEFAULT_BUCKETS) -> None:
        self.name = name
        self.buckets = buckets
        self.counts = [0] * (len(buckets) + 1)  # last slot is +Inf
        self.sum = 0.0
        self.count = 0
        self._samples: list[float] = []

    def observe(self, value: float) -> None:
        """Record one observation into its bucket and the sample list."""
        idx = bisect.bisect_left(self.buckets, value)
        self.counts[idx] += 1
        self.sum += value
        self.count += 1
        self._samples.append(value)

    def merge(self, other: "Histogram") -> None:
        """Sum another histogram's buckets (fleet-wide aggregation)."""
        if self.buckets != other.buckets:
            raise ValueError("cannot merge histograms with different buckets")
        self.counts = [a + b for a, b in zip(self.counts, other.counts)]
        self.sum += other.sum
        self.count += other.count
        self._samples.extend(other._samples)

    def quantile(self, q: float) -> float:
        """Approximate q-quantile from bucket counts; exact when samples kept."""
        if self._samples:
            return percentile(self._samples, q)
        if self.count == 0:
            return math.nan
        target = q * self.count
        running = 0
        for i, c in enumerate(self.counts):
            running += c
            if running >= target:
                return self.buckets[i] if i < len(self.buckets) else math.inf
        return math.inf

    def p50(self) -> float:
        """Median observation."""
        return self.quantile(0.5)

    def p95(self) -> float:
        """95th-percentile observation."""
        return self.quantile(0.95)

    def p99(self) -> float:
        """99th-percentile observation."""
        return self.quantile(0.99)


class SlidingWindow:
    """Time-windowed aggregation over (timestamp, value) samples."""

    def __init__(self, window_seconds: float) -> None:
        self.window_seconds = window_seconds
        self._points: deque[tuple[float, float]] = deque()

    def add(self, value: float, timestamp: float | None = None) -> None:
        """Append a sample, evicting points older than the window."""
        ts = time.monotonic() if timestamp is None else timestamp
        self._points.append((ts, value))
        cutoff = ts - self.window_seconds
        while self._points and self._points[0][0] < cutoff:
            self._points.popleft()

    def rollup(self) -> dict[str, float]:
        """Spike-preserving rollup: min, max, sum, count, mean of the window."""
        vals = [v for _ts, v in self._points]
        if not vals:
            return {"min": math.nan, "max": math.nan, "sum": 0.0, "count": 0, "mean": math.nan}
        return {
            "min": min(vals),
            "max": max(vals),
            "sum": sum(vals),
            "count": len(vals),
            "mean": sum(vals) / len(vals),
        }


class AlertRule:
    """Threshold alert with Pending -> Firing hysteresis (for: + keep-firing)."""

    INACTIVE, PENDING, FIRING = "inactive", "pending", "firing"

    def __init__(self, name: str, threshold: float, for_seconds: float = 300.0,
                 keep_firing_seconds: float = 0.0, above: bool = True) -> None:
        self.name = name
        self.threshold = threshold
        self.for_seconds = for_seconds
        self.keep_firing_seconds = keep_firing_seconds
        self.above = above
        self.state = self.INACTIVE
        self._pending_since: float | None = None
        self._firing_until: float | None = None

    def _breached(self, value: float) -> bool:
        """True when value crosses the threshold in the configured direction."""
        return value > self.threshold if self.above else value < self.threshold

    def evaluate(self, value: float, now: float | None = None) -> str:
        """Evaluate one sample; returns the alert state after this sample."""
        now = time.monotonic() if now is None else now
        breached = self._breached(value)
        if self.state == self.FIRING:
            if self._firing_until is not None and now >= self._firing_until:
                # Keep-firing cooldown expired: resolve, then re-evaluate below.
                self.state = self.INACTIVE
                self._firing_until = None
            elif breached:
                self._firing_until = None
                return self.FIRING
            else:
                if self._firing_until is None:
                    self._firing_until = now + self.keep_firing_seconds
                    if self.keep_firing_seconds <= 0:
                        self.state = self.INACTIVE
                        self._firing_until = None
                        return self.state
                return self.FIRING
        if self.state == self.INACTIVE and breached:
            self.state = self.PENDING
            self._pending_since = now
        elif self.state == self.PENDING:
            if breached:
                if self._pending_since is not None and now - self._pending_since >= self.for_seconds:
                    self.state = self.FIRING
            else:
                self.state = self.INACTIVE
                self._pending_since = None
        return self.state

    def is_firing(self) -> bool:
        """True while the alert is in the FIRING state."""
        return self.state == self.FIRING


def slo_check(good: int, total: int, target: float) -> dict[str, float]:
    """SLI/SLO check: ratio, target, and remaining error budget (fraction)."""
    ratio = good / total if total else 1.0
    allowed_bad = (1.0 - target) * total
    bad = total - good
    return {
        "sli": ratio,
        "target": target,
        "error_budget_remaining": max(0.0, allowed_bad - bad) / total if total else 1.0,
        "breaching": ratio < target,
    }
