"""Part VI, Chapter 28 — Ad Click Aggregation Pipeline.

Translates Chapter 28 of "Distributed Systems from the Ground Up"
(Arpan Pathak, CC BY 4.0, 2026) into Python, standard library only.

The book's design: clicks carry a client event timestamp and a unique
click id. A streaming operator groups clicks into event-time tumbling
windows, advances a heuristic watermark (newest event time minus a
lag allowance), deduplicates by click id, and emits PROVISIONAL
counts when the watermark passes a window's end. Clicks inside the
allowed-lateness grace period update the window with a higher
revision; extreme stragglers go to a late-event side output. A nightly
batch reconciliation over the immutable raw archive produces the
exact FINAL counts.
"""

from dataclasses import dataclass

DAY_SECONDS = 86400


@dataclass(frozen=True)
class Click:
    """One ad-click beacon from a browser or mobile SDK."""
    click_id: str
    ad_id: int
    event_ts: float   # seconds: when the visitor actually clicked
    ingest_ts: float  # seconds: when the collector received it


@dataclass
class WindowCount:
    """One (ad, window) aggregate with its finality label."""
    ad_id: int
    window_start: float
    count: int
    status: str       # "OPEN", "PROVISIONAL", or "FINAL"
    revision: int = 1


class ClickAggregator:
    """Event-time tumbling-window aggregation with watermarks."""

    def __init__(self, window_seconds=60, watermark_lag=10,
                 allowed_lateness=20, max_future_skew=5,
                 max_age_days=7):
        self.window_seconds = window_seconds
        self.watermark_lag = watermark_lag
        self.allowed_lateness = allowed_lateness
        self.max_future_skew = max_future_skew
        self.max_age = max_age_days * DAY_SECONDS
        self.watermark = None       # heuristic watermark W(t)
        self._max_event_ts = None
        self.counts = {}            # (ad_id, window_start) -> WindowCount
        self._seen = {}             # window_start -> set of click_ids
        self.late_events = []      # extreme stragglers (side output)
        self.dead_letter = []      # implausibly old clicks (audit archive)
        self.duplicates = 0
        self.archive = []          # immutable raw log, for reconciliation
        self.arrival_counts = {}   # window_start -> count by ingest time

    def _window_start(self, event_ts):
        """Return the tumbling-window start containing ``event_ts``."""
        return (event_ts // self.window_seconds) * self.window_seconds

    def _advance_watermark(self, event_ts):
        """Advance W(t) = max event time seen minus the lag allowance."""
        if self._max_event_ts is None or event_ts > self._max_event_ts:
            self._max_event_ts = event_ts
        candidate = self._max_event_ts - self.watermark_lag
        if self.watermark is None or candidate > self.watermark:
            self.watermark = candidate

    def ingest(self, click):
        """Accept one click; return its disposition.

        Dispositions: "accepted", "duplicate", "late" (side output),
        "dead_letter" (too old to trust). Future timestamps are clamped
        to ingest time plus the small skew allowance.
        """
        event_ts = click.event_ts
        if event_ts > click.ingest_ts + self.max_future_skew:
            event_ts = click.ingest_ts  # clamp a drifted client clock
        if event_ts < click.ingest_ts - self.max_age:
            self.dead_letter.append(click)
            return "dead_letter"
        click = Click(click.click_id, click.ad_id, event_ts, click.ingest_ts)
        self.archive.append(click)
        arrival = self._window_start(click.ingest_ts)
        self.arrival_counts[arrival] = self.arrival_counts.get(arrival, 0) + 1
        start = self._window_start(event_ts)
        window_end = start + self.window_seconds
        seen = self._seen.setdefault(start, set())
        if click.click_id in seen:
            self.duplicates += 1
            return "duplicate"
        if (self.watermark is not None
                and self.watermark > window_end + self.allowed_lateness):
            self.late_events.append(click)
            return "late"
        seen.add(click.click_id)
        key = (click.ad_id, start)
        bucket = self.counts.get(key)
        if bucket is None:
            self.counts[key] = WindowCount(click.ad_id, start, 1, "OPEN")
        else:
            bucket.count += 1
            if self.watermark is not None and self.watermark >= window_end:
                bucket.revision += 1  # late-but-allowed update (upsert)
        self._advance_watermark(event_ts)
        self._purge_old_windows()
        return "accepted"

    def _purge_old_windows(self):
        """Drop dedup state for windows past watermark + lateness."""
        if self.watermark is None:
            return
        for start in list(self._seen):
            if self.watermark > start + self.window_seconds \
                    + self.allowed_lateness:
                del self._seen[start]

    def windows(self, ad_id=None):
        """Return window counts, each labelled OPEN/PROVISIONAL/FINAL."""
        out = []
        for bucket in sorted(self.counts.values(),
                             key=lambda b: (b.window_start, b.ad_id)):
            if ad_id is not None and bucket.ad_id != ad_id:
                continue
            status = bucket.status
            if status != "FINAL":
                end = bucket.window_start + self.window_seconds
                if self.watermark is not None and self.watermark >= end:
                    status = "PROVISIONAL"
                else:
                    status = "OPEN"
            out.append(WindowCount(bucket.ad_id, bucket.window_start,
                                   bucket.count, status, bucket.revision))
        return out

    def top_k(self, window_start, k=10):
        """Return the top ``k`` ads by count in one window."""
        rows = [(b.count, b.ad_id) for b in self.counts.values()
                if b.window_start == window_start]
        rows.sort(reverse=True)
        return [(ad_id, count) for count, ad_id in rows[:k]]

    def finalize(self):
        """Reconcile from the raw archive: exact FINAL counts.

        Replays every archived click, deduplicated by click id, grouped
        by event time — the nightly batch job over the immutable log.
        """
        final = {}
        seen = set()
        for click in self.archive:
            if click.click_id in seen:
                continue
            seen.add(click.click_id)
            start = self._window_start(click.event_ts)
            key = (click.ad_id, start)
            final[key] = final.get(key, 0) + 1
        for key, count in final.items():
            bucket = self.counts.get(key)
            if bucket is None:
                self.counts[key] = WindowCount(key[0], key[1], count,
                                               "FINAL")
            else:
                bucket.count = count
                bucket.status = "FINAL"
                bucket.revision += 1
        return self.windows()

    def drift(self):
        """Return provisional-vs-final drift per window (fraction)."""
        provisional = sum(b.count for b in self.counts.values()
                          if b.status != "FINAL")
        final = sum(b.count for b in self.counts.values()
                    if b.status == "FINAL")
        total = provisional + final
        return 0.0 if total == 0 else abs(provisional - final) / total
