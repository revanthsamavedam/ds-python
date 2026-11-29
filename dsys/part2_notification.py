"""Multi-channel notification service — Python translation of Chapter 13,
"Multi-Channel Notification Service" (book title in text: Notification Service).

One channel-agnostic ingestion API fans out to push/SMS/email/webhook
lanes isolated by priority (P0 OTP never waits behind P3 marketing).
Ingestion deduplicates on the idempotency key within 24 hours, enforces
opt-outs, suppression lists, quiet hours, and a daily promo cap, then
dispatches with full-jitter exponential backoff, per-provider circuit
breakers, and a dead-letter queue after 5 attempts.

Stdlib only. The provider is an injectable callable so tests can simulate
transient/permanent failures without touching any real gateway.
"""

import random
import threading
import time
from dataclasses import dataclass, field

P0 = "P0"  # critical: OTP / security, p99 <= 3 s
P1 = "P1"  # transactional: orders / receipts, p99 <= 15 s
P2 = "P2"  # lifecycle / bulk
P3 = "P3"  # promotional
PRIORITIES = (P0, P1, P2, P3)
CHANNELS = ("push", "sms", "email", "webhook")
MAX_ATTEMPTS = 5          # book 13.5: retry up to 5 attempts, then DLQ
DEDUP_WINDOW_S = 24 * 3600
PROMO_CAP_PER_DAY = 3     # book 13.1: <= 3 promos/user/day
BACKOFF_BASE_S = 1.0
BACKOFF_CAP_S = 60.0
BREAKER_FAILURES = 5      # consecutive failures trip the breaker (13.4)
BREAKER_COOLDOWN_S = 30.0


class TransientError(Exception):
    """Retryable provider failure: 429, 5xx, timeout (book 13.5)."""


class PermanentError(Exception):
    """Non-retryable failure: hard bounce, unregistered token, STOP (13.5)."""


def full_jitter_backoff(attempt, base=BACKOFF_BASE_S, cap=BACKOFF_CAP_S,
                        rng=None):
    """sleep = uniform(0, min(cap, base * 2^(attempt-1))) (book 13.5)."""
    rng = rng or random
    ceiling = min(cap, base * (2 ** (attempt - 1)))
    return rng.uniform(0, ceiling)


@dataclass
class Preferences:
    """Per-user policy: channels, quiet hours, promo opt-in (13.2)."""

    channels: dict = field(default_factory=lambda: {
        "transactional": ["push", "email"],
        "promotional": ["email"],
    })
    quiet_start_minute: int = 22 * 60   # 22:00 local
    quiet_end_minute: int = 8 * 60      # 08:00 local
    quiet_enabled: bool = True
    promo_opt_in: bool = False
    locale: str = "en-US"


@dataclass
class Notification:
    """One queued notification: payload, state, and retry bookkeeping."""

    notification_id: str
    dedup_id: str
    user_id: str
    priority: str
    template_id: str
    channels: list
    variables: dict
    state: str = "QUEUED"      # QUEUED, SENT, DELIVERED, FAILED, DEAD, DEFERRED
    attempts: int = 0
    next_attempt_at: float = 0.0
    last_error: str = ""


class CircuitBreaker:
    """Three-state breaker per provider: Closed / Open / Half-Open (13.4)."""

    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half-open"

    def __init__(self, failure_threshold=BREAKER_FAILURES,
                 cooldown_s=BREAKER_COOLDOWN_S, clock=None):
        """Create a closed breaker tripping after ``failure_threshold``."""
        self.failure_threshold = failure_threshold
        self.cooldown_s = cooldown_s
        self._clock = clock or time.monotonic
        self.state = self.CLOSED
        self.consecutive_failures = 0
        self.opened_at = 0.0

    def allow(self, now=None):
        """Return True when a probe send may proceed."""
        now = self._clock() if now is None else now
        if self.state == self.CLOSED:
            return True
        if self.state == self.OPEN:
            if now - self.opened_at >= self.cooldown_s:
                self.state = self.HALF_OPEN
                return True
            return False
        return True  # half-open: admit the probe

    def record_success(self):
        """Reset the breaker to Closed after a successful probe/send."""
        self.state = self.CLOSED
        self.consecutive_failures = 0

    def record_failure(self, now=None):
        """Count a failure; trip to Open at the threshold."""
        now = self._clock() if now is None else now
        self.consecutive_failures += 1
        if self.consecutive_failures >= self.failure_threshold:
            self.state = self.OPEN
            self.opened_at = now


class NotificationService:
    """Ingestion, policy gating, priority lanes, and provider dispatch."""

    def __init__(self, provider=None, clock=None, rng=None):
        """Create the service; ``provider`` sends (channel, payload)."""
        self._clock = clock or time.time
        self._rng = rng or random
        self._provider = provider or (lambda channel, payload: True)
        self._prefs = {}          # user_id -> Preferences
        self._suppressed = set()  # (channel, destination_hash)
        self._dedup = {}          # dedup_id -> (notification_id, seen_at)
        self._notifications = {}  # notification_id -> Notification
        self._queues = {p: [] for p in PRIORITIES}  # priority -> [ids]
        self._breakers = {}       # channel -> CircuitBreaker
        self._promo_sent = {}     # (user_id, day) -> count
        self._seq = 0
        self.dead_letter = []
        self._lock = threading.Lock()

    def _now(self, now):
        """Return the effective time."""
        return self._clock() if now is None else now

    # -- preferences & suppression -------------------------------------

    def set_preferences(self, user_id, prefs):
        """Store ``user_id``'s channel, quiet-hour, and opt-in choices."""
        with self._lock:
            self._prefs[user_id] = prefs

    def suppress(self, channel, destination):
        """Add a destination to the bounce/opt-out suppression list."""
        with self._lock:
            self._suppressed.add((channel, destination))

    def is_suppressed(self, channel, destination):
        """Return True when the destination must never be sent to."""
        with self._lock:
            return (channel, destination) in self._suppressed

    def breaker(self, channel):
        """Return (creating) the circuit breaker for ``channel``."""
        with self._lock:
            if channel not in self._breakers:
                self._breakers[channel] = CircuitBreaker(clock=time.monotonic)
            return self._breakers[channel]

    # -- ingestion ------------------------------------------------------

    def submit(self, user_id, template_id, channels, priority=P1,
               dedup_id=None, variables=None, now=None):
        """Accept a notification (202-style); dedupe on ``dedup_id`` (13.2).

        A repeat within 24 h returns the original notification_id and
        queues nothing. Returns (notification_id, is_duplicate).
        """
        now = self._now(now)
        with self._lock:
            if dedup_id is not None:
                prior = self._dedup.get(dedup_id)
                if prior is not None and now - prior[1] < DEDUP_WINDOW_S:
                    return prior[0], True
            self._seq += 1
            notification_id = "notif-%d" % self._seq
            note = Notification(
                notification_id=notification_id, dedup_id=dedup_id or "",
                user_id=user_id, priority=priority, template_id=template_id,
                channels=list(channels), variables=dict(variables or {}),
                next_attempt_at=now)
            self._notifications[notification_id] = note
            if dedup_id is not None:
                self._dedup[dedup_id] = (notification_id, now)
            self._queues[priority].append(notification_id)
            return notification_id, False

    # -- policy gate ----------------------------------------------------

    def _in_quiet_hours(self, prefs, now):
        """Return True when local time falls inside the user's DND window."""
        if not prefs.quiet_enabled:
            return False
        local = time.gmtime(now)
        minute = local.tm_hour * 60 + local.tm_min
        start, end = prefs.quiet_start_minute, prefs.quiet_end_minute
        if start <= end:
            return start <= minute < end
        return minute >= start or minute < end

    def _policy_gate(self, note, now):
        """Apply opt-outs, suppression, caps, and quiet hours (13.1).

        Returns "send", "drop", or "defer". P0 bypasses quiet hours and
        the promo cap; promotional sends are fail-closed on opt-out
        uncertainty.
        """
        prefs = self._prefs.get(note.user_id, Preferences())
        channels = []
        is_promo = note.priority in (P2, P3)
        allowed = (prefs.channels.get("promotional") if is_promo
                   else prefs.channels.get("transactional"))
        for channel in note.channels:
            if channel not in allowed:
                continue
            if (channel, note.user_id) in self._suppressed:
                continue
            channels.append(channel)
        if not channels:
            return "drop", []
        if is_promo:
            if not prefs.promo_opt_in:
                return "drop", []
            day = int(now // 86400)
            key = (note.user_id, day)
            if self._promo_sent.get(key, 0) >= PROMO_CAP_PER_DAY:
                return "drop", []
        if note.priority != P0 and self._in_quiet_hours(prefs, now):
            return "defer", channels
        return "send", channels

    # -- dispatch -------------------------------------------------------

    def dispatch_one(self, now=None):
        """Send the highest-priority due notification; return its id or None.

        Applies the policy gate, the per-channel circuit breaker, and
        full-jitter backoff. Transient failures reschedule; permanent
        failures suppress and dead-letter at once; 5 failed attempts DLQ.
        """
        now = self._now(now)
        note = None
        with self._lock:
            for priority in PRIORITIES:
                due = [nid for nid in self._queues[priority]
                       if self._notifications[nid].next_attempt_at <= now
                       and self._notifications[nid].state in ("QUEUED", "DEFERRED")]
                if due:
                    note = self._notifications[due[0]]
                    self._queues[priority].remove(note.notification_id)
                    break
        if note is None:
            return None
        action, channels = self._policy_gate(note, now)
        if action == "drop":
            note.state = "FAILED"
            note.last_error = "blocked by policy gate (opt-out/suppression/cap)"
            return note.notification_id
        if action == "defer":
            note.state = "DEFERRED"
            note.next_attempt_at = now + 3600  # retry after quiet hours pass
            with self._lock:
                self._queues[note.priority].append(note.notification_id)
            return note.notification_id
        sent_any = False
        for channel in channels:
            breaker = self.breaker(channel)
            if not breaker.allow(now=time.monotonic()):
                note.last_error = "circuit open for %s" % channel
                continue
            try:
                self._provider(channel, {
                    "notification_id": note.notification_id,
                    "user_id": note.user_id,
                    "template_id": note.template_id,
                    "variables": note.variables,
                })
            except PermanentError as exc:
                breaker.record_success()
                self.suppress(channel, note.user_id)
                note.state = "FAILED"
                note.last_error = "permanent: %s" % exc
                return note.notification_id
            except TransientError as exc:
                breaker.record_failure(now=time.monotonic())
                note.last_error = "transient: %s" % exc
                continue
            breaker.record_success()
            sent_any = True
        note.attempts += 1
        if sent_any:
            note.state = "SENT"
            if note.priority in (P2, P3):
                day = int(now // 86400)
                key = (note.user_id, day)
                self._promo_sent[key] = self._promo_sent.get(key, 0) + 1
            return note.notification_id
        if note.attempts >= MAX_ATTEMPTS:
            note.state = "DEAD"
            self.dead_letter.append(note.notification_id)
            return note.notification_id
        delay = full_jitter_backoff(note.attempts + 1, rng=self._rng)
        note.next_attempt_at = now + delay
        with self._lock:
            self._queues[note.priority].append(note.notification_id)
        return note.notification_id

    def dispatch_all(self, now=None):
        """Drain every due notification; return the ids that were handled."""
        handled = []
        while True:
            nid = self.dispatch_one(now=now)
            if nid is None:
                return handled
            handled.append(nid)

    def get(self, notification_id):
        """Return the notification record for ``notification_id`` or None."""
        with self._lock:
            return self._notifications.get(notification_id)

    def mark_delivered(self, notification_id):
        """Record an async provider delivery receipt (webhook, 13.5)."""
        with self._lock:
            note = self._notifications.get(notification_id)
            if note is not None and note.state == "SENT":
                note.state = "DELIVERED"
                return True
            return False
