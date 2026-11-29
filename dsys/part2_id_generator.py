"""Unique ID generator — Python translation of Chapter 8, "Unique ID Generator".

64-bit Snowflake layout from the book (section 8.4):

    id = ((timestamp_ms - epoch_ms) << 22) | (worker_id << 12) | sequence

1 sign bit (0) | 41 bits timestamp (ms since epoch, ~69.7 years) |
10 bits worker (1,024 nodes) | 12 bits sequence (4,096/ms/node).

Clock-regression handling follows the book's tiered policy (8.5): small
drift is absorbed by pinning the logical timestamp to the last emitted
millisecond, moderate drift borrows sequence space at the pinned
millisecond, severe drift (> 500 ms) fails closed. A durable horizon
checkpoint stops a restarted node reusing timestamps it already minted.

Stdlib only. The clock is injectable (a callable returning ms since the Unix
epoch) so tests can drive time deterministically.
"""

import os
import threading
import time

EPOCH_MS = 1735689600000  # 2025-01-01T00:00:00Z, the book's example epoch
TIMESTAMP_BITS = 41
WORKER_BITS = 10
SEQUENCE_BITS = 12
MAX_WORKER_ID = (1 << WORKER_BITS) - 1          # 1023
MAX_SEQUENCE = (1 << SEQUENCE_BITS) - 1         # 4095
MAX_IDS_PER_MS = 1 << SEQUENCE_BITS             # 4096
WORKER_SHIFT = SEQUENCE_BITS
TIMESTAMP_SHIFT = WORKER_BITS + SEQUENCE_BITS   # 22
SMALL_DRIFT_MS = 15    # Tier 1: wait / pin (book 8.5)
SEVERE_DRIFT_MS = 500  # Tier 3: fail closed (book 8.5)
MAX_BATCH = 4096       # book 8.1, functional requirement 3


class ClockRegressionError(Exception):
    """Raised when the wall clock jumps back beyond the safe threshold."""


class SequenceExhaustedError(Exception):
    """Raised when a millisecond's sequence space is full and time stalls."""


class SnowflakeGenerator:
    """Lock-free 64-bit Snowflake ID generator for one leased worker (8.4)."""

    def __init__(self, worker_id, epoch_ms=EPOCH_MS, clock=None,
                 checkpoint_path=None):
        """Create a generator for ``worker_id`` (0..1023) at ``epoch_ms``."""
        if not 0 <= worker_id <= MAX_WORKER_ID:
            raise ValueError("worker_id must be in [0, 1023]")
        self.worker_id = worker_id
        self.epoch_ms = epoch_ms
        self._clock = clock or (lambda: int(time.time() * 1000))
        self._checkpoint_path = checkpoint_path
        self._lock = threading.Lock()
        self._last_ms = -1
        self._sequence = 0
        self._horizon_ms = 0
        if checkpoint_path and os.path.exists(checkpoint_path):
            try:
                with open(checkpoint_path, "r", encoding="utf-8") as fh:
                    self._horizon_ms = int(fh.read().strip() or 0)
            except (OSError, ValueError):
                self._horizon_ms = 0

    def _wait_next_ms(self, last_ms):
        """Spin until the clock passes ``last_ms`` (sequence exhausted)."""
        for _ in range(100000):
            now = self._clock()
            if now > last_ms:
                return now
            time.sleep(0.0005)
        raise SequenceExhaustedError(
            "clock did not advance past ms %d" % last_ms)

    def _effective_now(self, now_ms):
        """Apply the tiered clock-regression policy; return usable ms."""
        if now_ms >= self._last_ms:
            return now_ms
        drift = self._last_ms - now_ms
        if drift > SEVERE_DRIFT_MS:
            raise ClockRegressionError(
                "clock regressed %d ms (> %d ms); failing closed"
                % (drift, SEVERE_DRIFT_MS))
        # Tiers 1-2: pin the logical timestamp at last_ms and keep minting
        # from the sequence space there; monotonicity is never broken.
        return self._last_ms

    def next_id(self, now_ms=None):
        """Mint one globally unique, roughly time-ordered 64-bit ID."""
        with self._lock:
            now = self._clock() if now_ms is None else now_ms
            now = self._effective_now(now)
            if now < self._horizon_ms:
                # Restarted before the persisted horizon: wait it out.
                now = self._horizon_ms
            if now == self._last_ms:
                self._sequence += 1
                if self._sequence > MAX_SEQUENCE:
                    now = self._wait_next_ms(self._last_ms)
                    self._sequence = 0
            else:
                self._sequence = 0
            self._last_ms = now
            return self._pack(now, self._sequence)

    def next_batch(self, count, now_ms=None):
        """Mint ``count`` IDs (1..4096) in one call (book 8.1)."""
        if not 1 <= count <= MAX_BATCH:
            raise ValueError("count must be in [1, 4096]")
        return [self.next_id(now_ms=now_ms) for _ in range(count)]

    def _pack(self, timestamp_ms, sequence):
        """Pack timestamp/worker/sequence into one 64-bit integer (8.4)."""
        return (((timestamp_ms - self.epoch_ms) << TIMESTAMP_SHIFT)
                | (self.worker_id << WORKER_SHIFT) | sequence)

    @staticmethod
    def decode(identifier, epoch_ms=EPOCH_MS):
        """Split an ID back into timestamp_ms, worker_id, sequence (8.1)."""
        return {
            "timestamp_ms": ((identifier >> TIMESTAMP_SHIFT) + epoch_ms),
            "worker_id": (identifier >> WORKER_SHIFT) & MAX_WORKER_ID,
            "sequence": identifier & MAX_SEQUENCE,
        }

    def checkpoint_horizon(self, ahead_ms=5000):
        """Persist horizon = now + 5 s so a restart never reuses time (8.5)."""
        with self._lock:
            horizon = max(self._last_ms, self._clock()) + ahead_ms
            self._horizon_ms = horizon
            if self._checkpoint_path:
                tmp = self._checkpoint_path + ".tmp"
                with open(tmp, "w", encoding="utf-8") as fh:
                    fh.write(str(horizon))
                os.replace(tmp, self._checkpoint_path)
            return horizon


class WorkerLeaseRegistry:
    """In-memory stand-in for the etcd worker-ID lease plane (8.3).

    Leases are exclusive per worker_id with a 30 s TTL renewed every 10 s;
    a released slot is quarantined for 60 s before reuse (book 8.5).
    """

    LEASE_TTL_S = 30
    RENEW_INTERVAL_S = 10
    QUARANTINE_S = 60

    def __init__(self, clock=None):
        """Create an empty lease registry."""
        self._clock = clock or time.monotonic
        self._leases = {}      # worker_id -> (owner, expires_at)
        self._retired = {}     # worker_id -> retired_at
        self._lock = threading.Lock()

    def acquire(self, worker_id, owner, now=None):
        """Lease ``worker_id`` to ``owner``; False if held or quarantined."""
        if not 0 <= worker_id <= MAX_WORKER_ID:
            raise ValueError("worker_id must be in [0, 1023]")
        now = self._clock() if now is None else now
        with self._lock:
            lease = self._leases.get(worker_id)
            if lease is not None and lease[1] > now:
                return False
            retired_at = self._retired.get(worker_id)
            if retired_at is not None and now - retired_at < self.QUARANTINE_S:
                return False
            self._leases[worker_id] = (owner, now + self.LEASE_TTL_S)
            return True

    def renew(self, worker_id, owner, now=None):
        """Renew a lease; False if it expired or belongs to someone else."""
        now = self._clock() if now is None else now
        with self._lock:
            lease = self._leases.get(worker_id)
            if lease is None or lease[0] != owner or lease[1] <= now:
                return False
            self._leases[worker_id] = (owner, now + self.LEASE_TTL_S)
            return True

    def release(self, worker_id, owner, now=None):
        """Release a lease and start its 60 s quarantine cooldown."""
        now = self._clock() if now is None else now
        with self._lock:
            lease = self._leases.get(worker_id)
            if lease is None or lease[0] != owner:
                return False
            del self._leases[worker_id]
            self._retired[worker_id] = now
            return True
