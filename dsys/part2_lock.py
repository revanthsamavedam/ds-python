"""Distributed lock service — Python translation of Chapter 10,
"Distributed Lock Service".

Leases are time-bounded (a crashed holder can never deadlock the cluster)
and every grant carries a strictly increasing 64-bit fencing token. Safety
does not come from the lease alone — a paused holder can outlive its lease
— it comes from the protected storage layer rejecting any write whose
token is below the highest token it has already accepted (book 10.4).

In production the lock table lives in a 5-node Raft group and the token is
the Raft log index; here a single in-process service models the same
state machine so the fencing logic can be exercised directly.
"""

import threading
import time
from dataclasses import dataclass


@dataclass
class Lease:
    """A granted lock lease: key, holder, token, and expiry."""

    key: str
    holder: str
    lease_id: int
    token: int
    expires_at: float


class LockHeld(Exception):
    """Raised when acquire() is called with raise_on_conflict and held."""


class LockService:
    """Linearizable-style lock service: exclusive leases + fencing tokens."""

    def __init__(self, clock=None):
        """Create an empty lock service (token counter starts at 0)."""
        self._clock = clock or time.monotonic
        self._locks = {}    # key -> Lease
        self._token = 0     # strictly increasing fencing token
        self._lease_seq = 0
        self._idempotency = {}  # idempotency_key -> Lease
        self._lock = threading.Lock()

    def _now(self, now):
        """Return the effective time."""
        return self._clock() if now is None else now

    def _expired(self, lease, now):
        """Return True when ``lease`` has passed its deadline."""
        return now >= lease.expires_at

    def acquire(self, key, holder, ttl_seconds=30, idempotency_key=None,
                now=None):
        """Grant an exclusive lease or return None if the key is held (10.2).

        A retry carrying the same idempotency key receives its original
        lease instead of a 409, exactly as the book's POST /v1/locks.
        """
        now = self._now(now)
        with self._lock:
            if idempotency_key is not None:
                prior = self._idempotency.get(idempotency_key)
                if prior is not None and not self._expired(prior, now):
                    return prior
            current = self._locks.get(key)
            if current is not None and not self._expired(current, now):
                return None
            self._token += 1
            self._lease_seq += 1
            lease = Lease(key=key, holder=holder, lease_id=self._lease_seq,
                          token=self._token, expires_at=now + ttl_seconds)
            self._locks[key] = lease
            if idempotency_key is not None:
                self._idempotency[idempotency_key] = lease
            return lease

    def renew(self, key, holder, token, extend_seconds=30, now=None):
        """Extend a lease; only the current holder with the right token (10.2)."""
        now = self._now(now)
        with self._lock:
            current = self._locks.get(key)
            if (current is None or current.holder != holder
                    or current.token != token or self._expired(current, now)):
                return None
            current.expires_at = now + extend_seconds
            return current

    def release(self, key, holder, token, now=None):
        """Conditional release: delete only if token matches (10.5).

        An unconditional DELETE lets a delayed worker delete its successor's
        lock; comparing the token first closes that bug.
        """
        now = self._now(now)
        with self._lock:
            current = self._locks.get(key)
            if current is None:
                return False
            if current.holder != holder or current.token != token:
                return False
            if self._expired(current, now):
                # Already expired: the slot is effectively free; drop the
                # stale record so the next acquire is clean.
                del self._locks[key]
                return False
            del self._locks[key]
            return True

    def expire_leases(self, now=None):
        """Sweep expired leases; return the keys that were reclaimed."""
        now = self._now(now)
        with self._lock:
            dead = [k for k, lease in self._locks.items()
                    if self._expired(lease, now)]
            for key in dead:
                del self._locks[key]
            return dead

    def holder(self, key, now=None):
        """Return the live lease for ``key`` or None."""
        now = self._now(now)
        with self._lock:
            lease = self._locks.get(key)
            if lease is None or self._expired(lease, now):
                return None
            return lease


class FencedStore:
    """Protected storage that enforces monotonic fencing tokens (10.2).

    Every write carries the writer's token; the store keeps
    ``last_fence_tok`` per key and accepts a write only when
    ``token >= last_fence_tok``. A stale holder's late write is rejected
    even though its packets still arrive.
    """

    def __init__(self):
        """Create an empty fenced store."""
        self._data = {}       # key -> (value, last_token)
        self._lock = threading.Lock()
        self.rejections = 0

    def write(self, key, value, token):
        """Write ``value`` if ``token`` is not stale; return accepted bool."""
        with self._lock:
            _, last = self._data.get(key, (None, 0))
            if token < last:
                self.rejections += 1
                return False
            self._data[key] = (value, token)
            return True

    def read(self, key):
        """Return (value, last_token) or (None, 0) when absent."""
        with self._lock:
            return self._data.get(key, (None, 0))

    def last_token(self, key):
        """Return the highest fencing token accepted for ``key``."""
        with self._lock:
            return self._data.get(key, (None, 0))[1]
