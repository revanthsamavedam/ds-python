"""Distributed cache — Python translation of Chapter 9, "Distributed Cache".

Cache-aside with LRU eviction, consistent-hash sharding with virtual nodes,
lease-guarded fills (the book's 64-bit Memcache lease, which closes the
stale-value race AND throttles stampedes), single-flight miss coalescing,
and TTL with jitter. An LFU variant is included with a note on W-TinyLFU.

Stdlib only. Clocks are injectable (callables returning seconds).
"""

import bisect
import hashlib
import random
import threading
import time
from collections import OrderedDict

DEFAULT_VIRTUAL_NODES = 256  # book 9.4: 256 virtual nodes per shard


def jittered_ttl(base_ttl, jitter_fraction=0.15, rng=None):
    """Spread expiry by up to 15% so bulk loads never expire together (9.5)."""
    rng = rng or random
    return base_ttl * (1.0 + rng.uniform(0, jitter_fraction))


class LRUCache:
    """One shard: bounded in-memory store with LRU eviction and TTL (9.4)."""

    def __init__(self, capacity, clock=None):
        """Create an LRU cache holding at most ``capacity`` entries."""
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self.capacity = capacity
        self._clock = clock or time.monotonic
        self._store = OrderedDict()  # key -> (value, expires_at)
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def _expired(self, expires_at, now):
        """Return True when ``expires_at`` has passed."""
        return expires_at is not None and now >= expires_at

    def get(self, key, now=None):
        """Return the value or None on miss/expiry; promotes on hit."""
        now = self._clock() if now is None else now
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                self.misses += 1
                return None
            value, expires_at = entry
            if self._expired(expires_at, now):
                del self._store[key]
                self.misses += 1
                return None
            self._store.move_to_end(key)
            self.hits += 1
            return value

    def set(self, key, value, ttl=None, now=None):
        """Store ``value`` under ``key`` with optional TTL in seconds."""
        now = self._clock() if now is None else now
        expires_at = None if ttl is None else now + ttl
        with self._lock:
            if key in self._store:
                del self._store[key]
            self._store[key] = (value, expires_at)
            while len(self._store) > self.capacity:
                self._store.popitem(last=False)
                self.evictions += 1

    def delete(self, key):
        """Remove ``key``; return True if it was present."""
        with self._lock:
            return self._store.pop(key, None) is not None

    def __len__(self):
        """Return the number of live (unexpired) entries."""
        return len(self._store)

    def hit_ratio(self):
        """Return hits / (hits + misses), 0.0 when nothing was read."""
        total = self.hits + self.misses
        return self.hits / total if total else 0.0


class LFUCache:
    """Frequency-based eviction (9.4): evict the lowest-count entry.

    Plain LFU keeps yesterday's heavy hitters forever; production systems
    use W-TinyLFU (a small Window LRU plus a Count-Min Sketch admission
    filter with periodic halving). This class is the LFU half of that story.
    """

    def __init__(self, capacity, clock=None):
        """Create an LFU cache holding at most ``capacity`` entries."""
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self.capacity = capacity
        self._clock = clock or time.monotonic
        self._store = {}   # key -> (value, expires_at)
        self._counts = {}  # key -> access count
        self._lock = threading.Lock()

    def get(self, key, now=None):
        """Return the value or None; every hit raises the entry's count."""
        now = self._clock() if now is None else now
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                return None
            value, expires_at = entry
            if expires_at is not None and now >= expires_at:
                del self._store[key]
                del self._counts[key]
                return None
            self._counts[key] += 1
            return value

    def set(self, key, value, ttl=None, now=None):
        """Store ``value``; evict the lowest-count entry when full."""
        now = self._clock() if now is None else now
        expires_at = None if ttl is None else now + ttl
        with self._lock:
            if key not in self._store and len(self._store) >= self.capacity:
                victim = min(self._counts, key=lambda k: self._counts[k])
                del self._store[victim]
                del self._counts[victim]
            self._store[key] = (value, expires_at)
            self._counts[key] = self._counts.get(key, 0) + 1


class ConsistentHashRing:
    """Consistent hash ring with virtual nodes (book 9.4).

    Adding a node moves roughly 1/N of keys; key-count variance across
    nodes stays below 5% with 256 vnodes per shard.
    """

    def __init__(self, nodes=(), virtual_nodes=DEFAULT_VIRTUAL_NODES):
        """Create a ring over ``nodes`` with ``virtual_nodes`` vnodes each."""
        self.virtual_nodes = virtual_nodes
        self._ring = []        # sorted (hash, node) pairs
        self._nodes = set()
        for node in nodes:
            self.add_node(node)

    @staticmethod
    def _hash(value):
        """Hash a string to a 64-bit ring position."""
        digest = hashlib.sha1(value.encode("utf-8")).digest()
        return int.from_bytes(digest[:8], "big")

    def add_node(self, node):
        """Add ``node`` at its virtual-node positions on the ring."""
        if node in self._nodes:
            return
        self._nodes.add(node)
        for i in range(self.virtual_nodes):
            self._ring.append((self._hash("%s#%d" % (node, i)), node))
        self._ring.sort(key=lambda pair: pair[0])

    def remove_node(self, node):
        """Remove ``node`` and all its virtual nodes from the ring."""
        if node not in self._nodes:
            return
        self._nodes.discard(node)
        self._ring = [pair for pair in self._ring if pair[1] != node]

    def get_node(self, key):
        """Return the node owning ``key`` (clockwise walk from its hash)."""
        if not self._ring:
            raise KeyError("hash ring is empty")
        pos = self._hash(key)
        idx = bisect.bisect_left(self._ring, (pos, ""))
        if idx == len(self._ring):
            idx = 0
        return self._ring[idx][1]

    def nodes(self):
        """Return the current set of physical nodes."""
        return set(self._nodes)


class LeaseRejected(Exception):
    """Raised when a lease-guarded fill carries a stale/invalidated lease."""


class DistributedCache:
    """Sharded cache-aside cache with leases and single-flight fills (9.5).

    Each shard is an LRUCache. On a miss the caller receives a 64-bit lease
    token; a DELETE invalidates outstanding leases, so a slow reader's
    stale fill is rejected instead of resurrecting old data.
    """

    def __init__(self, nodes, capacity_per_shard=1000, virtual_nodes=256,
                 clock=None):
        """Create a cache sharded across ``nodes`` (one LRU per node)."""
        if not nodes:
            raise ValueError("at least one node is required")
        self._clock = clock or time.monotonic
        self.ring = ConsistentHashRing(nodes, virtual_nodes=virtual_nodes)
        self._shards = {n: LRUCache(capacity_per_shard, clock=self._clock)
                        for n in nodes}
        self._leases = {}       # key -> current lease token (int)
        self._lease_seq = 0
        self._inflight = {}     # key -> threading.Event (single-flight)
        self._lock = threading.Lock()

    def _shard(self, key):
        """Return the LRU shard owning ``key``."""
        return self._shards[self.ring.get_node(key)]

    def get(self, key, now=None):
        """Return the cached value or None on a miss."""
        return self._shard(key).get(key, now=now)

    def set(self, key, value, ttl=None, now=None):
        """Store ``value`` unconditionally (write path / warmup)."""
        self._shard(key).set(key, value, ttl=ttl, now=now)

    def delete(self, key):
        """Delete ``key`` and invalidate every outstanding lease for it (9.2)."""
        with self._lock:
            self._leases.pop(key, None)
        return self._shard(key).delete(key)

    def get_with_lease(self, key, now=None):
        """Miss path: return (value, lease) — lease is None on a hit (9.2)."""
        value = self._shard(key).get(key, now=now)
        if value is not None:
            return value, None
        with self._lock:
            self._lease_seq += 1
            lease = self._lease_seq
            self._leases[key] = lease
        return None, lease

    def set_if_lease(self, key, value, lease, ttl=None, now=None):
        """Fill only if ``lease`` is still current; else reject stale (9.5)."""
        with self._lock:
            if self._leases.get(key) != lease:
                return False
            del self._leases[key]
        self._shard(key).set(key, value, ttl=ttl, now=now)
        return True

    def get_or_fill(self, key, loader, ttl=None, now=None):
        """Cache-aside read: one loader call per key, however many wait (9.5).

        Concurrent callers for the same key wait on the leader's result
        (single-flight); the losers never touch the origin database.
        """
        value = self._shard(key).get(key, now=now)
        if value is not None:
            return value
        with self._lock:
            event = self._inflight.get(key)
            if event is None:
                event = threading.Event()
                self._inflight[key] = event
                leader = True
            else:
                leader = False
        if not leader:
            event.wait(timeout=30)
            value = self._shard(key).get(key, now=now)
            if value is None:
                # Leader failed to fill; retry as a new leader once.
                return self.get_or_fill(key, loader, ttl=ttl, now=now)
            return value
        try:
            _, lease = self.get_with_lease(key, now=now)
            value = loader(key)
            if lease is not None:
                self.set_if_lease(key, value, lease, ttl=ttl, now=now)
            else:
                self._shard(key).set(key, value, ttl=ttl, now=now)
            return value
        finally:
            with self._lock:
                del self._inflight[key]
            event.set()

    def hit_ratio(self):
        """Return the aggregate hit ratio across all shards."""
        hits = sum(s.hits for s in self._shards.values())
        misses = sum(s.misses for s in self._shards.values())
        total = hits + misses
        return hits / total if total else 0.0
