"""Chapter 5 — Consistent-Hash Request Router (Rust original: ring, kvrouter).

Stateless routing: keys hash onto a 64-bit ring, a binary search over the
sorted virtual-node table (O(log V)) finds the owning shard, and a cached
leader hint picks the member to forward to. The safe-retry invariant:
forward to another member only after a failure that provably modified
zero state (421, no-leader 503, connection refused); never retry an
ambiguous timeout. The book uses xxhash64; Python stdlib has no xxhash,
so this translation hashes with SHA-256 truncated to 64 bits — the ring
mechanics are identical.
"""

from __future__ import annotations

import bisect
import hashlib
from dataclasses import dataclass, field

RING_SIZE = 1 << 64


def _hash64(text: str) -> int:
    """Hash text to a 64-bit ring position (SHA-256, first 8 bytes, big-endian)."""
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big")


class Ring:
    """Consistent-hash ring: virtual nodes per owner, O(log V) lookup."""

    def __init__(self, virtual_nodes: int = 256):
        self.virtual_nodes = virtual_nodes
        self._tokens: list[tuple[int, str]] = []  # (position, owner), sorted
        self._positions: list[int] = []

    def add(self, owner: str) -> None:
        """Place virtual_nodes tokens for owner on the ring."""
        for i in range(self.virtual_nodes):
            self._tokens.append((_hash64(f"{owner}#{i}"), owner))
        self._tokens.sort()
        self._positions = [pos for pos, _ in self._tokens]

    def remove(self, owner: str) -> None:
        """Remove every token belonging to owner."""
        self._tokens = [(pos, o) for pos, o in self._tokens if o != owner]
        self._positions = [pos for pos, _ in self._tokens]

    def owner(self, key: str) -> str | None:
        """Return the owner of key: first token clockwise from H(key)."""
        if not self._tokens:
            return None
        index = bisect.bisect_left(self._positions, _hash64(key))
        return self._tokens[index % len(self._tokens)][1]

    def owners(self, key: str, count: int) -> list[str]:
        """Return count distinct owners walking clockwise from H(key)."""
        if not self._tokens:
            return []
        found, index = [], bisect.bisect_left(self._positions, _hash64(key))
        while len(found) < count and len(found) < len({o for _, o in self._tokens}):
            owner = self._tokens[index % len(self._tokens)][1]
            if owner not in found:
                found.append(owner)
            index += 1
        return found


@dataclass
class Shard:
    """One shard as the router knows it: members plus a cached leader hint."""

    name: str
    members: list[str]
    leader_hint: int = 0

    def leader(self) -> str:
        """Return the member the hint currently points at."""
        return self.members[self.leader_hint]


@dataclass
class Attempt:
    """The outcome of asking one member: served, refused, or unknown."""

    kind: str  # "served" | "refused" | "unknown"
    response: object = None
    named_leader: int | None = None
    detail: str = ""


class Router:
    """Stateless router over a ring of shards and a dict of member callables."""

    def __init__(self, ring: Ring, shards: dict[str, Shard],
                 members: dict[str, object]):
        self.ring = ring
        self.shards = shards
        self.members = members  # address -> object with handle(method, key, ...) 
        self.max_attempts = 12
        self.pause_seconds = 0.15

    def shard_for(self, key: str) -> Shard | None:
        """Return the shard owning key, or None when the ring is empty."""
        owner = self.ring.owner(key)
        return self.shards.get(owner) if owner else None

    def ask(self, member: str, method: str, key: str, value=None,
            condition=None) -> Attempt:
        """Send one request to one member and classify what comes back."""
        target = self.members.get(member)
        if target is None:
            return Attempt("refused")  # connection refused: zero bytes accepted
        try:
            return target.handle(method, key, value, condition)
        except TimeoutError as exc:
            return Attempt("unknown", detail=str(exc))

    def forward(self, method: str, key: str, value=None,
                condition=None) -> Attempt:
        """Route a request to the owning shard's leader, retrying only safe refusals."""
        shard = self.shard_for(key)
        if shard is None:
            return Attempt("unknown", detail="no shard owns this key")
        for attempt in range(1, self.max_attempts + 1):
            tried = shard.leader_hint
            member = shard.members[tried]
            outcome = self.ask(member, method, key, value, condition)
            if outcome.kind == "served":
                return outcome
            if outcome.kind == "unknown":
                return outcome  # ambiguous: never guess, never duplicate
            nxt = outcome.named_leader
            if nxt is None or not 0 <= nxt < len(shard.members):
                nxt = (tried + 1) % len(shard.members)
            shard.leader_hint = nxt
            if attempt >= len(shard.members):
                import time
                time.sleep(self.pause_seconds)
        return Attempt("unknown", detail="shard has no leader at the moment")


def distribution(ring: Ring, keys: list[str]) -> dict[str, int]:
    """Count how many of keys each owner holds (for balance checks)."""
    counts: dict[str, int] = {}
    for key in keys:
        owner = ring.owner(key)
        counts[owner] = counts.get(owner, 0) + 1
    return counts
