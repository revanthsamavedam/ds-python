"""Chapter 1 — Key-Value Store: System Design (Rust original: kv::store, kvd::api).

An in-memory key-value store with the book's HTTP-style API surface: put /
get / delete with If-Match / If-None-Match preconditions, monotonic per-key
versions, the quorum rule R + W > N, and monotonic term fencing.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

MAX_KEY = 256
MAX_VALUE = 1 << 20  # 1 MiB, book §1.1 functional requirement 0

_KEY_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def valid_key(key: str) -> bool:
    """Return True when key is 1-256 ASCII chars from [A-Za-z0-9._-]."""
    return 1 <= len(key) <= MAX_KEY and bool(_KEY_RE.match(key))


class StoreError(Exception):
    """Base error for store operations."""


class NotFoundError(StoreError):
    """The key does not exist (HTTP 404)."""


class ConditionFailedError(StoreError):
    """A precondition did not hold (HTTP 412); carries the current version."""

    def __init__(self, current):
        super().__init__(f"condition failed, current version is {current}")
        self.current = current


class InvalidKeyError(StoreError):
    """The key is not valid (HTTP 400)."""


@dataclass(frozen=True)
class Condition:
    """A write precondition: always, absent, or a specific version."""

    kind: str  # "always" | "absent" | "version"
    version: int | None = None

    @staticmethod
    def always():
        """An unconditional write."""
        return Condition("always")

    @staticmethod
    def absent():
        """Require the key to not exist (If-None-Match: *)."""
        return Condition("absent")

    @staticmethod
    def version(expected: int):
        """Require the key to be at exactly this version (If-Match)."""
        return Condition("version", expected)


def check_condition(condition: Condition, current: int | None) -> None:
    """Raise ConditionFailedError unless the condition holds against current."""
    holds = (
        condition.kind == "always"
        or (condition.kind == "absent" and current is None)
        or (condition.kind == "version" and current == condition.version)
    )
    if not holds:
        raise ConditionFailedError(current)


@dataclass
class Entry:
    """One stored value plus its monotonic version."""

    value: bytes
    version: int


@dataclass
class Written:
    """Result of a successful put: the new version and whether it created the key."""

    version: int
    created: bool


def quorum_size(n: int) -> int:
    """Return the majority size for a group of n replicas (floor(n/2) + 1)."""
    return n // 2 + 1


def quorum_rule_holds(reads: int, writes: int, n: int) -> bool:
    """Return True when R + W > N, so every read set overlaps every write set."""
    return reads + writes > n


def term_fenced(request_term: int, local_term: int) -> bool:
    """Return True when an RPC with request_term must be rejected as stale."""
    return request_term < local_term


class KVStore:
    """In-memory key-value store with monotonic versions and preconditions.

    This is the state machine the book's WAL (Chapter 2) and replication
    (Chapter 3) layers sit on top of: versions are assigned by the caller
    (the WAL sequence number), so live state and recovered state agree.
    """

    def __init__(self):
        self._entries: dict[str, Entry] = {}

    def put(self, key: str, value: bytes, version: int,
            condition: Condition = Condition.always()) -> Written:
        """Store value under key at the given version, honouring condition."""
        if not valid_key(key):
            raise InvalidKeyError(key)
        if len(value) > MAX_VALUE:
            raise ValueError("value exceeds 1 MiB")
        current = self.version(key)
        check_condition(condition, current)
        self._entries[key] = Entry(value, version)
        return Written(version=version, created=current is None)

    def get(self, key: str) -> Entry | None:
        """Return the entry for key, or None when it does not exist."""
        return self._entries.get(key)

    def delete(self, key: str, version: int,
               condition: Condition = Condition.always()) -> None:
        """Delete key, honouring condition; raises NotFoundError when absent."""
        if not valid_key(key):
            raise InvalidKeyError(key)
        current = self.version(key)
        if current is None:
            raise NotFoundError(key)
        check_condition(condition, current)
        del self._entries[key]

    def version(self, key: str) -> int | None:
        """Return the current version of key, or None when it does not exist."""
        entry = self._entries.get(key)
        return entry.version if entry else None

    def list(self, prefix: str = "", after: str | None = None,
             limit: int = 1000) -> tuple[list[tuple[str, int, int]], bool]:
        """Return up to limit (key, version, size) pairs after cursor, plus has-more."""
        keys = sorted(k for k in self._entries if k.startswith(prefix))
        if after is not None:
            keys = [k for k in keys if k > after]
        page = keys[:limit]
        more = len(keys) > limit
        return ([(k, self._entries[k].version, len(self._entries[k].value))
                 for k in page], more)

    def apply_put(self, key: str, value: bytes, version: int) -> None:
        """Apply a committed put unconditionally (used by WAL replay)."""
        self._entries[key] = Entry(value, version)

    def apply_delete(self, key: str) -> None:
        """Apply a committed delete unconditionally (used by WAL replay)."""
        self._entries.pop(key, None)

    def __len__(self) -> int:
        """Return the number of live keys."""
        return len(self._entries)
