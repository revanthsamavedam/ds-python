"""Chapter 3 — Leader-Follower Quorum Replication (Rust original: repl, kvnode).

A three-replica shard: one leader appends to its WAL and streams Append
RPCs to followers; a write commits once a majority (2 of 3) holds it
durably. Followers enforce two checks — term fencing and exact
previous_sequence continuation — and always report last_sequence, so a
lagging follower realigns in one round trip. Pure in-process message
passing; no real network.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .part1_kv import Condition, KVStore, NotFoundError, StoreError, check_condition
from .part1_wal import Change, Log, Record


@dataclass
class Append:
    """The message a leader sends a follower (term, previous seq, records, commit)."""

    term: int
    previous_sequence: int
    records: list[Record] = field(default_factory=list)
    committed_sequence: int = 0


@dataclass
class Appended:
    """A follower's answer: its term, whether it appended, and its last sequence."""

    term: int
    appended: bool
    last_sequence: int


def majority_sequence(last_sequences: list[int]) -> int:
    """Return the highest sequence stored on a majority (median, descending)."""
    ordered = sorted(last_sequences, reverse=True)
    return ordered[len(ordered) // 2] if ordered else 0


class Replica:
    """One shard replica: durable WAL, in-memory log mirror, committed-only map."""

    def __init__(self, directory: str | Path, sync: bool = True, term: int = 1):
        self._log, recovery = Log.open(directory, sync)
        self.records: list[Record] = list(recovery.records)
        self.entries = KVStore()
        self.committed = 0
        self.term = term

    def last_sequence(self) -> int:
        """Return the sequence of the last record in this replica's log."""
        return len(self.records)

    def is_settled(self) -> bool:
        """Return True when every record in the log is committed."""
        return self.committed == self.last_sequence()

    def get(self, key: str):
        """Return the committed entry for key, or None."""
        return self.entries.get(key)

    def commit(self, sequence: int) -> None:
        """Apply records up to sequence (clamped to the log) to the visible map."""
        until = min(sequence, self.last_sequence())
        while self.committed < until:
            record = self.records[self.committed]
            if record.change.kind == "put":
                self.entries.apply_put(record.change.key, record.change.value,
                                       record.sequence)
            else:
                self.entries.apply_delete(record.change.key)
            self.committed += 1

    def handle_append(self, request: Append) -> Appended:
        """Process a leader Append: fence stale terms, demand exact continuation."""
        def refuse() -> Appended:
            return Appended(self.term, False, self.last_sequence())

        if request.term < self.term:
            return refuse()
        self.term = request.term
        if request.previous_sequence != self.last_sequence():
            return refuse()
        if request.records:
            self._log.append_records(request.records)
            self.records.extend(request.records)
        self.commit(request.committed_sequence)
        return Appended(self.term, True, self.last_sequence())

    def propose(self, change: Change, condition: Condition = Condition.always()) -> int:
        """Validate a client write and append it locally (leader only, settled only)."""
        if not self.is_settled():
            raise StoreError("leader has uncommitted records; cannot accept a write")
        key = change.key
        current = self.entries.version(key)
        if change.kind == "delete" and current is None:
            raise NotFoundError(key)
        check_condition(condition, current)
        record = self._log.append(change)
        self.records.append(record)
        return record.sequence

    def append_for(self, follower_last: int) -> Append:
        """Build the message that brings a follower ending at follower_last up to date."""
        start = min(follower_last, self.last_sequence())
        return Append(term=self.term, previous_sequence=start,
                      records=list(self.records[start:]),
                      committed_sequence=self.committed)

    def close(self) -> None:
        """Close the underlying WAL."""
        self._log.close()


class Cluster:
    """A three-replica shard with in-process message passing and fault injection."""

    def __init__(self, root: str | Path, sync: bool = False):
        root = Path(root)
        self.leader = Replica(root / "leader", sync, term=1)
        self.followers = [Replica(root / f"follower-{i}", sync, term=1)
                          for i in (1, 2)]
        self.reported = [0, 0]  # last sequence each follower has reported

    def exchange(self, follower: int, fate: str = "delivered") -> None:
        """One leader->follower exchange; fate is delivered / request-lost / answer-lost."""
        message = self.leader.append_for(self.reported[follower])
        if fate == "request-lost":
            return
        answer = self.followers[follower].handle_append(message)
        if fate == "answer-lost":
            return
        self.reported[follower] = answer.last_sequence
        stored = [self.leader.last_sequence(), *self.reported]
        self.leader.commit(majority_sequence(stored))

    def write(self, key: str, value: bytes,
              fates: tuple[str, str] = ("delivered", "delivered")) -> bool | None:
        """Propose a write and replicate it once to each follower.

        Returns True when the write committed on a majority, False when it
        did not, and None when the leader could not accept it (not settled).
        """
        if not self.leader.is_settled():
            return None
        sequence = self.leader.propose(Change.put(key, value))
        self.exchange(0, fates[0])
        self.exchange(1, fates[1])
        return self.leader.committed >= sequence

    def lasts(self) -> tuple[int, int, int]:
        """Return (leader, follower-1, follower-2) last sequences."""
        return (self.leader.last_sequence(),
                self.followers[0].last_sequence(),
                self.followers[1].last_sequence())

    def close(self) -> None:
        """Close every replica's WAL."""
        self.leader.close()
        for follower in self.followers:
            follower.close()
