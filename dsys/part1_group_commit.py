"""Chapter 6 — Group Commit and Throughput Engineering (Rust original: kvgroup).

One fsync amortised across a whole batch: a dedicated committer thread
blocks for the first write, drains every write already waiting (up to the
batch cap, 256), and persists them with a single WAL append + fsync.
Store.commit runs the book's three passes — check against an intra-batch
pending overlay, persist once, apply — so a batch is indistinguishable
from running its writes one by one in sequence.
"""

from __future__ import annotations

import queue
import threading
from dataclasses import dataclass

from .part1_kv import Condition, NotFoundError, StoreError, check_condition
from .part1_wal import Change, Record, Store

BATCH_LIMIT = 256


@dataclass
class Write:
    """One write of a batch: the change and the condition it carries."""

    change: Change
    condition: Condition = Condition.always()


@dataclass
class Written:
    """Per-write outcome: the assigned version and whether it created the key."""

    version: int
    created: bool


def commit_batch(store: Store, writes: list[Write]) -> list:
    """Perform several writes with a single wait for the disk (three passes).

    Pass 0 checks every precondition against a pending overlay of earlier
    accepted writes in the batch; pass 1 persists all accepted records in
    one append; pass 2 applies them. Returns one result per write, in order.
    """
    pending: dict[str, int | None] = {}
    records: list[Record] = []
    results: list = []
    first = store.last_sequence() + 1
    for write in writes:
        key = write.change.key
        if key in pending:
            current = pending[key]
        else:
            entry = store.get(key)
            current = entry.version if entry else None
        deletes = write.change.kind == "delete"
        if deletes and current is None:
            results.append(NotFoundError(key))
            continue
        try:
            check_condition(write.condition, current)
        except StoreError as exc:
            results.append(exc)
            continue
        sequence = first + len(records)
        pending[key] = None if deletes else sequence
        results.append(Written(version=sequence, created=current is None))
        records.append(Record(sequence, write.change))
    if records:
        try:
            store._log.append_records(records)
        except OSError as exc:
            failure = str(exc)
            return [r if isinstance(r, Exception)
                    else StoreError(f"log failure: {failure}") for r in results]
        for record in records:
            store._apply(record)
    return results


class Committer:
    """One thread owns the store; handlers submit writes and await results."""

    def __init__(self, store: Store, batch_limit: int = BATCH_LIMIT):
        self._store = store
        self._batch_limit = batch_limit
        self._queue: queue.Queue = queue.Queue()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self.batches = 0
        self.writes = 0

    def start(self) -> None:
        """Start the committer thread."""
        self._thread.start()

    def submit(self, write: Write):
        """Hand one write to the committer and wait for its result."""
        reply: queue.Queue = queue.Queue(maxsize=1)
        self._queue.put((write, reply))
        return reply.get()

    def submit_many(self, writes: list[Write]) -> list:
        """Submit several writes at once (lets them land in one batch)."""
        replies = []
        for write in writes:
            reply: queue.Queue = queue.Queue(maxsize=1)
            self._queue.put((write, reply))
            replies.append(reply)
        return [reply.get() for reply in replies]

    def _run(self) -> None:
        """Committer loop: block for the first write, drain the rest, commit once."""
        while True:
            first, reply = self._queue.get()
            batch = [(first, reply)]
            while len(batch) < self._batch_limit:
                try:
                    batch.append(self._queue.get_nowait())
                except queue.Empty:
                    break
            writes = [w for w, _ in batch]
            replies = [r for _, r in batch]
            self.batches += 1
            self.writes += len(writes)
            for result, reply in zip(commit_batch(self._store, writes), replies):
                reply.put(result)

    def average_batch(self) -> float:
        """Return the mean writes per batch so far (0 when no batch ran)."""
        return self.writes / self.batches if self.batches else 0.0
