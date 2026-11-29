"""Distributed message queue — Python translation of Chapter 11,
"Distributed Message Queue".

A partitioned append-only commit log (Kafka-style): records are immutable,
ordered by a monotonic 64-bit offset inside each partition, and reading
never deletes. Delivery is at-least-once — commit after work, so a crash
before commit replays — with a visibility timeout, per-key ordering, an
idempotent producer, and a dead-letter queue after max retries.

Stdlib only. Clocks are injectable (callables returning seconds).
"""

import hashlib
import threading
import time
from dataclasses import dataclass, field

DEFAULT_PARTITIONS = 3
DEFAULT_MAX_RETRIES = 5  # book 11.5: after N bounded attempts (e.g. 5) -> DLQ


@dataclass
class Record:
    """One immutable log record: offset, key, value, producer metadata."""

    offset: int
    key: str
    value: object
    producer_id: str = ""
    sequence: int = 0


@dataclass
class _Inflight:
    """A delivered-but-unacked record: delivery count and visibility deadline."""

    record: Record
    deliveries: int = 1
    visible_at: float = 0.0


class Topic:
    """One topic: N ordered partitions of append-only records."""

    def __init__(self, name, partitions=DEFAULT_PARTITIONS):
        """Create a topic with ``partitions`` empty partitions."""
        self.name = name
        self.partitions = [[] for _ in range(partitions)]

    def partition_for(self, key):
        """Route a key to its partition: hash(key) mod P (book 11.3)."""
        digest = hashlib.sha256(key.encode("utf-8")).digest()
        return int.from_bytes(digest[:8], "big") % len(self.partitions)

    def append(self, key, value, producer_id="", sequence=0):
        """Append one record; return (partition, offset)."""
        part = self.partition_for(key)
        log = self.partitions[part]
        record = Record(offset=len(log), key=key, value=value,
                        producer_id=producer_id, sequence=sequence)
        log.append(record)
        return part, record.offset


class ConsumerGroup:
    """One consumer group: per-partition offsets, ack/nack, DLQ (11.5).

    Offsets commit only after work (at-least-once). A nack — or a crash
    before ack — makes the record visible again after the visibility
    timeout, so the next poll redelivers it. After ``max_retries``
    deliveries the record moves to the dead-letter list and the offset
    advances past it, so one poison pill never stalls its partition.
    """

    def __init__(self, topic, group_id, max_retries=DEFAULT_MAX_RETRIES,
                 visibility_timeout=30.0, clock=None):
        """Join ``group_id`` on ``topic`` with retry/visibility settings."""
        self.topic = topic
        self.group_id = group_id
        self.max_retries = max_retries
        self.visibility_timeout = float(visibility_timeout)
        self._clock = clock or time.monotonic
        self._committed = {p: 0 for p in range(len(topic.partitions))}
        self._acked = {p: set() for p in range(len(topic.partitions))}
        self._inflight = {p: {} for p in range(len(topic.partitions))}
        self._seen_sequences = {}  # (producer_id, partition) -> last seq
        self.dead_letter = []      # list of (partition, Record, reason)
        self._lock = threading.Lock()

    def _now(self, now):
        """Return the effective time."""
        return self._clock() if now is None else now

    def _advance_committed(self, partition):
        """Move the committed offset past every contiguous acked record."""
        nxt = self._committed[partition]
        while nxt in self._acked[partition]:
            self._acked[partition].discard(nxt)
            nxt += 1
        self._committed[partition] = nxt

    def poll(self, partition, max_records=10, now=None):
        """Fetch up to ``max_records`` visible records from ``partition``.

        Returns records at or after the committed offset that are not
        currently invisible (in flight within their visibility timeout).
        """
        now = self._now(now)
        with self._lock:
            log = self.topic.partitions[partition]
            out = []
            offset = self._committed[partition]
            while offset < len(log) and len(out) < max_records:
                inflight = self._inflight[partition].get(offset)
                if inflight is not None and now < inflight.visible_at:
                    offset += 1
                    continue
                record = log[offset]
                self._inflight[partition][offset] = _Inflight(
                    record=record,
                    deliveries=(inflight.deliveries + 1
                                if inflight is not None else 1),
                    visible_at=now + self.visibility_timeout)
                out.append(record)
                offset += 1
            return out

    def ack(self, partition, offset, now=None):
        """Commit ``offset`` after successful work; advance the cursor."""
        with self._lock:
            if offset not in self._inflight[partition]:
                return False
            del self._inflight[partition][offset]
            self._acked[partition].add(offset)
            self._advance_committed(partition)
            return True

    def nack(self, partition, offset, now=None):
        """Return ``offset`` for redelivery; DLQ it past max retries."""
        now = self._now(now)
        with self._lock:
            inflight = self._inflight[partition].get(offset)
            if inflight is None:
                return False
            if inflight.deliveries >= self.max_retries:
                del self._inflight[partition][offset]
                self.dead_letter.append(
                    (partition, inflight.record,
                     "exceeded %d deliveries" % self.max_retries))
                self._acked[partition].add(offset)
                self._advance_committed(partition)
                return "dead_letter"
            # Make it visible immediately so the next poll redelivers it.
            inflight.visible_at = now
            return True

    def committed_offset(self, partition):
        """Return the group's committed offset for ``partition``."""
        with self._lock:
            return self._committed[partition]

    def lag(self, partition):
        """Return unread records (log end minus committed offset)."""
        with self._lock:
            return len(self.topic.partitions[partition]) - self._committed[partition]


class MessageQueue:
    """A broker: named topics plus an idempotent producer (11.5).

    With idempotence on, a retried batch carrying an already-seen
    (producer_id, sequence) is acknowledged without appending a duplicate.
    """

    def __init__(self, partitions=DEFAULT_PARTITIONS):
        """Create an empty broker with ``partitions`` per new topic."""
        self.partitions = partitions
        self._topics = {}
        self._producer_seqs = {}  # (producer_id, topic, partition) -> last seq
        self._lock = threading.Lock()

    def create_topic(self, name, partitions=None):
        """Create ``name``; return the existing topic if it already exists."""
        with self._lock:
            if name not in self._topics:
                self._topics[name] = Topic(
                    name, partitions or self.partitions)
            return self._topics[name]

    def produce(self, topic_name, key, value, producer_id="",
                sequence=None, idempotent=False):
        """Append to ``topic_name``; return (partition, offset, duplicate)."""
        topic = self.create_topic(topic_name)
        part = topic.partition_for(key)
        with self._lock:
            if idempotent and sequence is not None:
                seen_key = (producer_id, topic_name, part)
                if self._producer_seqs.get(seen_key) == sequence:
                    # Retried batch: already committed; ack, do not duplicate.
                    log = topic.partitions[part]
                    return part, len(log) - 1, True
                self._producer_seqs[seen_key] = sequence
            part, offset = topic.append(key, value,
                                        producer_id=producer_id,
                                        sequence=sequence or 0)
            return part, offset, False

    def subscribe(self, topic_name, group_id, **kwargs):
        """Return a ConsumerGroup reading ``topic_name``."""
        topic = self.create_topic(topic_name)
        return ConsumerGroup(topic, group_id, **kwargs)
