"""Chapter 2 — Storage Node and Write-Ahead Logging (Rust original: kv::log, kv::record).

Append-only WAL with the book's binary frame format: an 8-byte header
(4-byte little-endian payload length + 4-byte CRC-32 checksum) in front of
each payload. Startup scan keeps the valid prefix and truncates any torn
tail; replay rebuilds the in-memory store deterministically.

Python note: the book uses CRC-32C (Castagnoli); the stdlib only ships
IEEE CRC-32 (zlib.crc32). The framing, detection, and recovery behaviour
are identical — only the polynomial differs.
"""

from __future__ import annotations

import os
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path

FRAME = 8  # 4-byte length + 4-byte CRC
MAX_PAYLOAD = (1 << 20) + 1024  # 1 MiB value + fixed fields (book §2.3)
FILE_NAME = "kv.log"

PUT = 1
DELETE = 2


@dataclass(frozen=True)
class Change:
    """One logical mutation: a put of key/value bytes or a delete tombstone."""

    kind: str  # "put" | "delete"
    key: str
    value: bytes = b""

    @staticmethod
    def put(key: str, value: bytes):
        """Build a Put change."""
        return Change("put", key, value)

    @staticmethod
    def delete(key: str):
        """Build a Delete change."""
        return Change("delete", key)


@dataclass(frozen=True)
class Record:
    """A change paired with its strictly monotonic log sequence number."""

    sequence: int
    change: Change

    def encode(self) -> bytes:
        """Serialise the record as length + CRC-32 + payload frame bytes."""
        payload = struct.pack("<Q", self.sequence)
        payload += bytes([PUT if self.change.kind == "put" else DELETE])
        key = self.change.key.encode()
        payload += struct.pack("<H", len(key)) + key
        if self.change.kind == "put":
            payload += self.change.value
        crc = zlib.crc32(payload) & 0xFFFFFFFF
        return struct.pack("<II", len(payload), crc) + payload

    @staticmethod
    def decode(data: bytes):
        """Decode the record at the front of data.

        Returns (record, bytes_consumed), ("incomplete", 0) when the buffer
        ends mid-frame, or ("corrupt", 0) on checksum / format failure.
        """
        if len(data) < FRAME:
            return ("incomplete", 0)
        length, crc = struct.unpack_from("<II", data, 0)
        if length > MAX_PAYLOAD:
            return ("corrupt", 0)
        if len(data) < FRAME + length:
            return ("incomplete", 0)
        payload = data[FRAME:FRAME + length]
        if zlib.crc32(payload) & 0xFFFFFFFF != crc:
            return ("corrupt", 0)
        record = _parse(payload)
        if record is None:
            return ("corrupt", 0)
        return (record, FRAME + length)


def _parse(payload: bytes) -> Record | None:
    """Split a payload into its fields; None when malformed."""
    if len(payload) < 11:
        return None
    sequence = struct.unpack_from("<Q", payload, 0)[0]
    kind = payload[8]
    key_len = struct.unpack_from("<H", payload, 9)[0]
    if len(payload) < 11 + key_len:
        return None
    try:
        key = payload[11:11 + key_len].decode()
    except UnicodeDecodeError:
        return None
    value = payload[11 + key_len:]
    if kind == PUT:
        return Record(sequence, Change.put(key, value))
    if kind == DELETE and value == b"":
        return Record(sequence, Change.delete(key))
    return None


def scan(data: bytes) -> tuple[list[Record], int]:
    """Read records from the front until one is incomplete or corrupt."""
    records, valid = [], 0
    while True:
        result, length = Record.decode(data[valid:])
        if not isinstance(result, Record):
            break
        records.append(result)
        valid += length
    return records, valid


@dataclass
class Recovery:
    """What Log.open found: the intact records and the discarded tail bytes."""

    records: list[Record]
    discarded: int


class Log:
    """An open append-only WAL, positioned at its end (book kv::log)."""

    def __init__(self, path: Path, sync: bool, next_seq: int):
        self._path = path
        self._sync = sync
        self.next = next_seq
        self.failed = False
        self._file = open(path, "ab")

    @classmethod
    def open(cls, directory: str | Path, sync: bool = True) -> tuple["Log", Recovery]:
        """Open (or create) the log, truncating any torn tail past the valid prefix."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / FILE_NAME
        raw = path.read_bytes() if path.exists() else b""
        records, valid = scan(raw)
        discarded = len(raw) - valid
        if discarded:
            with open(path, "r+b") as f:
                f.truncate(valid)
                if sync:
                    f.flush()
                    os.fsync(f.fileno())
        log = cls(path, sync, (records[-1].sequence + 1) if records else 1)
        if sync:
            log._file.flush()
            os.fsync(log._file.fileno())
            dir_fd = os.open(directory, os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        return log, Recovery(records, discarded)

    def append(self, change: Change) -> Record:
        """Append one change durably (fsync when opened with sync) and return its record."""
        if self.failed:
            raise OSError("the log failed on an earlier write and is closed")
        record = Record(self.next, change)
        try:
            self._write(record.encode())
        except (OSError, ValueError):
            self.failed = True
            raise OSError("the log failed on an earlier write and is closed")
        self.next += 1
        return record

    def append_records(self, records: list[Record]) -> None:
        """Append a batch in one write and one fsync; sequences must be contiguous."""
        if self.failed:
            raise OSError("the log failed on an earlier write and is closed")
        for expected, record in zip(range(self.next, self.next + len(records)), records):
            if record.sequence != expected:
                raise ValueError(
                    f"record {record.sequence} cannot follow record {expected - 1}")
        try:
            self._write(b"".join(r.encode() for r in records))
        except (OSError, ValueError):
            self.failed = True
            raise OSError("the log failed on an earlier write and is closed")
        self.next += len(records)

    def truncate(self, keep: int, length: int) -> None:
        """Remove every record after keep, which ends at byte length of the file."""
        self._file.flush()
        self._file.close()
        with open(self._path, "r+b") as f:
            f.truncate(length)
            if self._sync:
                f.flush()
                os.fsync(f.fileno())
        self.next = keep + 1
        self._file = open(self._path, "ab")

    def _write(self, data: bytes) -> None:
        """Write bytes and fsync when sync is on; fail-stop latch set by callers."""
        self._file.write(data)
        self._file.flush()
        if self._sync:
            os.fsync(self._file.fileno())

    def last_sequence(self) -> int:
        """Return the sequence of the last record, or 0 for an empty log."""
        return self.next - 1

    def close(self) -> None:
        """Close the log file."""
        self._file.close()


class Store:
    """Durable key-value store: WAL first, in-memory map second (book kv::store)."""

    def __init__(self, directory: str | Path, sync: bool = True):
        from .part1_kv import KVStore
        self._kv = KVStore()
        self._log, recovery = Log.open(directory, sync)
        self.applied = 0
        self.discarded = recovery.discarded
        for record in recovery.records:
            self._apply(record)
            self.applied += 1

    def _apply(self, record: Record) -> None:
        """Apply one record to the in-memory map (replay and live writes share this)."""
        if record.change.kind == "put":
            self._kv.apply_put(record.change.key, record.change.value,
                               record.sequence)
        else:
            self._kv.apply_delete(record.change.key)

    def put(self, key: str, value: bytes, condition=None) -> int:
        """Check the precondition, append to the WAL, apply, return the version."""
        from .part1_kv import Condition, check_condition
        condition = condition or Condition.always()
        check_condition(condition, self._kv.version(key))
        record = self._log.append(Change.put(key, value))
        self._apply(record)
        return record.sequence

    def delete(self, key: str, condition=None) -> None:
        """Delete key via a WAL tombstone; raises NotFoundError when absent."""
        from .part1_kv import Condition, NotFoundError, check_condition
        condition = condition or Condition.always()
        current = self._kv.version(key)
        if current is None:
            raise NotFoundError(key)
        check_condition(condition, current)
        record = self._log.append(Change.delete(key))
        self._apply(record)

    def get(self, key: str):
        """Return the entry for key, or None."""
        return self._kv.get(key)

    def list(self, prefix: str = "", after: str | None = None, limit: int = 1000):
        """Return a page of (key, version, size) pairs plus a has-more flag."""
        return self._kv.list(prefix, after, limit)

    def last_sequence(self) -> int:
        """Return the sequence of the last WAL record."""
        return self._log.last_sequence()

    def close(self) -> None:
        """Close the underlying WAL."""
        self._log.close()
