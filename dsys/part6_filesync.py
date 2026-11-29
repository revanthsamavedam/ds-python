"""Part VI, Chapter 25 — File Synchronization Service.

Translates Chapter 25 of "Distributed Systems from the Ground Up"
(Arpan Pathak, CC BY 4.0, 2026) into Python, standard library only.

The book's design: files are sliced with content-defined chunking
(FastCDC), chunks are stored in an immutable content-addressed block
store keyed by SHA-256, and a strongly consistent metadata service
guards every manifest commit with an optimistic ``If-Match`` version
precondition. Only changed chunks cross the network; two offline
devices editing the same base version produce a conflict copy, never
a silent overwrite.
"""

import hashlib
from dataclasses import dataclass, field

# ---------------------------------------------------------------------------
# Content-defined chunking (FastCDC idea, simplified rolling hash)
# ---------------------------------------------------------------------------

_WINDOW = 16  # bytes of local context the rolling hash looks at


def _window_hash(data, end):
    """Hash the last ``_WINDOW`` bytes ending at ``end`` (exclusive)."""
    start = max(0, end - _WINDOW)
    h = 0
    for b in data[start:end]:
        h = (h * 31 + b) & 0xFFFFFFFFFFFFFFFF
    return h


def chunk_bytes(data, min_size=64, max_size=512, mask_bits=6):
    """Split ``data`` at content-defined boundaries.

    A cut happens once the chunk is at least ``min_size`` bytes and the
    low ``mask_bits`` of the rolling hash are zero; ``max_size`` forces
    a cut. Because a boundary depends only on nearby bytes, inserting
    bytes near the start changes only the first chunk — the rest
    re-align to the same boundaries.
    """
    chunks = []
    start = 0
    n = len(data)
    mask = (1 << mask_bits) - 1
    i = min_size
    while i < n:
        if i - start >= max_size:
            chunks.append(data[start:i])
            start = i
            i = start + min_size
            continue
        if i - start >= min_size and _window_hash(data, i) & mask == 0:
            chunks.append(data[start:i])
            start = i
            i = start + min_size
            continue
        i += 1
    if start < n:
        chunks.append(data[start:])
    return chunks


def chunk_fixed(data, size=512):
    """Split ``data`` at fixed offsets (the naive baseline)."""
    return [data[i:i + size] for i in range(0, len(data), size)]


def chunk_digest(chunk):
    """Return the SHA-256 hex digest addressing one chunk."""
    return hashlib.sha256(chunk).hexdigest()


def merkle_root(digests):
    """Return the Merkle root hash over an ordered list of digests."""
    level = [bytes.fromhex(d) for d in digests]
    if not level:
        return hashlib.sha256(b"").hexdigest()
    while len(level) > 1:
        nxt = []
        for i in range(0, len(level), 2):
            left = level[i]
            right = level[i + 1] if i + 1 < len(level) else left
            nxt.append(hashlib.sha256(left + right).digest())
        level = nxt
    return level[0].hex()


# ---------------------------------------------------------------------------
# Content-addressed block store
# ---------------------------------------------------------------------------

class BlockStore:
    """Immutable chunks keyed by SHA-256 digest, with dedup."""

    def __init__(self):
        self._blocks = {}

    def put(self, chunk):
        """Store ``chunk``; return (digest, was_new)."""
        digest = chunk_digest(chunk)
        is_new = digest not in self._blocks
        if is_new:
            self._blocks[digest] = bytes(chunk)
        return digest, is_new

    def has(self, digest):
        """Return True if the block is already stored."""
        return digest in self._blocks

    def get(self, digest):
        """Return the bytes for ``digest`` (KeyError if absent)."""
        return self._blocks[digest]

    def missing(self, digests):
        """Return the subset of ``digests`` not yet stored."""
        return [d for d in digests if d not in self._blocks]

    def __len__(self):
        return len(self._blocks)


# ---------------------------------------------------------------------------
# Metadata service: conditional manifest commits + change feed
# ---------------------------------------------------------------------------

@dataclass
class FileRecord:
    """One file's manifest: version, chunk digests, author device."""
    file_id: int
    path: str
    version: int = 1
    chunks: list = field(default_factory=list)
    size_bytes: int = 0
    last_idem_key: str = ""
    last_device: str = ""


@dataclass
class CommitResult:
    """Outcome of a conditional manifest commit."""
    status: str  # "committed", "replayed", or "conflict"
    version: int
    file_id: int
    conflict_copy_id: int | None = None


class SyncServer:
    """Strongly consistent metadata service (the book's control plane)."""

    def __init__(self):
        self.blocks = BlockStore()
        self.files = {}
        self.change_log = []  # (seq, file_id, op, version)
        self._next_file_id = 1
        self._seq = 0

    def _log(self, file_id, op, version):
        """Append one entry to the monotonic change feed."""
        self._seq += 1
        self.change_log.append((self._seq, file_id, op, version))
        return self._seq

    def create_file(self, path, chunks, size_bytes, device, idem_key):
        """Create a new file manifest at version 1."""
        file_id = self._next_file_id
        self._next_file_id += 1
        self.files[file_id] = FileRecord(
            file_id, path, 1, list(chunks), size_bytes, idem_key, device)
        self._log(file_id, "UPSERT", 1)
        return file_id

    def commit(self, file_id, base_version, chunks, size_bytes, device, idem_key):
        """Commit a new manifest iff ``base_version`` is still current.

        A matching idempotency key replays the earlier success (a retried
        commit after a dropped reply is not a conflict). A stale base
        version with a new key is a conflict: the caller's bytes are
        preserved as a conflict copy, never overwritten.
        """
        record = self.files[file_id]
        if base_version != record.version:
            if idem_key == record.last_idem_key:
                return CommitResult("replayed", record.version, file_id)
            copy_path = record.path + " (conflicted copy)"
            copy_id = self.create_file(
                copy_path, chunks, size_bytes, device, idem_key)
            return CommitResult("conflict", record.version, file_id, copy_id)
        record.version += 1
        record.chunks = list(chunks)
        record.size_bytes = size_bytes
        record.last_idem_key = idem_key
        record.last_device = device
        self._log(file_id, "UPSERT", record.version)
        return CommitResult("committed", record.version, file_id)

    def changes_since(self, cursor, limit=500):
        """Return change-feed entries with seq greater than ``cursor``."""
        return [e for e in self.change_log if e[0] > cursor][:limit]

    def delete(self, file_id, base_version, device, idem_key):
        """Record an explicit tombstone for a deleted file."""
        record = self.files[file_id]
        if base_version != record.version:
            return CommitResult("conflict", record.version, file_id)
        record.version += 1
        record.chunks = []
        record.last_idem_key = idem_key
        record.last_device = device
        self._log(file_id, "TOMBSTONE", record.version)
        return CommitResult("committed", record.version, file_id)


# ---------------------------------------------------------------------------
# Client-side sync: delta upload, then conditional commit
# ---------------------------------------------------------------------------

def sync_file(server, file_id, path, data, base_version, device, idem_key,
              **chunk_kw):
    """Upload only the chunks the server lacks, then commit the manifest.

    Returns (CommitResult, n_uploaded_chunks, n_total_chunks).
    """
    chunks = chunk_bytes(data, **chunk_kw)
    digests = []
    uploaded = 0
    for chunk in chunks:
        digest, is_new = server.blocks.put(chunk)
        digests.append(digest)
        if is_new:
            uploaded += 1
    result = server.commit(file_id, base_version, digests, len(data),
                           device, idem_key)
    return result, uploaded, len(chunks)


def delta_digests(local_chunks, server):
    """Return the digests of ``local_chunks`` the server does not hold."""
    digests = [chunk_digest(c) for c in local_chunks]
    return server.blocks.missing(digests)


def reassemble(server, digests):
    """Rebuild file bytes from chunk digests in the block store."""
    return b"".join(server.blocks.get(d) for d in digests)
