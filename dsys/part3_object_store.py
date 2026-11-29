"""Chapter 16: Object Store.

Translates the book's design: immutable objects under flat keys,
metadata index kept separate from chunk bytes (like the GFS master
versus chunkservers), chunked uploads with content-addressed chunks
and deduplication, versioning, byte-range reads, and HMAC-signed
presigned-style tokens.

Stdlib only.
"""

import hashlib
import hmac
import os
import time
import uuid

CHUNK_SIZE = 64 * 1024  # 64 KiB chunks in this demo (64 MiB in the book)


def _sha256(data):
    """Return the hex SHA-256 of ``data``."""
    return hashlib.sha256(data).hexdigest()


class ObjectNotFound(KeyError):
    """Raised when a bucket, key, or version does not exist."""


class ObjectStore:
    """An object store: metadata index separate from chunk bytes."""

    def __init__(self, root, clock=time.time):
        """Create a store rooted at directory ``root``."""
        self.root = root
        self._clock = clock
        os.makedirs(os.path.join(root, "chunks"), exist_ok=True)
        self._manifests = {}   # (bucket, key) -> list of versions, newest last
        self._chunks = {}      # sha256 -> (path, refcount)
        self._uploads = {}     # upload_id -> dict(bucket, key, parts)

    # -- chunk layer (the "chunkservers") --------------------------------
    def _store_chunk(self, data):
        """Store one chunk by content hash; dedupe identical bytes."""
        digest = _sha256(data)
        if digest not in self._chunks:
            path = os.path.join(self.root, "chunks", digest)
            with open(path, "wb") as handle:
                handle.write(data)
            self._chunks[digest] = (path, 0)
        path, refs = self._chunks[digest]
        self._chunks[digest] = (path, refs + 1)
        return digest

    def _read_chunk(self, digest):
        """Read a chunk back and verify its checksum."""
        path, _ = self._chunks[digest]
        with open(path, "rb") as handle:
            data = handle.read()
        if _sha256(data) != digest:
            raise ValueError(f"chunk {digest} failed checksum verification")
        return data

    def _split(self, data):
        """Split bytes into chunk digests."""
        return [self._store_chunk(data[i:i + CHUNK_SIZE])
                for i in range(0, len(data), CHUNK_SIZE)] or []

    def _assemble(self, digests):
        """Reassemble chunk digests into the original bytes."""
        return b"".join(self._read_chunk(d) for d in digests)

    # -- object layer (the "metadata index") -----------------------------
    def put(self, bucket, key, data):
        """Store ``data`` under (bucket, key); return the version id."""
        version = "v_" + uuid.uuid4().hex[:16]
        manifest = {"version": version, "size": len(data),
                    "chunks": self._split(data), "deleted": False,
                    "etag": _sha256(data)}
        self._manifests.setdefault((bucket, key), []).append(manifest)
        return version

    def _latest(self, bucket, key, version=None):
        """Return the latest (or named) live manifest for a key."""
        versions = self._manifests.get((bucket, key), [])
        if version is not None:
            for manifest in versions:
                if manifest["version"] == version:
                    if manifest["deleted"]:
                        raise ObjectNotFound(key)
                    return manifest
            raise ObjectNotFound(key)
        if not versions:
            raise ObjectNotFound(key)
        latest = versions[-1]
        if latest["deleted"]:
            raise ObjectNotFound(key)
        return latest

    def get(self, bucket, key, version=None, start=None, end=None):
        """Fetch an object, optionally a byte range [start, end]."""
        manifest = self._latest(bucket, key, version)
        data = self._assemble(manifest["chunks"])
        if start is not None or end is not None:
            data = data[start:end]
        return data

    def delete(self, bucket, key):
        """Delete by writing a delete marker; old versions are kept."""
        versions = self._manifests.get((bucket, key))
        if not versions:
            raise ObjectNotFound(key)
        versions.append({"version": "v_" + uuid.uuid4().hex[:16],
                         "size": 0, "chunks": [], "deleted": True,
                         "etag": ""})

    def list_versions(self, bucket, key):
        """Return all version ids for a key, oldest first."""
        return [m["version"] for m in self._manifests.get((bucket, key), [])]

    def list_prefix(self, bucket, prefix=""):
        """List live keys in ``bucket`` starting with ``prefix``."""
        keys = []
        for (bkt, key), versions in self._manifests.items():
            if bkt == bucket and key.startswith(prefix):
                if any(not m["deleted"] for m in versions):
                    keys.append(key)
        return sorted(keys)

    # -- multipart upload -------------------------------------------------
    def init_multipart(self, bucket, key):
        """Begin a multipart upload; return its upload id."""
        upload_id = uuid.uuid4().hex
        self._uploads[upload_id] = {"bucket": bucket, "key": key, "parts": {}}
        return upload_id

    def upload_part(self, upload_id, part_number, data):
        """Upload one part; return its etag (chunk checksums verified)."""
        upload = self._uploads[upload_id]
        digest = self._store_chunk(data)
        upload["parts"][part_number] = (digest, _sha256(data))
        return _sha256(data)

    def complete_multipart(self, upload_id):
        """Seal a multipart upload atomically; return the version id."""
        upload = self._uploads.pop(upload_id)
        digests = [upload["parts"][n][0] for n in sorted(upload["parts"])]
        data = self._assemble(digests)
        return self.put(upload["bucket"], upload["key"], data)

    def abort_multipart(self, upload_id):
        """Abandon an in-flight multipart upload."""
        self._uploads.pop(upload_id, None)

    # -- presigned-style tokens -------------------------------------------
    def presigned_token(self, secret, bucket, key, ttl_seconds=3600):
        """Mint an HMAC token authorising a GET until it expires."""
        expiry = int(self._clock()) + ttl_seconds
        message = f"{bucket}/{key}:{expiry}".encode()
        sig = hmac.new(secret.encode(), message, hashlib.sha256).hexdigest()
        return f"{expiry}:{sig}"

    def verify_token(self, secret, bucket, key, token):
        """Check a presigned token; False when expired or forged."""
        try:
            expiry, sig = token.split(":")
            if int(self._clock()) > int(expiry):
                return False
            message = f"{bucket}/{key}:{expiry}".encode()
            expected = hmac.new(secret.encode(), message,
                                hashlib.sha256).hexdigest()
            return hmac.compare_digest(sig, expected)
        except (ValueError, AttributeError):
            return False
