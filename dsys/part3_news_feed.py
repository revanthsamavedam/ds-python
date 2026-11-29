"""Chapter 15: News Feed.

Translates the book's hybrid fan-out design: fan-out on write (push)
for ordinary accounts, fan-out on read (pull) for celebrity accounts
above a follower threshold, K-way merge of inbox and celebrity
outboxes, keyset cursor pagination, and read-time filtering of
unfollows and deletions.

Stdlib only.
"""

import base64
import heapq
import json
import time

DEFAULT_CELEBRITY_CUTOFF = 100_000
INBOX_CAP = 500


def _encode_cursor(timestamp_ms, post_id):
    """Encode a (timestamp, post_id) keyset cursor opaquely."""
    raw = json.dumps({"ts": timestamp_ms, "id": post_id}).encode()
    return base64.urlsafe_b64encode(raw).decode()


def _decode_cursor(cursor):
    """Decode a keyset cursor back to (timestamp_ms, post_id)."""
    raw = base64.urlsafe_b64decode(cursor.encode())
    data = json.loads(raw)
    return data["ts"], data["id"]


class FeedService:
    """A news feed with hybrid push/pull fan-out and cursor pages."""

    def __init__(self, celebrity_cutoff=DEFAULT_CELEBRITY_CUTOFF,
                 clock=None):
        """Create an empty feed service."""
        self.celebrity_cutoff = celebrity_cutoff
        self._clock = clock or (lambda: int(time.time() * 1000))
        self._seq = 0
        self._posts = {}        # post_id -> post dict
        self._following = {}    # user -> set(author)
        self._followers = {}    # author -> set(user)
        self._inbox = {}        # user -> list of (ts, post_id), newest first
        self._outbox = {}       # author -> list of (ts, post_id), newest first

    def follow(self, user, author):
        """Follow ``author``; backfills their recent posts if ordinary."""
        self._following.setdefault(user, set()).add(author)
        self._followers.setdefault(author, set()).add(user)
        if len(self._followers[author]) <= self.celebrity_cutoff:
            for item in self._outbox.get(author, []):
                self._push_to_inbox(user, item)

    def unfollow(self, user, author):
        """Unfollow ``author``; their posts vanish on the next read."""
        self._following.get(user, set()).discard(author)
        self._followers.get(author, set()).discard(user)

    def publish(self, author, body):
        """Publish a post; return its time-ordered post id."""
        timestamp_ms = self._clock()
        self._seq += 1
        # Snowflake-style id: timestamp in the high bits, counter below.
        post_id = (timestamp_ms << 22) | self._seq
        post = {"post_id": post_id, "author_id": author, "body": body,
                "created_at_ms": timestamp_ms, "deleted": False}
        self._posts[post_id] = post
        item = (timestamp_ms, post_id)
        self._outbox.setdefault(author, []).insert(0, item)
        followers = self._followers.get(author, set())
        if len(followers) <= self.celebrity_cutoff:
            for user in followers:
                self._push_to_inbox(user, item)
        return post_id

    def delete_post(self, post_id):
        """Tombstone a post; read-time filtering hides it everywhere."""
        if post_id in self._posts:
            self._posts[post_id]["deleted"] = True

    def _push_to_inbox(self, user, item):
        """Insert one (ts, post_id) into a follower inbox, capped at 500."""
        inbox = self._inbox.setdefault(user, [])
        inbox.insert(0, item)
        del inbox[INBOX_CAP:]

    def get_feed(self, user, limit=20, cursor=None):
        """Return ``(items, next_cursor)`` newest first for ``user``."""
        if limit < 1 or limit > 100:
            raise ValueError("limit must be between 1 and 100")
        following = self._following.get(user, set())
        # K-way merge: precomputed inbox + celebrity outboxes + own outbox.
        streams = [self._inbox.get(user, [])]
        authors = {a for a in following
                   if len(self._followers.get(a, set())) > self.celebrity_cutoff}
        authors.add(user)  # read-own-writes: always merge own outbox
        for author in authors:
            streams.append(self._outbox.get(author, []))
        merged = heapq.merge(*streams, reverse=True)
        seen = set()
        items = []
        last_key = None
        after = _decode_cursor(cursor) if cursor else None
        for key in merged:
            if after is not None and key >= after:
                continue  # keyset cursor: only items strictly older
            ts, post_id = key
            if post_id in seen:
                continue
            seen.add(post_id)
            post = self._posts[post_id]
            if post["deleted"]:
                continue
            if post["author_id"] != user and post["author_id"] not in following:
                continue  # unfollowed/blocked authors are filtered at read time
            items.append(post)
            last_key = key
            if len(items) == limit:
                break
        next_cursor = _encode_cursor(*last_key) if last_key else None
        return items, next_cursor
