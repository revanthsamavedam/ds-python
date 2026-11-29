"""Chapter 18: Real-Time Chat System.

Translates the book's design: per-conversation gapless monotonic
sequence numbers, idempotent sends via client-generated client_id,
the three-branch cursor rule (display / gap / duplicate), offline
inbox catch-up by cursor, presence with heartbeat leases, and
cumulative delivery/read watermarks.

Stdlib only.
"""

import time

HEARTBEAT_TTL_SECONDS = 30  # book: 30 s session lease
OFFLINE_GRACE_SECONDS = 20  # book: 15-30 s offline hysteresis debounce


class ChatServer:
    """The durable side: rooms, sequencing, dedupe, offline inbox."""

    def __init__(self, clock=time.time):
        """Create an empty chat server."""
        self._clock = clock
        self._rooms = {}        # room -> {"next_seq", "messages", "by_client"}
        self._presence = {}     # user -> {"online": bool, "last_seen": float}
        self._watermarks = {}   # (user, room) -> last read seq

    def create_room(self, room, members):
        """Create ``room`` with the given member user ids."""
        self._rooms[room] = {"members": set(members), "next_seq": 1,
                             "messages": [], "by_client": {}}

    def send(self, room, sender, body, client_id):
        """Send a message; retries with the same client_id return one seq."""
        state = self._rooms[room]
        if client_id in state["by_client"]:
            return state["by_client"][client_id]  # exactly-once store
        seq = state["next_seq"]
        state["next_seq"] += 1
        message = {"seq": seq, "sender": sender, "body": body,
                   "client_id": client_id, "committed_at": self._clock()}
        state["messages"].append(message)
        state["by_client"][client_id] = message
        return message

    def messages_after(self, room, cursor, limit=100):
        """Return messages with seq > ``cursor`` (offline catch-up)."""
        state = self._rooms[room]
        return [m for m in state["messages"] if m["seq"] > cursor][:limit]

    def set_presence(self, user, online):
        """Record a heartbeat-driven presence change for ``user``."""
        self._presence[user] = {"online": online, "last_seen": self._clock()}

    def is_online(self, user):
        """True if ``user`` is online and inside the heartbeat lease."""
        entry = self._presence.get(user)
        if not entry or not entry["online"]:
            return False
        return self._clock() - entry["last_seen"] <= HEARTBEAT_TTL_SECONDS

    def mark_read(self, user, room, seq):
        """Advance a user's cumulative read watermark for ``room``."""
        key = (user, room)
        self._watermarks[key] = max(seq, self._watermarks.get(key, 0))

    def read_watermark(self, user, room):
        """Return the user's last read seq for ``room`` (0 if none)."""
        return self._watermarks.get((user, room), 0)


class ChatClient:
    """One device: applies the book's three-branch cursor rule."""

    def __init__(self, server, user, room):
        """Attach ``user`` to ``room`` on ``server``; cursor starts at 0."""
        self.server = server
        self.user = user
        self.room = room
        self.cursor = 0
        self.shown = []       # messages displayed, in order
        self._buffered = {}   # seq -> message, held while a gap is open

    def receive(self, message):
        """Apply the cursor rule to one incoming frame.

        Returns "shown", "gap", or "duplicate".
        """
        seq = message["seq"]
        if seq == self.cursor + 1:
            self._show(message)
            while self.cursor + 1 in self._buffered:
                self._show(self._buffered.pop(self.cursor + 1))
            return "shown"
        if seq > self.cursor + 1:
            self._buffered[seq] = message  # gap: hold, do not display
            return "gap"
        return "duplicate"  # seq <= cursor: already shown

    def _show(self, message):
        """Display a message and advance the cursor."""
        self.shown.append(message)
        self.cursor = message["seq"]

    def reconnect(self):
        """Catch up on everything missed while offline, in order."""
        missed = self.server.messages_after(self.room, self.cursor)
        for message in missed:
            self.receive(message)
        return missed
