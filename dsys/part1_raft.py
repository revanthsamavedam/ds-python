"""Chapter 4 — Raft Leader Election and Fencing (Rust original: raft, kvraft).

Pure, clock-free, network-free Raft state machine: three roles, monotonic
terms, deterministic staggered election timeouts, the three-part voting
rule, log matching with conflicting-tail truncation, and the current-term
commit rule. Term markers are in-band records with an empty key (the HTTP
API forbids empty keys, so they can never collide with user data).
Callers drive it with tick() / handle() and deliver the returned messages.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from .part1_kv import Condition, KVStore, NotFoundError, StoreError, check_condition
from .part1_wal import Change, Log, Record

MARKER = ""  # empty key: the term marker, never a user key
STATE_FILE = "state"


def election_timeout(node_id: int, term: int) -> int:
    """Return the ticks a member waits before standing: 10-19, staggered per id/term."""
    return 10 + (node_id * 7 + term * 3) % 10


def _marker(term: int) -> Change:
    """Build the term-marker change for a new leader's term."""
    return Change.put(MARKER, term.to_bytes(8, "little"))


def _marked_term(record: Record) -> int | None:
    """Return the term a record marks, or None when it is not a marker."""
    if record.change.kind == "put" and record.change.key == MARKER \
            and len(record.change.value) == 8:
        return int.from_bytes(record.change.value, "little")
    return None


def _terms_of(records: list[Record], term: int = 0) -> list[int]:
    """Rebuild the per-record term vector from in-band markers."""
    terms = []
    for record in records:
        term = _marked_term(record) or term
        terms.append(term)
    return terms


@dataclass
class AppendRequest:
    """Leader-to-follower AppendEntries: term, leader, previous seq/term, records."""

    term: int
    leader: int
    previous_sequence: int
    previous_term: int
    records: list[Record] = field(default_factory=list)
    committed_sequence: int = 0


@dataclass
class AppendAnswer:
    """Follower reply to AppendEntries, with a backtrack hint on refusal."""

    term: int
    sender: int
    appended: bool
    last_sequence: int


@dataclass
class VoteRequest:
    """Candidate-to-peer vote request carrying the end of the candidate's log."""

    term: int
    candidate: int
    last_sequence: int
    last_term: int


@dataclass
class VoteAnswer:
    """Peer reply to a vote request."""

    term: int
    sender: int
    granted: bool


@dataclass
class Outgoing:
    """A message and the member it is addressed to."""

    to: int
    message: object


class Member:
    """One Raft member: durable log + vote state, volatile role/progress."""

    def __init__(self, directory: str | Path, node_id: int, peers: list[int],
                 sync: bool = False):
        self.id = node_id
        self.peers = list(peers)
        self.directory = Path(directory)
        self._sync = sync
        self._log, recovery = Log.open(self.directory, sync)
        self.records: list[Record] = list(recovery.records)
        self.terms: list[int] = _terms_of(self.records)
        self.entries = KVStore()
        self.committed = 0
        self.term, self.voted_for = self._read_state()
        self.role = "follower"
        self.leader: int | None = None
        self.votes = 0
        self.progress: dict[int, dict] = {}
        self.now = 0
        self.quiet_since = 0
        self.discarded = 0

    # -- persisted election state -------------------------------------------
    def _read_state(self) -> tuple[int, int | None]:
        """Read (term, voted_for) from disk; (0, None) when no state file exists."""
        path = self.directory / STATE_FILE
        if not path.exists():
            return 0, None
        fields = path.read_text().split()
        if not fields:
            raise ValueError("the state file is malformed")
        term = int(fields[0])
        voted_for = int(fields[1]) if len(fields) > 1 and fields[1] else None
        return term, voted_for

    def _save_state(self) -> None:
        """Persist (term, voted_for) via atomic write-sync-rename + dir sync."""
        tmp = self.directory / "state.new"
        vote = "" if self.voted_for is None else str(self.voted_for)
        with open(tmp, "w") as f:
            f.write(f"{self.term} {vote}\n")
            if self._sync:
                f.flush()
                os.fsync(f.fileno())
        os.rename(tmp, self.directory / STATE_FILE)
        if self._sync:
            fd = os.open(self.directory, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)

    # -- accessors -----------------------------------------------------------
    def last_sequence(self) -> int:
        """Return the sequence of the last log record."""
        return len(self.records)

    def last_term(self) -> int:
        """Return the term of the last log record, or 0 for an empty log."""
        return self.terms[-1] if self.terms else 0

    def _term_at(self, sequence: int) -> int:
        """Return the term of record sequence, or 0 for position 0."""
        return 0 if sequence == 0 else self.terms[sequence - 1]

    def _majority(self) -> int:
        """Return the votes needed to win an election in this shard."""
        return (len(self.peers) + 1) // 2 + 1

    # -- role transitions ----------------------------------------------------
    def _step_down(self, term: int) -> None:
        """Adopt a higher term, clear the vote, and revert to follower."""
        if term > self.term:
            self.term = term
            self.voted_for = None
            self._save_state()
        self.role = "follower"
        self.leader = None
        self.progress.clear()

    def _stand(self) -> list[Outgoing]:
        """Stand for election in the next term, persisting the self-vote first."""
        self.term += 1
        self.voted_for = self.id
        self._save_state()
        self.role = "candidate"
        self.leader = None
        self.votes = 1
        self.quiet_since = self.now
        request = VoteRequest(self.term, self.id, self.last_sequence(),
                              self.last_term())
        return [Outgoing(to=peer, message=("vote", request)) for peer in self.peers]

    def _lead(self) -> list[Outgoing]:
        """Become leader: initialise follower progress and append the term marker."""
        self.role = "leader"
        self.leader = self.id
        nxt = self.last_sequence()
        self.progress = {p: {"next": nxt, "matched": 0, "heard": self.now}
                         for p in self.peers}
        record = self._log.append(_marker(self.term))
        self.records.append(record)
        self.terms.append(self.term)
        return self.replicate()

    # -- voting ---------------------------------------------------------------
    def _on_vote(self, request: VoteRequest) -> VoteAnswer:
        """Grant the vote only when the three-part rule holds; persist it first."""
        if request.term > self.term:
            self._step_down(request.term)
        complete = (request.last_term, request.last_sequence) >= \
            (self.last_term(), self.last_sequence())
        free = self.voted_for is None or self.voted_for == request.candidate
        granted = request.term == self.term and complete and free
        if granted:
            self.voted_for = request.candidate
            self._save_state()
            self.quiet_since = self.now
        return VoteAnswer(self.term, self.id, granted)

    def _on_voted(self, answer: VoteAnswer) -> list[Outgoing]:
        """Tally a granted vote; become leader on reaching a majority."""
        if answer.term > self.term:
            self._step_down(answer.term)
            return []
        if self.role != "candidate" or answer.term != self.term \
                or not answer.granted:
            return []
        self.votes += 1
        return self._lead() if self.votes >= self._majority() else []

    # -- log matching ---------------------------------------------------------
    def _commit(self, sequence: int) -> None:
        """Apply records up to sequence, skipping term markers (they change no key)."""
        until = min(sequence, self.last_sequence())
        for index in range(self.committed, until):
            record = self.records[index]
            if _marked_term(record) is None:
                if record.change.kind == "put":
                    self.entries.apply_put(record.change.key,
                                           record.change.value, record.sequence)
                else:
                    self.entries.apply_delete(record.change.key)
        self.committed = max(self.committed, until)

    def _truncate(self, keep: int) -> None:
        """Remove records after keep; refused when keep is below the commit index."""
        if keep < self.committed:
            raise OSError(f"record {keep + 1} is committed and differs "
                          "from the leader's")
        length = sum(len(r.encode()) for r in self.records[:keep])
        self.discarded += self.last_sequence() - keep
        self._log.truncate(keep, length)
        del self.records[keep:]
        del self.terms[keep:]

    def _store(self, previous: int, previous_term: int,
               records: list[Record]) -> None:
        """Make the log equal the leader's from previous onward (skip/truncate/append)."""
        terms = _terms_of(records, previous_term)
        fresh = 0
        for index, record in enumerate(records):
            sequence = previous + index + 1
            if sequence > self.last_sequence():
                break
            if self._term_at(sequence) != terms[index] \
                    or self.records[sequence - 1] != record:
                self._truncate(sequence - 1)
                break
            fresh = index + 1
        if fresh < len(records):
            self._log.append_records(records[fresh:])
            self.records.extend(records[fresh:])
            self.terms.extend(terms[fresh:])

    def _on_append(self, request: AppendRequest) -> AppendAnswer:
        """Validate AppendEntries with the three checks, then store and commit."""
        def refuse(last: int) -> AppendAnswer:
            return AppendAnswer(self.term, self.id, False, last)

        if request.term < self.term:
            return refuse(self.last_sequence())
        self._step_down(request.term)
        self.leader = request.leader
        self.quiet_since = self.now
        if request.previous_sequence > self.last_sequence():
            return refuse(self.last_sequence())
        if self._term_at(request.previous_sequence) != request.previous_term:
            return refuse(request.previous_sequence - 1)
        matched = request.previous_sequence + len(request.records)
        self._store(request.previous_sequence, request.previous_term,
                    request.records)
        self._commit(min(request.committed_sequence, matched))
        return AppendAnswer(self.term, self.id, True, matched)

    def _on_appended(self, answer: AppendAnswer) -> list[Outgoing]:
        """Update follower progress from a reply and advance the commit index."""
        if answer.term > self.term:
            self._step_down(answer.term)
            return []
        if self.role != "leader" or answer.term != self.term:
            return []
        progress = self.progress.get(answer.sender)
        if progress is None:
            return []
        progress["heard"] = self.now
        progress["next"] = answer.last_sequence
        if answer.appended:
            progress["matched"] = max(progress["matched"], answer.last_sequence)
        self._advance()
        if not answer.appended or answer.last_sequence < self.last_sequence():
            outgoing = self._append_for(answer.sender)
            return [outgoing] if outgoing else []
        return []

    def _advance(self) -> None:
        """Commit by replica counting only for entries of the current term."""
        stored = sorted([p["matched"] for p in self.progress.values()]
                        + [self.last_sequence()], reverse=True)
        on_majority = stored[self._majority() - 1]
        if on_majority > self.committed \
                and self._term_at(on_majority) == self.term:
            self._commit(on_majority)

    # -- driver entry points --------------------------------------------------
    def tick(self) -> list[Outgoing]:
        """Advance the logical clock one tick: heartbeat, or stand for election."""
        self.now += 1
        if self.role == "leader":
            return self.replicate()
        if self.now - self.quiet_since >= election_timeout(self.id, self.term):
            return self._stand()
        return []

    def replicate(self) -> list[Outgoing]:
        """Build one Append message per follower (heartbeat when caught up)."""
        return [o for peer in self.peers
                for o in [self._append_for(peer)] if o is not None]

    def _append_for(self, peer: int) -> Outgoing | None:
        """Build the Append for one peer from its tracked next index."""
        progress = self.progress.get(peer)
        if progress is None:
            return None
        start = min(progress["next"], self.last_sequence())
        request = AppendRequest(term=self.term, leader=self.id,
                                previous_sequence=start,
                                previous_term=self._term_at(start),
                                records=list(self.records[start:]),
                                committed_sequence=self.committed)
        return Outgoing(to=peer, message=("append", request))

    def handle(self, message: tuple) -> list[Outgoing]:
        """Dispatch one incoming message and return the messages to send back."""
        kind, payload = message
        if kind == "append":
            answer = self._on_append(payload)
            return [Outgoing(to=payload.leader, message=("appended", answer))]
        if kind == "vote":
            answer = self._on_vote(payload)
            return [Outgoing(to=payload.candidate, message=("voted", answer))]
        if kind == "appended":
            return self._on_appended(payload)
        if kind == "voted":
            return self._on_voted(payload)
        raise ValueError(f"unknown message kind {kind}")

    # -- client API -----------------------------------------------------------
    def is_settled(self) -> bool:
        """Return True when this member leads and every log record is committed."""
        return self.role == "leader" and self.committed == self.last_sequence()

    def can_read(self) -> bool:
        """Return True when this leader may serve a linearizable read."""
        recent = sum(1 for p in self.progress.values()
                     if self.now - p["heard"] < 10)
        return (self.role == "leader"
                and self._term_at(self.committed) == self.term
                and recent + 1 >= self._majority())

    def propose(self, change: Change,
                condition: Condition = Condition.always()) -> int:
        """Check the precondition and append a client write to the leader's log."""
        key = change.key
        current = self.entries.version(key)
        if change.kind == "delete" and current is None:
            raise NotFoundError(key)
        check_condition(condition, current)
        record = self._log.append(change)
        self.records.append(record)
        self.terms.append(self.term)
        return record.sequence

    def get(self, key: str):
        """Return the committed entry for key, or None."""
        return self.entries.get(key)

    def close(self) -> None:
        """Close the underlying WAL."""
        self._log.close()
