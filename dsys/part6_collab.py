"""Part VI, Chapter 26 — Collaborative Editing.

Translates Chapter 26 of "Distributed Systems from the Ground Up"
(Arpan Pathak, CC BY 4.0, 2026) into Python, standard library only.

Two mechanisms from the book are implemented:

* Operational Transformation (Jupiter style): a central server fixes
  one total order; a client op is transformed against every server op
  it has not seen yet, so all replicas converge (TP1).
* Sequence CRDT (RGA style): every character carries an immutable
  (lamport_clock, site_id) identifier and a left anchor; concurrent
  inserts commute, and siblings under one anchor are ordered by
  descending (clock, site_id), so any delivery order converges.
"""

from dataclasses import dataclass
from itertools import permutations

# ---------------------------------------------------------------------------
# Operational Transformation over insert/delete operations
# ---------------------------------------------------------------------------

@dataclass
class Op:
    """One positional edit: insert text or delete a range."""
    kind: str            # "ins" or "del"
    pos: int
    text: str = ""       # for "ins"
    length: int = 0      # for "del"
    site_id: int = 0
    clock: int = 0

    def __post_init__(self):
        if self.kind == "ins":
            self.length = len(self.text)

    def copy(self):
        """Return an independent copy of this op."""
        return Op(self.kind, self.pos, self.text, self.length,
                  self.site_id, self.clock)


def transform(op, other):
    """Rewrite ``op`` so it applies correctly after ``other`` ran.

    ``other`` is a concurrent op that already applied. The result is
    the op that has the same intent against the new document state.
    """
    out = op.copy()
    if op.kind == "ins" and other.kind == "ins":
        if other.pos < out.pos or (other.pos == out.pos
                                  and other.site_id < out.site_id):
            out.pos += len(other.text)
    elif op.kind == "ins" and other.kind == "del":
        if other.pos + other.length <= out.pos:
            out.pos -= other.length
        elif other.pos < out.pos:
            out.pos = other.pos
    elif op.kind == "del" and other.kind == "ins":
        if other.pos <= out.pos:
            out.pos += len(other.text)
    elif op.kind == "del" and other.kind == "del":
        if other.pos + other.length <= out.pos:
            out.pos -= other.length
        elif other.pos < out.pos:
            overlap = other.pos + other.length - out.pos
            out.pos = other.pos
            out.length = max(0, out.length - overlap)
        elif other.pos < out.pos + out.length:
            overlap = min(other.length, out.pos + out.length - other.pos)
            out.length = max(0, out.length - overlap)
    return out


def apply_op(text, op):
    """Apply one op to a plain string and return the new string."""
    if op.kind == "ins":
        pos = max(0, min(op.pos, len(text)))
        return text[:pos] + op.text + text[pos:]
    start = max(0, min(op.pos, len(text)))
    end = max(start, min(op.pos + op.length, len(text)))
    return text[:start] + text[end:]


class OTServer:
    """Jupiter-style central server: one total order, TP1 transforms."""

    def __init__(self, initial=""):
        self.text = initial
        self.log = []  # transformed ops in canonical server order

    def receive(self, op, base_rev):
        """Transform ``op`` against ops since ``base_rev``, apply it.

        Returns (transformed_op, new_rev).
        """
        transformed = op.copy()
        for prior in self.log[base_rev:]:
            transformed = transform(transformed, prior)
        self.text = apply_op(self.text, transformed)
        self.log.append(transformed)
        return transformed, len(self.log)


class OTReplica:
    """One author's local copy, synced through an OTServer."""

    def __init__(self, server, site_id, initial=""):
        self.server = server
        self.site_id = site_id
        self.text = initial
        self.rev = 0
        self.clock = 0

    def local_insert(self, pos, text):
        """Type ``text`` locally, then send it through the server."""
        self.clock += 1
        op = Op("ins", pos, text=text, site_id=self.site_id,
                clock=self.clock)
        self.text = apply_op(self.text, op)
        transformed, self.rev = self.server.receive(op, self.rev)
        return transformed

    def local_delete(self, pos, length):
        """Delete ``length`` chars locally, then send it through the server."""
        self.clock += 1
        op = Op("del", pos, length=length, site_id=self.site_id,
                clock=self.clock)
        self.text = apply_op(self.text, op)
        transformed, self.rev = self.server.receive(op, self.rev)
        return transformed

    def receive_remote(self, op):
        """Apply a server-transformed op from another author."""
        self.text = apply_op(self.text, op)
        self.rev += 1


def ot_converges(initial, op_a, op_b):
    """Check both orders of two concurrent ops converge (TP1).

    Returns (text_a_first, text_b_first).
    """
    a_first = apply_op(apply_op(initial, op_a), transform(op_b, op_a))
    b_first = apply_op(apply_op(initial, op_b), transform(op_a, op_b))
    return a_first, b_first


# ---------------------------------------------------------------------------
# Sequence CRDT (RGA): immutable ids, causal left anchors
# ---------------------------------------------------------------------------

@dataclass
class CharOp:
    """One CRDT edit: insert a char after ``left_id``, or delete ``target``."""
    kind: str                     # "ins" or "del"
    char_id: tuple | None = None  # (lamport_clock, site_id) for "ins"
    left_id: tuple | None = None  # anchor id, None = document start
    char: str = ""
    target: tuple | None = None   # char id to tombstone, for "del"


class CRDTDocument:
    """A text document whose inserts commute in any delivery order."""

    def __init__(self):
        self.nodes = {}   # char_id -> [char, left_id, deleted]
        self.seen = set()  # applied op keys, for idempotency

    def _key(self, op):
        """Return the idempotency key for one op."""
        return (op.kind, op.char_id, op.target)

    def apply(self, op):
        """Apply one char op; duplicates and unknown anchors are safe."""
        key = self._key(op)
        if key in self.seen:
            return False
        self.seen.add(key)
        if op.kind == "ins":
            self.nodes[op.char_id] = [op.char, op.left_id, False]
        elif op.kind == "del" and op.target in self.nodes:
            self.nodes[op.target][2] = True
        return True

    def text(self):
        """Return the visible text in deterministic total order."""
        children = {}
        for char_id, (_, left_id, _) in self.nodes.items():
            children.setdefault(left_id, []).append(char_id)
        out = []

        def walk(left_id):
            # RGA rule: siblings under one anchor, descending (clock, site).
            for char_id in sorted(children.get(left_id, []), reverse=True):
                char, _, deleted = self.nodes[char_id]
                if not deleted:
                    out.append(char)
                walk(char_id)

        walk(None)
        return "".join(out)


class CRDTReplica:
    """One author's CRDT copy with a Lamport clock."""

    def __init__(self, site_id):
        self.site_id = site_id
        self.clock = 0
        self.doc = CRDTDocument()

    def insert(self, left_id, char):
        """Insert ``char`` after ``left_id`` and return the op to broadcast."""
        self.clock += 1
        op = CharOp("ins", char_id=(self.clock, self.site_id),
                    left_id=left_id, char=char)
        self.doc.apply(op)
        return op

    def delete(self, char_id):
        """Tombstone ``char_id`` and return the op to broadcast."""
        self.clock += 1
        op = CharOp("del", target=char_id)
        self.doc.apply(op)
        return op

    def receive(self, op):
        """Apply a remote op (any order, duplicates ignored)."""
        self.clock = max(self.clock, (op.char_id or (0, 0))[0])
        self.doc.apply(op)

    def text(self):
        """Return this replica's current visible text."""
        return self.doc.text()


def crdt_converges(ops):
    """Apply ``ops`` in every order; return True if all texts agree."""
    texts = set()
    for order in permutations(ops):
        doc = CRDTDocument()
        for op in order:
            doc.apply(op)
        texts.add(doc.text())
    return len(texts) == 1
