"""Search autocomplete: precomputed top-K prefix trie (book Chapter 22).

Translates the book's design: every trie node stores its sorted top-K
completions, precomputed offline, so a keystroke lookup is a fixed-depth
walk of at most L hops with no subtree scan and no online sorting.
Scores use exponential frequency decay (S(t) = a*C(t) + (1-a)*S(t-1))
so recent sustained interest outranks stale totals. Standard library only.
"""

from __future__ import annotations


class _Node:
    """One trie node: child edges plus its precomputed top-K list."""

    __slots__ = ("children", "top", "own")

    def __init__(self) -> None:
        self.children: dict[str, _Node] = {}
        # Precomputed top-K completions of this node's whole subtree,
        # as (score, term) pairs sorted by descending score.
        self.top: list[tuple[float, str]] = []
        # Score of a query terminating exactly at this node, else None.
        self.own: tuple[float, str] | None = None


class AutocompleteTrie:
    """Prefix trie with a precomputed top-K list stored at every node."""

    def __init__(self, k: int = 5) -> None:
        self.k = k
        self.root = _Node()
        self._scores: dict[str, float] = {}
        self._blocked: set[str] = set()

    def insert(self, term: str, score: float) -> None:
        """Insert or re-score one query term, refreshing top-K on its path."""
        term = term.strip().lower()
        if not term:
            return
        self._scores[term] = score
        node = self.root
        path = [node]
        for ch in term:
            node = node.children.setdefault(ch, _Node())
            path.append(node)
        node.own = (score, term)
        for n in reversed(path):
            self._refresh(n)

    def record(self, term: str, count: float = 1.0) -> None:
        """Add observed search volume to a term's score."""
        term = term.strip().lower()
        self.insert(term, self._scores.get(term, 0.0) + count)

    def decay(self, alpha: float = 0.35) -> None:
        """Apply one exponential-decay step: S = a*C + (1-a)*S is approximated here as S *= (1 - alpha)."""
        for term in list(self._scores):
            self.insert(term, self._scores[term] * (1.0 - alpha))

    def block(self, term: str) -> None:
        """Suppress a term from all suggestions (emergency blocklist)."""
        self._blocked.add(term.strip().lower())

    def unblock(self, term: str) -> None:
        """Remove a term from the blocklist."""
        self._blocked.discard(term.strip().lower())

    def suggest(self, prefix: str, limit: int | None = None) -> list[tuple[str, float]]:
        """Return up to K (term, score) completions for prefix, best first."""
        node = self.root
        for ch in prefix.strip().lower():
            node = node.children.get(ch)
            if node is None:
                return []
        limit = self.k if limit is None else limit
        out = [(t, s) for s, t in node.top if t not in self._blocked]
        return out[:limit]

    def _refresh(self, node: _Node) -> None:
        """Recompute one node's top-K from its children plus its own term."""
        merged: dict[str, float] = {}
        if node.own is not None:
            merged[node.own[1]] = node.own[0]
        for child in node.children.values():
            for score, term in child.top:
                if term not in merged or score > merged[term]:
                    merged[term] = score
        node.top = sorted(
            ((s, t) for t, s in merged.items()), reverse=True
        )[: self.k]


def decayed_score(previous: float, current_count: float, alpha: float = 0.35) -> float:
    """One exponential-decay step: S(t) = a*C(t) + (1-a)*S(t-1)."""
    return alpha * current_count + (1.0 - alpha) * previous
