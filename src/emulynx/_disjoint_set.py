"""Shared path-compressed disjoint-set (union-find) helper (pure leaf module)."""

from __future__ import annotations


class _DisjointSet:
    """Path-compressed disjoint-set (union-find) structure with deterministic minimum-index roots."""

    def __init__(self, size: int) -> None:
        """Initialize ``size`` singleton sets ``0..size-1``."""
        self.parent: list[int] = list(range(size))

    def add_labels(self, count: int) -> int:
        """Append ``count`` new singleton sets and return the first new label index."""
        start = len(self.parent)
        self.parent.extend(range(start, start + count))
        return start

    def find(self, a: int) -> int:
        """Return the canonical representative root of element ``a``."""
        parent = self.parent
        root = a
        while parent[root] != root:
            root = parent[root]
        while parent[a] != root:
            nxt = parent[a]
            parent[a] = root
            a = nxt
        return root

    def union(self, a: int, b: int) -> int:
        """Merge sets containing ``a`` and ``b``, returning the smaller canonical root."""
        ra = self.find(a)
        rb = self.find(b)
        if ra == rb:
            return ra
        if ra < rb:
            self.parent[rb] = ra
            return ra
        self.parent[ra] = rb
        return rb

    def groups(self) -> dict[int, list[int]]:
        """Return a mapping from each canonical root to its sorted member indices."""
        out: dict[int, list[int]] = {}
        for idx in range(len(self.parent)):
            out.setdefault(self.find(idx), []).append(idx)
        return out
