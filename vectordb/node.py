"""Immutable HNSW graph node.

A ``Node`` describes a single point's place in the hierarchical graph: its
external id, the maximum level it appears at, and per-level adjacency lists.

Design notes:
- Frozen dataclass: mutation returns a new Node (``with_neighbors``).
- Adjacency lists are stored as sorted tuples of ints. Sorted by distance is
  enforced by the caller (the index) — the Node just holds immutable state.
- Tuples give us structural hashing, cheap slicing, and O(1) len().
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Dict, Iterable, Mapping, Tuple


NeighborMap = Mapping[int, Tuple[int, ...]]


@dataclass(frozen=True)
class Node:
    """Immutable record for a node in an HNSWIndex.

    Attributes:
        id: Integer id (usually the row index into the vector array).
        level: Highest HNSW level this node exists at (0-based).
        neighbors: Mapping from level -> tuple of neighbor ids. Expected to be
            sorted by distance to ``self`` ascending, but this Node does not
            enforce that invariant — callers do.
    """

    id: int
    level: int
    neighbors: Dict[int, Tuple[int, ...]] = field(default_factory=dict)

    def with_neighbors(self, level: int, neighbors: Iterable[int]) -> "Node":
        """Return a new Node whose adjacency at ``level`` is ``neighbors``."""
        new_neighbors = dict(self.neighbors)
        new_neighbors[level] = tuple(int(n) for n in neighbors)
        return replace(self, neighbors=new_neighbors)

    def get_neighbors(self, level: int) -> Tuple[int, ...]:
        """Return the adjacency tuple at ``level``, or ``()`` if absent."""
        return self.neighbors.get(level, ())

    def to_dict(self) -> dict:
        """Serialize to a JSON-friendly dict."""
        return {
            "id": int(self.id),
            "level": int(self.level),
            "neighbors": {str(lvl): list(ns) for lvl, ns in self.neighbors.items()},
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Node":
        """Inverse of :meth:`to_dict`."""
        neighbors = {
            int(lvl): tuple(int(n) for n in ns)
            for lvl, ns in data.get("neighbors", {}).items()
        }
        return cls(
            id=int(data["id"]),
            level=int(data["level"]),
            neighbors=neighbors,
        )
