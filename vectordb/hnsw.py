"""Hand-rolled HNSW index (Malkov & Yashunin 2016).

No FAISS, no hnswlib, no annoy — just numpy + heapq. The implementation
follows the paper's algorithms:

* Algorithm 1: INSERT
* Algorithm 2: SEARCH-LAYER (beam search with candidate + result heaps)
* Algorithm 4: SELECT-NEIGHBORS-HEURISTIC
* Algorithm 5: K-NN-SEARCH

Level generation uses ``floor(-ln(U(0,1)) * m_L)`` with ``m_L = 1/ln(M)``,
so the number of nodes at level L is ~ N * exp(-L/m_L): higher levels
are exponentially rarer, matching the paper.

Vector storage and distance kernels live in :mod:`vectordb._storage`; this
module owns the graph (levels, adjacency, insert/search algorithms).

Immutability: mutating a Node always produces a new Node via
``Node.with_neighbors``. The ``_nodes`` dict holds the current snapshot.
"""

from __future__ import annotations

import heapq
import math
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

from . import _serialize
from ._storage import VectorStorage
from .distance import get_distance_fn
from .node import Node


class HNSWIndex:
    """In-memory HNSW approximate nearest-neighbor index."""

    def __init__(
        self,
        dim: int,
        metric: str = "cosine",
        M: int = 16,
        M_max0: int = 32,
        ef_construction: int = 200,
        seed: Optional[int] = None,
    ) -> None:
        if dim <= 0:
            raise ValueError(f"dim must be positive, got {dim}")
        if M < 2:
            raise ValueError(f"M must be >= 2, got {M}")
        if M_max0 < M:
            raise ValueError(f"M_max0 ({M_max0}) must be >= M ({M})")
        if ef_construction < 1:
            raise ValueError(f"ef_construction must be >= 1, got {ef_construction}")

        self.dim = int(dim)
        self.metric = metric
        self.M = int(M)
        self.M_max0 = int(M_max0)
        self.ef_construction = int(ef_construction)
        self.m_L = 1.0 / math.log(self.M)

        # Public distance helper; the hot path uses VectorStorage's kernels.
        self._distance = get_distance_fn(metric)
        self._storage = VectorStorage(dim=self.dim, metric=self.metric)

        self._nodes: Dict[int, Node] = {}
        self._ids: List[int] = []
        self._id_to_row: Dict[int, int] = {}
        self._identity_ids: bool = True  # fast path when id == row index
        self._entry_point: Optional[int] = None
        self._top_level: int = -1
        self._rng = np.random.default_rng(seed)

    # ---------------------------------------------------------------- helpers
    def __len__(self) -> int:
        return len(self._storage)

    @property
    def entry_point(self) -> Optional[int]:
        return self._entry_point

    @property
    def top_level(self) -> int:
        return self._top_level

    def _rows_for(self, ids: Sequence[int]) -> np.ndarray:
        """Vectorized id -> row conversion with identity fast path."""
        if self._identity_ids:
            return np.asarray(ids, dtype=np.int64)
        return np.fromiter(
            (self._id_to_row[i] for i in ids), dtype=np.int64, count=len(ids)
        )

    def _max_conn(self, level: int) -> int:
        return self.M_max0 if level == 0 else self.M

    def _replace_node(self, node: Node) -> None:
        self._nodes[node.id] = node

    def _sample_level(self) -> int:
        u = max(self._rng.random(), 1e-12)
        return int(math.floor(-math.log(u) * self.m_L))

    # ------------------------------------------------------------ search core
    def _search_layer(
        self,
        q: np.ndarray,
        entry_points: Iterable[int],
        ef: int,
        level: int,
    ) -> List[Tuple[float, int]]:
        """Beam search one layer (Algorithm 2).

        ``q`` is assumed to already be passed through
        :meth:`VectorStorage.prepare_query`. Returns ``(distance, id)``
        pairs for the ``ef`` closest vectors found.
        """
        nodes = self._nodes
        heappush = heapq.heappush
        heappop = heapq.heappop
        rows_for = self._rows_for
        dist_scalar = self._storage.dist_scalar
        dist_batch = self._storage.dist_batch
        id_to_row = self._id_to_row

        visited: Set[int] = set()
        candidates: List[Tuple[float, int]] = []  # min-heap on distance
        results: List[Tuple[float, int]] = []     # max-heap on -distance

        for ep in entry_points:
            if ep in visited:
                continue
            visited.add(ep)
            d = dist_scalar(q, id_to_row[ep])
            heappush(candidates, (d, ep))
            heappush(results, (-d, ep))

        result_size = len(results)
        while candidates:
            c_dist, c_id = heappop(candidates)
            worst_dist = -results[0][0]
            if c_dist > worst_dist and result_size >= ef:
                break

            neighbors = nodes[c_id].get_neighbors(level)
            fresh = [n for n in neighbors if n not in visited]
            if not fresh:
                continue
            visited.update(fresh)
            rows = rows_for(fresh)
            dists = dist_batch(q, rows).tolist()
            for n, n_dist_f in zip(fresh, dists):
                if result_size < ef:
                    heappush(candidates, (n_dist_f, n))
                    heappush(results, (-n_dist_f, n))
                    result_size += 1
                    worst_dist = -results[0][0]
                elif n_dist_f < worst_dist:
                    heappush(candidates, (n_dist_f, n))
                    heappush(results, (-n_dist_f, n))
                    heappop(results)
                    worst_dist = -results[0][0]

        return [(-nd, nid) for nd, nid in results]

    def _greedy_step_down(self, q: np.ndarray, ep: int, level: int) -> int:
        """Walk one layer greedily toward ``q``; returns local minimum."""
        current = ep
        current_dist = self._storage.dist_scalar(q, self._id_to_row[current])
        changed = True
        while changed:
            changed = False
            neighbors = self._nodes[current].get_neighbors(level)
            if not neighbors:
                break
            rows = self._rows_for(neighbors)
            dists = self._storage.dist_batch(q, rows)
            best_idx = int(np.argmin(dists))
            best_d = float(dists[best_idx])
            if best_d < current_dist:
                current_dist = best_d
                current = neighbors[best_idx]
                changed = True
        return current

    # ---------------------------------------------------------- neighbor pick
    def _select_neighbors_heuristic(
        self,
        candidates: List[Tuple[float, int]],
        m: int,
    ) -> List[int]:
        """SELECT-NEIGHBORS-HEURISTIC (Algorithm 4, simplified).

        Keep a candidate only if it's closer to the pivot than to every
        already-selected neighbor. Produces a geometrically diverse set of
        connections — the key to navigability on long-range edges.
        """
        if m <= 0 or not candidates:
            return []
        ordered = sorted(candidates, key=lambda x: x[0])
        chosen_ids: List[int] = []
        chosen_rows: List[int] = []
        dist_batch = self._storage.dist_batch
        id_to_row = self._id_to_row
        for dist_to_q, cid in ordered:
            if len(chosen_ids) >= m:
                break
            c_row = id_to_row[cid]
            if not chosen_ids:
                chosen_ids.append(cid)
                chosen_rows.append(c_row)
                continue
            c_vec = self._storage.row(c_row)
            d_to_chosen = dist_batch(
                c_vec, np.asarray(chosen_rows, dtype=np.int64)
            )
            if bool(np.all(d_to_chosen > dist_to_q)):
                chosen_ids.append(cid)
                chosen_rows.append(c_row)
        return chosen_ids

    def _sort_by_distance(
        self, pivot_id: int, ids: Sequence[int]
    ) -> List[int]:
        """Sort ``ids`` by distance to ``pivot_id``."""
        if not ids:
            return []
        pivot_row = self._id_to_row[pivot_id]
        rows = self._rows_for(ids)
        dists = self._storage.dist_batch(self._storage.row(pivot_row), rows)
        order = np.argsort(dists)
        return [ids[i] for i in order]

    # ----------------------------------------------------------------- insert
    def add(
        self,
        vectors: np.ndarray,
        ids: Optional[Iterable[int]] = None,
    ) -> List[int]:
        """Insert ``vectors`` into the index. Returns assigned ids."""
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim == 1:
            vectors = vectors[np.newaxis, :]
        if vectors.ndim != 2 or vectors.shape[1] != self.dim:
            raise ValueError(
                f"vectors must have shape (N, {self.dim}); got {vectors.shape}"
            )

        n = vectors.shape[0]
        start = len(self._ids)
        assigned = (
            list(range(start, start + n)) if ids is None else [int(i) for i in ids]
        )
        if len(assigned) != n:
            raise ValueError(f"len(ids)={len(assigned)} != len(vectors)={n}")

        self._storage.reserve(n)
        for vec, aid in zip(vectors, assigned):
            self._insert_one(vec, aid)
        return assigned

    def _insert_one(self, vec: np.ndarray, aid: int) -> None:
        if aid in self._id_to_row:
            raise ValueError(f"duplicate id: {aid}")

        row = self._storage.append(vec)
        self._id_to_row[aid] = row
        self._ids.append(aid)
        if aid != row:
            self._identity_ids = False

        level = self._sample_level()
        new_node = Node(
            id=aid, level=level, neighbors={lvl: () for lvl in range(level + 1)}
        )
        self._replace_node(new_node)

        if self._entry_point is None:
            self._entry_point = aid
            self._top_level = level
            return

        # Stored (possibly normalized) vector is the query in the graph.
        q = self._storage.row(row)

        ep = self._entry_point
        top = self._top_level

        # Phase 1: greedy descent above the new node's level.
        for lvl in range(top, level, -1):
            ep = self._greedy_step_down(q, ep, lvl)

        # Phase 2: beam search + heuristic connect on levels [min(top,level)..0].
        entry_points: Sequence[int] = [ep]
        for lvl in range(min(top, level), -1, -1):
            candidates = self._search_layer(q, entry_points, self.ef_construction, lvl)
            max_conn = self._max_conn(lvl)
            selected = self._select_neighbors_heuristic(candidates, self.M)

            # Outgoing edges, sorted by distance to self.
            sorted_sel = self._sort_by_distance(aid, selected)
            self._replace_node(self._nodes[aid].with_neighbors(lvl, sorted_sel))

            # Reverse edges; heuristic-prune if any neighbor overflows budget.
            for nid in selected:
                self._add_reverse_edge(nid, aid, lvl, max_conn)

            entry_points = [cid for _, cid in candidates]

        if level > top:
            self._entry_point = aid
            self._top_level = level

    def _add_reverse_edge(
        self, node_id: int, new_id: int, level: int, max_conn: int
    ) -> None:
        node = self._nodes[node_id]
        existing = list(node.get_neighbors(level))
        if new_id in existing:
            return
        existing.append(new_id)

        if len(existing) <= max_conn:
            sorted_ids = self._sort_by_distance(node_id, existing)
            self._replace_node(node.with_neighbors(level, sorted_ids))
            return

        # Over budget: reselect via heuristic from the full set.
        node_row = self._id_to_row[node_id]
        rows = self._rows_for(existing)
        dists = self._storage.dist_batch(self._storage.row(node_row), rows)
        candidates = [(float(dists[i]), existing[i]) for i in range(len(existing))]
        pruned = self._select_neighbors_heuristic(candidates, max_conn)
        sorted_pruned = self._sort_by_distance(node_id, pruned)
        self._replace_node(node.with_neighbors(level, sorted_pruned))

    # ----------------------------------------------------------------- query
    def search(
        self,
        query: np.ndarray,
        k: int,
        ef: int = 50,
    ) -> Tuple[List[int], List[float]]:
        """Return ``(ids, distances)`` for the ``k`` approximate nearest vectors."""
        if k <= 0 or self._entry_point is None:
            return [], []
        query = np.asarray(query, dtype=np.float32)
        if query.ndim != 1 or query.shape[0] != self.dim:
            raise ValueError(f"query must have shape ({self.dim},); got {query.shape}")

        q = self._storage.prepare_query(query)
        ef_eff = max(ef, k)
        ep = self._entry_point
        for lvl in range(self._top_level, 0, -1):
            ep = self._greedy_step_down(q, ep, lvl)

        results = self._search_layer(q, [ep], ef_eff, 0)
        results.sort(key=lambda x: x[0])
        top = results[:k]
        return [nid for _, nid in top], [float(d) for d, _ in top]

    # ------------------------------------------------------------ persistence
    def save(self, path: str | Path) -> None:
        _serialize.save_index(self, path)

    @classmethod
    def load(cls, path: str | Path) -> "HNSWIndex":
        return _serialize.load_index(cls, path)
