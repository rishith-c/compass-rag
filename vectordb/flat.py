"""Brute-force flat index: ground-truth reference for HNSW.

For ``metric="cosine"`` we pre-normalize stored vectors so distance is
``1 - V @ q_norm`` (a single BLAS call). For ``metric="l2"`` we compute
``||V - q||`` via broadcasting. Both paths are sub-millisecond at 10K scale
because they collapse to a single vectorized numpy expression.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import numpy as np

_EPS = 1e-12


class FlatIndex:
    """Exact kNN by scanning all stored vectors.

    Exposes the same ``add`` / ``search`` / ``save`` / ``load`` surface as
    :class:`HNSWIndex` so benchmarks and tests can swap them 1:1.
    """

    def __init__(self, dim: int, metric: str = "cosine") -> None:
        if dim <= 0:
            raise ValueError(f"dim must be positive, got {dim}")
        if metric not in ("cosine", "l2"):
            raise ValueError(f"unknown metric: {metric!r}")
        self.dim = int(dim)
        self.metric = metric
        # For cosine we store the L2-normalized copy so search is one matmul.
        self._vectors: np.ndarray = np.empty((0, self.dim), dtype=np.float32)
        self._ids: List[int] = []
        self._id_to_row: dict[int, int] = {}

    # ------------------------------------------------------------------ core
    def __len__(self) -> int:
        return len(self._ids)

    def add(
        self,
        vectors: np.ndarray,
        ids: Optional[Iterable[int]] = None,
    ) -> List[int]:
        """Append ``vectors`` to the index.

        Returns the list of assigned ids (auto-generated if ``ids`` is None).
        """
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[1] != self.dim:
            raise ValueError(
                f"vectors must have shape (N, {self.dim}); got {vectors.shape}"
            )

        n = vectors.shape[0]
        start = len(self._ids)
        assigned: List[int] = (
            list(range(start, start + n)) if ids is None else [int(i) for i in ids]
        )
        if len(assigned) != n:
            raise ValueError(
                f"len(ids)={len(assigned)} does not match len(vectors)={n}"
            )
        for aid in assigned:
            if aid in self._id_to_row:
                raise ValueError(f"duplicate id: {aid}")

        if self.metric == "cosine":
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            norms = np.where(norms < _EPS, 1.0, norms)
            vectors = vectors / norms

        self._vectors = np.vstack([self._vectors, vectors])
        for aid in assigned:
            self._id_to_row[aid] = len(self._ids)
            self._ids.append(aid)
        return assigned

    def search(
        self, query: np.ndarray, k: int, ef: Optional[int] = None
    ) -> Tuple[List[int], List[float]]:
        """Return ``(ids, distances)`` for the ``k`` closest vectors.

        ``ef`` is accepted for interface parity with HNSW and ignored.
        """
        del ef  # parity arg
        if k <= 0:
            return [], []
        n = len(self._ids)
        if n == 0:
            return [], []
        query = np.asarray(query, dtype=np.float32)
        if query.ndim != 1 or query.shape[0] != self.dim:
            raise ValueError(
                f"query must have shape ({self.dim},); got {query.shape}"
            )

        if self.metric == "cosine":
            q_norm = float(np.linalg.norm(query))
            if q_norm < _EPS:
                dists = np.ones(n, dtype=np.float32)
            else:
                dists = 1.0 - (self._vectors @ (query / q_norm))
        else:
            diff = self._vectors - query
            dists = np.sqrt(
                np.maximum(np.einsum("ij,ij->i", diff, diff), 0.0)
            )
        k_eff = min(k, n)
        # argpartition for speed, then sort only the k slice.
        part_idx = np.argpartition(dists, k_eff - 1)[:k_eff]
        sorted_idx = part_idx[np.argsort(dists[part_idx])]
        ids = [self._ids[i] for i in sorted_idx]
        ds = [float(dists[i]) for i in sorted_idx]
        return ids, ds

    # ------------------------------------------------------------ persistence
    def save(self, path: str | Path) -> None:
        """Persist to ``{path}.npz`` (vectors) + ``{path}.json`` (metadata)."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez(p.with_suffix(".npz"), vectors=self._vectors)
        meta = {"dim": self.dim, "metric": self.metric, "ids": self._ids}
        p.with_suffix(".json").write_text(json.dumps(meta))

    @classmethod
    def load(cls, path: str | Path) -> "FlatIndex":
        p = Path(path)
        meta = json.loads(p.with_suffix(".json").read_text())
        idx = cls(dim=int(meta["dim"]), metric=str(meta["metric"]))
        idx._vectors = np.load(p.with_suffix(".npz"))["vectors"].astype(np.float32)
        idx._ids = [int(x) for x in meta["ids"]]
        idx._id_to_row = {aid: row for row, aid in enumerate(idx._ids)}
        return idx
