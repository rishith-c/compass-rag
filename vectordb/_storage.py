"""Backing vector storage for HNSW.

Split out from :mod:`vectordb.hnsw` to keep that module focused on graph
logic. This class owns the numpy array, the grow-by-doubling policy, and
the fast-path distance kernels that the graph traversal uses.

For ``metric="cosine"`` we store L2-normalized copies of input vectors so
pairwise cosine distance collapses to ``1 - a @ b`` — one BLAS call per
batch. For ``metric="l2"`` we compute ``||a - b||`` via broadcasting.

This module is an internal detail; callers should use :class:`HNSWIndex`.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

_GROW_CHUNK = 4096
_EPS = 1e-12


class VectorStorage:
    """Append-only vector store with fast batch/scalar distance kernels."""

    def __init__(self, dim: int, metric: str) -> None:
        if metric not in ("cosine", "l2"):
            raise ValueError(f"unknown metric: {metric!r}")
        self.dim = int(dim)
        self.metric = metric
        self._vectors: np.ndarray = np.empty((0, self.dim), dtype=np.float32)
        self._count: int = 0

    # ---------------------------------------------------------------- layout
    def __len__(self) -> int:
        return self._count

    @property
    def data(self) -> np.ndarray:
        """View of the populated rows (not a copy)."""
        return self._vectors[: self._count]

    def row(self, idx: int) -> np.ndarray:
        return self._vectors[idx]

    def replace_backing(self, arr: np.ndarray) -> None:
        """Replace the backing store, e.g. after loading from disk."""
        if arr.ndim != 2 or arr.shape[1] != self.dim:
            raise ValueError(
                f"expected shape (N, {self.dim}); got {arr.shape}"
            )
        self._vectors = arr.astype(np.float32, copy=False)
        self._count = arr.shape[0]

    def _ensure_capacity(self, extra: int) -> None:
        needed = self._count + extra
        capacity = self._vectors.shape[0]
        if needed <= capacity:
            return
        new_cap = max(capacity * 2, needed, _GROW_CHUNK)
        new_store = np.empty((new_cap, self.dim), dtype=np.float32)
        if self._count:
            new_store[: self._count] = self._vectors[: self._count]
        self._vectors = new_store

    def append(self, vec: np.ndarray) -> int:
        """Append one vector (normalized for cosine). Returns its row index."""
        self._ensure_capacity(1)
        row = self._count
        if self.metric == "cosine":
            n = float(np.linalg.norm(vec))
            self._vectors[row] = vec / n if n > _EPS else vec
        else:
            self._vectors[row] = vec
        self._count += 1
        return row

    def reserve(self, extra: int) -> None:
        """Hint the store to pre-grow for ``extra`` more insertions."""
        self._ensure_capacity(extra)

    def prepare_query(self, q: np.ndarray) -> np.ndarray:
        """Match the stored representation so dot == cosine similarity."""
        if self.metric != "cosine":
            return q
        n = float(np.linalg.norm(q))
        if n < _EPS:
            return q
        return q / n

    # --------------------------------------------------------------- kernels
    def dist_scalar(self, q: np.ndarray, row: int) -> float:
        """Distance from ``q`` to the vector at ``row``."""
        v = self._vectors[row]
        if self.metric == "cosine":
            return 1.0 - float(np.dot(q, v))
        diff = q - v
        return float(math.sqrt(float(np.dot(diff, diff))))

    def dist_batch(self, q: np.ndarray, rows: np.ndarray) -> np.ndarray:
        """Distances from ``q`` to a batch of rows given by integer indices."""
        batch = self._vectors[rows]
        if self.metric == "cosine":
            return 1.0 - (batch @ q)
        diff = batch - q
        sq = np.einsum("ij,ij->i", diff, diff)
        return np.sqrt(np.maximum(sq, 0.0))

    def pairwise_to(self, pivot_row: int, rows: Sequence[int]) -> np.ndarray:
        """Distance from a stored pivot to each row in ``rows``."""
        pivot = self._vectors[pivot_row]
        return self.dist_batch(pivot, np.asarray(rows, dtype=np.int64))
