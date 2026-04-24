"""Distance functions for vector similarity.

All functions accept either:
- (a: 1D, b: 1D)  -> scalar float
- (a: 1D, b: 2D)  -> 1D ndarray (broadcast a against each row of b)

Vectors are assumed to be finite float32/float64 ndarrays. Input validation
happens at the public boundary of the index, not here, so these stay tight.
"""

from __future__ import annotations

from typing import Union

import numpy as np

ArrayLike = np.ndarray
DistanceResult = Union[float, np.ndarray]

_EPS = 1e-12


def _as_2d(x: np.ndarray) -> np.ndarray:
    """View a 1D vector as a 1xD matrix; leave 2D arrays alone."""
    if x.ndim == 1:
        return x[np.newaxis, :]
    if x.ndim == 2:
        return x
    raise ValueError(f"expected 1D or 2D array, got ndim={x.ndim}")


def _squeeze_if_single(out: np.ndarray, b_was_1d: bool) -> DistanceResult:
    if b_was_1d:
        return float(out[0])
    return out


def l2_distance(a: ArrayLike, b: ArrayLike) -> DistanceResult:
    """Euclidean distance between ``a`` and each row of ``b``.

    Uses ``(a-b)^2`` sum with an ``np.maximum(..., 0)`` clamp to guard against
    negative values from floating-point rounding before the square root.
    """
    a = np.asarray(a)
    b_was_1d = b.ndim == 1 if isinstance(b, np.ndarray) else True
    b = np.asarray(b)
    b2 = _as_2d(b)
    diff = b2 - a
    sq = np.einsum("ij,ij->i", diff, diff)
    sq = np.maximum(sq, 0.0)
    out = np.sqrt(sq)
    return _squeeze_if_single(out, b_was_1d)


def cosine_distance(a: ArrayLike, b: ArrayLike) -> DistanceResult:
    """Cosine distance = 1 - cos(a, b) in ``[0, 2]``.

    A zero vector produces a distance of 1.0 (the neutral / undefined value)
    to avoid propagating NaN through the graph.
    """
    a = np.asarray(a)
    b_was_1d = b.ndim == 1 if isinstance(b, np.ndarray) else True
    b = np.asarray(b)
    b2 = _as_2d(b)

    a_norm = float(np.linalg.norm(a))
    if a_norm < _EPS:
        out = np.ones(b2.shape[0], dtype=np.float64)
        return _squeeze_if_single(out, b_was_1d)

    b_norms = np.linalg.norm(b2, axis=1)
    dots = b2 @ a
    denom = b_norms * a_norm
    # Safe divide: where denom is ~0, similarity is 0 -> distance is 1.
    sims = np.where(denom > _EPS, dots / np.where(denom > _EPS, denom, 1.0), 0.0)
    # Clamp to [-1, 1] to absorb floating-point drift.
    sims = np.clip(sims, -1.0, 1.0)
    out = 1.0 - sims
    return _squeeze_if_single(out, b_was_1d)


def get_distance_fn(metric: str):
    """Return the distance function for ``metric`` ('cosine' or 'l2')."""
    if metric == "cosine":
        return cosine_distance
    if metric == "l2":
        return l2_distance
    raise ValueError(f"unknown metric: {metric!r} (expected 'cosine' or 'l2')")
