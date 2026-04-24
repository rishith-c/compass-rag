"""Hybrid dense + sparse retrieval.

The retriever runs two independent searches — dense (vector-store ANN) and
sparse (BM25) — and fuses the ranked candidate lists. Two fusion strategies
are available:

- **Reciprocal Rank Fusion (RRF)**, Cormack et al. (SIGIR 2009). For each
  document appearing in retriever ``r`` at 1-indexed rank ``rank_r``::

      RRF_score(d) = Σ_r  1 / (K + rank_r)

  with ``K = 60`` by convention. Rank fusion is agnostic to the scale of the
  underlying scores, which makes it robust across heterogeneous retrievers —
  this is the default.

- **Score-based weighted fusion**: normalize each retriever's scores to
  ``[0, 1]`` and take ``alpha * dense + (1 - alpha) * sparse``. Use when the
  scores are calibrated and you want fine control (``alpha`` closer to 1 =
  trust dense more).

Both strategies produce :class:`RetrievalResult` objects populated with
whichever scores were available, so downstream code (e.g. a cross-encoder
reranker) can use either signal.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence, Tuple

import numpy as np

from .bm25 import BM25Index

__all__ = ["RetrievalResult", "HybridRetriever", "reciprocal_rank_fusion"]


# Cormack et al. (2009). The constant dampens the influence of the very top
# ranks so that a single retriever can't dominate the fused ordering.
RRF_K: int = 60


@dataclass(frozen=True)
class RetrievalResult:
    """A single retrieved chunk with its fused + per-retriever scores.

    ``cross_score`` is populated by the reranker (if used); kept here so
    results survive the full pipeline as a single immutable record.
    """

    doc_id: int
    text: str
    source: str = ""
    dense_score: Optional[float] = None
    sparse_score: Optional[float] = None
    rrf_score: float = 0.0
    cross_score: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def with_scores(
        self,
        *,
        dense_score: Optional[float] = None,
        sparse_score: Optional[float] = None,
        rrf_score: Optional[float] = None,
        cross_score: Optional[float] = None,
    ) -> "RetrievalResult":
        """Return a copy with any subset of score fields updated."""
        return replace(
            self,
            dense_score=self.dense_score if dense_score is None else dense_score,
            sparse_score=self.sparse_score if sparse_score is None else sparse_score,
            rrf_score=self.rrf_score if rrf_score is None else rrf_score,
            cross_score=self.cross_score if cross_score is None else cross_score,
        )


class _DenseRetriever(Protocol):
    """Minimal interface for the dense side.

    Implementations return ``(doc_id, score)`` pairs where ``score`` is a
    *similarity* (higher is better) — e.g. ``1 - cosine_distance`` or dot
    product. The hybrid layer converts to rank order, so the absolute scale
    doesn't matter for RRF.
    """

    def search(self, query_vec: np.ndarray, k: int) -> List[Tuple[int, float]]:  # pragma: no cover
        ...


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[int]],
    k_constant: int = RRF_K,
) -> Dict[int, float]:
    """Compute RRF scores for a set of ranked lists.

    Args:
        ranked_lists: Each inner sequence is an ordered list of ``doc_id`` s,
            best-first. A ``doc_id`` may appear in some lists and not others.
        k_constant: The ``K`` in ``1 / (K + rank)``. Defaults to 60.

    Returns:
        Dict mapping ``doc_id -> RRF score`` (higher is better).
    """
    if k_constant < 0:
        raise ValueError(f"k_constant must be >= 0, got {k_constant}")

    scores: Dict[int, float] = {}
    for ranked in ranked_lists:
        for rank_0, doc_id in enumerate(ranked):
            rank_1 = rank_0 + 1  # Cormack et al. use 1-indexed ranks.
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k_constant + rank_1)
    return scores


def _min_max_normalize(scores: np.ndarray) -> np.ndarray:
    """Scale ``scores`` to [0, 1] with a safe divide for the degenerate case."""
    if scores.size == 0:
        return scores
    lo = float(scores.min())
    hi = float(scores.max())
    span = hi - lo
    if span < 1e-12:
        # All scores equal -> uniform 0.5 (avoid divide-by-zero and avoid
        # collapsing to 0 which would silently drop the retriever from fusion).
        return np.full_like(scores, 0.5, dtype=np.float64)
    return (scores - lo) / span


class HybridRetriever:
    """Fuses a dense retriever (ANN over embeddings) with a BM25 index.

    The retriever is stateless w.r.t. queries — the dense retriever and BM25
    index own their data. ``docs`` is a lookup from ``doc_id -> (text, source)``
    used to materialize :class:`RetrievalResult` objects; it is populated via
    :meth:`register_docs` so callers don't pay for a second copy of the corpus
    in the dense retriever.
    """

    def __init__(
        self,
        dense_retriever: _DenseRetriever,
        bm25_index: BM25Index,
        embed_query: Callable[[str], np.ndarray],
    ) -> None:
        self._dense = dense_retriever
        self._bm25 = bm25_index
        self._embed_query = embed_query
        self._docs: Dict[int, Tuple[str, str]] = {}

    def register_docs(self, doc_ids: Sequence[int], texts: Sequence[str], sources: Sequence[str]) -> None:
        """Remember text/source for each ``doc_id`` so results carry content."""
        if not (len(doc_ids) == len(texts) == len(sources)):
            raise ValueError("doc_ids, texts, sources must all have the same length")
        for doc_id, text, source in zip(doc_ids, texts, sources):
            self._docs[int(doc_id)] = (text, source)

    # --------------------------------------------------------------- retrieve

    def retrieve(
        self,
        query: str,
        k: int,
        alpha: float = 0.5,
        dense_candidates: int = 30,
        sparse_candidates: int = 30,
        fusion: str = "rrf",
    ) -> List[RetrievalResult]:
        """Retrieve the top-``k`` fused results for ``query``.

        Args:
            query: Raw query string.
            k: Number of results to return.
            alpha: Weight for the dense retriever in ``weighted`` fusion only.
                Ignored when ``fusion="rrf"``.
            dense_candidates: Pool size from the dense retriever.
            sparse_candidates: Pool size from BM25.
            fusion: Either ``"rrf"`` (default) or ``"weighted"``.
        """
        if k <= 0:
            raise ValueError(f"k must be positive, got {k}")
        if dense_candidates <= 0 or sparse_candidates <= 0:
            raise ValueError("candidate counts must be positive")
        if fusion not in ("rrf", "weighted"):
            raise ValueError(f"unknown fusion strategy: {fusion!r}")
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"alpha must be in [0, 1], got {alpha}")

        dense_hits = self._dense_search(query, dense_candidates)
        sparse_hits = self._bm25.search(query, sparse_candidates)

        dense_map: Dict[int, float] = {doc_id: score for doc_id, score in dense_hits}
        sparse_map: Dict[int, float] = {doc_id: score for doc_id, score in sparse_hits}

        if fusion == "rrf":
            rrf = reciprocal_rank_fusion(
                [
                    [doc_id for doc_id, _ in dense_hits],
                    [doc_id for doc_id, _ in sparse_hits],
                ]
            )
            ranked_ids = sorted(rrf.keys(), key=lambda d: (-rrf[d], d))
            fused_scores = rrf
        else:
            fused_scores = self._weighted_fuse(dense_hits, sparse_hits, alpha=alpha)
            ranked_ids = sorted(fused_scores.keys(), key=lambda d: (-fused_scores[d], d))

        ranked_ids = ranked_ids[:k]
        return [
            self._make_result(
                doc_id=doc_id,
                dense_score=dense_map.get(doc_id),
                sparse_score=sparse_map.get(doc_id),
                rrf_score=float(fused_scores.get(doc_id, 0.0)),
            )
            for doc_id in ranked_ids
        ]

    # --------------------------------------------------------------- helpers

    def _dense_search(self, query: str, k: int) -> List[Tuple[int, float]]:
        vec = self._embed_query(query)
        vec = np.asarray(vec)
        if vec.ndim != 1:
            raise ValueError(f"embed_query must return a 1D vector, got ndim={vec.ndim}")
        return list(self._dense.search(vec, k))

    def _weighted_fuse(
        self,
        dense_hits: Sequence[Tuple[int, float]],
        sparse_hits: Sequence[Tuple[int, float]],
        alpha: float,
    ) -> Dict[int, float]:
        """Min-max normalize each side and take a convex combination.

        Missing scores (doc present in one retriever only) are treated as 0
        on the missing side — this biases the fused score toward retrievers
        that agreed, which is usually the desired behavior.
        """
        all_ids = sorted(set([d for d, _ in dense_hits]) | set([d for d, _ in sparse_hits]))
        if not all_ids:
            return {}

        dense_raw = np.array([dict(dense_hits).get(d, 0.0) for d in all_ids], dtype=np.float64)
        sparse_raw = np.array([dict(sparse_hits).get(d, 0.0) for d in all_ids], dtype=np.float64)

        # Only normalize over the docs that actually scored in that retriever;
        # zeros should stay zero.
        dense_norm = self._normalize_nonzero(dense_raw)
        sparse_norm = self._normalize_nonzero(sparse_raw)

        fused = alpha * dense_norm + (1.0 - alpha) * sparse_norm
        return {d: float(s) for d, s in zip(all_ids, fused)}

    @staticmethod
    def _normalize_nonzero(x: np.ndarray) -> np.ndarray:
        mask = x > 0.0
        if not mask.any():
            return x
        active = x[mask]
        normalized = _min_max_normalize(active)
        out = np.zeros_like(x, dtype=np.float64)
        out[mask] = normalized
        return out

    def _make_result(
        self,
        doc_id: int,
        dense_score: Optional[float],
        sparse_score: Optional[float],
        rrf_score: float,
    ) -> RetrievalResult:
        text, source = self._docs.get(doc_id, ("", ""))
        return RetrievalResult(
            doc_id=int(doc_id),
            text=text,
            source=source,
            dense_score=None if dense_score is None else float(dense_score),
            sparse_score=None if sparse_score is None else float(sparse_score),
            rrf_score=float(rrf_score),
        )
