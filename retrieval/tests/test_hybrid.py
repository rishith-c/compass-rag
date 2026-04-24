"""Hybrid retrieval + RRF tests."""

from __future__ import annotations

import math

import numpy as np
import pytest

from retrieval.bm25 import BM25Index
from retrieval.hybrid import HybridRetriever, RetrievalResult, reciprocal_rank_fusion


def test_rrf_agreement() -> None:
    """When two retrievers agree on the top-ranked doc, it should dominate
    the fused ordering."""
    rrf = reciprocal_rank_fusion([[7, 3, 1], [7, 5, 2]])
    # doc 7 appears at rank 1 in both lists -> 1/61 + 1/61 = 2/61
    assert math.isclose(rrf[7], 2 / 61, rel_tol=1e-9)
    # doc 3 at rank 2 only in the first list -> 1/62
    assert math.isclose(rrf[3], 1 / 62, rel_tol=1e-9)
    # Ordering: 7 > everyone else.
    ranked = sorted(rrf.items(), key=lambda x: -x[1])
    assert ranked[0][0] == 7


def test_rrf_disagreement_combines() -> None:
    """A doc ranked middling by both retrievers can beat a doc ranked #1 by
    one and unseen by the other (this is what makes RRF a consensus metric)."""
    rrf = reciprocal_rank_fusion([[1, 9], [2, 9]])
    # doc 9: 1/62 + 1/62 = 2/62 ≈ 0.0323
    # doc 1: 1/61           ≈ 0.0164
    # doc 2: 1/61           ≈ 0.0164
    assert rrf[9] > rrf[1]
    assert rrf[9] > rrf[2]


def test_rrf_empty_lists() -> None:
    assert reciprocal_rank_fusion([]) == {}
    assert reciprocal_rank_fusion([[], []]) == {}


def test_rrf_rejects_negative_k() -> None:
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([[1]], k_constant=-1)


# --------------------------------------------------------- HybridRetriever

class _FixedDense:
    """Dense retriever that returns a pre-canned result list."""

    def __init__(self, hits) -> None:
        self._hits = hits

    def search(self, query_vec, k):  # noqa: ARG002 - vector is unused
        return list(self._hits[:k])


def _embed_const(_: str) -> np.ndarray:
    return np.ones(4, dtype=np.float32)


def test_hybrid_rrf_agreement_top1() -> None:
    """If both dense and sparse say doc 7 is best, hybrid should agree."""
    bm25 = BM25Index()
    bm25.add([5, 7, 9], ["cat dog", "fox quickly jumps", "unrelated text"])
    dense = _FixedDense([(7, 0.9), (5, 0.8), (9, 0.1)])

    h = HybridRetriever(dense, bm25, embed_query=_embed_const)
    h.register_docs([5, 7, 9], ["cat dog", "fox quickly jumps", "unrelated text"], ["", "", ""])

    results = h.retrieve("fox quickly", k=3)
    assert results[0].doc_id == 7
    # Populated both score fields.
    assert results[0].dense_score is not None
    assert results[0].sparse_score is not None


def test_hybrid_weighted_fusion_respects_alpha() -> None:
    """alpha=1.0 -> pure dense ordering; alpha=0.0 -> pure sparse ordering."""
    bm25 = BM25Index()
    bm25.add([1, 2], ["banana banana banana", "apple"])
    # Dense ranks doc 2 above doc 1.
    dense = _FixedDense([(2, 0.99), (1, 0.10)])

    h = HybridRetriever(dense, bm25, embed_query=_embed_const)
    h.register_docs([1, 2], ["banana banana banana", "apple"], ["", ""])

    pure_dense = h.retrieve("apple", k=2, fusion="weighted", alpha=1.0)
    assert pure_dense[0].doc_id == 2

    pure_sparse = h.retrieve("apple", k=2, fusion="weighted", alpha=0.0)
    # BM25 only scores doc 2 (contains 'apple'); doc 1 gets 0.
    assert pure_sparse[0].doc_id == 2


def test_hybrid_retrieval_result_has_rrf_score() -> None:
    bm25 = BM25Index()
    bm25.add([1], ["hello world"])
    dense = _FixedDense([(1, 0.5)])
    h = HybridRetriever(dense, bm25, embed_query=_embed_const)
    h.register_docs([1], ["hello world"], [""])

    results = h.retrieve("hello", k=1)
    assert len(results) == 1
    r = results[0]
    assert isinstance(r, RetrievalResult)
    assert r.rrf_score > 0.0
    assert r.cross_score is None  # reranker hasn't run


def test_hybrid_invalid_fusion_rejected() -> None:
    bm25 = BM25Index()
    bm25.add([1], ["hi"])
    dense = _FixedDense([(1, 0.1)])
    h = HybridRetriever(dense, bm25, embed_query=_embed_const)

    with pytest.raises(ValueError, match="unknown fusion"):
        h.retrieve("q", k=1, fusion="bogus")

    with pytest.raises(ValueError, match="k must be positive"):
        h.retrieve("q", k=0)

    with pytest.raises(ValueError, match="alpha must be"):
        h.retrieve("q", k=1, alpha=2.0)


def test_retrieval_result_with_scores_returns_copy() -> None:
    r = RetrievalResult(doc_id=1, text="x", rrf_score=0.1)
    r2 = r.with_scores(cross_score=0.9)
    assert r.cross_score is None  # original untouched (immutability)
    assert r2.cross_score == 0.9
    assert r2.rrf_score == 0.1  # unchanged fields preserved
