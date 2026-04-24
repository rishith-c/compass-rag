"""HNSW tests: correctness on trivial cases + recall vs. flat baseline."""

from __future__ import annotations

import numpy as np
import pytest

from vectordb import FlatIndex, HNSWIndex


@pytest.fixture(autouse=True)
def _seed():
    np.random.seed(42)


def test_hnsw_single_vector_top1():
    idx = HNSWIndex(dim=8, metric="cosine", seed=0)
    v = np.random.randn(8).astype(np.float32)
    idx.add(v[np.newaxis, :])
    ids, dists = idx.search(v, k=1)
    assert ids == [0]
    assert dists[0] == pytest.approx(0.0, abs=1e-5)


def test_hnsw_empty_search_returns_empty():
    idx = HNSWIndex(dim=8, seed=0)
    ids, dists = idx.search(np.zeros(8, dtype=np.float32), k=5)
    assert ids == []
    assert dists == []


def test_hnsw_self_query_finds_self():
    vecs = np.random.randn(50, 16).astype(np.float32)
    idx = HNSWIndex(dim=16, M=8, ef_construction=100, seed=0)
    idx.add(vecs)
    # Every inserted vector should return itself as top-1.
    for i in range(50):
        ids, dists = idx.search(vecs[i], k=1, ef=64)
        assert ids[0] == i
        assert dists[0] == pytest.approx(0.0, abs=1e-4)


def test_hnsw_recall_at_10_exceeds_bar():
    n, dim = 1000, 64
    vecs = np.random.randn(n, dim).astype(np.float32)

    flat = FlatIndex(dim=dim, metric="cosine")
    flat.add(vecs)

    hnsw = HNSWIndex(
        dim=dim,
        metric="cosine",
        M=16,
        M_max0=32,
        ef_construction=200,
        seed=7,
    )
    hnsw.add(vecs)

    queries = np.random.randn(50, dim).astype(np.float32)
    total_recall = 0.0
    for q in queries:
        exact_ids, _ = flat.search(q, k=10)
        approx_ids, _ = hnsw.search(q, k=10, ef=100)
        total_recall += len(set(exact_ids) & set(approx_ids)) / 10.0
    mean_recall = total_recall / len(queries)
    assert mean_recall > 0.85, f"recall@10 = {mean_recall:.3f}"


def test_hnsw_save_load_preserves_recall(tmp_path):
    n, dim = 300, 32
    vecs = np.random.randn(n, dim).astype(np.float32)

    hnsw = HNSWIndex(dim=dim, M=8, ef_construction=100, seed=5)
    hnsw.add(vecs)

    queries = np.random.randn(20, dim).astype(np.float32)
    before = [hnsw.search(q, k=5, ef=50) for q in queries]

    path = tmp_path / "hnsw_index"
    hnsw.save(path)
    loaded = HNSWIndex.load(path)
    after = [loaded.search(q, k=5, ef=50) for q in queries]

    for (ids_b, d_b), (ids_a, d_a) in zip(before, after):
        assert ids_b == ids_a
        np.testing.assert_allclose(d_b, d_a, atol=1e-6)


def test_hnsw_invalid_ctor_args():
    with pytest.raises(ValueError):
        HNSWIndex(dim=0)
    with pytest.raises(ValueError):
        HNSWIndex(dim=4, M=1)
    with pytest.raises(ValueError):
        HNSWIndex(dim=4, M=16, M_max0=8)


def test_hnsw_dim_mismatch():
    idx = HNSWIndex(dim=4, seed=0)
    with pytest.raises(ValueError):
        idx.add(np.random.randn(2, 5).astype(np.float32))
    idx.add(np.random.randn(1, 4).astype(np.float32))
    with pytest.raises(ValueError):
        idx.search(np.zeros(5, dtype=np.float32), k=1)


def test_hnsw_l2_metric_works():
    n, dim = 500, 32
    vecs = np.random.randn(n, dim).astype(np.float32)
    flat = FlatIndex(dim=dim, metric="l2")
    hnsw = HNSWIndex(dim=dim, metric="l2", M=16, ef_construction=100, seed=11)
    flat.add(vecs)
    hnsw.add(vecs)
    q = np.random.randn(dim).astype(np.float32)
    exact, _ = flat.search(q, k=10)
    approx, _ = hnsw.search(q, k=10, ef=64)
    recall = len(set(exact) & set(approx)) / 10.0
    assert recall > 0.7
