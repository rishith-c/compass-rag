"""FlatIndex tests: exact kNN correctness + persistence."""

from __future__ import annotations

import numpy as np
import pytest

from vectordb import FlatIndex


@pytest.fixture(autouse=True)
def _seed():
    np.random.seed(123)


def _brute_topk(query: np.ndarray, vectors: np.ndarray, k: int, metric: str):
    if metric == "l2":
        d = np.linalg.norm(vectors - query, axis=1)
    else:
        qn = np.linalg.norm(query)
        vn = np.linalg.norm(vectors, axis=1)
        sim = (vectors @ query) / np.where(vn * qn > 0, vn * qn, 1.0)
        d = 1.0 - sim
    order = np.argsort(d)[:k]
    return order.tolist(), d[order].tolist()


@pytest.mark.parametrize("metric", ["cosine", "l2"])
def test_flat_topk_matches_argsort(metric):
    vecs = np.random.randn(200, 32).astype(np.float32)
    idx = FlatIndex(dim=32, metric=metric)
    idx.add(vecs)

    query = np.random.randn(32).astype(np.float32)
    ids, dists = idx.search(query, k=10)
    want_ids, want_d = _brute_topk(query, vecs, 10, metric)
    assert ids == want_ids
    np.testing.assert_allclose(dists, want_d, atol=1e-5)


def test_flat_duplicate_id_rejected():
    idx = FlatIndex(dim=4)
    idx.add(np.random.randn(2, 4).astype(np.float32), ids=[0, 1])
    with pytest.raises(ValueError):
        idx.add(np.random.randn(1, 4).astype(np.float32), ids=[0])


def test_flat_dim_mismatch_rejected():
    idx = FlatIndex(dim=4)
    with pytest.raises(ValueError):
        idx.add(np.random.randn(2, 5).astype(np.float32))


def test_flat_save_load_round_trip(tmp_path):
    vecs = np.random.randn(50, 16).astype(np.float32)
    idx = FlatIndex(dim=16, metric="cosine")
    idx.add(vecs)

    query = np.random.randn(16).astype(np.float32)
    ids_before, dists_before = idx.search(query, k=5)

    path = tmp_path / "flat_index"
    idx.save(path)
    loaded = FlatIndex.load(path)
    ids_after, dists_after = loaded.search(query, k=5)

    assert ids_before == ids_after
    np.testing.assert_allclose(dists_before, dists_after, atol=1e-6)


def test_flat_empty_search_returns_empty():
    idx = FlatIndex(dim=4)
    ids, dists = idx.search(np.zeros(4, dtype=np.float32), k=5)
    assert ids == []
    assert dists == []
