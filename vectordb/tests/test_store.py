"""VectorStore tests: metadata round-trip and integration with indexes."""

from __future__ import annotations

import numpy as np
import pytest

from vectordb import FlatIndex, HNSWIndex, VectorStore


@pytest.fixture(autouse=True)
def _seed():
    np.random.seed(0)


def test_store_add_and_query_flat():
    idx = FlatIndex(dim=8, metric="cosine")
    store = VectorStore(idx)
    texts = ["alpha", "beta", "gamma"]
    embs = np.random.randn(3, 8).astype(np.float32)
    meta = [{"source": f"doc{i}.md", "chunk_idx": i} for i in range(3)]
    store.add_documents(texts, embs, meta)

    # Query with the second embedding should return doc 1 as top-1.
    results = store.query(embs[1], k=1)
    assert len(results) == 1
    doc_id, dist, rec = results[0]
    assert doc_id == 1
    assert rec["text"] == "beta"
    assert rec["source"] == "doc1.md"
    assert dist == pytest.approx(0.0, abs=1e-5)


def test_store_add_and_query_hnsw():
    idx = HNSWIndex(dim=8, M=8, ef_construction=64, seed=0)
    store = VectorStore(idx)
    texts = [f"t{i}" for i in range(20)]
    embs = np.random.randn(20, 8).astype(np.float32)
    store.add_documents(texts, embs)

    results = store.query(embs[5], k=3, ef=32)
    assert results[0][0] == 5  # self-match wins


def test_store_metadata_lengths_must_match():
    idx = FlatIndex(dim=4)
    store = VectorStore(idx)
    with pytest.raises(ValueError):
        store.add_documents(
            ["a", "b"],
            np.random.randn(2, 4).astype(np.float32),
            metadata=[{"x": 1}],  # wrong length
        )


def test_store_embeddings_shape_must_match_texts():
    idx = FlatIndex(dim=4)
    store = VectorStore(idx)
    with pytest.raises(ValueError):
        store.add_documents(
            ["a", "b"],
            np.random.randn(3, 4).astype(np.float32),
        )


def test_store_save_load_round_trip_flat(tmp_path):
    idx = FlatIndex(dim=6, metric="cosine")
    store = VectorStore(idx)
    texts = ["x", "y", "z"]
    embs = np.random.randn(3, 6).astype(np.float32)
    store.add_documents(texts, embs, [{"k": i} for i in range(3)])

    path = tmp_path / "store"
    store.save(path)
    loaded = VectorStore.load(path)

    for i in range(3):
        results = loaded.query(embs[i], k=1)
        assert results[0][0] == i
        assert results[0][2]["text"] == texts[i]
        assert results[0][2]["k"] == i


def test_store_save_load_round_trip_hnsw(tmp_path):
    idx = HNSWIndex(dim=6, M=8, ef_construction=64, seed=0)
    store = VectorStore(idx)
    texts = [f"doc{i}" for i in range(15)]
    embs = np.random.randn(15, 6).astype(np.float32)
    store.add_documents(texts, embs)

    path = tmp_path / "store_hnsw"
    store.save(path)
    loaded = VectorStore.load(path)
    assert len(loaded) == 15

    # Query an inserted vector and check it still returns itself.
    results = loaded.query(embs[3], k=1, ef=32)
    assert results[0][0] == 3
    assert results[0][2]["text"] == "doc3"
