"""Full-pipeline smoke test.

Indexes 10 short documents with the fake embed model + brute-force vector
store, runs 3 queries through the full pipeline (with and without the
reranker) and asserts:
- All results have sensible shapes.
- Every returned doc_id was actually indexed.
- Scores are populated on the correct side.
"""

from __future__ import annotations

import pytest
import torch

from retrieval.bm25 import BM25Index
from retrieval.chunking import Chunk
from retrieval.pipeline import RetrievalPipeline
from retrieval.reranker import CrossEncoderConfig, CrossEncoderModel, CrossEncoderReranker


def _make_chunks(texts):
    return [
        Chunk(text=t, source=f"src_{i}", chunk_idx=0, char_start=0, char_end=len(t))
        for i, t in enumerate(texts)
    ]


@pytest.fixture
def pipeline(fake_embed_model, fake_vector_store, fake_tokenizer, toy_corpus):
    bm25 = BM25Index()
    pipe = RetrievalPipeline(
        embed_model=fake_embed_model,
        tokenizer=fake_tokenizer,
        vector_store=fake_vector_store,
        bm25_index=bm25,
        reranker=None,
    )
    ids = pipe.index(_make_chunks(toy_corpus))
    assert len(ids) == len(toy_corpus)
    return pipe


def test_pipeline_indexes_all_docs(pipeline, toy_corpus) -> None:
    assert pipeline.size == len(toy_corpus)


def test_pipeline_retrieve_without_reranker(pipeline, toy_queries) -> None:
    for query in toy_queries:
        results = pipeline.retrieve(query, k=3, use_reranker=False, rerank_candidates=10)
        assert 0 < len(results) <= 3
        for r in results:
            assert r.text, "result text should be populated"
            assert r.rrf_score > 0.0
            # Cross score only populated when the reranker runs.
            assert r.cross_score is None
            # doc_id must be one of the ones we indexed.
            assert pipeline.get_chunk(r.doc_id) is not None


def test_pipeline_retrieve_with_reranker(fake_embed_model, fake_vector_store, fake_tokenizer, toy_corpus, toy_queries) -> None:
    bm25 = BM25Index()
    # Tiny reranker to keep the smoke test fast.
    cfg = CrossEncoderConfig(
        vocab_size=256, max_seq_len=32, d_model=16, n_layer=1, n_head=2, d_ff=32, dropout=0.0
    )
    torch.manual_seed(0)
    model = CrossEncoderModel(cfg).eval()
    reranker = CrossEncoderReranker(model, fake_tokenizer, batch_size=4, device="cpu")

    pipe = RetrievalPipeline(
        embed_model=fake_embed_model,
        tokenizer=fake_tokenizer,
        vector_store=fake_vector_store,
        bm25_index=bm25,
        reranker=reranker,
    )
    pipe.index(_make_chunks(toy_corpus))

    for query in toy_queries:
        results = pipe.retrieve(query, k=3, use_reranker=True, rerank_candidates=6)
        assert 0 < len(results) <= 3
        for r in results:
            assert r.cross_score is not None
            assert 0.0 <= r.cross_score <= 1.0

        # Reranked results should be sorted by cross_score desc.
        cross = [r.cross_score for r in results]
        assert cross == sorted(cross, reverse=True)


def test_pipeline_rejects_bad_k(pipeline) -> None:
    with pytest.raises(ValueError, match="k must be positive"):
        pipeline.retrieve("foo", k=0)

    with pytest.raises(ValueError, match="rerank_candidates"):
        pipeline.retrieve("foo", k=10, rerank_candidates=3)


def test_pipeline_index_with_ids_assigns_correctly(fake_embed_model, fake_vector_store, fake_tokenizer) -> None:
    bm25 = BM25Index()
    pipe = RetrievalPipeline(
        embed_model=fake_embed_model,
        tokenizer=fake_tokenizer,
        vector_store=fake_vector_store,
        bm25_index=bm25,
    )
    chunks = _make_chunks(["alpha beta", "gamma delta"])
    pipe.index_with_ids([100, 200], chunks)
    assert pipe.get_chunk(100) is not None
    assert pipe.get_chunk(200) is not None
    # Next auto-assigned id should be strictly above the highest manual id.
    next_ids = pipe.index(_make_chunks(["extra"]))
    assert next_ids[0] >= 201


def test_pipeline_empty_index_returns_empty(fake_embed_model, fake_vector_store, fake_tokenizer) -> None:
    bm25 = BM25Index()
    pipe = RetrievalPipeline(
        embed_model=fake_embed_model,
        tokenizer=fake_tokenizer,
        vector_store=fake_vector_store,
        bm25_index=bm25,
    )
    assert pipe.retrieve("anything", k=5) == []
