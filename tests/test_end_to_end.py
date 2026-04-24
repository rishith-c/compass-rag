"""End-to-end smoke test: build mini index → retrieve → generate (random init)."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import torch

from corpus import load_corpus
from embed import BPETokenizer, EmbedConfig, EmbedModel
from rag import RAGChatConfig, RAGChatModel, RAGGenerator
from rag.tokenizer import RAGTokenizer
from retrieval import BM25Index, chunk_by_paragraphs
from retrieval.chunking import Chunk
from vectordb import HNSWIndex, VectorStore


def _mini_tokenizer(text: str) -> BPETokenizer:
    tok = BPETokenizer()
    # Tiny vocab: 256 bytes + merges + specials. A handful of merges suffice.
    tok.train(text, vocab_size=512, verbose=False)
    return tok


def _mini_embed_vectors(
    tok: BPETokenizer, texts, max_len: int = 32
) -> tuple[np.ndarray, EmbedConfig]:
    cfg = EmbedConfig(
        vocab_size=tok.vocab_size,
        max_seq_len=max_len,
        d_model=32,
        n_layer=2,
        n_head=4,
        d_ff=64,
        embed_dim=16,
    )
    model = EmbedModel(cfg, pad_id=tok.pad_id).eval()
    ids, mask = tok.encode_batch(texts, max_len=max_len)
    input_ids = torch.tensor(ids, dtype=torch.long)
    attn = torch.tensor(mask, dtype=torch.long)
    with torch.no_grad():
        vecs = model.encode(input_ids, attention_mask=attn).cpu().numpy()
    return vecs.astype(np.float32), cfg


def test_end_to_end_retrieve_and_generate() -> None:
    docs = load_corpus()[:3]  # Smaller slice for speed.
    chunks: list[Chunk] = []
    for doc in docs:
        chunks.extend(chunk_by_paragraphs(doc.content, source=doc.source, max_chars=600))
    assert chunks

    texts = [c.text for c in chunks]
    corpus_text = "\n\n".join(texts)
    tok = _mini_tokenizer(corpus_text)

    # Dense side.
    vectors, cfg = _mini_embed_vectors(tok, texts)
    store = VectorStore(HNSWIndex(dim=vectors.shape[1], metric="cosine", seed=0))
    doc_ids = list(range(len(chunks)))
    store.add_documents(texts=texts, embeddings=vectors, ids=doc_ids)
    assert len(store) == len(chunks)

    # Sparse side.
    bm25 = BM25Index()
    bm25.add(doc_ids, texts)

    # Query retrieval paths individually to assert they don't crash.
    with torch.no_grad():
        model = EmbedModel(cfg, pad_id=tok.pad_id).eval()
        ids, mask = tok.encode_batch(["water"], max_len=cfg.max_seq_len)
        q_vec = model.encode(
            torch.tensor(ids), torch.tensor(mask)
        ).cpu().numpy()[0]
    dense_hits = store.query(q_vec, k=3)
    assert len(dense_hits) > 0
    sparse_hits = bm25.search("water", k=3)
    assert isinstance(sparse_hits, list)

    # Generate with a random-init tiny LM. Output will be gibberish but the
    # pipeline must complete without raising and return a GenerationResult.
    rag_tok = RAGTokenizer(tok)
    rag_cfg = RAGChatConfig(
        vocab_size=rag_tok.vocab_size,
        max_seq_len=256,
        d_model=32,
        n_layer=2,
        n_head=4,
        d_ff=64,
    )
    rag_model = RAGChatModel(rag_cfg).eval()
    gen = RAGGenerator(rag_model, rag_tok, temperature=1.0, top_k=20)
    # Fake chunks compatible with format_prompt.
    from dataclasses import dataclass

    @dataclass(frozen=True)
    class _C:
        text: str
        source: str

    ctx = [_C(text=c.text, source=c.source) for c in chunks[:3]]
    out = gen.generate("what is this about?", ctx, max_tokens=8)
    assert isinstance(out.answer, str)
    assert out.token_count > 0
    # Citations from a random-init model may be empty — that's fine; we just
    # verify the parser returns a list and not None.
    assert isinstance(out.cited_chunk_ids, list)
