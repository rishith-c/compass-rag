"""Reconstruct a :class:`RetrievalPipeline` from persisted artifacts.

This is the runtime counterpart to :mod:`scripts.build_index`. It assumes the
index directory has been populated (``compass index build``) and loads:

    - tokenizer      → ``indexes/tokenizer.json``
    - embed model    → ``checkpoints/embed.pt`` (or random-init fallback)
    - vector store   → ``indexes/hnsw.*``
    - BM25 index     → ``indexes/bm25.json``
    - chunks         → ``indexes/chunks.json``

Returns a ready-to-query pipeline plus the list of :class:`Chunk` objects
so UIs can render citations.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from embed import BPETokenizer, EMBED_SMALL, EmbedModel  # noqa: E402
from retrieval import BM25Index, Chunk, RetrievalPipeline  # noqa: E402
from vectordb import VectorStore  # noqa: E402

from .build_index import (  # noqa: E402  — reuse the same adapters as build step
    BM25_PATH,
    CHUNKS_PATH,
    EMBED_CKPT_PATH,
    STATS_PATH,
    TOKENIZER_PATH,
    VECTORS_PATH,
    _EmbedEncoder,
    _VectorStoreAdapter,
)


@dataclass(frozen=True)
class LoadedPipeline:
    """Container for everything a UI or CLI needs at runtime."""

    pipeline: RetrievalPipeline
    chunks: List[Chunk]
    tokenizer: BPETokenizer
    embed_model: EmbedModel
    stats: dict


def load_pipeline(use_reranker: bool = False) -> LoadedPipeline:
    """Assemble a :class:`RetrievalPipeline` from persisted artifacts."""
    if not TOKENIZER_PATH.exists() or not CHUNKS_PATH.exists():
        raise FileNotFoundError(
            "Index artifacts missing. Run `compass index build` first."
        )

    tok = BPETokenizer.load(TOKENIZER_PATH)
    cfg = EMBED_SMALL.with_vocab(tok.vocab_size)
    if EMBED_CKPT_PATH.exists():
        state = torch.load(EMBED_CKPT_PATH, map_location="cpu", weights_only=False)
        # Use checkpoint's config if present so model shape matches weights
        if isinstance(state, dict) and "config" in state and isinstance(state["config"], dict):
            from embed.config import EmbedConfig
            cfg = EmbedConfig(**state["config"])
        model = EmbedModel(cfg, pad_id=tok.pad_id)
        if isinstance(state, dict) and "state_dict" in state:
            model.load_state_dict(state["state_dict"])
        elif isinstance(state, dict) and "model" in state:
            model.load_state_dict(state["model"])
        else:
            model.load_state_dict(state)
    else:
        model = EmbedModel(cfg, pad_id=tok.pad_id)
    model.eval()

    store = VectorStore.load(VECTORS_PATH)
    bm25 = BM25Index.load(BM25_PATH)
    chunk_payload = json.loads(CHUNKS_PATH.read_text())
    chunks = [
        Chunk(
            text=c["text"],
            source=c["source"],
            chunk_idx=int(c["chunk_idx"]),
            char_start=int(c["char_start"]),
            char_end=int(c["char_end"]),
        )
        for c in chunk_payload
    ]
    stats = (
        json.loads(STATS_PATH.read_text()) if STATS_PATH.exists() else {}
    )

    encoder = _EmbedEncoder(model, tok, max_len=cfg.max_seq_len)
    store_adapter = _VectorStoreAdapter(store)
    pipeline = RetrievalPipeline(
        embed_model=encoder,
        tokenizer=tok,
        vector_store=store_adapter,
        bm25_index=bm25,
        reranker=None,  # Trained reranker integration is a future step.
    )
    # Re-register chunks so `pipeline.get_chunk(doc_id)` works. The indexes
    # were built with ids matching chunk order.
    pipeline._chunks = {i: c for i, c in enumerate(chunks)}
    # Re-register texts + sources with the hybrid layer so RetrievalResult
    # objects carry the chunk body and source (they would otherwise come
    # back empty because the hybrid retriever's text map is built on index).
    doc_ids = list(range(len(chunks)))
    texts = [c.text for c in chunks]
    sources = [c.source for c in chunks]
    pipeline._hybrid.register_docs(doc_ids, texts, sources)
    return LoadedPipeline(
        pipeline=pipeline,
        chunks=chunks,
        tokenizer=tok,
        embed_model=model,
        stats=stats,
    )
