"""Retrieval subsystem: chunking, BM25, hybrid dense+sparse, reranking, pipeline.

The public API is deliberately small. Most consumers need only
:class:`RetrievalPipeline` (one call retrieves + reranks) and the
:class:`Chunk` dataclass that represents a single retrievable unit.
"""

from __future__ import annotations

from .bm25 import BM25Index, tokenize
from .chunking import Chunk, chunk_by_paragraphs, chunk_by_tokens
from .hybrid import HybridRetriever, RetrievalResult, reciprocal_rank_fusion
from .pipeline import RetrievalPipeline
from .reranker import (
    CrossEncoderConfig,
    CrossEncoderModel,
    CrossEncoderReranker,
    PairDataset,
    train_reranker,
)

# Short alias for callers who prefer ``BM25`` over ``BM25Index``.
BM25 = BM25Index

__all__ = [
    "BM25",
    "BM25Index",
    "Chunk",
    "CrossEncoderConfig",
    "CrossEncoderModel",
    "CrossEncoderReranker",
    "HybridRetriever",
    "PairDataset",
    "RetrievalPipeline",
    "RetrievalResult",
    "chunk_by_paragraphs",
    "chunk_by_tokens",
    "reciprocal_rank_fusion",
    "tokenize",
    "train_reranker",
]
