"""End-to-end retrieval pipeline for COMPASS.

The pipeline composes the pieces built in this package:

    chunks  --index-->  [BM25Index, VectorStore]
    query   --embed-->  dense candidates
            --BM25-->   sparse candidates
            --RRF-->    hybrid top-N
            --xenc-->   reranked top-K   (optional)

``RetrievalPipeline`` intentionally owns no state beyond references to its
collaborators — the embed model, the vector store, the BM25 index, and
(optionally) the reranker. This keeps the pipeline cheap to construct and
easy to mock in tests: each stage is a separate, individually testable unit.
"""

from __future__ import annotations

from typing import Any, Callable, List, Optional, Protocol, Sequence, Tuple

import numpy as np

from .bm25 import BM25Index
from .chunking import Chunk
from .hybrid import HybridRetriever, RetrievalResult
from .reranker import CrossEncoderReranker

__all__ = ["RetrievalPipeline"]


class _EmbedModel(Protocol):
    """Minimal embed-model interface used by the pipeline.

    The trained encoder in ``embed/`` exposes ``encode(texts)`` returning a
    ``(N, D)`` array. The pipeline calls it for both indexing (batch of chunk
    texts) and querying (a single query string wrapped in a list).
    """

    def encode(self, texts: Sequence[str]) -> np.ndarray:  # pragma: no cover
        ...


class _VectorStore(Protocol):
    """Minimal vector-store interface used by the pipeline."""

    def add(self, doc_ids: Sequence[int], vectors: np.ndarray) -> None:  # pragma: no cover
        ...

    def search(self, query_vec: np.ndarray, k: int) -> List[Tuple[int, float]]:  # pragma: no cover
        ...


class RetrievalPipeline:
    """Indexes chunks once; answers queries repeatedly.

    Args:
        embed_model: Trained sentence encoder. Must expose ``encode(list[str])``.
        tokenizer: Only used if a reranker is attached — the reranker needs
            it to build ``[CLS] q [SEP] d [SEP]`` sequences. May be ``None``
            when ``reranker`` is ``None``.
        vector_store: Dense ANN index (e.g. ``HNSWIndex`` from ``vectordb/``).
        bm25_index: BM25 sparse index.
        reranker: Optional cross-encoder for second-stage reranking.
    """

    def __init__(
        self,
        embed_model: _EmbedModel,
        tokenizer: Optional[Any],
        vector_store: _VectorStore,
        bm25_index: BM25Index,
        reranker: Optional[CrossEncoderReranker] = None,
    ) -> None:
        self._embed_model = embed_model
        self._tokenizer = tokenizer
        self._vector_store = vector_store
        self._bm25 = bm25_index
        self._reranker = reranker

        # The hybrid retriever needs a callable that maps query -> vector.
        # We close over ``embed_model`` here rather than storing it separately
        # so the hybrid layer doesn't know about the embed model interface.
        def _embed_query(q: str) -> np.ndarray:
            vec = embed_model.encode([q])
            vec = np.asarray(vec)
            if vec.ndim != 2 or vec.shape[0] != 1:
                raise ValueError(f"embed_model.encode([q]) must return (1, D); got {vec.shape}")
            return vec[0]

        self._hybrid = HybridRetriever(
            dense_retriever=vector_store,
            bm25_index=bm25_index,
            embed_query=_embed_query,
        )

        # doc_id -> Chunk, so we can materialize rich results (text + source
        # + offsets) from whatever the retrievers return.
        self._chunks: dict[int, Chunk] = {}
        # Monotonically increasing doc id assignment for chunks registered
        # via ``index``. Callers who already have ids can use ``index_with_ids``.
        self._next_doc_id: int = 0

    # ---------------------------------------------------------------- index

    def index(self, chunks: Sequence[Chunk]) -> List[int]:
        """Assign doc ids to ``chunks`` and index them into both retrievers.

        Returns the assigned doc ids in the same order as ``chunks``.
        """
        if not chunks:
            return []
        doc_ids = list(range(self._next_doc_id, self._next_doc_id + len(chunks)))
        self._next_doc_id += len(chunks)
        self.index_with_ids(doc_ids, chunks)
        return doc_ids

    def index_with_ids(self, doc_ids: Sequence[int], chunks: Sequence[Chunk]) -> None:
        """Index ``chunks`` under caller-supplied ``doc_ids``.

        Useful when chunks span multiple documents and the caller already
        owns an id space (e.g. hashes of (source, chunk_idx)).
        """
        if len(doc_ids) != len(chunks):
            raise ValueError("doc_ids and chunks must have the same length")
        texts = [c.text for c in chunks]
        sources = [c.source for c in chunks]

        # Dense side.
        vectors = np.asarray(self._embed_model.encode(texts))
        if vectors.ndim != 2 or vectors.shape[0] != len(chunks):
            raise ValueError(
                f"embed_model.encode returned shape {vectors.shape}; expected ({len(chunks)}, D)"
            )
        self._vector_store.add(doc_ids, vectors)

        # Sparse side.
        self._bm25.add(doc_ids, texts)

        # Hybrid metadata.
        self._hybrid.register_docs(doc_ids, texts, sources)

        for doc_id, chunk in zip(doc_ids, chunks):
            self._chunks[int(doc_id)] = chunk

        # Keep _next_doc_id above any externally provided id so future
        # ``index`` calls won't collide.
        if doc_ids:
            self._next_doc_id = max(self._next_doc_id, max(int(d) for d in doc_ids) + 1)

    # -------------------------------------------------------------- retrieve

    def retrieve(
        self,
        query: str,
        k: int = 5,
        use_reranker: bool = True,
        rerank_candidates: int = 20,
        dense_candidates: int = 30,
        sparse_candidates: int = 30,
        fusion: str = "rrf",
        alpha: float = 0.5,
    ) -> List[RetrievalResult]:
        """Retrieve the top-``k`` results for ``query``.

        When ``use_reranker=True`` and a reranker is attached, we first fuse
        to the top-``rerank_candidates`` and then cross-encode them down to
        the final ``k``. Without a reranker (or ``use_reranker=False``), we
        return the fused top-``k`` directly.
        """
        if k <= 0:
            raise ValueError(f"k must be positive, got {k}")
        if rerank_candidates < k:
            raise ValueError(
                f"rerank_candidates ({rerank_candidates}) must be >= k ({k})"
            )

        first_stage_k = rerank_candidates if (use_reranker and self._reranker is not None) else k
        fused = self._hybrid.retrieve(
            query=query,
            k=first_stage_k,
            alpha=alpha,
            dense_candidates=dense_candidates,
            sparse_candidates=sparse_candidates,
            fusion=fusion,
        )

        if not fused:
            return []

        if use_reranker and self._reranker is not None:
            return self._reranker.rerank(query, fused, top_k=k)
        return fused[:k]

    # --------------------------------------------------------------- lookup

    def get_chunk(self, doc_id: int) -> Optional[Chunk]:
        """Look up the original ``Chunk`` for a retrieved ``doc_id``."""
        return self._chunks.get(int(doc_id))

    @property
    def size(self) -> int:
        return len(self._chunks)
