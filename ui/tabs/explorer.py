"""Tab 3: Index explorer.

Displays corpus statistics and lets the user compare the three retrieval
mechanisms side by side:
    - BM25 (sparse, keyword)
    - Dense vector ANN
    - Hybrid (BM25 + dense, fused via RRF)
"""

from __future__ import annotations

from typing import List

import numpy as np
import streamlit as st

from retrieval import RetrievalResult

from .. import components, state as ui_state


def render() -> None:
    """Entry point for the Explorer tab."""
    ctx = ui_state.get_context()
    if ctx is None:
        st.warning("Index artifacts not found. Run `compass index build` first.")
        return

    st.subheader("Index explorer")
    st.caption(
        "Stats + live comparison of BM25, dense, and hybrid retrieval. "
        "Hybrid uses reciprocal-rank fusion (RRF)."
    )

    _render_stats_row(ctx)
    st.markdown("---")
    _render_compare_block(ctx)


# ------------------------------------------------------------------ stats


def _render_stats_row(ctx) -> None:
    stats = ctx.loaded.stats or {}
    num_chunks = stats.get("num_chunks") or len(ctx.loaded.chunks)
    num_docs = stats.get("num_docs") or len({c.source for c in ctx.loaded.chunks})
    avg_chars = stats.get("avg_chunk_chars") or (
        int(
            sum(len(c.text) for c in ctx.loaded.chunks)
            / max(len(ctx.loaded.chunks), 1)
        )
    )
    embed_dim = stats.get("embed_dim", "?")
    vocab = stats.get("vocab_size", "?")

    cols = st.columns(5)
    cols[0].metric("Documents", num_docs)
    cols[1].metric("Chunks", num_chunks)
    cols[2].metric("Avg chunk chars", avg_chars)
    cols[3].metric("Embed dim", embed_dim)
    cols[4].metric("Vocab size", vocab)


# --------------------------------------------------------------- comparison


def _render_compare_block(ctx) -> None:
    query = st.text_input(
        "Test query",
        key="explorer_query",
        placeholder="How does the water cycle work?",
    )
    k = st.slider("Top-k", min_value=1, max_value=10, value=5, key="explorer_k")
    if not st.button("Compare", use_container_width=False):
        return
    if not query.strip():
        st.warning("Enter a test query.")
        return

    with st.spinner("Running all three retrievers…"):
        dense_hits = _dense_only(ctx, query, k)
        sparse_hits = _sparse_only(ctx, query, k)
        hybrid_hits = ctx.pipeline.retrieve(query, k=k, use_reranker=False)

    col_bm25, col_dense, col_hybrid = st.columns(3)
    with col_bm25:
        st.markdown("#### BM25 (sparse)")
        components.render_retrieval_results(sparse_hits, score_field="sparse_score")
    with col_dense:
        st.markdown("#### Dense (embedding)")
        components.render_retrieval_results(dense_hits, score_field="dense_score")
    with col_hybrid:
        st.markdown("#### Hybrid (RRF)")
        components.render_retrieval_results(hybrid_hits, score_field="rrf_score")


# ------------------------------------------------------------------ helpers


def _dense_only(ctx, query: str, k: int) -> List[RetrievalResult]:
    """Run just the dense retriever via the pipeline's embed callback."""
    # Use the pipeline's internal embed shim by reaching through a harmless
    # pathway: call the hybrid layer with a single-retriever list.
    hybrid = ctx.pipeline._hybrid  # pragma: no cover - trusted private access
    vec = hybrid._embed_query(query)
    hits = hybrid._dense.search(np.asarray(vec), k)
    out: List[RetrievalResult] = []
    for doc_id, score in hits:
        chunk = ctx.pipeline.get_chunk(int(doc_id))
        text = chunk.text if chunk else ""
        source = chunk.source if chunk else ""
        out.append(
            RetrievalResult(
                doc_id=int(doc_id),
                text=text,
                source=source,
                dense_score=float(score),
                sparse_score=None,
                rrf_score=0.0,
            )
        )
    return out


def _sparse_only(ctx, query: str, k: int) -> List[RetrievalResult]:
    """Run just the BM25 retriever."""
    bm25 = ctx.pipeline._bm25
    hits = bm25.search(query, k=k)
    out: List[RetrievalResult] = []
    for doc_id, score in hits:
        chunk = ctx.pipeline.get_chunk(int(doc_id))
        text = chunk.text if chunk else ""
        source = chunk.source if chunk else ""
        out.append(
            RetrievalResult(
                doc_id=int(doc_id),
                text=text,
                source=source,
                dense_score=None,
                sparse_score=float(score),
                rrf_score=0.0,
            )
        )
    return out
