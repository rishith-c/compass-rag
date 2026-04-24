"""Tab 1: Chat with docs.

Flow:
    user types a query
    → Retrieve button: top-5 chunks rendered as cards
    → Generate button: RAG answer with clickable citation pills
    → clicking a pill highlights the matching chunk
"""

from __future__ import annotations

from typing import List, Optional

import streamlit as st

from .. import components, state as ui_state


def render() -> None:
    """Entry point for the Chat tab."""
    ctx = ui_state.get_context()
    if ctx is None:
        _render_missing_index()
        return

    st.subheader("Ask the library")
    st.caption(
        "Retrieve the top-k matching chunks, then let the small RAG model "
        "write a cited answer."
    )

    query = st.text_input(
        "Query",
        key="chat_query",
        placeholder="What is entropy? How do vaccines produce herd immunity?",
    )
    k = st.slider("Top-k chunks", min_value=1, max_value=10, value=5)
    col_retrieve, col_generate, _ = st.columns([1, 1, 3])
    retrieve_clicked = col_retrieve.button("Retrieve", use_container_width=True)
    generate_clicked = col_generate.button("Generate answer", use_container_width=True)

    if retrieve_clicked or generate_clicked:
        if not query.strip():
            st.warning("Enter a query first.")
            return
        with st.spinner("Retrieving…"):
            results = ctx.pipeline.retrieve(query, k=k, use_reranker=False)
        st.session_state["chat_results"] = results
        st.session_state["chat_query_used"] = query
        if not generate_clicked:
            ui_state.set_selected_citation(None)

    results = st.session_state.get("chat_results", [])
    query_used = st.session_state.get("chat_query_used", "")

    if results:
        highlight_doc_id = _marker_to_doc_id(
            ui_state.get_selected_citation(), results
        )
        left, right = st.columns([1, 1])
        with left:
            st.markdown("#### Retrieved chunks")
            components.render_retrieval_results(
                results, highlight_id=highlight_doc_id, score_field="rrf_score"
            )
        with right:
            st.markdown("#### Answer")
            if generate_clicked:
                chunks_for_gen = _results_to_chunk_view(results)
                with st.spinner("Generating…"):
                    gen = ctx.rag.generate(
                        query_used, chunks_for_gen, max_tokens=192
                    )
                st.session_state["chat_answer"] = gen

            gen = st.session_state.get("chat_answer")
            if gen is None:
                st.info("Click **Generate answer** to compose a response.")
            else:
                components.render_answer_with_citations(
                    gen.answer,
                    gen.cited_chunk_ids,
                    on_click_key_prefix=f"chat-cite-{hash(query_used) & 0xFFFF}",
                )
                components.render_metadata_row(
                    [
                        ("tokens", str(gen.token_count)),
                        ("latency_s", f"{gen.latency_s:.3f}"),
                        ("stop", gen.stopped_reason),
                    ]
                )


# ---------------------------------------------------------- helpers


class _ChunkView:
    """Tiny duck-typed chunk for the generator (needs .text + .source)."""

    __slots__ = ("text", "source")

    def __init__(self, text: str, source: str) -> None:
        self.text = text
        self.source = source


def _results_to_chunk_view(results) -> List[_ChunkView]:
    return [_ChunkView(text=r.text, source=r.source) for r in results]


def _marker_to_doc_id(marker: Optional[int], results) -> Optional[int]:
    """Map a 1-indexed citation marker back to the retrieved doc_id."""
    if marker is None or marker < 1 or marker > len(results):
        return None
    return int(results[marker - 1].doc_id)


def _render_missing_index() -> None:
    st.warning(
        "Index artifacts not found. Run `compass index build` (or "
        "`python -m scripts.build_index`) from the project root first."
    )
