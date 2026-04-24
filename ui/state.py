"""Cached loaders + session-state helpers for the Streamlit app.

Streamlit re-runs the full script on every widget event. Expensive objects
(tokenizer, embed model, indexes, RAG model) are memoized with
``@st.cache_resource`` so they're built once per process.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import streamlit as st

from agent import ReActAgent, ToolRegistry, make_calculator_tool, make_respond_tool, make_search_tool
from rag import RAGChatConfig, RAGChatModel, RAGGenerator
from rag.config import RAG_SMALL
from rag.tokenizer import RAGTokenizer
from retrieval import RetrievalPipeline
from scripts.load_pipeline import LoadedPipeline, load_pipeline


@dataclass(frozen=True)
class AppContext:
    """Top-level handle shared by every tab."""

    pipeline: RetrievalPipeline
    loaded: LoadedPipeline
    rag: RAGGenerator
    agent: ReActAgent


@st.cache_resource(show_spinner=False)
def _load_all() -> Optional[AppContext]:
    """Cached bootstrap: indexes + models + agent."""
    try:
        loaded = load_pipeline()
    except FileNotFoundError:
        return None

    # RAG tokenizer wraps the embed-side BPE tokenizer with chat specials.
    rag_tokenizer = RAGTokenizer(loaded.tokenizer)
    rag_cfg = RAG_SMALL
    # The chat LM uses an independent vocab; align it to the wrapped
    # tokenizer's size so token ids never index out of range.
    rag_cfg = RAGChatConfig(
        vocab_size=rag_tokenizer.vocab_size,
        max_seq_len=rag_cfg.max_seq_len,
        d_model=rag_cfg.d_model,
        n_layer=rag_cfg.n_layer,
        n_head=rag_cfg.n_head,
        d_ff=rag_cfg.d_ff,
        rope_theta=rag_cfg.rope_theta,
        rms_eps=rag_cfg.rms_eps,
        dropout=rag_cfg.dropout,
        tie_word_embeddings=rag_cfg.tie_word_embeddings,
        pad_id=rag_cfg.pad_id,
    )
    rag_model = RAGChatModel(rag_cfg)
    checkpoint = Path("checkpoints/rag.pt")
    if checkpoint.exists():
        try:
            from rag.model import load_rag_model

            rag_model = load_rag_model(checkpoint)
        except Exception:  # noqa: BLE001 — fall back to random init if incompatible
            pass

    rag = RAGGenerator(rag_model, rag_tokenizer, temperature=0.8, top_k=40)
    tools = ToolRegistry(
        [
            make_search_tool(loaded.pipeline),
            make_calculator_tool(),
            make_respond_tool(),
        ]
    )
    agent = ReActAgent(rag, tools, max_steps=5, max_tokens_per_turn=192)
    return AppContext(
        pipeline=loaded.pipeline,
        loaded=loaded,
        rag=rag,
        agent=agent,
    )


def get_context() -> Optional[AppContext]:
    """Return the shared :class:`AppContext`, or ``None`` if indexes missing."""
    return _load_all()


# ----------------------------------------------------------- session helpers


def set_selected_citation(marker: Optional[int]) -> None:
    st.session_state["selected_citation"] = marker


def get_selected_citation() -> Optional[int]:
    return st.session_state.get("selected_citation")


def reset_agent_trace() -> None:
    st.session_state.pop("agent_trace", None)
    st.session_state.pop("agent_steps_live", None)


def set_agent_trace(trace) -> None:
    st.session_state["agent_trace"] = trace


def get_agent_trace():
    return st.session_state.get("agent_trace")
