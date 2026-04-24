"""Streamlit entry point for COMPASS.

Run with::

    streamlit run app.py

Three tabs:
    1. Chat with docs — RAG retrieval + generator with citations.
    2. Agent mode    — ReAct trace timeline.
    3. Index explorer — BM25 vs dense vs hybrid side-by-side.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure project root is importable whether the user runs `streamlit run app.py`
# from the repo root or from a wrapper.
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import streamlit as st  # noqa: E402

from ui import theme  # noqa: E402
from ui.tabs import agent as agent_tab  # noqa: E402
from ui.tabs import chat as chat_tab  # noqa: E402
from ui.tabs import explorer as explorer_tab  # noqa: E402


def main() -> None:
    st.set_page_config(
        page_title="COMPASS — RAG + Agents",
        page_icon="⌖",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    theme.inject()

    st.markdown("# COMPASS")
    st.caption(
        "A RAG + agent stack built from first principles — BPE, HNSW, BM25, "
        "cross-encoder reranking, a small chat LM, and a ReAct loop."
    )

    chat, agent, explorer = st.tabs(["Chat with docs", "Agent mode", "Index explorer"])
    with chat:
        chat_tab.render()
    with agent:
        agent_tab.render()
    with explorer:
        explorer_tab.render()


if __name__ == "__main__":
    main()
