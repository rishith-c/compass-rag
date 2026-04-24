"""Reusable UI widgets — chunk cards, citation pills, trace timeline."""

from __future__ import annotations

import html
import re
from typing import List, Optional, Sequence

import streamlit as st

from agent.react import AgentStep, AgentTrace
from retrieval import Chunk, RetrievalResult

from . import state as ui_state


_CITATION_RE = re.compile(r"\[(\d+)\]")


def render_chunk_card(
    index: int,
    chunk_text: str,
    source: str,
    *,
    score: Optional[float] = None,
    score_label: str = "rrf",
    highlight: bool = False,
) -> None:
    """Render a single chunk as a bordered card."""
    cls = "compass-chunk highlight" if highlight else "compass-chunk"
    safe_text = html.escape(chunk_text).replace("\n", "<br/>")
    safe_source = html.escape(source)
    score_line = ""
    if score is not None:
        score_line = (
            f"<div class='compass-mono'>[{index}] · {score_label}={score:.4f} · "
            f"source: {safe_source}</div>"
        )
    else:
        score_line = (
            f"<div class='compass-mono'>[{index}] · source: {safe_source}</div>"
        )
    st.markdown(
        f"""
        <div class="{cls}">
            {score_line}
            <p>{safe_text}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_retrieval_results(
    results: Sequence[RetrievalResult],
    *,
    highlight_id: Optional[int] = None,
    score_field: str = "rrf_score",
) -> None:
    """Render a retrieval result list as chunk cards with rank + score."""
    if not results:
        st.info("No matches.")
        return
    for i, res in enumerate(results, start=1):
        raw_score = getattr(res, score_field, None)
        if raw_score is None:
            raw_score = res.rrf_score
        render_chunk_card(
            index=i,
            chunk_text=res.text,
            source=res.source,
            score=float(raw_score),
            score_label=score_field.replace("_score", ""),
            highlight=(highlight_id is not None and res.doc_id == highlight_id),
        )


def render_answer_with_citations(
    answer: str,
    cited: Sequence[int],
    on_click_key_prefix: str = "cite",
) -> None:
    """Render answer text, turning ``[1]`` markers into clickable pills.

    Streamlit can't inject true JS click handlers without a custom component,
    so we render a row of ``st.button`` widgets under the answer that let the
    user highlight the matching chunk. The text itself still shows the
    citation marker inline for readability.
    """
    # Replace markers with styled spans so the HTML preview is tidy.
    def _replace(match: re.Match) -> str:
        num = match.group(1)
        return f"<span class='compass-cite'>[{num}]</span>"

    safe = html.escape(answer)
    rendered = _CITATION_RE.sub(_replace, safe).replace("\n", "<br/>")
    st.markdown(
        f"<div class='compass-response'>{rendered}</div>",
        unsafe_allow_html=True,
    )
    if cited:
        st.write("")
        cols = st.columns(len(cited))
        for col, marker in zip(cols, cited):
            with col:
                if st.button(f"Show [{marker}]", key=f"{on_click_key_prefix}-{marker}"):
                    ui_state.set_selected_citation(int(marker))


def render_metadata_row(items: Sequence[tuple[str, str]]) -> None:
    """Render a monospaced ``key: value`` row, pipe-separated."""
    if not items:
        return
    safe_parts = [f"{html.escape(k)}: {html.escape(str(v))}" for k, v in items]
    st.markdown(
        "<div class='compass-mono'>" + " · ".join(safe_parts) + "</div>",
        unsafe_allow_html=True,
    )


# ----------------------------------------------------------- trace timeline


def render_agent_step(i: int, step: AgentStep) -> None:
    """Render a single ReAct step in the trace timeline."""
    terminal_badge = " · terminal" if step.terminal else ""
    parse_badge = "" if step.parse_ok else " · malformed"
    st.markdown(
        f"""
        <div class="compass-step">
            <h6>step {i}{terminal_badge}{parse_badge}</h6>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("**Thought**")
    st.markdown(
        f"<div class='compass-response'>{html.escape(step.thought) or '<em>(empty)</em>'}</div>",
        unsafe_allow_html=True,
    )
    st.markdown("**Action**")
    st.code(
        f'{{"tool": "{step.action_tool}", "args": {_short_json(step.action_args)} }}',
        language="json",
    )
    st.markdown("**Observation**")
    obs = step.observation or "(empty)"
    st.code(obs, language="text")


def render_agent_trace(trace: AgentTrace) -> None:
    """Render the full trace as a vertical timeline."""
    render_metadata_row(
        [
            ("steps", str(len(trace.steps))),
            ("latency_s", f"{trace.total_latency_s:.3f}"),
            ("stopped", trace.stopped_reason),
        ]
    )
    for i, step in enumerate(trace.steps, start=1):
        render_agent_step(i, step)
    st.markdown("---")
    st.markdown("**Final answer**")
    st.markdown(
        f"<div class='compass-response'>{html.escape(trace.final_answer)}</div>",
        unsafe_allow_html=True,
    )


def _short_json(obj) -> str:
    """Compact JSON rendering for single-line Action displays."""
    import json

    try:
        return json.dumps(obj, ensure_ascii=False)
    except (TypeError, ValueError):
        return str(obj)
