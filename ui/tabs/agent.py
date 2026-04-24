"""Tab 2: Agent mode.

The agent runs the ReAct loop with access to three tools: ``search``,
``calculator``, ``respond``. Each step emits a Thought / Action / Observation
triple; we render them as a vertical timeline. Replay-friendly: the trace
persists in session state so re-clicking around tabs doesn't wipe it.
"""

from __future__ import annotations

import streamlit as st

from .. import components, state as ui_state


def render() -> None:
    """Entry point for the Agent tab."""
    ctx = ui_state.get_context()
    if ctx is None:
        st.warning(
            "Index artifacts not found. Run `compass index build` first."
        )
        return

    st.subheader("Agent mode")
    st.caption(
        "The ReAct agent decides which tools to call. Tools: "
        "`search` (the document corpus), `calculator`, `respond`."
    )

    query = st.text_input(
        "Task",
        key="agent_query",
        placeholder=(
            "Summarize what the corpus says about climate change, and compute "
            "0.07 * 1200."
        ),
    )
    col_run, col_reset, _ = st.columns([1, 1, 3])
    run_clicked = col_run.button("Run agent", use_container_width=True)
    if col_reset.button("Reset", use_container_width=True):
        ui_state.reset_agent_trace()
        st.rerun()

    if run_clicked:
        if not query.strip():
            st.warning("Enter a task first.")
            return
        with st.spinner("Agent is thinking…"):
            trace = ctx.agent.run(query)
        ui_state.set_agent_trace(trace)

    trace = ui_state.get_agent_trace()
    if trace is None:
        st.info("Run the agent to see its reasoning trace.")
        return
    components.render_agent_trace(trace)
