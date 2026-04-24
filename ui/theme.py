"""COMPASS UI theme: dark teal + cream, serif for responses, mono for metadata.

The palette aims for an academic-library feel — high-contrast but warm,
typography that rewards long-form reading, and sparse accent colors.
"""

from __future__ import annotations

from typing import Final

# ---------------------------------------------------------------- palette
# All colors are picked from a 24-stop ramp so they compose cleanly in charts.
INK: Final[str] = "#0E2A2B"       # near-black teal (body)
MIDNIGHT: Final[str] = "#14393B"   # primary dark surface
SLATE: Final[str] = "#1F4F52"      # secondary surface
TEAL: Final[str] = "#2F8F89"       # accent, links, chips
FOG: Final[str] = "#B9C6C0"        # muted border
CREAM: Final[str] = "#F4EEDC"      # text on dark surface
PARCHMENT: Final[str] = "#E9DEC2"  # card backgrounds
EMBER: Final[str] = "#C96A3A"      # warning / citation highlight
MOSS: Final[str] = "#6B8F3B"       # success / positive delta


CUSTOM_CSS: Final[str] = f"""
<style>
    :root {{
        --compass-ink: {INK};
        --compass-midnight: {MIDNIGHT};
        --compass-slate: {SLATE};
        --compass-teal: {TEAL};
        --compass-fog: {FOG};
        --compass-cream: {CREAM};
        --compass-parchment: {PARCHMENT};
        --compass-ember: {EMBER};
        --compass-moss: {MOSS};
    }}

    .stApp {{
        background: var(--compass-ink);
        color: var(--compass-cream);
    }}

    /* Serif family for the main response area */
    .compass-response, .compass-response * {{
        font-family: "Iowan Old Style", "Cambria", Georgia, serif;
        font-size: 1.05rem;
        line-height: 1.55;
    }}

    /* Monospace for metadata */
    .compass-mono {{
        font-family: "JetBrains Mono", "SF Mono", Menlo, Consolas, monospace;
        color: var(--compass-fog);
        font-size: 0.82rem;
    }}

    /* Citation pills */
    .compass-cite {{
        display: inline-block;
        padding: 1px 6px;
        margin: 0 2px;
        border-radius: 4px;
        background: var(--compass-teal);
        color: var(--compass-cream);
        font-family: "JetBrains Mono", monospace;
        font-size: 0.80rem;
        cursor: pointer;
        border: 1px solid rgba(255,255,255,0.08);
    }}
    .compass-cite:hover {{
        background: var(--compass-ember);
    }}

    /* Chunk cards */
    .compass-chunk {{
        background: var(--compass-slate);
        border: 1px solid var(--compass-fog);
        border-left: 4px solid var(--compass-teal);
        border-radius: 6px;
        padding: 12px 14px;
        margin-bottom: 10px;
    }}
    .compass-chunk.highlight {{
        border-left-color: var(--compass-ember);
        background: var(--compass-midnight);
    }}
    .compass-chunk h5 {{
        color: var(--compass-cream);
        margin: 0 0 6px 0;
        font-family: "Iowan Old Style", Georgia, serif;
    }}
    .compass-chunk p {{
        margin: 0;
        color: var(--compass-parchment);
    }}

    /* Trace timeline */
    .compass-step {{
        border-left: 3px solid var(--compass-teal);
        padding: 8px 0 8px 14px;
        margin-bottom: 14px;
    }}
    .compass-step h6 {{
        color: var(--compass-ember);
        margin: 0 0 4px 0;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        font-size: 0.72rem;
        font-family: "JetBrains Mono", monospace;
    }}
    .compass-step pre {{
        background: var(--compass-midnight);
        color: var(--compass-parchment);
        padding: 8px 10px;
        border-radius: 4px;
        font-size: 0.82rem;
        overflow-x: auto;
    }}

    /* Primary Streamlit buttons */
    .stButton button {{
        background: var(--compass-teal);
        color: var(--compass-cream);
        border: 1px solid var(--compass-fog);
        font-family: "JetBrains Mono", monospace;
    }}
    .stButton button:hover {{
        background: var(--compass-ember);
        border-color: var(--compass-cream);
    }}

    /* Page headings */
    h1, h2, h3 {{
        font-family: "Iowan Old Style", Georgia, serif;
        color: var(--compass-cream);
    }}

    /* Subdue Streamlit default tab lines */
    div[data-baseweb="tab-list"] button[role="tab"] {{
        color: var(--compass-fog);
    }}
    div[data-baseweb="tab-list"] button[role="tab"][aria-selected="true"] {{
        color: var(--compass-cream);
        border-bottom: 2px solid var(--compass-ember);
    }}
</style>
"""


def inject() -> None:
    """Apply theme CSS. Call once at the top of the Streamlit app."""
    import streamlit as st

    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
