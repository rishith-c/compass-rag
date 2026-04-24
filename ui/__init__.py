"""COMPASS Streamlit UI package.

Modules are kept small (<300 lines each) and composable:

    theme       — color palette + CSS overrides
    state       — one-shot loaders cached via st.cache_resource
    components  — reusable widgets (citation chips, trace timeline, …)
    tabs/       — one file per tab in the main app
"""

from . import theme, state, components

__all__ = ["theme", "state", "components"]
