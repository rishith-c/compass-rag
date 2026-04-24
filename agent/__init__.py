"""COMPASS agent layer: tools + ReAct loop.

Public surface:
    Tool, ToolRegistry, make_search_tool, make_calculator_tool, make_respond_tool
    ReActAgent, AgentTrace, AgentStep
"""

from .tools import (
    Tool,
    ToolRegistry,
    ToolError,
    make_calculator_tool,
    make_respond_tool,
    make_search_tool,
    safe_calculator,
)
from .react import (
    AgentStep,
    AgentTrace,
    ReActAgent,
    parse_action,
)

__all__ = [
    "Tool",
    "ToolError",
    "ToolRegistry",
    "make_search_tool",
    "make_calculator_tool",
    "make_respond_tool",
    "safe_calculator",
    "AgentStep",
    "AgentTrace",
    "ReActAgent",
    "parse_action",
]
