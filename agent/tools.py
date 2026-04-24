"""Tool abstractions for the ReAct agent.

A :class:`Tool` is a frozen dataclass carrying a name, human description,
JSON-schema-ish parameters, and a callable. The :class:`ToolRegistry` owns
a dict of tools and knows how to format them for an LLM prompt.

Three built-in factories are provided:

- :func:`make_search_tool`    — wraps a retrieval pipeline
- :func:`make_calculator_tool` — uses :func:`safe_calculator` for arithmetic
- :func:`make_respond_tool`   — terminal action; the returned string is the
                                 agent's final answer to the user.

Security:
    The calculator must NEVER call Python's built-in ``eval`` with
    ``__builtins__``. We parse the expression with the ``ast`` module and
    whitelist node types. Anything else (attribute access, names, imports)
    raises :class:`ToolError`.
"""

from __future__ import annotations

import ast
import json
import operator
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Protocol, Sequence, Tuple


# ------------------------------------------------------------------- errors


class ToolError(Exception):
    """Raised when a tool fails or receives invalid arguments."""


# --------------------------------------------------------------------- tool


@dataclass(frozen=True)
class Tool:
    """An agent tool.

    Attributes:
        name: Short identifier the LLM uses in its ``Action`` JSON.
        description: One-line description shown in the tool-listing prompt.
        parameters: Minimal JSON-schema-style dict describing arguments.
            Keys should be argument names; values are dicts with ``type``
            and ``description`` (``required`` is supported at the top level).
        fn: The callable invoked with ``**args``. Should return a string
            (which becomes the ``Observation``) or raise :class:`ToolError`.
        terminal: True for tools that end the ReAct loop (e.g. ``respond``).
    """

    name: str
    description: str
    parameters: Mapping[str, Any]
    fn: Callable[..., str]
    terminal: bool = False

    def spec(self) -> Dict[str, Any]:
        """JSON-serializable schema for prompting the LLM."""
        return {
            "name": self.name,
            "description": self.description,
            "parameters": dict(self.parameters),
            "terminal": bool(self.terminal),
        }

    def invoke(self, args: Mapping[str, Any]) -> str:
        """Call the underlying function with ``args``; wrap exceptions."""
        try:
            out = self.fn(**dict(args))
        except ToolError:
            raise
        except TypeError as e:
            raise ToolError(f"{self.name}: invalid arguments ({e})") from e
        except Exception as e:  # noqa: BLE001 — we want to surface any failure
            raise ToolError(f"{self.name}: {type(e).__name__}: {e}") from e
        if out is None:
            return ""
        return str(out)


# -------------------------------------------------------------- tool registry


class ToolRegistry:
    """A named collection of tools."""

    def __init__(self, tools: Sequence[Tool] = ()) -> None:
        self._tools: Dict[str, Tool] = {}
        for tool in tools:
            self.register(tool)

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"tool {tool.name!r} already registered")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Optional[Tool]:
        return self._tools.get(name)

    def names(self) -> List[str]:
        return list(self._tools.keys())

    def __iter__(self):
        return iter(self._tools.values())

    def __len__(self) -> int:
        return len(self._tools)

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    def specs(self) -> List[Dict[str, Any]]:
        return [t.spec() for t in self._tools.values()]

    def format_for_prompt(self) -> str:
        """Render the tool spec as a JSON block for the LLM prompt."""
        return json.dumps(self.specs(), indent=2)


# ----------------------------------------------------------- safe calculator


# Whitelist of AST nodes + operators. Anything outside this set is rejected.
_ALLOWED_BINOPS: Dict[type, Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_ALLOWED_UNARYOPS: Dict[type, Callable[[Any], Any]] = {
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def safe_calculator(expression: str) -> float:
    """Evaluate an arithmetic expression without exposing Python globals.

    Supports: numeric literals, ``+ - * / // % **``, parentheses, unary
    ``+``/``-``. Rejects everything else (names, attribute access, calls,
    subscripts, imports, …).

    Raises :class:`ToolError` on any unsupported syntax.
    """
    if not isinstance(expression, str):
        raise ToolError("expression must be a string")
    expr = expression.strip()
    if not expr:
        raise ToolError("expression must be non-empty")
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as e:
        raise ToolError(f"syntax error: {e.msg}") from e

    def _eval(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float)):
                return node.value
            raise ToolError(f"unsupported constant: {type(node.value).__name__}")
        if isinstance(node, ast.BinOp):
            op_type = type(node.op)
            if op_type not in _ALLOWED_BINOPS:
                raise ToolError(f"operator {op_type.__name__} is not allowed")
            left = _eval(node.left)
            right = _eval(node.right)
            try:
                return _ALLOWED_BINOPS[op_type](left, right)
            except ZeroDivisionError as e:
                raise ToolError("division by zero") from e
            except OverflowError as e:
                raise ToolError("numerical overflow") from e
        if isinstance(node, ast.UnaryOp):
            op_type = type(node.op)
            if op_type not in _ALLOWED_UNARYOPS:
                raise ToolError(f"unary op {op_type.__name__} is not allowed")
            return _ALLOWED_UNARYOPS[op_type](_eval(node.operand))
        # Everything else is forbidden.
        raise ToolError(f"disallowed node in expression: {type(node).__name__}")

    return float(_eval(tree))


# ------------------------------------------------------------ tool factories


class _SearchablePipeline(Protocol):
    """Anything with ``retrieve(query, k) -> List[result]`` works.

    ``result`` must expose at least ``.text`` and ``.source`` (as
    :class:`retrieval.RetrievalResult` does) for our formatter.
    """

    def retrieve(self, query: str, k: int) -> Any:  # pragma: no cover - protocol
        ...


def make_search_tool(
    pipeline: _SearchablePipeline,
    *,
    default_k: int = 5,
    max_k: int = 20,
    chunk_preview: int = 300,
) -> Tool:
    """Return a ``search`` tool wrapping a retrieval pipeline.

    The tool formats hits as a numbered, single-line-per-chunk block —
    shallow enough for the LM to parse, with the source appended so the
    agent can cite it.
    """

    def _search(query: str, k: int = default_k) -> str:
        if not isinstance(query, str) or not query.strip():
            raise ToolError("search: 'query' must be a non-empty string")
        k = int(k)
        if k < 1 or k > max_k:
            raise ToolError(f"search: 'k' must be in [1, {max_k}]")
        hits = pipeline.retrieve(query, k=k)
        if not hits:
            return "No results."
        lines: List[str] = [f"Top {len(hits)} results for: {query!r}"]
        for i, hit in enumerate(hits, start=1):
            text = " ".join(str(getattr(hit, "text", "")).split())
            if len(text) > chunk_preview:
                text = text[: chunk_preview - 1] + "…"
            source = getattr(hit, "source", "")
            lines.append(f"[{i}] {text} (source: {source})")
        return "\n".join(lines)

    return Tool(
        name="search",
        description="Search the document corpus and return the top-k chunks.",
        parameters={
            "query": {"type": "string", "description": "The search query."},
            "k": {
                "type": "integer",
                "description": f"Number of chunks to return (1..{max_k}).",
                "default": default_k,
            },
            "required": ["query"],
        },
        fn=_search,
    )


def make_calculator_tool() -> Tool:
    """Return a safe arithmetic calculator tool."""

    def _calc(expression: str) -> str:
        result = safe_calculator(expression)
        # Integers stay integer-shaped; floats print with repr precision.
        if float(result).is_integer():
            return str(int(result))
        return repr(result)

    return Tool(
        name="calculator",
        description="Evaluate an arithmetic expression (numbers, + - * / ** % //).",
        parameters={
            "expression": {
                "type": "string",
                "description": "The arithmetic expression to evaluate.",
            },
            "required": ["expression"],
        },
        fn=_calc,
    )


def make_respond_tool() -> Tool:
    """Return a terminal ``respond`` tool that the agent uses to finish."""

    def _respond(answer: str) -> str:
        if not isinstance(answer, str):
            raise ToolError("respond: 'answer' must be a string")
        return answer

    return Tool(
        name="respond",
        description="Return the final answer to the user and end the loop.",
        parameters={
            "answer": {
                "type": "string",
                "description": "The final answer to the user.",
            },
            "required": ["answer"],
        },
        fn=_respond,
        terminal=True,
    )


def default_registry(search_pipeline: Optional[_SearchablePipeline] = None) -> ToolRegistry:
    """Build a :class:`ToolRegistry` with calculator, respond, and optionally search."""
    tools: List[Tool] = [make_calculator_tool(), make_respond_tool()]
    if search_pipeline is not None:
        tools.insert(0, make_search_tool(search_pipeline))
    return ToolRegistry(tools)
