"""ReAct-style agent (Yao et al. 2022).

Loop:
    1. Format tools + conversation + current query.
    2. LLM emits::
           Thought: <free text>
           Action: {"tool": "<name>", "args": {...}}
    3. Parse the action. If terminal (``respond``), return the answer.
       Otherwise execute the tool, append ``Observation: <result>`` to the
       history, and loop.

Robustness:
    Malformed LLM output shouldn't crash the agent. If parsing fails,
    :func:`parse_action` returns a synthetic ``respond`` action carrying
    the raw text. Tool errors are logged as observations and the loop
    continues; step budget caps runaway behavior.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence, Tuple

from .tools import Tool, ToolError, ToolRegistry


# ----------------------------------------------------------------- structures


@dataclass(frozen=True)
class AgentStep:
    """One iteration of the ReAct loop."""

    thought: str
    action_tool: str
    action_args: Dict[str, Any]
    observation: str
    terminal: bool = False
    parse_ok: bool = True


@dataclass(frozen=True)
class AgentTrace:
    """Full execution record for a single user query."""

    query: str
    steps: List[AgentStep]
    final_answer: str
    total_latency_s: float = 0.0
    stopped_reason: str = "respond"

    def with_step(self, step: AgentStep) -> "AgentTrace":
        return replace(self, steps=self.steps + [step])


# ----------------------------------------------------------- protocols / LLM


class _LLM(Protocol):
    """Minimal LLM interface for the agent.

    Must expose a ``generate_text(prompt, max_tokens, stop) -> str`` call
    that returns *just* the model continuation (without the prompt). The
    shim below adapts our :class:`rag.generator.RAGGenerator` to this shape.
    """

    def generate_text(self, prompt: str, *, max_tokens: int, stop: Sequence[str]) -> str:  # pragma: no cover
        ...


# -------------------------------------------------------------- prompt builder


REACT_SYSTEM = (
    "You are a careful agent. Use tools to answer the user's question.\n"
    "On each turn, write exactly two lines:\n"
    "Thought: <your reasoning>\n"
    "Action: <JSON object with keys 'tool' and 'args'>\n"
    "Valid tools are listed below. When you have the final answer, call the "
    "'respond' tool with the answer."
)


def build_react_prompt(
    user_query: str,
    tools: ToolRegistry,
    steps: Sequence[AgentStep],
) -> str:
    """Render the ReAct prompt for the next turn."""
    parts: List[str] = []
    parts.append(REACT_SYSTEM)
    parts.append("")
    parts.append("Tools:")
    parts.append(tools.format_for_prompt())
    parts.append("")
    parts.append(f"User: {user_query}")
    for step in steps:
        parts.append(f"Thought: {step.thought}")
        parts.append(
            f"Action: {json.dumps({'tool': step.action_tool, 'args': step.action_args})}"
        )
        parts.append(f"Observation: {step.observation}")
    parts.append("Thought:")
    return "\n".join(parts)


# -------------------------------------------------------------- action parser


# Thought capture: everything after "Thought:" up to "Action:" or EOS.
_THOUGHT_RE = re.compile(r"Thought:\s*(.*?)(?=\n\s*Action:|\Z)", re.DOTALL)


def _extract_balanced_json(text: str, start: int = 0) -> Optional[str]:
    r"""Return the first ``{...}`` block with balanced braces starting at or
    after ``start``, or ``None`` if no balanced block exists.

    A naive ``{.*?\}`` regex stops at the first ``}`` which breaks on nested
    objects (e.g. ``{"args": {"answer": "hi"}}``). We walk the string once,
    tracking depth, and skip braces inside string literals.
    """
    i = start
    n = len(text)
    while i < n:
        if text[i] != "{":
            i += 1
            continue
        depth = 0
        in_str = False
        escape = False
        quote_char = ""
        for j in range(i, n):
            ch = text[j]
            if in_str:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == quote_char:
                    in_str = False
                continue
            if ch in ('"', "'"):
                in_str = True
                quote_char = ch
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[i : j + 1]
        # Unbalanced — skip this opening brace and keep searching.
        i += 1
    return None


def parse_action(text: str) -> Tuple[str, str, Dict[str, Any], bool]:
    """Parse a model emission into ``(thought, tool, args, parse_ok)``.

    Robust to malformed JSON — if parsing fails, we synthesize a
    ``respond`` action carrying the raw text as the answer. This keeps the
    loop making progress instead of raising at the first ragged output.
    """
    if not isinstance(text, str) or not text.strip():
        return ("", "respond", {"answer": ""}, False)

    thought_match = _THOUGHT_RE.search(text)
    thought = thought_match.group(1).strip() if thought_match else text.strip()

    # Prefer the block that follows ``Action:`` — that's where we expect it.
    action_marker = text.find("Action:")
    if action_marker != -1:
        candidate = _extract_balanced_json(text, start=action_marker + len("Action:"))
        if candidate is not None:
            parsed = _parse_json_strict_or_lenient(candidate)
            if parsed is not None:
                return _extract_action(parsed, thought)

    # Fallback: any balanced JSON object anywhere in the text.
    candidate = _extract_balanced_json(text, start=0)
    if candidate is not None:
        parsed = _parse_json_strict_or_lenient(candidate)
        if parsed is not None:
            return _extract_action(parsed, thought)

    # Nothing parseable — treat the entire output as the final answer.
    return (thought, "respond", {"answer": text.strip()}, False)


def _parse_json_strict_or_lenient(raw: str) -> Optional[Dict[str, Any]]:
    """Try ``json.loads`` first; apply a small number of lenient fixes."""
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        pass
    # Common LLM glitch: single quotes instead of double. Only safe when there
    # are no double quotes inside to collide with.
    if '"' not in raw and "'" in raw:
        try:
            return json.loads(raw.replace("'", '"'))
        except json.JSONDecodeError:
            return None
    return None


def _extract_action(
    parsed: Dict[str, Any], thought: str
) -> Tuple[str, str, Dict[str, Any], bool]:
    tool = parsed.get("tool") or parsed.get("name") or parsed.get("action")
    args = parsed.get("args") or parsed.get("arguments") or {}
    if not isinstance(args, dict):
        args = {}
    if not isinstance(tool, str) or not tool:
        return (thought, "respond", {"answer": json.dumps(parsed)}, False)
    return (thought, tool, dict(args), True)


# ----------------------------------------------------------------- the agent


class ReActAgent:
    """Driver for the ReAct loop.

    Args:
        llm: Anything with ``generate_text(prompt, max_tokens, stop)``.
        tools: The registry of available tools. Should include a terminal
            ``respond`` tool; if not, the agent returns the last observation.
        max_steps: Hard cap on loop iterations. Prevents runaway agents.
        max_tokens_per_turn: Cap on LLM output per turn.
        on_step: Optional callback invoked after each step (for UI streaming).
    """

    def __init__(
        self,
        llm: _LLM,
        tools: ToolRegistry,
        *,
        max_steps: int = 5,
        max_tokens_per_turn: int = 256,
        on_step: Optional[Callable[[AgentStep], None]] = None,
    ) -> None:
        if max_steps <= 0:
            raise ValueError("max_steps must be positive")
        self._llm = llm
        self._tools = tools
        self._max_steps = int(max_steps)
        self._max_tokens = int(max_tokens_per_turn)
        self._on_step = on_step

    def run(self, user_query: str) -> AgentTrace:
        """Execute the ReAct loop; return the full trace."""
        if not isinstance(user_query, str) or not user_query.strip():
            raise ValueError("user_query must be a non-empty string")

        steps: List[AgentStep] = []
        final_answer: str = ""
        stopped = "max_steps"
        t0 = time.perf_counter()

        for _ in range(self._max_steps):
            prompt = build_react_prompt(user_query, self._tools, steps)
            raw = self._llm.generate_text(
                prompt,
                max_tokens=self._max_tokens,
                stop=("\nObservation:", "\nUser:"),
            )
            thought, tool_name, args, parse_ok = parse_action(raw)

            tool = self._tools.get(tool_name)
            if tool is None:
                observation = (
                    f"[error] unknown tool {tool_name!r}. "
                    f"Valid tools: {', '.join(self._tools.names())}"
                )
                terminal = False
            else:
                try:
                    observation = tool.invoke(args)
                    terminal = tool.terminal
                except ToolError as err:
                    observation = f"[error] {err}"
                    terminal = False

            step = AgentStep(
                thought=thought,
                action_tool=tool_name,
                action_args=args,
                observation=observation,
                terminal=terminal,
                parse_ok=parse_ok,
            )
            steps.append(step)
            if self._on_step is not None:
                try:
                    self._on_step(step)
                except Exception:  # noqa: BLE001 — UI callbacks shouldn't kill the run
                    pass

            if terminal:
                final_answer = observation
                stopped = tool_name
                break
        else:
            # max_steps hit; synthesize an answer from the last observation.
            final_answer = steps[-1].observation if steps else ""

        latency = time.perf_counter() - t0
        return AgentTrace(
            query=user_query,
            steps=steps,
            final_answer=final_answer,
            total_latency_s=float(latency),
            stopped_reason=stopped,
        )
