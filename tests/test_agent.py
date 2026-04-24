"""Tests for the agent layer: tools, parser, ReAct loop."""

from __future__ import annotations

import json
from typing import List

import pytest

from agent import (
    ReActAgent,
    ToolError,
    ToolRegistry,
    make_calculator_tool,
    make_respond_tool,
    make_search_tool,
    parse_action,
    safe_calculator,
)


# ---------------------------------------------------------------- calculator


def test_safe_calculator_basic_arithmetic() -> None:
    assert safe_calculator("1+2*3") == 7
    assert safe_calculator("(1+2)*3") == 9
    assert safe_calculator("-4 + 2") == -2
    assert safe_calculator("2**10") == 1024
    assert safe_calculator("10 / 4") == 2.5
    assert safe_calculator("10 // 3") == 3
    assert safe_calculator("10 % 3") == 1


def test_safe_calculator_rejects_dangerous_input() -> None:
    for expr in [
        "__import__('os').system('ls')",
        "open('x')",
        "1 if True else 2",
        "max(1,2)",
        "a.b",
        "[1,2]",
        "lambda: 1",
        "print(1)",
    ]:
        with pytest.raises(ToolError):
            safe_calculator(expr)


def test_safe_calculator_divide_by_zero() -> None:
    with pytest.raises(ToolError):
        safe_calculator("1/0")


# -------------------------------------------------------------- action parser


def test_parse_action_strict_json() -> None:
    text = 'Thought: I need data.\nAction: {"tool": "search", "args": {"query": "x", "k": 3}}'
    thought, tool, args, ok = parse_action(text)
    assert ok
    assert tool == "search"
    assert args == {"query": "x", "k": 3}
    assert "I need data" in thought


def test_parse_action_falls_back_on_malformed() -> None:
    text = "garbled output with no json"
    thought, tool, args, ok = parse_action(text)
    assert not ok
    assert tool == "respond"
    assert "answer" in args
    assert args["answer"]


def test_parse_action_single_quote_fix() -> None:
    text = "Thought: ok\nAction: {'tool': 'respond', 'args': {'answer': 'hi'}}"
    thought, tool, args, ok = parse_action(text)
    assert ok
    assert tool == "respond"
    assert args == {"answer": "hi"}


def test_parse_action_empty_input() -> None:
    thought, tool, args, ok = parse_action("")
    assert not ok
    assert tool == "respond"


# --------------------------------------------------------------- tool wiring


class _FakePipeline:
    """Pipeline stub for make_search_tool."""

    def __init__(self, hits):
        self._hits = hits

    def retrieve(self, query, k=5):
        return self._hits[:k]


class _FakeHit:
    def __init__(self, text: str, source: str):
        self.text = text
        self.source = source


def test_search_tool_formats_results() -> None:
    pipeline = _FakePipeline([_FakeHit("alpha", "s1"), _FakeHit("beta", "s2")])
    tool = make_search_tool(pipeline, default_k=2)
    out = tool.invoke({"query": "hi"})
    assert "[1]" in out and "[2]" in out
    assert "alpha" in out and "beta" in out
    assert "source: s1" in out


def test_search_tool_rejects_bad_k() -> None:
    tool = make_search_tool(_FakePipeline([]))
    with pytest.raises(ToolError):
        tool.invoke({"query": "hi", "k": 999})


def test_respond_tool_is_terminal() -> None:
    tool = make_respond_tool()
    assert tool.terminal is True
    assert tool.invoke({"answer": "42"}) == "42"


# -------------------------------------------------------------- react agent


class _ScriptedLLM:
    """LLM stub that returns pre-recorded outputs in order."""

    def __init__(self, outputs: List[str]) -> None:
        self._outputs = list(outputs)
        self.calls = 0

    def generate_text(self, prompt: str, *, max_tokens: int, stop):
        self.calls += 1
        if not self._outputs:
            return "Thought: done.\nAction: {\"tool\": \"respond\", \"args\": {\"answer\": \"ok\"}}"
        return self._outputs.pop(0)


def test_react_runs_search_then_respond() -> None:
    pipeline = _FakePipeline([_FakeHit("water cycle text", "src/water")])
    tools = ToolRegistry(
        [
            make_search_tool(pipeline),
            make_calculator_tool(),
            make_respond_tool(),
        ]
    )
    llm = _ScriptedLLM(
        [
            'Thought: I need info.\nAction: {"tool": "search", "args": {"query": "water"}}',
            'Thought: Done.\nAction: {"tool": "respond", "args": {"answer": "See [1]."}}',
        ]
    )
    agent = ReActAgent(llm, tools, max_steps=5)
    trace = agent.run("explain the water cycle")
    assert len(trace.steps) == 2
    assert trace.steps[0].action_tool == "search"
    assert trace.steps[1].action_tool == "respond"
    assert trace.steps[1].terminal
    assert trace.final_answer == "See [1]."
    assert trace.stopped_reason == "respond"


def test_react_handles_malformed_emission() -> None:
    tools = ToolRegistry([make_respond_tool()])
    llm = _ScriptedLLM(["this is not json at all"])
    agent = ReActAgent(llm, tools, max_steps=2)
    trace = agent.run("do something")
    # Parser falls back to respond with raw text → terminal.
    assert len(trace.steps) == 1
    assert trace.steps[0].action_tool == "respond"
    assert trace.final_answer  # non-empty


def test_react_caps_at_max_steps() -> None:
    # LLM keeps calling calculator in a loop.
    tools = ToolRegistry([make_calculator_tool(), make_respond_tool()])
    llm = _ScriptedLLM(
        ['Thought: loop.\nAction: {"tool": "calculator", "args": {"expression": "1+1"}}'] * 10
    )
    agent = ReActAgent(llm, tools, max_steps=3)
    trace = agent.run("loop forever")
    assert len(trace.steps) == 3
    assert trace.stopped_reason == "max_steps"
