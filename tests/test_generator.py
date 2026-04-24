"""Tests for the RAG generator prompt formatting + citation parsing."""

from __future__ import annotations

from dataclasses import dataclass

from rag.generator import format_prompt, parse_citations


@dataclass(frozen=True)
class _FakeChunk:
    text: str
    source: str


def test_format_prompt_includes_context_and_markers() -> None:
    chunks = [
        _FakeChunk(text="A" * 40, source="s1"),
        _FakeChunk(text="B" * 40, source="s2"),
    ]
    prompt = format_prompt("what is it?", chunks)
    assert "<|system|>" in prompt
    assert "<|context|>" in prompt
    assert "[1]" in prompt and "[2]" in prompt
    assert "source: s1" in prompt
    assert "<|user|>what is it?<|end|>" in prompt
    # Must end with the assistant start so the LM knows to generate.
    assert prompt.endswith("<|asst|>")


def test_format_prompt_collapses_internal_newlines() -> None:
    chunk = _FakeChunk(text="first line\n\nsecond line", source="s")
    prompt = format_prompt("q", [chunk])
    # The context line should be single-line (newlines flattened).
    assert "first line\n\nsecond line" not in prompt
    assert "first line second line" in prompt


def test_parse_citations_unique_and_in_range() -> None:
    text = "See [1] and [2]. Also [2] and [5] again but only [1] matters."
    out = parse_citations(text, num_chunks=3)
    # [5] is out of range → dropped. Duplicates deduped. Order preserved.
    assert out == [1, 2]


def test_parse_citations_empty() -> None:
    assert parse_citations("no brackets here", num_chunks=5) == []
    assert parse_citations("[1] but zero chunks", num_chunks=0) == []
