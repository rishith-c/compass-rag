"""Chunking tests."""

from __future__ import annotations

from typing import List

import pytest

from retrieval.chunking import Chunk, chunk_by_paragraphs, chunk_by_tokens


class _WhitespaceTokenizer:
    """Minimal tokenizer for the token-chunk tests."""

    def encode(self, text: str) -> List[int]:
        # Use the string's own whitespace split as "token ids" via enumeration;
        # we only need len() and decode() to roundtrip.
        self._last = text.split()
        return list(range(len(self._last)))

    def decode(self, ids: List[int]) -> str:
        # Decoding back uses the tokens we saw on the most recent encode call.
        return " ".join(self._last[i] for i in ids)


def test_five_paragraphs_produce_at_most_five_chunks() -> None:
    # Each paragraph ~300 chars, so they fit individually within max_chars=800
    # and the chunker shouldn't merge unnecessarily. But it will merge to hit
    # min_chars=200 first, so the count should be <= 5.
    paras = [("lorem ipsum " * 25).strip() for _ in range(5)]
    text = "\n\n".join(paras)
    chunks = chunk_by_paragraphs(text, max_chars=800, source="doc.md")

    assert 1 <= len(chunks) <= 5
    for c in chunks[:-1]:  # tail may be short if input length forces it
        assert len(c.text) >= 200, f"chunk under min_chars: len={len(c.text)}"
    # Every chunk should carry the source and a valid index.
    for i, c in enumerate(chunks):
        assert c.source == "doc.md"
        assert c.chunk_idx == i


def test_short_input_produces_one_short_chunk() -> None:
    text = "too short"
    chunks = chunk_by_paragraphs(text, max_chars=800)
    assert len(chunks) == 1
    assert chunks[0].text == "too short"


def test_offsets_are_valid_substring() -> None:
    text = (
        "First paragraph here, long enough to survive. " * 5
        + "\n\n"
        + "Second paragraph follows with different content. " * 5
    )
    chunks = chunk_by_paragraphs(text, max_chars=400)
    for c in chunks:
        # The chunk text should appear at the declared offsets.
        assert text[c.char_start : c.char_end] == c.text


def test_max_chars_is_respected_for_normal_paragraphs() -> None:
    paras = [("x " * 100).strip() for _ in range(4)]  # 199 chars each
    text = "\n\n".join(paras)
    chunks = chunk_by_paragraphs(text, max_chars=400)
    # Two ~199-char paragraphs can merge (~400 with sep) but adding a third
    # would blow the budget — so we expect at least two chunks.
    assert len(chunks) >= 2
    for c in chunks:
        # Allow a small slack for separator overhead; never more than max_chars + 2.
        assert len(c.text) <= 402


def test_empty_text_returns_empty() -> None:
    assert chunk_by_paragraphs("", max_chars=800) == []
    assert chunk_by_paragraphs("   \n\n  ", max_chars=800) == []


def test_chunk_by_tokens_basic() -> None:
    tok = _WhitespaceTokenizer()
    text = " ".join(f"w{i}" for i in range(100))
    chunks = chunk_by_tokens(text, tokenizer=tok, max_tokens=20, overlap=5, source="doc")

    assert len(chunks) >= 5
    assert chunks[0].source == "doc"
    assert chunks[0].chunk_idx == 0
    # Overlap means consecutive chunks share tokens — the second chunk should
    # start at the 16th word (step = max_tokens - overlap = 15).
    assert chunks[1].text.split()[0] == "w15"


def test_chunk_by_tokens_overlap_guard() -> None:
    tok = _WhitespaceTokenizer()
    with pytest.raises(ValueError, match="overlap"):
        chunk_by_tokens("foo bar baz", tok, max_tokens=4, overlap=4)


def test_chunk_rejects_invalid_offsets() -> None:
    with pytest.raises(ValueError):
        Chunk(text="x", source="", chunk_idx=0, char_start=10, char_end=5)
    with pytest.raises(ValueError):
        Chunk(text="x", source="", chunk_idx=-1, char_start=0, char_end=1)


def test_chunk_is_frozen() -> None:
    c = Chunk(text="x", source="", chunk_idx=0, char_start=0, char_end=1)
    with pytest.raises(Exception):
        c.text = "y"  # type: ignore[misc]
