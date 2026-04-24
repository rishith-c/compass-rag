"""Document chunking utilities.

Two strategies are supported:

- :func:`chunk_by_paragraphs`: split on blank lines, merging short fragments
  upward so every chunk is at least ``MIN_CHARS`` characters (unless the input
  itself is shorter). This preserves semantic boundaries (paragraphs) and is
  the default for prose documents.

- :func:`chunk_by_tokens`: fixed-width sliding window over tokens with overlap.
  Useful when the downstream model has a hard token budget (e.g. the embed
  model's ``max_seq_len``).

Both return a list of ``Chunk`` dataclasses carrying source + offsets so the
retriever can highlight the exact span at query time. Chunks are immutable.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Protocol

__all__ = [
    "Chunk",
    "chunk_by_paragraphs",
    "chunk_by_tokens",
]

# Lower bound for paragraph chunking. Very short chunks produce noisy BM25
# statistics and hurt embedding quality (the model can't learn much from 10
# tokens). 200 chars (~40 tokens) is a practical floor for prose retrieval.
MIN_CHARS: int = 200


@dataclass(frozen=True)
class Chunk:
    """A slice of a source document.

    Attributes:
        text: The chunk's text content.
        source: Opaque document identifier (filename, URL, doc_id, ...).
        chunk_idx: 0-based position of this chunk within its source.
        char_start: Offset of ``text[0]`` inside the original source string.
        char_end: Exclusive offset of the end of the chunk.
    """

    text: str
    source: str
    chunk_idx: int
    char_start: int
    char_end: int

    def __post_init__(self) -> None:  # type: ignore[override]
        if self.char_start < 0 or self.char_end < self.char_start:
            raise ValueError(
                f"invalid offsets: char_start={self.char_start}, char_end={self.char_end}"
            )
        if self.chunk_idx < 0:
            raise ValueError(f"chunk_idx must be >= 0, got {self.chunk_idx}")


class _Tokenizer(Protocol):
    """Minimal tokenizer interface used by :func:`chunk_by_tokens`."""

    def encode(self, text: str) -> List[int]:  # pragma: no cover - protocol
        ...

    def decode(self, ids: List[int]) -> str:  # pragma: no cover - protocol
        ...


def _find_paragraph_spans(text: str) -> List[tuple[int, int]]:
    """Return ``(start, end)`` offsets for each paragraph (split on \\n\\n+).

    Offsets reference the original ``text`` so the caller can reconstruct
    absolute spans. Empty paragraphs are skipped.
    """
    spans: List[tuple[int, int]] = []
    n = len(text)
    i = 0
    while i < n:
        # Skip leading whitespace/blank lines between paragraphs.
        while i < n and text[i] in ("\n", "\r", "\t", " ") and _is_blank_run(text, i):
            i += 1
        if i >= n:
            break
        start = i
        # Walk until we see a blank-line separator (double newline) or EOF.
        while i < n:
            if text[i] == "\n" and i + 1 < n and text[i + 1] == "\n":
                break
            i += 1
        end = i
        # Trim trailing whitespace from the paragraph.
        while end > start and text[end - 1] in (" ", "\t", "\n", "\r"):
            end -= 1
        if end > start:
            spans.append((start, end))
        # Advance past the blank-line run.
        while i < n and text[i] in ("\n", "\r"):
            i += 1
    return spans


def _is_blank_run(text: str, i: int) -> bool:
    """Heuristic: only treat whitespace at ``i`` as skippable if it's part of
    a run that separates paragraphs (double newline nearby)."""
    # We want to skip runs of whitespace that include at least one '\n\n' or
    # are leading/trailing the string. Otherwise a single space inside a
    # paragraph would be eaten.
    j = i
    n = len(text)
    saw_double_newline = False
    while j < n and text[j] in (" ", "\t", "\n", "\r"):
        if text[j] == "\n" and j + 1 < n and text[j + 1] == "\n":
            saw_double_newline = True
        j += 1
    return saw_double_newline or i == 0 or j == n


def chunk_by_paragraphs(
    text: str,
    max_chars: int = 800,
    source: str = "",
    min_chars: int = MIN_CHARS,
) -> List[Chunk]:
    """Split ``text`` into paragraph-aligned chunks.

    Merging rule: iterate paragraphs in order; append the next paragraph to the
    current buffer until adding one more would exceed ``max_chars``. Flush the
    buffer as a chunk, then start a new one. Very short buffers are still
    merged forward so that ``len(chunk.text) >= min_chars`` whenever possible.

    Args:
        text: Raw document text.
        max_chars: Soft upper bound on chunk length. A single paragraph longer
            than this is emitted as-is (we don't split mid-sentence here —
            use :func:`chunk_by_tokens` for strict bounds).
        source: Identifier for the document; copied into each ``Chunk``.
        min_chars: Floor for chunk length. Ignored for the final chunk and
            for inputs shorter than ``min_chars``.

    Returns:
        List of ``Chunk`` objects in document order.
    """
    if max_chars <= 0:
        raise ValueError(f"max_chars must be positive, got {max_chars}")
    if min_chars < 0:
        raise ValueError(f"min_chars must be >= 0, got {min_chars}")

    spans = _find_paragraph_spans(text)
    if not spans:
        return []

    chunks: List[Chunk] = []
    buf_start: int = spans[0][0]
    buf_end: int = spans[0][0]  # Exclusive. Grows as we append paragraphs.
    chunk_idx = 0

    def _flush(end: int) -> None:
        nonlocal chunk_idx, buf_start, buf_end
        if end <= buf_start:
            return
        chunk_text = text[buf_start:end]
        chunks.append(
            Chunk(
                text=chunk_text,
                source=source,
                chunk_idx=chunk_idx,
                char_start=buf_start,
                char_end=end,
            )
        )
        chunk_idx += 1
        buf_start = end
        buf_end = end

    for p_start, p_end in spans:
        # Size if we append this paragraph (including an interleaving "\n\n").
        joined_end = p_end
        current_len = buf_end - buf_start
        # Separator between existing buffer and this paragraph, if any.
        sep_len = 2 if current_len > 0 else 0
        para_len = p_end - p_start
        projected = current_len + sep_len + para_len

        if current_len == 0:
            # Empty buffer — always accept the paragraph.
            buf_start = p_start
            buf_end = p_end
            continue

        if projected <= max_chars:
            # Fits; extend the buffer through this paragraph.
            buf_end = joined_end
            continue

        # Doesn't fit. Decide whether to flush.
        if current_len >= min_chars:
            _flush(buf_end)
            buf_start = p_start
            buf_end = p_end
        else:
            # Buffer is below the floor — keep merging even if we blow past
            # max_chars. Correctness > size bound for tiny leading paragraphs.
            buf_end = joined_end

    # Trailing flush. We don't enforce min_chars here because the tail may be
    # genuinely short and merging backward would reorder chunks.
    if buf_end > buf_start:
        _flush(buf_end)

    return chunks


def chunk_by_tokens(
    text: str,
    tokenizer: _Tokenizer,
    max_tokens: int = 128,
    overlap: int = 16,
    source: str = "",
) -> List[Chunk]:
    """Sliding-window chunking at the token level.

    The tokenizer must provide ``encode``/``decode``. Offsets in the returned
    chunks are *approximate* — we locate each decoded chunk inside ``text``
    via a substring scan because not all tokenizers expose offset mappings.
    When the decoded text cannot be found (e.g. the tokenizer is lossy), the
    offsets fall back to ``(0, len(text))`` and callers should treat them as
    best-effort.

    Args:
        text: Raw document text.
        tokenizer: Any object with ``encode(str) -> list[int]`` and
            ``decode(list[int]) -> str``.
        max_tokens: Window size in tokens.
        overlap: Number of tokens to retain from the previous window at the
            start of the next. Must be < ``max_tokens``.
        source: Identifier copied into each ``Chunk``.
    """
    if max_tokens <= 0:
        raise ValueError(f"max_tokens must be positive, got {max_tokens}")
    if overlap < 0 or overlap >= max_tokens:
        raise ValueError(
            f"overlap must be in [0, max_tokens); got overlap={overlap}, max_tokens={max_tokens}"
        )

    ids = tokenizer.encode(text)
    if not ids:
        return []

    step = max_tokens - overlap
    chunks: List[Chunk] = []
    search_cursor = 0  # Where to start locating the next decoded chunk.
    chunk_idx = 0

    for start in range(0, len(ids), step):
        window = ids[start : start + max_tokens]
        if not window:
            break
        decoded = tokenizer.decode(window)
        char_start, char_end = _locate(text, decoded, search_cursor)
        chunks.append(
            Chunk(
                text=decoded,
                source=source,
                chunk_idx=chunk_idx,
                char_start=char_start,
                char_end=char_end,
            )
        )
        chunk_idx += 1
        # Advance the search cursor past the current window's start so the
        # next chunk finds its own occurrence rather than re-matching this one.
        if char_end > search_cursor:
            search_cursor = max(char_start + 1, search_cursor)
        if start + max_tokens >= len(ids):
            break

    return chunks


def _locate(text: str, decoded: str, cursor: int) -> tuple[int, int]:
    """Best-effort locate ``decoded`` inside ``text`` starting at ``cursor``.

    Tokenizers sometimes emit normalized whitespace that doesn't match the
    source byte-for-byte. We first try a direct substring search; if that
    fails, fall back to ``(0, len(text))`` so the caller still has a chunk.
    """
    if not decoded:
        return (cursor, cursor)
    idx = text.find(decoded, cursor)
    if idx == -1:
        # Retry from the start (the window might overlap with an earlier match).
        idx = text.find(decoded)
    if idx == -1:
        return (0, len(text))
    return (idx, idx + len(decoded))
