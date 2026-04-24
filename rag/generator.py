"""RAG generator.

Wraps a chat-style LM with:
- prompt formatting (system + context + user)
- token sampling (temperature / top-k)
- streaming (yield tokens as they come)
- citation parsing (``[1]``, ``[2]`` markers in output)

The generator is intentionally decoupled from any specific LM — callers can
pass the tiny :class:`rag.model.RAGChatModel`, a larger checkpoint, or any
object that exposes ``forward(input_ids) -> logits``.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Iterator, List, Optional, Protocol, Sequence

import torch

from retrieval import Chunk as RetrievalChunk

from .config import CHAT_SPECIALS, RAGChatConfig
from .tokenizer import RAGTokenizer


# Regex used to find citation markers in generated text. We accept any
# non-negative integer inside square brackets, so both ``[1]`` and ``[12]``
# parse. Escaping is light — the surrounding text can be arbitrary.
CITATION_RE = re.compile(r"\[(\d+)\]")


class _ChunkLike(Protocol):
    """Anything with ``text`` and ``source`` attributes can be a chunk here."""

    text: str
    source: str


@dataclass(frozen=True)
class GenerationResult:
    """Immutable record returned by :meth:`RAGGenerator.generate`.

    Attributes:
        answer: The generated answer, with citation markers preserved.
        cited_chunk_ids: 1-indexed citation markers that appear in ``answer``,
            mapped back to the caller-provided chunk indices (also 1-indexed).
            Duplicates are dropped; order follows first appearance.
        token_count: Number of output tokens the model produced (excluding the
            prompt).
        latency_s: Wall-clock time the generation loop took.
        prompt_token_count: Number of prompt tokens fed into the model.
        stopped_reason: Why generation halted — one of ``"end_token"``,
            ``"max_tokens"``, or ``"eos"``.
    """

    answer: str
    cited_chunk_ids: List[int]
    token_count: int
    latency_s: float
    prompt_token_count: int = 0
    stopped_reason: str = "end_token"


# ------------------------------------------------------------------ formatter


def format_prompt(
    query: str,
    context_chunks: Sequence[_ChunkLike],
    *,
    system_prompt: Optional[str] = None,
) -> str:
    """Render the RAG chat prompt as a single string.

    Template::

        <|system|>{system}<|end|>
        <|context|>
        [1] {c1.text} (source: {c1.source})
        [2] {c2.text} (source: {c2.source})
        ...
        <|end|>
        <|user|>{query}<|end|><|asst|>

    Context markers are 1-indexed so they match natural citation language.
    """
    sys = (
        system_prompt
        if system_prompt is not None
        else (
            "Answer the user's question using the provided context. "
            "Cite sources by chunk number, e.g. [1] [2]."
        )
    )
    lines: List[str] = [f"<|system|>{sys}<|end|>"]
    if context_chunks:
        ctx_lines = ["<|context|>"]
        for i, chunk in enumerate(context_chunks, start=1):
            # Strip internal newlines in chunk text so each citation is one line.
            body = " ".join(chunk.text.split())
            ctx_lines.append(f"[{i}] {body} (source: {chunk.source})")
        ctx_lines.append("<|end|>")
        lines.append("\n".join(ctx_lines))
    lines.append(f"<|user|>{query}<|end|><|asst|>")
    return "\n".join(lines)


def parse_citations(
    text: str,
    num_chunks: int,
) -> List[int]:
    """Extract 1-indexed citation markers from ``text``, clamped to ``num_chunks``.

    Returns unique markers in first-appearance order. Out-of-range markers
    (e.g. ``[7]`` when only 5 chunks were provided) are dropped because they
    can't be linked back to a source.
    """
    if num_chunks <= 0:
        return []
    seen: List[int] = []
    seen_set: set[int] = set()
    for match in CITATION_RE.finditer(text):
        marker = int(match.group(1))
        if marker < 1 or marker > num_chunks:
            continue
        if marker in seen_set:
            continue
        seen_set.add(marker)
        seen.append(marker)
    return seen


# ------------------------------------------------------------------ generator


class _ChatLM(Protocol):
    """Minimal LM interface consumed by :class:`RAGGenerator`."""

    def __call__(self, input_ids: torch.Tensor) -> torch.Tensor:  # pragma: no cover
        ...

    cfg: RAGChatConfig


class RAGGenerator:
    """Formats a RAG prompt, samples an answer, and parses citations."""

    def __init__(
        self,
        model: _ChatLM,
        tokenizer: RAGTokenizer,
        *,
        device: Optional[str] = None,
        temperature: float = 0.8,
        top_k: int = 40,
        system_prompt: Optional[str] = None,
    ) -> None:
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self._model = model  # type: ignore[assignment]
        self._tokenizer = tokenizer
        self._device = device
        self._temperature = float(temperature)
        self._top_k = int(top_k)
        self._system_prompt = system_prompt

        if hasattr(model, "to"):
            model.to(device)  # type: ignore[attr-defined]
        if hasattr(model, "eval"):
            model.eval()  # type: ignore[attr-defined]

    # ------------------------------------------------------------------ core
    @torch.no_grad()
    def generate(
        self,
        query: str,
        context_chunks: Sequence[_ChunkLike],
        max_tokens: int = 256,
        *,
        stream: Optional[Callable[[str], None]] = None,
    ) -> GenerationResult:
        """Generate an answer conditioned on the retrieved context.

        Args:
            query: The user question.
            context_chunks: Chunks to put into the context window, 1-indexed
                when cited.
            max_tokens: Cap on new tokens (prompt tokens are excluded).
            stream: Optional callback invoked with each decoded *piece* of
                text — useful for streaming UIs. Does not affect the final
                return value.
        """
        if max_tokens <= 0:
            raise ValueError(f"max_tokens must be positive, got {max_tokens}")

        prompt = format_prompt(
            query, context_chunks, system_prompt=self._system_prompt
        )
        prompt_ids = self._tokenizer.encode(prompt)
        if not prompt_ids:
            raise ValueError("tokenizer returned no ids for the prompt")

        max_ctx = self._model.cfg.max_seq_len
        if len(prompt_ids) >= max_ctx:
            # Hard truncate — rare with a short corpus but keeps the model
            # within its learned position range.
            prompt_ids = prompt_ids[-(max_ctx - 1) :]

        generated: List[int] = []
        decoded_so_far = ""
        stopped = "max_tokens"
        t0 = time.perf_counter()

        for _ in range(max_tokens):
            ids = prompt_ids + generated
            if len(ids) >= max_ctx:
                # Keep the most recent context — truncating from the front is
                # lossy but safer than exceeding the model's position range.
                ids = ids[-(max_ctx - 1) :]

            input_tensor = torch.tensor(ids, dtype=torch.long, device=self._device).unsqueeze(0)
            logits = self._model(input_tensor)  # type: ignore[operator]
            next_logits = logits[0, -1, :]
            next_id = self._sample(next_logits)
            generated.append(int(next_id))

            # Streaming hook: emit whatever is new since the last callback.
            if stream is not None:
                full = self._tokenizer.decode(generated, skip_special=True)
                new = full[len(decoded_so_far) :]
                if new:
                    stream(new)
                    decoded_so_far = full

            if int(next_id) == self._tokenizer.end_id:
                stopped = "end_token"
                break

        latency = time.perf_counter() - t0
        answer = self._tokenizer.decode(generated, skip_special=True).strip()
        citations = parse_citations(answer, num_chunks=len(context_chunks))
        return GenerationResult(
            answer=answer,
            cited_chunk_ids=citations,
            token_count=len(generated),
            latency_s=float(latency),
            prompt_token_count=len(prompt_ids),
            stopped_reason=stopped,
        )

    def stream(
        self,
        query: str,
        context_chunks: Sequence[_ChunkLike],
        max_tokens: int = 256,
    ) -> Iterator[str]:
        """Stream decoded pieces as the model generates.

        This is a generator wrapper around :meth:`generate` that uses a
        bounded queue — suitable for Streamlit-style UIs.
        """
        pieces: List[str] = []

        def _cb(piece: str) -> None:
            pieces.append(piece)

        # This simple wrapper blocks until generation completes, then yields
        # each piece. For true incremental streaming inside a UI, call
        # ``generate`` with a ``stream`` callback directly — which Streamlit
        # can push into ``st.write_stream``.
        self.generate(query, context_chunks, max_tokens=max_tokens, stream=_cb)
        for piece in pieces:
            yield piece

    # ------------------------------------------------------- agent LM adapter

    @torch.no_grad()
    def generate_text(
        self,
        prompt: str,
        *,
        max_tokens: int = 256,
        stop: Sequence[str] = (),
    ) -> str:
        """Plain prompt-completion API (no context chunks, no citation parsing).

        Used by the agent layer: the agent builds its own prompt with tool
        specs and conversation history, and just needs the LM to continue it.
        Stops early when any of ``stop`` appears in the decoded output.
        """
        if max_tokens <= 0:
            raise ValueError(f"max_tokens must be positive, got {max_tokens}")
        prompt_ids = self._tokenizer.encode(prompt)
        if not prompt_ids:
            return ""
        max_ctx = self._model.cfg.max_seq_len
        if len(prompt_ids) >= max_ctx:
            prompt_ids = prompt_ids[-(max_ctx - 1) :]

        generated: List[int] = []
        decoded = ""
        for _ in range(max_tokens):
            ids = prompt_ids + generated
            if len(ids) >= max_ctx:
                ids = ids[-(max_ctx - 1) :]
            input_tensor = torch.tensor(ids, dtype=torch.long, device=self._device).unsqueeze(0)
            logits = self._model(input_tensor)  # type: ignore[operator]
            next_id = self._sample(logits[0, -1, :])
            generated.append(int(next_id))
            if int(next_id) == self._tokenizer.end_id:
                break
            decoded = self._tokenizer.decode(generated, skip_special=True)
            if any(s and s in decoded for s in stop):
                break
        return self._tokenizer.decode(generated, skip_special=True)

    # ---------------------------------------------------------------- helpers
    def _sample(self, logits: torch.Tensor) -> int:
        """Temperature + top-k sampling. Deterministic when temperature==0."""
        if self._temperature <= 0.0:
            return int(torch.argmax(logits).item())
        scaled = logits / max(self._temperature, 1e-6)
        if self._top_k > 0 and self._top_k < scaled.numel():
            topk = torch.topk(scaled, self._top_k)
            mask = torch.full_like(scaled, float("-inf"))
            mask.scatter_(0, topk.indices, topk.values)
            scaled = mask
        probs = torch.softmax(scaled, dim=-1)
        # torch.multinomial returns a 1D tensor; extract the scalar.
        idx = torch.multinomial(probs, num_samples=1)
        return int(idx.item())
