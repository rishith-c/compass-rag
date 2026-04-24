"""Chat-aware wrapper around :class:`embed.BPETokenizer`.

The BPE tokenizer already ships with ``[CLS]``/``[SEP]``/``[PAD]``/``[UNK]``
specials, but RAG needs a richer set — ``<|system|>``, ``<|user|>``,
``<|asst|>``, ``<|context|>``, ``<|end|>``. Rather than retrain the tokenizer,
we register these string templates as *atomic* ids that live above the BPE
vocab. Encoding splits on those strings first and emits the corresponding id;
the remaining spans go through the underlying BPE encoder.

This keeps the BPE vocab reusable across tasks and avoids stepping on the
embedder's checkpoints.
"""

from __future__ import annotations

import re
from typing import Dict, List, Sequence, Tuple

from embed.tokenizer import BPETokenizer

from .config import CHAT_SPECIALS


class RAGTokenizer:
    """BPETokenizer + chat-template special tokens.

    Thread-safety: immutable after :meth:`__init__` (no mutation during
    encode/decode). Specials are assigned contiguous ids above the BPE vocab.
    """

    def __init__(self, bpe: BPETokenizer, specials: Sequence[str] = CHAT_SPECIALS) -> None:
        self._bpe = bpe
        # Assign chat-specials ids above everything in the BPE vocab to avoid
        # colliding with BPE merges or the base [CLS]/[SEP]/[PAD]/[UNK] slots.
        base_vocab = max(bpe.vocab.keys()) + 1 if bpe.vocab else 0
        self._chat_specials: Dict[str, int] = {
            tok: base_vocab + i for i, tok in enumerate(specials)
        }
        self._inv_chat: Dict[int, str] = {v: k for k, v in self._chat_specials.items()}
        # Precompiled split pattern: longest-first so e.g. "<|asst|>" wins over
        # any accidental prefix. We escape every special.
        escaped = sorted((re.escape(s) for s in specials), key=len, reverse=True)
        self._split_re = re.compile("(" + "|".join(escaped) + ")") if escaped else None

    # ------------------------------------------------------------------ props
    @property
    def vocab_size(self) -> int:
        # BPE vocab size + chat specials.
        return self._bpe.vocab_size + len(self._chat_specials)

    @property
    def pad_id(self) -> int:
        return self._bpe.pad_id

    def special_id(self, token: str) -> int:
        """Return the id of a chat-template special token."""
        if token in self._chat_specials:
            return self._chat_specials[token]
        raise KeyError(f"unknown chat special: {token!r}")

    @property
    def end_id(self) -> int:
        return self._chat_specials["<|end|>"]

    @property
    def asst_id(self) -> int:
        return self._chat_specials["<|asst|>"]

    # ------------------------------------------------------------------ encode
    def encode(self, text: str, add_special: bool = False) -> List[int]:
        """Encode ``text`` into ids, respecting chat-template specials.

        ``add_special=False`` is the default — RAG prompts already embed
        specials inline, so we don't wrap with ``[CLS]``/``[SEP]``.
        """
        if not text:
            return []
        if self._split_re is None:
            return self._bpe.encode(text, add_special=add_special)
        pieces = self._split_re.split(text)
        out: List[int] = []
        for piece in pieces:
            if not piece:
                continue
            if piece in self._chat_specials:
                out.append(self._chat_specials[piece])
            else:
                out.extend(self._bpe.encode(piece, add_special=False))
        if add_special:
            out = [self._bpe.cls_id] + out + [self._bpe.sep_id]
        return out

    # ------------------------------------------------------------------ decode
    def decode(self, ids: Sequence[int], skip_special: bool = False) -> str:
        """Decode ids back to a string.

        Chat-template specials round-trip by default; set ``skip_special=True``
        to drop them.
        """
        out: List[str] = []
        buffer: List[int] = []
        for i in ids:
            if i in self._inv_chat:
                if buffer:
                    out.append(self._bpe.decode(buffer, skip_special=skip_special))
                    buffer = []
                if not skip_special:
                    out.append(self._inv_chat[i])
            else:
                buffer.append(int(i))
        if buffer:
            out.append(self._bpe.decode(buffer, skip_special=skip_special))
        return "".join(out)

    # ---------------------------------------------------- embedder-compat API
    def encode_for_embed(self, text: str, max_len: int) -> Tuple[List[int], List[int]]:
        """Encode ``text`` for the embed model (with [CLS]/[SEP], padded)."""
        ids = self._bpe.encode(text, add_special=True, max_len=max_len)
        mask = [1] * len(ids) + [0] * (max_len - len(ids))
        ids = ids + [self._bpe.pad_id] * (max_len - len(ids))
        return ids[:max_len], mask[:max_len]
