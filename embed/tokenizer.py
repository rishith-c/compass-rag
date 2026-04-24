"""Byte-level BPE tokenizer with BERT-style special tokens.

Why byte-level: starts from the 256 byte values — zero OOVs, any string
round-trips, language-agnostic. Special tokens ([CLS], [SEP], [PAD], [UNK])
are assigned ids above the merge range, same pattern as HF's byte-level BPE
but trained from scratch and kept under 200 lines.

Pre-tokenisation uses the GPT-2 split pattern so merges never straddle word
boundaries.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Final, Iterable, List, Tuple

import regex as re

_GPT2_SPLIT_PATTERN: Final[str] = (
    r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
)

# Fixed order: indices matter for the model's padding_idx and special handling.
CLS_TOKEN: Final[str] = "[CLS]"
SEP_TOKEN: Final[str] = "[SEP]"
PAD_TOKEN: Final[str] = "[PAD]"
UNK_TOKEN: Final[str] = "[UNK]"
SPECIAL_TOKENS: Final[Tuple[str, ...]] = (CLS_TOKEN, SEP_TOKEN, PAD_TOKEN, UNK_TOKEN)


class BPETokenizer:
    """Trainable byte-level BPE with [CLS]/[SEP]/[PAD]/[UNK] specials."""

    def __init__(self) -> None:
        self._pattern = re.compile(_GPT2_SPLIT_PATTERN)
        self.merges: List[Tuple[int, int, int]] = []
        self._merge_ranks: dict[Tuple[int, int], Tuple[int, int]] = {}
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        self.special_tokens: dict[str, int] = {}

    # --- Training ---------------------------------------------------------

    def train(self, text: str, vocab_size: int, verbose: bool = False) -> None:
        """Learn merges until `vocab_size` (256 bytes + merges + specials)."""
        min_vocab = 256 + len(SPECIAL_TOKENS)
        if vocab_size < min_vocab:
            raise ValueError(f"vocab_size must be at least {min_vocab}")
        num_merges = vocab_size - 256 - len(SPECIAL_TOKENS)

        chunks: List[List[int]] = [
            list(chunk.encode("utf-8"))
            for chunk in self._pattern.findall(text)
            if chunk
        ]
        if not chunks:
            raise ValueError("training text is empty after pre-tokenisation")

        pair_counts: Counter[Tuple[int, int]] = Counter()
        for seq in chunks:
            for a, b in zip(seq, seq[1:]):
                pair_counts[(a, b)] += 1

        for i in range(num_merges):
            if not pair_counts:
                break
            (best, count) = pair_counts.most_common(1)[0]
            if count < 2:
                break
            new_id = 256 + i
            self.merges.append((best[0], best[1], new_id))
            self._merge_ranks[best] = (i, new_id)
            self.vocab[new_id] = self.vocab[best[0]] + self.vocab[best[1]]
            chunks = _merge_chunks(chunks, best, new_id, pair_counts)
            if verbose and (i + 1) % 256 == 0:
                print(f"[bpe] merge {i + 1}/{num_merges}")

        # Register specials after merges for deterministic ids.
        base = 256 + len(self.merges)
        for offset, tok in enumerate(SPECIAL_TOKENS):
            self.special_tokens[tok] = base + offset
            self.vocab[base + offset] = tok.encode("utf-8")

    # --- Encoding / decoding ---------------------------------------------

    def encode(
        self,
        text: str,
        add_special: bool = True,
        max_len: int | None = None,
    ) -> List[int]:
        """Encode a string to ids. Optionally wrap with [CLS]/[SEP] and truncate."""
        ids: List[int] = []
        for chunk in self._pattern.findall(text):
            if not chunk:
                continue
            piece = list(chunk.encode("utf-8"))
            ids.extend(self._apply_merges(piece))
        if add_special:
            cls_id = self.special_tokens[CLS_TOKEN]
            sep_id = self.special_tokens[SEP_TOKEN]
            if max_len is not None:
                # Reserve two slots for [CLS] and [SEP].
                ids = ids[: max_len - 2]
            ids = [cls_id] + ids + [sep_id]
        elif max_len is not None:
            ids = ids[:max_len]
        return ids

    def encode_batch(
        self,
        texts: Iterable[str],
        max_len: int,
        add_special: bool = True,
    ) -> Tuple[List[List[int]], List[List[int]]]:
        """Batch-encode with padding. Returns (input_ids, attention_mask)."""
        pad_id = self.special_tokens[PAD_TOKEN]
        all_ids: List[List[int]] = []
        all_masks: List[List[int]] = []
        for t in texts:
            ids = self.encode(t, add_special=add_special, max_len=max_len)
            mask = [1] * len(ids) + [0] * (max_len - len(ids))
            ids = ids + [pad_id] * (max_len - len(ids))
            all_ids.append(ids[:max_len])
            all_masks.append(mask[:max_len])
        return all_ids, all_masks

    def decode(self, ids: Iterable[int], skip_special: bool = True) -> str:
        """Decode ids back to text, tolerating unknown ids."""
        special_ids = set(self.special_tokens.values()) if skip_special else set()
        pieces: List[bytes] = []
        for i in ids:
            if i in special_ids:
                continue
            pieces.append(self.vocab.get(i, b"\xef\xbf\xbd"))
        return b"".join(pieces).decode("utf-8", errors="replace")

    def _apply_merges(self, ids: List[int]) -> List[int]:
        while len(ids) >= 2:
            best_rank = len(self.merges) + 1
            best_idx = -1
            best_new_id = -1
            for idx in range(len(ids) - 1):
                entry = self._merge_ranks.get((ids[idx], ids[idx + 1]))
                if entry is not None and entry[0] < best_rank:
                    best_rank = entry[0]
                    best_idx = idx
                    best_new_id = entry[1]
            if best_idx == -1:
                break
            # Immutable rewrite: new list each pass, no in-place mutation.
            ids = ids[:best_idx] + [best_new_id] + ids[best_idx + 2 :]
        return ids

    # --- Persistence ------------------------------------------------------

    def save(self, path: str | Path) -> None:
        payload = {
            "merges": [[a, b, c] for a, b, c in self.merges],
            "special_tokens": self.special_tokens,
        }
        Path(path).write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        tok = cls()
        for rank, (a, b, new_id) in enumerate(payload["merges"]):
            tok.merges.append((a, b, new_id))
            tok._merge_ranks[(a, b)] = (rank, new_id)
            tok.vocab[new_id] = tok.vocab[a] + tok.vocab[b]
        tok.special_tokens = {k: int(v) for k, v in payload["special_tokens"].items()}
        for name, idx in tok.special_tokens.items():
            tok.vocab[idx] = name.encode("utf-8")
        return tok

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    @property
    def pad_id(self) -> int:
        return self.special_tokens[PAD_TOKEN]

    @property
    def cls_id(self) -> int:
        return self.special_tokens[CLS_TOKEN]

    @property
    def sep_id(self) -> int:
        return self.special_tokens[SEP_TOKEN]


def _merge_chunks(
    chunks: List[List[int]],
    pair: Tuple[int, int],
    new_id: int,
    pair_counts: Counter[Tuple[int, int]],
) -> List[List[int]]:
    """Apply a merge across all chunks, patching pair_counts incrementally."""
    a, b = pair
    pair_counts[pair] = 0
    new_chunks: List[List[int]] = []
    for seq in chunks:
        if len(seq) < 2:
            new_chunks.append(seq)
            continue
        out: List[int] = []
        i = 0
        while i < len(seq):
            if i < len(seq) - 1 and seq[i] == a and seq[i + 1] == b:
                if out:
                    pair_counts[(out[-1], a)] -= 1
                    pair_counts[(out[-1], new_id)] += 1
                if i + 2 < len(seq):
                    pair_counts[(b, seq[i + 2])] -= 1
                    pair_counts[(new_id, seq[i + 2])] += 1
                out.append(new_id)
                i += 2
            else:
                out.append(seq[i])
                i += 1
        new_chunks.append(out)
    for k in [k for k, v in pair_counts.items() if v <= 0]:
        del pair_counts[k]
    return new_chunks
