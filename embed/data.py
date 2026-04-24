"""Synthetic paraphrase pairs for contrastive training + retrieval eval data.

Pairs are built by cross-products of concepts × template families (see
`templates.py`). Deterministic under a seed so tests can assert convergence.

No external datasets — everything here is hand-authored so the model learns
real semantic equivalence rather than surface n-gram overlap.
"""

from __future__ import annotations

import itertools
import random
from dataclasses import dataclass
from typing import List, Sequence, Tuple

import torch
from torch.utils.data import Dataset

from .templates import CONCEPTS, DATES, FACTUAL, FAMILIES, HOWTO, dated_templates
from .tokenizer import BPETokenizer


def generate_paraphrase_pairs(
    n: int = 5000,
    seed: int = 13,
) -> List[Tuple[str, str]]:
    """Synthesise `n` paraphrase pairs. Deterministic for a given seed.

    Strategy: enumerate all (concept, family, template_a, template_b) with
    a != b, shuffle, take the first `n`. Cycle the pool with re-shuffles if
    the caller asks for more than we have unique pairs.
    """
    if n <= 0:
        raise ValueError("n must be positive")
    rng = random.Random(seed)

    pool: List[Tuple[str, str]] = []
    for family in FAMILIES:
        for concept in CONCEPTS:
            for a, b in itertools.combinations(family, 2):
                pool.append((a(concept), b(concept)))
    for date in DATES:
        family = dated_templates(date)
        for concept in CONCEPTS:
            for a, b in itertools.combinations(family, 2):
                pool.append((a(concept), b(concept)))

    rng.shuffle(pool)
    if n <= len(pool):
        return pool[:n]
    out: List[Tuple[str, str]] = list(pool)
    while len(out) < n:
        extra = list(pool)
        rng.shuffle(extra)
        out.extend(extra)
    return out[:n]


def load_test_queries(
    n: int = 100,
    seed: int = 7,
) -> List[Tuple[str, str]]:
    """Retrieval eval pairs: (query, target_passage) — different template
    families on each side so lexical overlap alone cannot win."""
    if n <= 0:
        raise ValueError("n must be positive")
    rng = random.Random(seed)
    pool: List[Tuple[str, str]] = []
    for concept in CONCEPTS:
        q = rng.choice(FACTUAL)(concept)
        p = rng.choice(HOWTO)(concept)
        pool.append((q, p))
    rng.shuffle(pool)
    if n <= len(pool):
        return pool[:n]
    out: List[Tuple[str, str]] = list(pool)
    while len(out) < n:
        extra = list(pool)
        rng.shuffle(extra)
        out.extend(extra)
    return out[:n]


# --- Tokenised dataset ---------------------------------------------------


@dataclass(frozen=True)
class EncodedPair:
    """Immutable tokenised pair — batches compose without hidden mutation."""

    input_ids_a: List[int]
    mask_a: List[int]
    input_ids_b: List[int]
    mask_b: List[int]


class TextPairDataset(Dataset[EncodedPair]):
    """Tokenises (text_a, text_b) pairs on-the-fly, with padding to max_len."""

    def __init__(
        self,
        pairs: Sequence[Tuple[str, str]],
        tokenizer: BPETokenizer,
        max_len: int,
    ) -> None:
        self.pairs = list(pairs)
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.pad_id = tokenizer.pad_id

    def __len__(self) -> int:
        return len(self.pairs)

    def _encode_one(self, text: str) -> Tuple[List[int], List[int]]:
        ids = self.tokenizer.encode(text, add_special=True, max_len=self.max_len)
        mask = [1] * len(ids) + [0] * (self.max_len - len(ids))
        ids = ids + [self.pad_id] * (self.max_len - len(ids))
        return ids[: self.max_len], mask[: self.max_len]

    def __getitem__(self, idx: int) -> EncodedPair:
        a, b = self.pairs[idx]
        ids_a, mask_a = self._encode_one(a)
        ids_b, mask_b = self._encode_one(b)
        return EncodedPair(
            input_ids_a=ids_a,
            mask_a=mask_a,
            input_ids_b=ids_b,
            mask_b=mask_b,
        )


def collate_fn(batch: Sequence[EncodedPair]) -> dict[str, torch.Tensor]:
    """Stack encoded pairs into long tensors for DataLoader."""
    ids_a = torch.tensor([ex.input_ids_a for ex in batch], dtype=torch.long)
    mask_a = torch.tensor([ex.mask_a for ex in batch], dtype=torch.long)
    ids_b = torch.tensor([ex.input_ids_b for ex in batch], dtype=torch.long)
    mask_b = torch.tensor([ex.mask_b for ex in batch], dtype=torch.long)
    return {
        "input_ids_a": ids_a,
        "attention_mask_a": mask_a,
        "input_ids_b": ids_b,
        "attention_mask_b": mask_b,
    }
