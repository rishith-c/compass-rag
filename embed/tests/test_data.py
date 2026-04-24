"""Synthetic data generator invariants."""

from __future__ import annotations

from embed.data import (
    TextPairDataset,
    collate_fn,
    generate_paraphrase_pairs,
    load_test_queries,
)
from embed.tokenizer import BPETokenizer


def _tok() -> BPETokenizer:
    t = BPETokenizer()
    t.train("the quick brown fox " * 50 + "what is it, please? explain it.", vocab_size=320)
    return t


def test_generate_paraphrase_pairs_returns_requested_count() -> None:
    pairs = generate_paraphrase_pairs(n=1000, seed=42)
    assert len(pairs) == 1000
    # Pairs should be meaningfully different strings, not (x, x).
    identical = sum(1 for a, b in pairs if a == b)
    assert identical == 0


def test_generate_paraphrase_pairs_is_deterministic_under_seed() -> None:
    a = generate_paraphrase_pairs(n=50, seed=1)
    b = generate_paraphrase_pairs(n=50, seed=1)
    assert a == b


def test_generate_paraphrase_pairs_varies_with_seed() -> None:
    a = generate_paraphrase_pairs(n=50, seed=1)
    b = generate_paraphrase_pairs(n=50, seed=2)
    assert a != b


def test_load_test_queries_yields_nonempty_pairs() -> None:
    queries = load_test_queries(n=30)
    assert len(queries) == 30
    for q, p in queries:
        assert q and p
        assert q != p


def test_text_pair_dataset_and_collate() -> None:
    pairs = generate_paraphrase_pairs(n=8, seed=0)
    tok = _tok()
    ds = TextPairDataset(pairs, tok, max_len=32)
    assert len(ds) == 8
    batch = collate_fn([ds[i] for i in range(4)])
    assert batch["input_ids_a"].shape == (4, 32)
    assert batch["attention_mask_a"].shape == (4, 32)
    assert batch["input_ids_b"].shape == (4, 32)
    assert batch["attention_mask_b"].shape == (4, 32)
    # Mask columns should be 0/1 only.
    assert set(batch["attention_mask_a"].unique().tolist()).issubset({0, 1})
