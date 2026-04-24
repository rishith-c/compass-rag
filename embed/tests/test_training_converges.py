"""Smoke training test: verify the model actually learns on a tiny corpus.

Spec requires: after 5 epochs on 500 pairs, in-batch R@1 > 0.7.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from embed.config import EMBED_TINY
from embed.trainer import TrainConfig, train_embedder


@pytest.mark.slow
def test_converges_on_500_pairs_in_5_epochs() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tcfg = TrainConfig(
            epochs=5,
            batch_size=32,
            lr=3e-4,
            weight_decay=0.01,
            num_pairs=500,
            val_frac=0.1,
            seed=13,
            device="cpu",
            checkpoint_dir=str(Path(tmp) / "ckpt"),
            history_path=str(Path(tmp) / "history.json"),
            tokenizer_vocab_size=1000,
        )
        _, _, state = train_embedder(EMBED_TINY, tcfg, verbose=False)
        assert state.best_r_at_1 > 0.7, (
            f"expected in-batch R@1 > 0.7 after 5 epochs, got {state.best_r_at_1:.3f}"
        )
