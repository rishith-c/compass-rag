"""Embedding model configuration.

Frozen dataclass: hyperparameters define tensor shapes for every parameter.
If they mutate at runtime, checkpoints silently diverge from the live model.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Final


@dataclass(frozen=True)
class EmbedConfig:
    """Hyperparameters for a contrastive sentence-embedding encoder.

    The encoder is bidirectional (BERT-style), pre-norm, with absolute learned
    position embeddings. A projection head maps pooled hidden states to
    `embed_dim`, and outputs are L2-normalized downstream.
    """

    vocab_size: int = 8000
    max_seq_len: int = 64
    d_model: int = 128
    n_layer: int = 3
    n_head: int = 4
    d_ff: int = 512
    embed_dim: int = 128
    dropout: float = 0.1
    layer_norm_eps: float = 1e-12
    # 'mean' = attention-mask-weighted average over tokens (recommended when
    # training from scratch — no pretrained [CLS] signal to exploit).
    # 'cls'  = take the [CLS] hidden state at position 0.
    pooling: str = "mean"

    def __post_init__(self) -> None:  # type: ignore[override]
        if self.d_model % self.n_head != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_head ({self.n_head})"
            )
        if self.vocab_size <= 0 or self.max_seq_len <= 0:
            raise ValueError("vocab_size and max_seq_len must be positive")
        if self.n_layer <= 0 or self.n_head <= 0:
            raise ValueError("n_layer and n_head must be positive")
        if self.embed_dim <= 0:
            raise ValueError("embed_dim must be positive")
        if self.pooling not in ("mean", "cls"):
            raise ValueError(f"pooling must be 'mean' or 'cls', got {self.pooling!r}")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError(f"dropout out of range: {self.dropout}")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_head

    def with_vocab(self, vocab_size: int) -> "EmbedConfig":
        """Return a copy with an updated vocab_size (used after tokenizer training)."""
        return replace(self, vocab_size=vocab_size)


# Two presets: EMBED_TINY is for CI and smoke tests; EMBED_SMALL is the default
# production embedder for COMPASS retrieval. Both keep `vocab_size` as a
# placeholder; the trainer overrides it via `config.with_vocab(tok.vocab_size)`.
EMBED_TINY: Final[EmbedConfig] = EmbedConfig(
    vocab_size=4000,
    max_seq_len=64,
    d_model=96,
    n_layer=2,
    n_head=4,
    d_ff=384,
    embed_dim=64,
    dropout=0.1,
    pooling="mean",
)

EMBED_SMALL: Final[EmbedConfig] = EmbedConfig(
    vocab_size=8000,
    max_seq_len=64,
    d_model=128,
    n_layer=3,
    n_head=4,
    d_ff=512,
    embed_dim=128,
    dropout=0.1,
    pooling="mean",
)

PRESETS: Final[dict[str, EmbedConfig]] = {
    "tiny": EMBED_TINY,
    "small": EMBED_SMALL,
}
