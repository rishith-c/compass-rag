"""Configuration for the RAG chat model.

The architecture mirrors AGORA's LLaMA-style decoder (RoPE + SwiGLU +
RMSNorm) but ships a much smaller preset suitable for a laptop demo. Chat
templating uses the usual ChatML-style specials plus a ``<|context|>`` role
so retrieved passages are in-band.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Tuple


# Chat-template special tokens. These string identifiers are registered as
# literal ids in the tokenizer via :meth:`RAGTokenizer.register_specials`
# (or by the BPETokenizer the embed module ships with). The order here is
# significant: indices are used for id->name lookups during generation stops.
CHAT_SPECIALS: Final[Tuple[str, ...]] = (
    "<|system|>",
    "<|user|>",
    "<|asst|>",
    "<|context|>",
    "<|end|>",
)


@dataclass(frozen=True)
class RAGChatConfig:
    """Hyperparameters for :class:`RAGChatModel`.

    Defaults are tiny (d_model=128, n_layer=4) so training and inference run
    in seconds on a laptop. Swap in a larger preset if you have GPU budget.
    """

    vocab_size: int = 8000
    max_seq_len: int = 512
    d_model: int = 128
    n_layer: int = 4
    n_head: int = 4
    d_ff: int = 512
    rope_theta: float = 10000.0
    rms_eps: float = 1e-6
    dropout: float = 0.0
    tie_word_embeddings: bool = True
    pad_id: int = 0

    def __post_init__(self) -> None:  # type: ignore[override]
        if self.d_model % self.n_head != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_head ({self.n_head})"
            )
        if self.vocab_size <= 0 or self.max_seq_len <= 0:
            raise ValueError("vocab_size and max_seq_len must be positive")
        if self.n_layer <= 0 or self.n_head <= 0:
            raise ValueError("n_layer and n_head must be positive")
        if self.rope_theta <= 0:
            raise ValueError("rope_theta must be positive")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError(f"dropout out of range: {self.dropout}")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_head


# Presets. TINY is for CI; SMALL is the default demo model.
RAG_TINY: Final[RAGChatConfig] = RAGChatConfig(
    vocab_size=2000,
    max_seq_len=256,
    d_model=64,
    n_layer=2,
    n_head=4,
    d_ff=256,
)

RAG_SMALL: Final[RAGChatConfig] = RAGChatConfig(
    vocab_size=8000,
    max_seq_len=512,
    d_model=128,
    n_layer=4,
    n_head=4,
    d_ff=512,
)

PRESETS: Final[dict[str, RAGChatConfig]] = {
    "tiny": RAG_TINY,
    "small": RAG_SMALL,
}
