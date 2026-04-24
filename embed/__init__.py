"""COMPASS sentence-embedding package.

Public API:
    EmbedModel          — the encoder-only transformer producing L2-normed vectors
    EmbedConfig         — frozen hyperparameter dataclass
    EMBED_TINY/SMALL    — preset configs
    BPETokenizer        — byte-level BPE tokenizer with BERT-style specials
    generate_paraphrase_pairs, load_test_queries — synthetic training/eval data
    train_embedder      — end-to-end contrastive training entrypoint
"""

from .config import EMBED_SMALL, EMBED_TINY, EmbedConfig
from .data import generate_paraphrase_pairs, load_test_queries
from .model import EmbedModel
from .tokenizer import BPETokenizer
from .trainer import train_embedder

__all__ = [
    "EmbedModel",
    "EmbedConfig",
    "EMBED_TINY",
    "EMBED_SMALL",
    "BPETokenizer",
    "generate_paraphrase_pairs",
    "load_test_queries",
    "train_embedder",
]
