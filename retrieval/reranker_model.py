"""Cross-encoder transformer model + config + pair encoder.

Separated from :mod:`retrieval.reranker` so the pure model code (which some
callers — e.g. export / conversion tools — may want without dragging in the
training + inference scaffolding) is independently importable.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Protocol, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "CrossEncoderConfig",
    "CrossEncoderModel",
    "encode_pair",
]


# -------------------------------------------------------------------- config


@dataclass(frozen=True)
class CrossEncoderConfig:
    """Hyperparameters for the cross-encoder transformer.

    Smaller than the bi-encoder by default (``d_model=96``, ``n_layer=2``)
    because the cross-encoder only runs over top-K candidates at query time,
    so per-call latency matters more than representational depth.
    """

    vocab_size: int = 8000
    max_seq_len: int = 128  # Needs to hold query + [SEP] + doc; bigger than bi-encoder.
    d_model: int = 96
    n_layer: int = 2
    n_head: int = 4
    d_ff: int = 384
    dropout: float = 0.1
    layer_norm_eps: float = 1e-12
    # Special token ids. Mirror the embed-side tokenizer by convention but
    # keep them here so the reranker is independently constructible.
    pad_id: int = 0
    cls_id: int = 1
    sep_id: int = 2

    def __post_init__(self) -> None:  # type: ignore[override]
        if self.d_model % self.n_head != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by n_head ({self.n_head})")
        if self.max_seq_len <= 2:
            raise ValueError("max_seq_len must leave room for [CLS] and [SEP]")
        if self.n_layer <= 0 or self.n_head <= 0:
            raise ValueError("n_layer and n_head must be positive")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError(f"dropout out of range: {self.dropout}")


# --------------------------------------------------------------------- blocks


class _MultiHeadSelfAttention(nn.Module):
    """Standard multi-head attention with an additive padding mask."""

    def __init__(self, d_model: int, n_head: int, dropout: float) -> None:
        super().__init__()
        if d_model % n_head != 0:
            raise ValueError("d_model must be divisible by n_head")
        self.n_head = n_head
        self.head_dim = d_model // n_head
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D); attn_mask: (B, T) with 1 for real tokens, 0 for padding.
        b, t, d = x.shape
        qkv = self.qkv(x).reshape(b, t, 3, self.n_head, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, H, T, hd)
        q, k, v = qkv[0], qkv[1], qkv[2]

        scale = 1.0 / math.sqrt(self.head_dim)
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale  # (B, H, T, T)

        # Padding mask: attention skips padded key positions.
        key_mask = attn_mask[:, None, None, :].to(dtype=scores.dtype)
        scores = scores.masked_fill(key_mask == 0, float("-inf"))

        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        out = torch.matmul(attn, v)  # (B, H, T, hd)
        out = out.transpose(1, 2).contiguous().reshape(b, t, d)
        return self.proj(out)


class _TransformerBlock(nn.Module):
    """Pre-norm transformer block: norm -> attn -> residual -> norm -> ffn -> residual."""

    def __init__(self, cfg: CrossEncoderConfig) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model, eps=cfg.layer_norm_eps)
        self.attn = _MultiHeadSelfAttention(cfg.d_model, cfg.n_head, cfg.dropout)
        self.ln2 = nn.LayerNorm(cfg.d_model, eps=cfg.layer_norm_eps)
        self.ffn = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_ff),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.d_ff, cfg.d_model),
        )
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        x = x + self.dropout(self.attn(self.ln1(x), attn_mask))
        x = x + self.dropout(self.ffn(self.ln2(x)))
        return x


# ---------------------------------------------------------------------- model


class CrossEncoderModel(nn.Module):
    """Tiny BERT-style encoder with a scalar scoring head.

    Pooling uses the ``[CLS]`` position (token 0) because cross-encoders are
    trained to concentrate sequence-level signal there. We don't use
    mean-pooling here — for a concat-encoded pair, the ``[CLS]`` head gives
    the model a dedicated "match/no-match" slot that's easier to optimize.
    """

    def __init__(self, cfg: CrossEncoderConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=cfg.pad_id)
        self.pos_emb = nn.Embedding(cfg.max_seq_len, cfg.d_model)
        # Segment embeddings for the two halves of the pair (0 = query, 1 = doc).
        self.seg_emb = nn.Embedding(2, cfg.d_model)
        self.emb_ln = nn.LayerNorm(cfg.d_model, eps=cfg.layer_norm_eps)
        self.emb_dropout = nn.Dropout(cfg.dropout)

        self.blocks = nn.ModuleList([_TransformerBlock(cfg) for _ in range(cfg.n_layer)])
        self.final_ln = nn.LayerNorm(cfg.d_model, eps=cfg.layer_norm_eps)
        self.head = nn.Linear(cfg.d_model, 1)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        segment_ids: torch.Tensor,
    ) -> torch.Tensor:
        b, t = input_ids.shape
        if t > self.cfg.max_seq_len:
            raise ValueError(f"sequence length {t} > max_seq_len {self.cfg.max_seq_len}")
        positions = torch.arange(t, device=input_ids.device)
        x = self.tok_emb(input_ids) + self.pos_emb(positions)[None, :, :] + self.seg_emb(segment_ids)
        x = self.emb_dropout(self.emb_ln(x))
        for block in self.blocks:
            x = block(x, attention_mask)
        x = self.final_ln(x)
        # [CLS] pool — position 0.
        pooled = x[:, 0, :]
        # Return raw logits; training uses BCEWithLogitsLoss, inference applies sigmoid.
        return self.head(pooled).squeeze(-1)


# -------------------------------------------------------------------- encoder


class _Tokenizer(Protocol):
    def encode(self, text: str) -> List[int]:  # pragma: no cover - protocol
        ...


def encode_pair(
    tokenizer: _Tokenizer,
    query: str,
    doc: str,
    cfg: CrossEncoderConfig,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode ``[CLS] query [SEP] doc [SEP]`` with segment ids.

    Truncates query and doc proportionally so the combined sequence fits
    within ``cfg.max_seq_len``. Returns CPU tensors of shape ``(T,)``.
    """
    q_ids = tokenizer.encode(query)
    d_ids = tokenizer.encode(doc)

    # Reserve 3 positions for special tokens: [CLS], [SEP], [SEP].
    budget = cfg.max_seq_len - 3
    if budget <= 0:
        raise ValueError("max_seq_len too small for special tokens")

    # Give the query a minimum share (up to 32 tokens) so it's never fully
    # truncated, then hand the rest to the document.
    q_budget = min(len(q_ids), min(32, budget // 2))
    d_budget = budget - q_budget
    q_ids = q_ids[:q_budget]
    d_ids = d_ids[:d_budget]

    ids = [cfg.cls_id, *q_ids, cfg.sep_id, *d_ids, cfg.sep_id]
    seg = [0] * (len(q_ids) + 2) + [1] * (len(d_ids) + 1)
    mask = [1] * len(ids)

    # Pad to max_seq_len for batching.
    pad_n = cfg.max_seq_len - len(ids)
    if pad_n > 0:
        ids = ids + [cfg.pad_id] * pad_n
        seg = seg + [0] * pad_n
        mask = mask + [0] * pad_n

    return (
        torch.tensor(ids, dtype=torch.long),
        torch.tensor(mask, dtype=torch.long),
        torch.tensor(seg, dtype=torch.long),
    )
