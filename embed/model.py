"""Encoder-only transformer for sentence embeddings.

Architecture: token + learned positional embeddings → pre-norm transformer
blocks (bidirectional self-attention, GELU MLP) → final LayerNorm → pooling
(mean over non-padding tokens, or [CLS]) → linear projection to embed_dim →
L2 normalise.

Small by design: for COMPASS retrieval we just need consistent, well-ordered
vectors on short text. Pre-norm is chosen for stable training at small batch
sizes. Pad ids are zeroed in the token embedding.
"""

from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import EmbedConfig


class MultiHeadSelfAttention(nn.Module):
    """Bidirectional multi-head self-attention with a padding mask."""

    def __init__(self, cfg: EmbedConfig) -> None:
        super().__init__()
        self.n_head = cfg.n_head
        self.head_dim = cfg.head_dim
        self.d_model = cfg.d_model

        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=True)
        self.out_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=True)
        self.attn_drop = nn.Dropout(cfg.dropout)
        self.resid_drop = nn.Dropout(cfg.dropout)

    def forward(
        self,
        hidden: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = hidden.shape
        qkv = self.qkv(hidden)
        q, k, v = qkv.chunk(3, dim=-1)
        # (B, H, T, Dh)
        q = q.view(bsz, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seq_len, self.n_head, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if attention_mask is not None:
            # Broadcast (B, T) → (B, 1, 1, T); masked keys get -inf.
            mask = attention_mask[:, None, None, :].to(dtype=scores.dtype)
            scores = scores.masked_fill(mask == 0, float("-inf"))

        attn = F.softmax(scores, dim=-1)
        # NaN guard: fully masked rows (shouldn't happen here, but be safe on MPS).
        attn = torch.nan_to_num(attn, nan=0.0)
        attn = self.attn_drop(attn)

        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        return self.resid_drop(self.out_proj(out))


class FeedForward(nn.Module):
    """Two-layer GELU MLP."""

    def __init__(self, cfg: EmbedConfig) -> None:
        super().__init__()
        self.fc1 = nn.Linear(cfg.d_model, cfg.d_ff)
        self.fc2 = nn.Linear(cfg.d_ff, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.fc2(F.gelu(self.fc1(x))))


class EncoderBlock(nn.Module):
    """Pre-norm encoder block: x = x + Attn(LN(x)); x = x + MLP(LN(x))."""

    def __init__(self, cfg: EmbedConfig) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model, eps=cfg.layer_norm_eps)
        self.attn = MultiHeadSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.d_model, eps=cfg.layer_norm_eps)
        self.mlp = FeedForward(cfg)

    def forward(
        self,
        hidden: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        hidden = hidden + self.attn(self.ln1(hidden), attention_mask=attention_mask)
        hidden = hidden + self.mlp(self.ln2(hidden))
        return hidden


class EmbedModel(nn.Module):
    """Sentence-embedding encoder. Produces L2-normalised vectors via `encode`."""

    def __init__(self, cfg: EmbedConfig, pad_id: int = 0) -> None:
        super().__init__()
        self.cfg = cfg
        self.pad_id = pad_id

        self.token_emb = nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=pad_id)
        self.pos_emb = nn.Embedding(cfg.max_seq_len, cfg.d_model)
        self.emb_ln = nn.LayerNorm(cfg.d_model, eps=cfg.layer_norm_eps)
        self.emb_drop = nn.Dropout(cfg.dropout)

        self.blocks = nn.ModuleList([EncoderBlock(cfg) for _ in range(cfg.n_layer)])
        self.final_ln = nn.LayerNorm(cfg.d_model, eps=cfg.layer_norm_eps)

        # Projection head: keeps the encoder free to learn richer representations
        # than the retrieval geometry directly demands.
        self.proj = nn.Linear(cfg.d_model, cfg.embed_dim, bias=True)

        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.padding_idx is not None:
                with torch.no_grad():
                    module.weight[module.padding_idx].zero_()
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    # --- Core forward -----------------------------------------------------

    def _backbone(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        """Token/pos embed → encoder stack → final LN. Returns (B, T, D)."""
        bsz, seq_len = input_ids.shape
        if seq_len > self.cfg.max_seq_len:
            raise ValueError(
                f"seq_len {seq_len} exceeds max_seq_len {self.cfg.max_seq_len}"
            )

        positions = torch.arange(seq_len, device=input_ids.device)
        positions = positions.unsqueeze(0).expand(bsz, -1)
        hidden = self.token_emb(input_ids) + self.pos_emb(positions)
        hidden = self.emb_drop(self.emb_ln(hidden))

        for block in self.blocks:
            hidden = block(hidden, attention_mask=attention_mask)
        return self.final_ln(hidden)

    def _pool(
        self,
        sequence: torch.Tensor,
        attention_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        """Pool (B, T, D) → (B, D). Mean (mask-weighted) or CLS at position 0."""
        if self.cfg.pooling == "cls":
            return sequence[:, 0, :]
        # Mean pooling: sum hidden * mask / sum mask, clamped to avoid divide-by-zero.
        if attention_mask is None:
            return sequence.mean(dim=1)
        mask = attention_mask.to(dtype=sequence.dtype).unsqueeze(-1)  # (B, T, 1)
        summed = (sequence * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1e-6)
        return summed / counts

    def encode(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Primary interface. Returns (B, embed_dim) L2-normalised vectors."""
        sequence = self._backbone(input_ids, attention_mask)
        pooled = self._pool(sequence, attention_mask)
        projected = self.proj(pooled)
        # L2 normalise so cosine similarity == dot product downstream.
        return F.normalize(projected, p=2, dim=-1, eps=1e-12)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Alias for `encode` so nn.Module.__call__ returns embeddings directly."""
        return self.encode(input_ids, attention_mask=attention_mask)

    # --- Convenience ------------------------------------------------------

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def embed_shape(self, batch_size: int) -> Tuple[int, int]:
        return (batch_size, self.cfg.embed_dim)
