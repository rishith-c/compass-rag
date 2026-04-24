"""Tiny LLaMA-style chat decoder for the RAG generator.

Architecture:
    Token embedding
    → N x { RMSNorm → Multi-Head Attn (RoPE, causal) → residual
            RMSNorm → SwiGLU MLP → residual }
    → RMSNorm → Linear (vocab) [weight-tied with token embeddings]

Small by default (d_model=128, n_layer=4) so a single-epoch training run
fits in minutes. The chat-template specials listed in
:data:`rag.config.CHAT_SPECIALS` are not baked into the model — the
tokenizer is responsible for mapping them to ids, and the model treats
them like any other tokens.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import RAGChatConfig
from .rope import apply_rope, build_rope_cache


class RMSNorm(nn.Module):
    """Root-mean-square layer norm. Cheaper than LayerNorm, no bias."""

    def __init__(self, d: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return x * rms * self.weight


class SwiGLU(nn.Module):
    """SwiGLU MLP: ``silu(W_gate x) * (W_up x) -> W_down``."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class CausalSelfAttention(nn.Module):
    """Multi-head self-attention with RoPE and a lower-triangular causal mask."""

    def __init__(self, cfg: RAGChatConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.n_head = cfg.n_head
        self.head_dim = cfg.head_dim
        self.d_model = cfg.d_model

        self.q_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.o_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        b, t, _ = x.shape
        q = self.q_proj(x).view(b, t, self.n_head, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, t, self.n_head, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.n_head, self.head_dim).transpose(1, 2)

        cos_t = cos[:t]
        sin_t = sin[:t]
        q = apply_rope(q, cos_t, sin_t)
        k = apply_rope(k, cos_t, sin_t)

        # Causal mask: (1, 1, T, T), -inf above diagonal.
        mask = torch.full((t, t), float("-inf"), device=x.device, dtype=q.dtype)
        mask = torch.triu(mask, diagonal=1)
        scores = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim**0.5)
        scores = scores + mask
        attn = F.softmax(scores, dim=-1)
        attn = self.drop(attn)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(b, t, self.d_model)
        return self.o_proj(out)


class DecoderBlock(nn.Module):
    """Pre-norm LLaMA block: RMSNorm → attn → residual → RMSNorm → SwiGLU → residual."""

    def __init__(self, cfg: RAGChatConfig) -> None:
        super().__init__()
        self.ln1 = RMSNorm(cfg.d_model, eps=cfg.rms_eps)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = RMSNorm(cfg.d_model, eps=cfg.rms_eps)
        self.mlp = SwiGLU(cfg.d_model, cfg.d_ff)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        x = x + self.attn(self.ln1(x), cos, sin)
        x = x + self.mlp(self.ln2(x))
        return x


class RAGChatModel(nn.Module):
    """Tiny causal decoder for the RAG generator."""

    def __init__(self, cfg: RAGChatConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=cfg.pad_id)
        self.blocks = nn.ModuleList([DecoderBlock(cfg) for _ in range(cfg.n_layer)])
        self.final_ln = RMSNorm(cfg.d_model, eps=cfg.rms_eps)
        if cfg.tie_word_embeddings:
            self.lm_head: nn.Module = _TiedHead(self.tok_emb)
        else:
            self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        # Register RoPE cache as a buffer so it moves with .to(device).
        cos, sin = build_rope_cache(cfg.max_seq_len, cfg.head_dim, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.padding_idx is not None:
                with torch.no_grad():
                    module.weight[module.padding_idx].zero_()

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Return logits of shape ``(B, T, vocab)``."""
        b, t = input_ids.shape
        if t > self.cfg.max_seq_len:
            raise ValueError(f"seq_len {t} exceeds max_seq_len {self.cfg.max_seq_len}")
        x = self.tok_emb(input_ids)
        for block in self.blocks:
            x = block(x, self.rope_cos, self.rope_sin)
        x = self.final_ln(x)
        return self.lm_head(x)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class _TiedHead(nn.Module):
    """LM head that shares weights with an input embedding."""

    def __init__(self, embedding: nn.Embedding) -> None:
        super().__init__()
        self._embedding = embedding

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self._embedding.weight)


def load_rag_model(
    checkpoint_path: str | Path,
    cfg: Optional[RAGChatConfig] = None,
    map_location: Optional[str] = None,
) -> RAGChatModel:
    """Load a :class:`RAGChatModel` from ``checkpoint_path``.

    The checkpoint is a dict with keys ``{"state_dict", "config"}``. If
    ``cfg`` is passed, it overrides the stored config (useful when the
    model was trained with one vocab size but we've re-tokenized).
    """
    path = Path(checkpoint_path)
    payload = torch.load(path, map_location=map_location or "cpu", weights_only=False)
    if cfg is None:
        stored = payload.get("config")
        if stored is None:
            raise ValueError(f"checkpoint {path} has no 'config' key and cfg was not provided")
        if isinstance(stored, dict):
            cfg = RAGChatConfig(**stored)
        else:
            cfg = stored
    model = RAGChatModel(cfg)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model


def save_rag_model(model: RAGChatModel, path: str | Path) -> None:
    """Persist a model + its config so :func:`load_rag_model` can round-trip."""
    from dataclasses import asdict

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"state_dict": model.state_dict(), "config": asdict(model.cfg)},
        out,
    )
