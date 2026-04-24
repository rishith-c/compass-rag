"""Rotary positional embeddings (RoPE) — Su et al. 2021.

RoPE encodes absolute positions as rotations of every pair of hidden
dimensions. The key property is that the rotation applied to the query at
position ``i`` and the key at position ``j`` cancels out into a function
of ``i - j`` — so attention effectively sees *relative* positions without
adding a bias term.

We precompute the cos/sin table once per (seq_len, head_dim, theta) triple
and cache it on device. The cache is rebuilt when any of those change,
which happens rarely (usually only at model load).
"""

from __future__ import annotations

import torch


def build_rope_cache(
    seq_len: int,
    head_dim: int,
    theta: float,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(cos, sin)`` tables of shape ``(seq_len, head_dim)``.

    ``head_dim`` must be even because we rotate consecutive dimension pairs.
    """
    if head_dim % 2 != 0:
        raise ValueError(f"head_dim must be even, got {head_dim}")
    # inv_freq: (head_dim/2,)
    half = head_dim // 2
    freq_idx = torch.arange(0, half, dtype=torch.float32, device=device)
    inv_freq = 1.0 / (theta ** (freq_idx * 2.0 / head_dim))
    positions = torch.arange(seq_len, dtype=torch.float32, device=device)
    # angles: (seq_len, head_dim/2)
    angles = torch.outer(positions, inv_freq)
    # duplicate to full head_dim by repeating each half-pair: (a, a, b, b, ...)
    cos = torch.cos(angles).repeat_interleave(2, dim=-1).to(dtype)
    sin = torch.sin(angles).repeat_interleave(2, dim=-1).to(dtype)
    return cos, sin


def apply_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Apply RoPE to ``x`` of shape ``(B, H, T, D)``.

    ``cos``/``sin`` must be ``(T, D)`` or broadcastable to ``x``. Pairs of
    adjacent dimensions are rotated: ``(x0, x1) -> (x0*c - x1*s, x0*s + x1*c)``.
    """
    # x shape: (..., T, D)
    # Build the "rotated" tensor [-x1, x0, -x3, x2, ...] by reshaping into pairs.
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    rot = torch.stack((-x2, x1), dim=-1).reshape_as(x)
    # Broadcast cos/sin: they're (T, D); x is (B, H, T, D).
    return x * cos + rot * sin
