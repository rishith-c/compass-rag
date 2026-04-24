"""Contrastive loss and in-batch retrieval metrics.

Symmetric InfoNCE with a learned temperature: for a batch of N aligned pairs
(a_i, b_i), (a_i, b_j) is a positive when i==j and a negative otherwise.
Averaging anchor→target and target→anchor cross-entropy prevents the
embedding space from becoming lopsided toward one side of the pair.
"""

from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# Temperature bookkeeping: we store log(1/tau). tau=0.05 -> log_temp ≈ 3.0.
DEFAULT_INIT_LOG_TEMP: float = math.log(1.0 / 0.05)
# Clamp prevents exp(log_temp) from blowing up logits early in training.
MAX_LOG_TEMP: float = 5.0


class ContrastiveLoss(nn.Module):
    """Symmetric InfoNCE with learned temperature, clamped at MAX_LOG_TEMP."""

    def __init__(self, init_log_temp: float = DEFAULT_INIT_LOG_TEMP) -> None:
        super().__init__()
        self.log_temp = nn.Parameter(torch.tensor(float(init_log_temp)))

    def forward(
        self,
        emb_a: torch.Tensor,
        emb_b: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Args are assumed L2-normalised. Returns (loss, cosine-sim matrix)."""
        log_temp = self.log_temp.clamp(max=MAX_LOG_TEMP)
        scale = torch.exp(log_temp)

        sim = emb_a @ emb_b.t()
        logits = sim * scale
        targets = torch.arange(sim.size(0), device=sim.device)

        loss_ab = F.cross_entropy(logits, targets)
        loss_ba = F.cross_entropy(logits.t(), targets)
        return 0.5 * (loss_ab + loss_ba), sim


def in_batch_r_at_1(sim: torch.Tensor) -> float:
    """Fraction of anchors whose top-1 match in the batch is their true partner."""
    if sim.numel() == 0:
        return 0.0
    preds = sim.argmax(dim=-1)
    targets = torch.arange(sim.size(0), device=sim.device)
    return (preds == targets).float().mean().item()
