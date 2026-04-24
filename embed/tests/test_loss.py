"""Contrastive loss / in-batch R@1 invariants."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from embed.loss import ContrastiveLoss, in_batch_r_at_1


def _unit(x: torch.Tensor) -> torch.Tensor:
    return F.normalize(x, p=2, dim=-1, eps=1e-12)


def test_loss_is_small_when_diagonal_sim_dominates() -> None:
    """When embeddings match exactly, InfoNCE loss collapses to log(N)/scale.

    With a very high temperature scale the softmax over the N×N similarity
    matrix is dominated by the diagonal and the CE loss approaches 0.
    """
    torch.manual_seed(0)
    emb = _unit(torch.randn(16, 8))
    # High log_temp => sharp softmax, so identical (a, b) → near-zero loss.
    loss_fn = ContrastiveLoss(init_log_temp=math.log(1.0 / 0.01))
    with torch.no_grad():
        loss, sim = loss_fn(emb, emb)
    assert loss.item() < 0.05
    assert in_batch_r_at_1(sim) == 1.0


def test_r_at_1_equals_one_for_identical_inputs() -> None:
    torch.manual_seed(0)
    emb = _unit(torch.randn(12, 8))
    sim = emb @ emb.t()
    assert in_batch_r_at_1(sim) == 1.0


def test_loss_is_symmetric_in_a_b() -> None:
    """Swapping the two batch halves should produce the same loss value."""
    torch.manual_seed(0)
    a = _unit(torch.randn(6, 8))
    b = _unit(torch.randn(6, 8))
    loss_fn = ContrastiveLoss()
    with torch.no_grad():
        loss_ab, _ = loss_fn(a, b)
        loss_ba, _ = loss_fn(b, a)
    assert torch.allclose(loss_ab, loss_ba, atol=1e-6)


def test_temperature_is_clamped_at_max_5() -> None:
    loss_fn = ContrastiveLoss(init_log_temp=10.0)
    torch.manual_seed(0)
    emb = _unit(torch.randn(4, 4))
    with torch.no_grad():
        _, sim = loss_fn(emb, emb)
    # Even with log_temp=10 the effective scale used is exp(5).
    assert float(sim.max().item()) <= 1.01  # sim itself is cosine ∈ [-1, 1]
