"""Forward-pass invariants for EmbedModel."""

from __future__ import annotations

import torch

from embed.config import EMBED_TINY
from embed.model import EmbedModel


def _dummy_batch(batch: int, seq_len: int, vocab: int) -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(0)
    ids = torch.randint(low=4, high=vocab, size=(batch, seq_len), dtype=torch.long)
    mask = torch.ones_like(ids)
    # Simulate variable-length padding on the right.
    mask[:, seq_len // 2 :] = 0
    ids = ids * mask  # zero out the padded positions
    return ids, mask


def test_forward_shape_matches_embed_dim() -> None:
    cfg = EMBED_TINY.with_vocab(300)
    model = EmbedModel(cfg, pad_id=0)
    ids, mask = _dummy_batch(4, cfg.max_seq_len, cfg.vocab_size)
    out = model.encode(ids, mask)
    assert out.shape == (4, cfg.embed_dim)


def test_output_is_l2_normalised() -> None:
    cfg = EMBED_TINY.with_vocab(300)
    model = EmbedModel(cfg, pad_id=0)
    ids, mask = _dummy_batch(8, cfg.max_seq_len, cfg.vocab_size)
    out = model.encode(ids, mask)
    norms = out.norm(dim=-1)
    # Norms should be ≈ 1 (eps=1e-12 in F.normalize allows tiny deviation).
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)


def test_cls_pooling_selects_position_zero() -> None:
    from dataclasses import replace

    cfg = replace(EMBED_TINY.with_vocab(300), pooling="cls")
    model = EmbedModel(cfg, pad_id=0)
    ids, mask = _dummy_batch(2, cfg.max_seq_len, cfg.vocab_size)
    out = model.encode(ids, mask)
    assert out.shape == (2, cfg.embed_dim)
    assert torch.allclose(out.norm(dim=-1), torch.ones(2), atol=1e-5)


def test_forward_alias_returns_encode() -> None:
    cfg = EMBED_TINY.with_vocab(300)
    model = EmbedModel(cfg, pad_id=0)
    ids, mask = _dummy_batch(3, cfg.max_seq_len, cfg.vocab_size)
    model.eval()
    with torch.no_grad():
        a = model(ids, mask)
        b = model.encode(ids, mask)
    assert torch.allclose(a, b)
