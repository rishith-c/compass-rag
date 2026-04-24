"""Cross-encoder reranker tests (shape checks + smoke reranking).

The reranker's *accuracy* depends on training, which is out of scope here.
These tests just verify that:
- the model produces a scalar per input pair (correct output shape);
- ``rerank`` reorders candidates by ``cross_score`` and preserves immutability;
- ``encode_pair`` obeys ``max_seq_len``.
"""

from __future__ import annotations

import pytest
import torch

from retrieval.hybrid import RetrievalResult
from retrieval.reranker import (
    CrossEncoderConfig,
    CrossEncoderModel,
    CrossEncoderReranker,
    encode_pair,
)


def _tiny_cfg() -> CrossEncoderConfig:
    # vocab_size matches the FakeTokenizer fixture so token ids stay in range.
    return CrossEncoderConfig(
        vocab_size=256,
        max_seq_len=32,
        d_model=16,
        n_layer=1,
        n_head=2,
        d_ff=32,
        dropout=0.0,
    )


def test_model_outputs_scalar_per_example(fake_tokenizer) -> None:
    cfg = _tiny_cfg()
    model = CrossEncoderModel(cfg).eval()
    ids, mask, seg = encode_pair(fake_tokenizer, "a quick question", "a quick answer", cfg)
    batch_ids = torch.stack([ids, ids])
    batch_mask = torch.stack([mask, mask])
    batch_seg = torch.stack([seg, seg])

    with torch.no_grad():
        out = model(batch_ids, batch_mask, batch_seg)

    # Shape (B,) scalar per example.
    assert out.shape == (2,)
    assert torch.isfinite(out).all()


def test_encode_pair_respects_max_seq_len(fake_tokenizer) -> None:
    cfg = _tiny_cfg()
    long_doc = " ".join(f"w{i}" for i in range(500))
    ids, mask, seg = encode_pair(fake_tokenizer, "query", long_doc, cfg)

    assert ids.shape == (cfg.max_seq_len,)
    assert mask.shape == (cfg.max_seq_len,)
    assert seg.shape == (cfg.max_seq_len,)
    # First token is always [CLS].
    assert int(ids[0]) == cfg.cls_id
    # At least one [SEP] between segments and possibly another at the end.
    assert cfg.sep_id in ids.tolist()


def test_encode_pair_pads_short_inputs(fake_tokenizer) -> None:
    cfg = _tiny_cfg()
    ids, mask, _ = encode_pair(fake_tokenizer, "q", "d", cfg)
    # Short inputs are padded up to max_seq_len.
    assert ids.shape == (cfg.max_seq_len,)
    # Padding positions carry pad_id and mask 0.
    pad_mask = mask == 0
    assert (ids[pad_mask] == cfg.pad_id).all()


def test_reranker_sorts_and_populates_cross_score(fake_tokenizer) -> None:
    cfg = _tiny_cfg()
    torch.manual_seed(0)
    model = CrossEncoderModel(cfg).eval()
    reranker = CrossEncoderReranker(model, fake_tokenizer, batch_size=4, device="cpu")

    candidates = [
        RetrievalResult(doc_id=10, text="apple pie recipe", rrf_score=0.1),
        RetrievalResult(doc_id=11, text="diesel engine manual", rrf_score=0.2),
        RetrievalResult(doc_id=12, text="python programming tutorial", rrf_score=0.3),
    ]
    out = reranker.rerank("how to bake apples", candidates, top_k=3)

    # All candidates returned with cross_score populated.
    assert len(out) == 3
    for r in out:
        assert r.cross_score is not None
        assert 0.0 <= r.cross_score <= 1.0

    # Sorted descending by cross_score.
    scores = [r.cross_score for r in out]
    assert scores == sorted(scores, reverse=True)

    # Immutability: original candidates untouched.
    assert all(c.cross_score is None for c in candidates)


def test_reranker_empty_input(fake_tokenizer) -> None:
    cfg = _tiny_cfg()
    model = CrossEncoderModel(cfg).eval()
    reranker = CrossEncoderReranker(model, fake_tokenizer, device="cpu")
    assert reranker.rerank("anything", [], top_k=5) == []


def test_reranker_top_k_truncates(fake_tokenizer) -> None:
    cfg = _tiny_cfg()
    model = CrossEncoderModel(cfg).eval()
    reranker = CrossEncoderReranker(model, fake_tokenizer, device="cpu")
    candidates = [
        RetrievalResult(doc_id=i, text=f"doc text number {i}", rrf_score=1.0)
        for i in range(5)
    ]
    out = reranker.rerank("query", candidates, top_k=2)
    assert len(out) == 2


def test_reranker_invalid_top_k(fake_tokenizer) -> None:
    cfg = _tiny_cfg()
    model = CrossEncoderModel(cfg).eval()
    reranker = CrossEncoderReranker(model, fake_tokenizer, device="cpu")
    candidates = [RetrievalResult(doc_id=0, text="x", rrf_score=0.1)]
    with pytest.raises(ValueError, match="top_k must be positive"):
        reranker.rerank("q", candidates, top_k=0)


def test_cross_encoder_config_validates() -> None:
    with pytest.raises(ValueError):
        CrossEncoderConfig(d_model=10, n_head=3)  # not divisible
    with pytest.raises(ValueError):
        CrossEncoderConfig(max_seq_len=1)
    with pytest.raises(ValueError):
        CrossEncoderConfig(dropout=1.5)
