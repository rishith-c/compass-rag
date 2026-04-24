"""Cross-encoder reranker for COMPASS retrieval.

A cross-encoder concatenates ``query`` and ``document`` into a single token
sequence (separated by a ``[SEP]`` token), runs a small bidirectional
transformer over it, and produces a scalar relevance score via a linear head
on a pooled representation. Unlike the bi-encoder used for first-stage
retrieval, the cross-encoder lets every query token attend to every document
token — more expensive, but much more accurate for top-k reranking.

Scoring at inference time::

    score(query, doc) = sigmoid(head · pool(encode(query, doc)))

Training is binary cross-entropy against a label of 1 for matched
(query, passage) pairs and 0 for random mismatches. The :func:`train_reranker`
function handles the standard training loop; downstream agents can call it
with their own dataloader.

The model code itself lives in :mod:`retrieval.reranker_model` — this module
focuses on the training + inference surface that callers interact with.
"""

from __future__ import annotations

from typing import Callable, List, Optional, Protocol, Sequence, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from .hybrid import RetrievalResult
from .reranker_model import (
    CrossEncoderConfig,
    CrossEncoderModel,
    encode_pair,
)

__all__ = [
    "CrossEncoderConfig",
    "CrossEncoderModel",
    "CrossEncoderReranker",
    "PairDataset",
    "encode_pair",
    "train_reranker",
]


class _Tokenizer(Protocol):
    def encode(self, text: str) -> List[int]:  # pragma: no cover - protocol
        ...


# -------------------------------------------------------------------- dataset


class PairDataset(Dataset):
    """Dataset of ``(query, doc, label)`` triples for BCE training.

    Labels should be in ``{0.0, 1.0}``. The dataset tokenizes lazily so
    ``__init__`` stays cheap on very large corpora.
    """

    def __init__(
        self,
        pairs: Sequence[Tuple[str, str, float]],
        tokenizer: _Tokenizer,
        cfg: CrossEncoderConfig,
    ) -> None:
        self._pairs = list(pairs)
        self._tokenizer = tokenizer
        self._cfg = cfg

    def __len__(self) -> int:
        return len(self._pairs)

    def __getitem__(self, idx: int) -> dict:
        query, doc, label = self._pairs[idx]
        ids, mask, seg = encode_pair(self._tokenizer, query, doc, self._cfg)
        return {
            "input_ids": ids,
            "attention_mask": mask,
            "segment_ids": seg,
            "label": torch.tensor(float(label), dtype=torch.float32),
        }


# -------------------------------------------------------------------- trainer


def train_reranker(
    model: CrossEncoderModel,
    dataset: PairDataset,
    *,
    epochs: int = 1,
    batch_size: int = 16,
    lr: float = 2e-4,
    weight_decay: float = 0.01,
    device: Optional[str] = None,
    shuffle: bool = True,
    log_every: int = 50,
    log_fn: Optional[Callable[[int, float], None]] = None,
) -> CrossEncoderModel:
    """Train ``model`` with BCE loss on ``dataset``.

    Returns the same ``model`` for fluent usage. The caller owns checkpointing;
    this function does not write to disk.
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.train()

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
    optim = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()

    step = 0
    for _ in range(epochs):
        for batch in loader:
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            seg = batch["segment_ids"].to(device)
            labels = batch["label"].to(device)

            logits = model(ids, mask, seg)
            loss = loss_fn(logits, labels)

            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()

            step += 1
            if log_fn is not None and step % log_every == 0:
                log_fn(step, float(loss.detach().cpu()))
    return model


# ------------------------------------------------------------------- reranker


class CrossEncoderReranker:
    """Score-and-sort candidate passages with the cross-encoder.

    The reranker holds the model + tokenizer but is stateless w.r.t. queries.
    Scores are sigmoid-ed logits in ``[0, 1]`` so they're directly
    interpretable as relevance probabilities.
    """

    def __init__(
        self,
        model: CrossEncoderModel,
        tokenizer: _Tokenizer,
        device: Optional[str] = None,
        batch_size: int = 16,
    ) -> None:
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self._model = model.to(device)
        self._model.eval()
        self._tokenizer = tokenizer
        self._device = device
        self._batch_size = batch_size

    @torch.no_grad()
    def score(self, query: str, docs: Sequence[str]) -> List[float]:
        """Return a probability in ``[0, 1]`` for each ``(query, doc)`` pair."""
        if not docs:
            return []
        cfg = self._model.cfg
        encoded = [encode_pair(self._tokenizer, query, doc, cfg) for doc in docs]

        out: List[float] = []
        for i in range(0, len(encoded), self._batch_size):
            batch = encoded[i : i + self._batch_size]
            ids = torch.stack([b[0] for b in batch]).to(self._device)
            mask = torch.stack([b[1] for b in batch]).to(self._device)
            seg = torch.stack([b[2] for b in batch]).to(self._device)
            logits = self._model(ids, mask, seg)
            probs = torch.sigmoid(logits).detach().cpu().tolist()
            out.extend(float(p) for p in probs)
        return out

    def rerank(
        self,
        query: str,
        candidates: Sequence[RetrievalResult],
        top_k: int,
    ) -> List[RetrievalResult]:
        """Return the top-``top_k`` candidates sorted by cross-encoder score.

        Each returned :class:`RetrievalResult` has its ``cross_score`` field
        populated. Ties are broken by the original ``rrf_score`` (stable).
        """
        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}")
        if not candidates:
            return []

        texts = [c.text for c in candidates]
        scores = self.score(query, texts)

        scored = [
            candidate.with_scores(cross_score=float(score))
            for candidate, score in zip(candidates, scores)
        ]
        # Sort by cross score desc; break ties on rrf_score then doc_id for
        # determinism across runs.
        scored.sort(
            key=lambda r: (
                -(r.cross_score if r.cross_score is not None else 0.0),
                -r.rrf_score,
                r.doc_id,
            )
        )
        return scored[:top_k]
