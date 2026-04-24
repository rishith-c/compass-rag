"""Train the RAG chat model on synthetic (context, query, answer) triples.

Data source: the paraphrase pairs in :mod:`embed.data`. For each pair
``(a, b)`` we treat ``a`` as the "context passage" and synthesize a factual
query over its concept, then generate a reference answer that cites ``[1]``.
This produces thousands of examples without any external data.

Training:
    - Loss: cross-entropy on the assistant response tokens only (the
      prompt + context + user question are masked out with ``-100``).
    - Optimizer: AdamW with weight decay, cosine learning-rate schedule with
      a short linear warmup, and gradient clipping.

The trainer is a plain function rather than a class so it's easy to call
from a notebook, script, or CLI — and just as easy to stub out in tests.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from embed.data import CONCEPTS, FACTUAL, generate_paraphrase_pairs

from .config import RAGChatConfig
from .model import RAGChatModel, save_rag_model
from .generator import format_prompt
from .tokenizer import RAGTokenizer


# Assistant response templates that always cite the single context chunk.
_ANSWER_TEMPLATES: Tuple[Callable[[str], str], ...] = (
    lambda concept: f"Based on the context [1], {concept} is well described there.",
    lambda concept: f"According to [1], {concept} is explained in the passage.",
    lambda concept: f"The context [1] addresses {concept} directly.",
    lambda concept: f"As [1] notes, {concept} is covered above.",
    lambda concept: f"Per [1], {concept} is the subject of the passage.",
)


# --------------------------------------------------------------------- types


@dataclass(frozen=True)
class RAGTrainingExample:
    """Immutable training example: prompt ids + label ids (with -100 mask)."""

    input_ids: List[int]
    label_ids: List[int]

    def __post_init__(self) -> None:  # type: ignore[override]
        if len(self.input_ids) != len(self.label_ids):
            raise ValueError("input_ids and label_ids must have the same length")


@dataclass(frozen=True)
class RAGTrainingTriple:
    """A raw training triple before tokenization."""

    context: str
    query: str
    answer: str
    source: str = "compass/synthetic"


# ------------------------------------------------------------------- dataset


def build_synthetic_triples(
    n: int = 2000,
    seed: int = 17,
) -> List[RAGTrainingTriple]:
    """Synthesize ``n`` (context, query, answer) triples from paraphrase pairs.

    Strategy:
        - Sample a paraphrase pair; treat the longer half as the context.
        - Pick the corresponding concept (best-effort: search CONCEPTS for a
          substring match; else take the last noun phrase).
        - Generate a FACTUAL-style query.
        - Fill an answer template that cites ``[1]``.
    """
    if n <= 0:
        raise ValueError("n must be positive")
    rng = random.Random(seed)
    pairs = generate_paraphrase_pairs(n=n, seed=seed)
    triples: List[RAGTrainingTriple] = []
    for a, b in pairs:
        context = a if len(a) >= len(b) else b
        concept = _match_concept(context) or _fallback_concept(context)
        query = rng.choice(FACTUAL)(concept)
        answer = rng.choice(_ANSWER_TEMPLATES)(concept)
        triples.append(
            RAGTrainingTriple(context=context, query=query, answer=answer)
        )
    return triples


def _match_concept(text: str) -> Optional[str]:
    """Return the first CONCEPTS entry that appears in ``text``."""
    low = text.lower()
    for concept in CONCEPTS:
        if concept.lower() in low:
            return concept
    return None


def _fallback_concept(text: str) -> str:
    """Crude fallback: last non-trivial word of the utterance."""
    tokens = [t.strip(".,!?:;") for t in text.split()]
    tokens = [t for t in tokens if t and t.lower() not in {"what", "is", "the", "a", "an"}]
    return tokens[-1] if tokens else "the topic"


class RAGTripleDataset(Dataset):
    """Tokenize RAG triples; returns label-masked training examples."""

    def __init__(
        self,
        triples: Sequence[RAGTrainingTriple],
        tokenizer: RAGTokenizer,
        max_len: int,
    ) -> None:
        self._triples = list(triples)
        self._tokenizer = tokenizer
        self._max_len = int(max_len)

    def __len__(self) -> int:
        return len(self._triples)

    def __getitem__(self, idx: int) -> RAGTrainingExample:
        triple = self._triples[idx]
        # A "chunk" just needs .text and .source for format_prompt. A local
        # namedtuple keeps this dataset self-contained (doesn't pull
        # retrieval.Chunk into the training loop unnecessarily).
        from collections import namedtuple

        Ctx = namedtuple("Ctx", ["text", "source"])
        prompt_no_answer = format_prompt(
            triple.query, [Ctx(text=triple.context, source=triple.source)]
        )
        # Encode the prompt (which already ends with ``<|asst|>``) and then the
        # answer + ``<|end|>``. Only the answer section contributes to the loss.
        prompt_ids = self._tokenizer.encode(prompt_no_answer)
        answer_ids = self._tokenizer.encode(triple.answer)
        end_id = self._tokenizer.end_id
        full_ids = prompt_ids + answer_ids + [end_id]

        # Truncate from the left (drop context first, keep the assistant turn).
        if len(full_ids) > self._max_len:
            full_ids = full_ids[-self._max_len :]
            # Recompute prompt_len for the truncated sequence: everything
            # before the first token of ``answer_ids`` within the window.
            # Because we truncated from the left, count how many prompt
            # tokens survived.
            surviving_prompt = max(0, self._max_len - (len(answer_ids) + 1))
            prompt_len = surviving_prompt
        else:
            prompt_len = len(prompt_ids)

        label_ids = [-100] * prompt_len + full_ids[prompt_len:]
        # Labels must align with predicted-next-token: for teacher-forcing
        # we align labels[i] with predictions at position i. Shifting is done
        # inside the loss computation in :func:`_compute_loss`.
        return RAGTrainingExample(input_ids=full_ids, label_ids=label_ids)


def _pad_batch(
    batch: Sequence[RAGTrainingExample], pad_id: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Stack examples into ``(input_ids, label_ids)`` long tensors."""
    max_t = max(len(ex.input_ids) for ex in batch)
    b = len(batch)
    input_ids = torch.full((b, max_t), pad_id, dtype=torch.long)
    label_ids = torch.full((b, max_t), -100, dtype=torch.long)
    for i, ex in enumerate(batch):
        n = len(ex.input_ids)
        input_ids[i, :n] = torch.tensor(ex.input_ids, dtype=torch.long)
        label_ids[i, :n] = torch.tensor(ex.label_ids, dtype=torch.long)
    return input_ids, label_ids


def _collate(batch: Sequence[RAGTrainingExample], pad_id: int):
    return _pad_batch(batch, pad_id)


# -------------------------------------------------------------------- trainer


def _cosine_lr(step: int, total: int, *, warmup: int, base_lr: float) -> float:
    """Cosine schedule with linear warmup. Returns an absolute LR for ``step``."""
    if total <= 0:
        return base_lr
    if step < warmup:
        return base_lr * float(step + 1) / max(warmup, 1)
    progress = (step - warmup) / max(1, total - warmup)
    progress = min(max(progress, 0.0), 1.0)
    return 0.5 * base_lr * (1.0 + math.cos(math.pi * progress))


def _compute_loss(
    model: RAGChatModel,
    input_ids: torch.Tensor,
    label_ids: torch.Tensor,
) -> torch.Tensor:
    """Shifted cross-entropy on positions with labels != -100."""
    logits = model(input_ids)
    # Next-token prediction: predict label[t+1] from logits at position t.
    shifted_logits = logits[:, :-1, :].contiguous()
    shifted_labels = label_ids[:, 1:].contiguous()
    loss_fn = nn.CrossEntropyLoss(ignore_index=-100)
    return loss_fn(shifted_logits.view(-1, shifted_logits.size(-1)), shifted_labels.view(-1))


def train_rag_model(
    model: RAGChatModel,
    dataset: RAGTripleDataset,
    *,
    epochs: int = 1,
    batch_size: int = 8,
    lr: float = 3e-4,
    weight_decay: float = 0.01,
    warmup_steps: int = 100,
    grad_clip: float = 1.0,
    device: Optional[str] = None,
    log_every: int = 50,
    log_fn: Optional[Callable[[int, float, float], None]] = None,
    checkpoint_path: Optional[Path | str] = None,
) -> RAGChatModel:
    """Fit ``model`` on ``dataset`` with AdamW + cosine LR + grad clipping.

    Returns the trained model. If ``checkpoint_path`` is provided, saves a
    final checkpoint there after the last epoch.
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).train()

    pad_id = dataset._tokenizer.pad_id
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=lambda b: _collate(b, pad_id),
    )
    total_steps = max(1, epochs * len(loader))
    optim = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    step = 0
    for _ in range(epochs):
        for input_ids, label_ids in loader:
            input_ids = input_ids.to(device)
            label_ids = label_ids.to(device)

            current_lr = _cosine_lr(step, total_steps, warmup=warmup_steps, base_lr=lr)
            for group in optim.param_groups:
                group["lr"] = current_lr

            loss = _compute_loss(model, input_ids, label_ids)

            optim.zero_grad(set_to_none=True)
            loss.backward()
            if grad_clip and grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optim.step()

            step += 1
            if log_fn is not None and step % max(log_every, 1) == 0:
                log_fn(step, float(loss.detach().cpu()), current_lr)

    model.eval()
    if checkpoint_path is not None:
        save_rag_model(model, checkpoint_path)
    return model
