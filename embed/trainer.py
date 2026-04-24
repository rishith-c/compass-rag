"""Contrastive trainer for sentence embeddings.

Drives training with symmetric InfoNCE + in-batch negatives (see `loss.py`),
AdamW, and linear-warmup-cosine-decay LR. Checkpoints the best model by
validation in-batch R@1, writes per-epoch metrics to `embed_history.json`.

Training geometry is intentionally small: the embedding model is modest,
paraphrase pairs are synthetic but well-structured, and the run is
reproducible under a fixed seed.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence, Tuple

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader

from .config import EmbedConfig
from .data import TextPairDataset, collate_fn, generate_paraphrase_pairs
from .loss import ContrastiveLoss, in_batch_r_at_1
from .model import EmbedModel
from .tokenizer import BPETokenizer


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 15
    batch_size: int = 64
    lr: float = 3e-4
    weight_decay: float = 0.01
    warmup_frac: float = 0.1
    num_pairs: int = 5000
    val_frac: float = 0.1
    max_grad_norm: float = 1.0
    seed: int = 13
    device: str = "cpu"
    checkpoint_dir: str = "checkpoints"
    history_path: str = "embed_history.json"
    tokenizer_vocab_size: int = 4000


@dataclass
class EpochMetrics:
    epoch: int
    train_loss: float
    val_loss: float
    val_r_at_1: float
    temperature: float


@dataclass
class TrainState:
    history: list[EpochMetrics] = field(default_factory=list)
    best_r_at_1: float = -1.0
    best_epoch: int = -1


def _warmup_cosine_lr(step: int, total_steps: int, warmup_steps: int) -> float:
    """Linear warmup to 1.0, then cosine decay to 0.0. Returns an LR multiplier."""
    if step < warmup_steps:
        return (step + 1) / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(max(progress, 0.0), 1.0)
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def _split_pairs(
    pairs: Sequence[Tuple[str, str]],
    val_frac: float,
    seed: int,
) -> Tuple[list[Tuple[str, str]], list[Tuple[str, str]]]:
    rng = random.Random(seed)
    shuffled = list(pairs)
    rng.shuffle(shuffled)
    n_val = max(1, int(len(shuffled) * val_frac))
    return shuffled[n_val:], shuffled[:n_val]


def _train_tokenizer(
    pairs: Sequence[Tuple[str, str]],
    vocab_size: int,
) -> BPETokenizer:
    corpus = "\n".join(a + "\n" + b for a, b in pairs)
    tok = BPETokenizer()
    tok.train(corpus, vocab_size=vocab_size)
    return tok


def _evaluate(
    model: EmbedModel,
    loss_fn: ContrastiveLoss,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_correct = 0.0
    total_count = 0
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            emb_a = model.encode(batch["input_ids_a"], batch["attention_mask_a"])
            emb_b = model.encode(batch["input_ids_b"], batch["attention_mask_b"])
            loss, sim = loss_fn(emb_a, emb_b)
            bs = emb_a.size(0)
            total_loss += loss.item() * bs
            total_correct += in_batch_r_at_1(sim) * bs
            total_count += bs
    if total_count == 0:
        return 0.0, 0.0
    return total_loss / total_count, total_correct / total_count


def _save_best(
    model: EmbedModel,
    tokenizer: BPETokenizer,
    cfg: EmbedConfig,
    ckpt_dir: Path,
) -> None:
    torch.save(
        {
            "model": model.state_dict(),
            "config": cfg.__dict__,
            "pad_id": tokenizer.pad_id,
        },
        ckpt_dir / "embed.pt",
    )
    tokenizer.save(ckpt_dir / "embed_tokenizer.json")


def _write_history(state: TrainState, path: str) -> None:
    payload = {
        "best_r_at_1": state.best_r_at_1,
        "best_epoch": state.best_epoch,
        "history": [m.__dict__ for m in state.history],
    }
    Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def train_embedder(
    cfg: EmbedConfig,
    tcfg: TrainConfig,
    pairs: Sequence[Tuple[str, str]] | None = None,
    tokenizer: BPETokenizer | None = None,
    verbose: bool = True,
) -> Tuple[EmbedModel, BPETokenizer, TrainState]:
    """End-to-end contrastive training. Returns (model, tokenizer, state)."""
    torch.manual_seed(tcfg.seed)

    pairs = list(pairs) if pairs is not None else generate_paraphrase_pairs(
        n=tcfg.num_pairs, seed=tcfg.seed
    )
    if tokenizer is None:
        tokenizer = _train_tokenizer(pairs, tcfg.tokenizer_vocab_size)

    cfg = cfg.with_vocab(tokenizer.vocab_size)
    device = torch.device(tcfg.device)

    train_pairs, val_pairs = _split_pairs(pairs, tcfg.val_frac, tcfg.seed)
    train_ds = TextPairDataset(train_pairs, tokenizer, max_len=cfg.max_seq_len)
    val_ds = TextPairDataset(val_pairs, tokenizer, max_len=cfg.max_seq_len)

    train_loader = DataLoader(
        train_ds,
        batch_size=tcfg.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=tcfg.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        drop_last=False,
    )

    model = EmbedModel(cfg, pad_id=tokenizer.pad_id).to(device)
    loss_fn = ContrastiveLoss().to(device)

    params = list(model.parameters()) + list(loss_fn.parameters())
    opt = AdamW(params, lr=tcfg.lr, weight_decay=tcfg.weight_decay)

    total_steps = max(1, tcfg.epochs * max(1, len(train_loader)))
    warmup_steps = max(1, int(total_steps * tcfg.warmup_frac))

    state = TrainState()
    ckpt_dir = Path(tcfg.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    global_step = 0
    for epoch in range(1, tcfg.epochs + 1):
        model.train()
        running_loss = 0.0
        running_count = 0
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            lr_mult = _warmup_cosine_lr(global_step, total_steps, warmup_steps)
            for g in opt.param_groups:
                g["lr"] = tcfg.lr * lr_mult

            emb_a = model.encode(batch["input_ids_a"], batch["attention_mask_a"])
            emb_b = model.encode(batch["input_ids_b"], batch["attention_mask_b"])
            loss, _ = loss_fn(emb_a, emb_b)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(params, tcfg.max_grad_norm)
            opt.step()

            bs = emb_a.size(0)
            running_loss += loss.item() * bs
            running_count += bs
            global_step += 1

        train_loss = running_loss / max(1, running_count)
        val_loss, val_r1 = _evaluate(model, loss_fn, val_loader, device)
        metrics = EpochMetrics(
            epoch=epoch,
            train_loss=train_loss,
            val_loss=val_loss,
            val_r_at_1=val_r1,
            temperature=float(torch.exp(loss_fn.log_temp).item()),
        )
        state.history.append(metrics)

        if val_r1 > state.best_r_at_1:
            state.best_r_at_1 = val_r1
            state.best_epoch = epoch
            _save_best(model, tokenizer, cfg, ckpt_dir)

        if verbose:
            print(
                f"[epoch {epoch:02d}] train_loss={train_loss:.4f} "
                f"val_loss={val_loss:.4f} val_R@1={val_r1:.3f} "
                f"temp={metrics.temperature:.2f}"
            )

        _write_history(state, tcfg.history_path)

    return model, tokenizer, state
