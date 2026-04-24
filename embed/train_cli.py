"""CLI entrypoint: python -m embed.train_cli --preset tiny --epochs 15 ..."""

from __future__ import annotations

import argparse

import torch

from .config import PRESETS, EmbedConfig
from .trainer import TrainConfig, train_embedder


def _pick_device(explicit: str) -> str:
    if explicit != "auto":
        return explicit
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train a COMPASS sentence-embedding model.")
    p.add_argument("--preset", choices=sorted(PRESETS.keys()), default="tiny")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--num-pairs", type=int, default=5000)
    p.add_argument("--val-frac", type=float, default=0.1)
    p.add_argument("--warmup-frac", type=float, default=0.1)
    p.add_argument("--tokenizer-vocab-size", type=int, default=4000)
    p.add_argument("--seed", type=int, default=13)
    p.add_argument("--device", default="auto", help="auto|cpu|mps|cuda")
    p.add_argument("--checkpoint-dir", default="checkpoints")
    p.add_argument("--history-path", default="embed_history.json")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    preset: EmbedConfig = PRESETS[args.preset]
    device = _pick_device(args.device)

    tcfg = TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        warmup_frac=args.warmup_frac,
        num_pairs=args.num_pairs,
        val_frac=args.val_frac,
        seed=args.seed,
        device=device,
        checkpoint_dir=args.checkpoint_dir,
        history_path=args.history_path,
        tokenizer_vocab_size=args.tokenizer_vocab_size,
    )

    print(f"[train] preset={args.preset} device={device} pairs={args.num_pairs}")
    model, tokenizer, state = train_embedder(preset, tcfg, verbose=True)
    print(
        f"[done] best val R@1 = {state.best_r_at_1:.3f} "
        f"at epoch {state.best_epoch} | "
        f"tokenizer_vocab={tokenizer.vocab_size} | "
        f"params={model.num_parameters():,}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
