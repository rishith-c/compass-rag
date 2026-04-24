"""CLI: python -m embed.encode_cli --text "hello world" --checkpoint ckpt.pt

Loads a trained EmbedModel checkpoint + tokenizer, encodes the input text,
and prints a preview of the resulting L2-normalised vector.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import torch

from .config import EmbedConfig
from .model import EmbedModel
from .tokenizer import BPETokenizer


def _pick_device(explicit: str) -> str:
    if explicit != "auto":
        return explicit
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _load_model(
    checkpoint_path: Path,
    tokenizer_path: Path,
    device: torch.device,
) -> Tuple[EmbedModel, BPETokenizer]:
    payload = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = EmbedConfig(**payload["config"])
    pad_id = int(payload.get("pad_id", 0))
    tokenizer = BPETokenizer.load(tokenizer_path)
    model = EmbedModel(cfg, pad_id=pad_id).to(device)
    model.load_state_dict(payload["model"])
    model.eval()
    return model, tokenizer


def encode_text(
    model: EmbedModel,
    tokenizer: BPETokenizer,
    text: str,
    device: torch.device,
) -> torch.Tensor:
    ids = tokenizer.encode(
        text, add_special=True, max_len=model.cfg.max_seq_len
    )
    attn = [1] * len(ids) + [0] * (model.cfg.max_seq_len - len(ids))
    ids = ids + [tokenizer.pad_id] * (model.cfg.max_seq_len - len(ids))
    input_ids = torch.tensor([ids[: model.cfg.max_seq_len]], dtype=torch.long, device=device)
    mask = torch.tensor([attn[: model.cfg.max_seq_len]], dtype=torch.long, device=device)
    with torch.no_grad():
        return model.encode(input_ids, mask).squeeze(0).cpu()


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Encode text with a trained EmbedModel.")
    p.add_argument("--text", required=True, help="Text to embed.")
    p.add_argument(
        "--checkpoint",
        default="checkpoints/embed.pt",
        help="Path to model checkpoint.",
    )
    p.add_argument(
        "--tokenizer",
        default="checkpoints/embed_tokenizer.json",
        help="Path to BPE tokenizer json.",
    )
    p.add_argument("--device", default="auto", help="auto|cpu|mps|cuda")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    device = torch.device(_pick_device(args.device))

    model, tokenizer = _load_model(
        Path(args.checkpoint), Path(args.tokenizer), device
    )
    vec = encode_text(model, tokenizer, args.text, device)

    preview = ", ".join(f"{v:+.4f}" for v in vec[:10].tolist())
    print(f"[text] {args.text!r}")
    print(f"[embed] dim={vec.numel()}  norm={vec.norm().item():.4f}")
    print(f"[embed] min={vec.min().item():+.4f}  max={vec.max().item():+.4f}")
    print(f"[embed] first-10: [{preview}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
