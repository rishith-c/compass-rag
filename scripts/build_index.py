"""Build the COMPASS retrieval indexes from the demo corpus.

Steps:
    1. Load the corpus.
    2. Chunk each document by paragraph.
    3. Load (or train) the BPE tokenizer over chunk text.
    4. Load (or init) the embed model; encode all chunks.
    5. Build the HNSW index + vector store.
    6. Fit BM25 over the same chunks.
    7. Persist everything under ``indexes/``.

All artifact paths are resolved relative to the project root (two levels up
from this file) so the script works whether invoked from the repo root or
from inside ``scripts/``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np
import torch

# Make project root importable when running as a script.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from corpus import load_corpus  # noqa: E402
from embed import BPETokenizer, EMBED_SMALL, EmbedConfig, EmbedModel  # noqa: E402
from retrieval import BM25Index, Chunk, chunk_by_paragraphs  # noqa: E402
from vectordb import HNSWIndex, VectorStore  # noqa: E402


INDEX_DIR = PROJECT_ROOT / "indexes"
TOKENIZER_PATH = INDEX_DIR / "tokenizer.json"
EMBED_CKPT_PATH = PROJECT_ROOT / "checkpoints" / "embed.pt"
VECTORS_PATH = INDEX_DIR / "hnsw"
BM25_PATH = INDEX_DIR / "bm25.json"
CHUNKS_PATH = INDEX_DIR / "chunks.json"
STATS_PATH = INDEX_DIR / "stats.json"


# --------------------------------------------------------------------- chunks


def chunk_corpus(min_chars: int = 200, max_chars: int = 800) -> List[Chunk]:
    """Chunk every corpus document by paragraph."""
    docs = load_corpus()
    all_chunks: List[Chunk] = []
    for doc in docs:
        # ``chunk_by_paragraphs`` returns Chunks scoped to a single source.
        doc_chunks = chunk_by_paragraphs(
            doc.content,
            max_chars=max_chars,
            min_chars=min_chars,
            source=doc.source,
        )
        all_chunks.extend(doc_chunks)
    return all_chunks


# ------------------------------------------------------------------ tokenizer


def load_or_train_tokenizer(
    chunks: Sequence[Chunk],
    vocab_size: int,
    verbose: bool = False,
) -> BPETokenizer:
    """Load an existing tokenizer if present; otherwise train one on chunk text.

    Priority: (1) index tokenizer if already built, (2) embedder's tokenizer
    (so vocab matches the trained embedder weights), (3) fresh training.
    """
    if TOKENIZER_PATH.exists():
        return BPETokenizer.load(TOKENIZER_PATH)
    TOKENIZER_PATH.parent.mkdir(parents=True, exist_ok=True)
    # Prefer the tokenizer that was saved alongside the trained embedder,
    # so the vocab (and pad_id) match the loaded checkpoint weights.
    from pathlib import Path
    embed_tok = Path("checkpoints/embed_tokenizer.json")
    if embed_tok.exists():
        tok = BPETokenizer.load(embed_tok)
        tok.save(TOKENIZER_PATH)
        return tok
    corpus_text = "\n\n".join(c.text for c in chunks)
    tok = BPETokenizer()
    tok.train(corpus_text, vocab_size=vocab_size, verbose=verbose)
    tok.save(TOKENIZER_PATH)
    return tok


# --------------------------------------------------------------- embed model


def load_or_init_embed_model(
    cfg: EmbedConfig,
    tokenizer: BPETokenizer,
) -> EmbedModel:
    """Load an embed checkpoint if present; otherwise use random-init weights.

    Random init is fine for a smoke test: retrieval still runs, it's just
    less accurate. For real recall, call ``embed.train_embedder`` first.
    """
    cfg = cfg.with_vocab(tokenizer.vocab_size)
    if EMBED_CKPT_PATH.exists():
        state = torch.load(EMBED_CKPT_PATH, map_location="cpu", weights_only=False)
        # Use config stored in checkpoint if present (trainer saves as
        # {"model": sd, "config": dict, "pad_id": int})
        if isinstance(state, dict) and "config" in state and isinstance(state["config"], dict):
            from embed.config import EmbedConfig
            cfg = EmbedConfig(**state["config"])
        model = EmbedModel(cfg, pad_id=tokenizer.pad_id)
        if isinstance(state, dict) and "state_dict" in state:
            model.load_state_dict(state["state_dict"])
        elif isinstance(state, dict) and "model" in state:
            model.load_state_dict(state["model"])
        else:
            model.load_state_dict(state)
    else:
        model = EmbedModel(cfg, pad_id=tokenizer.pad_id)
    model.eval()
    return model


class _EmbedEncoder:
    """Adapter: ``encode(List[str]) -> np.ndarray`` using the embed model."""

    def __init__(self, model: EmbedModel, tokenizer: BPETokenizer, max_len: int) -> None:
        self._model = model
        self._tokenizer = tokenizer
        self._max_len = int(max_len)

    @torch.no_grad()
    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._model.cfg.embed_dim), dtype=np.float32)
        all_ids, all_masks = self._tokenizer.encode_batch(texts, max_len=self._max_len)
        input_ids = torch.tensor(all_ids, dtype=torch.long)
        mask = torch.tensor(all_masks, dtype=torch.long)
        vecs = self._model.encode(input_ids, attention_mask=mask)
        return vecs.cpu().numpy().astype(np.float32)


# -------------------------------------------------------------- vector store


class _VectorStoreAdapter:
    """Adapter for :class:`retrieval.pipeline.RetrievalPipeline`.

    The pipeline expects a store with ``add(doc_ids, vectors)`` and
    ``search(query_vec, k) -> List[Tuple[int, float]]``. We wrap a
    :class:`vectordb.VectorStore` to provide exactly that.
    """

    def __init__(self, store: VectorStore) -> None:
        self._store = store

    def add(self, doc_ids: Sequence[int], vectors: np.ndarray) -> None:
        # VectorStore.add_documents wants texts + embeddings + ids + metadata.
        # We don't re-store text here (the pipeline already keeps chunks), so
        # pass through as empty placeholders.
        texts = ["" for _ in doc_ids]
        self._store.add_documents(texts=texts, embeddings=vectors, ids=list(doc_ids))

    def search(self, query_vec: np.ndarray, k: int) -> List[Tuple[int, float]]:
        hits = self._store.query(query_vec, k=k)
        # Convert cosine distance into a similarity score (higher is better)
        # so the hybrid layer's RRF works on sensible rank order.
        return [(int(doc_id), 1.0 - float(dist)) for doc_id, dist, _ in hits]


# ------------------------------------------------------------------ main


def build(*, vocab_size: int = 4000) -> dict:
    """Build all artifacts. Returns a stats dict that is also written to disk."""
    t0 = time.perf_counter()
    INDEX_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/6] chunking corpus…", flush=True)
    chunks = chunk_corpus()
    print(f"       → {len(chunks)} chunks across {len({c.source for c in chunks})} docs")

    print("[2/6] tokenizer…", flush=True)
    tok = load_or_train_tokenizer(chunks, vocab_size=vocab_size, verbose=False)
    print(f"       → vocab size {tok.vocab_size}")

    print("[3/6] embed model…", flush=True)
    cfg = EMBED_SMALL
    model = load_or_init_embed_model(cfg, tok)
    encoder = _EmbedEncoder(model, tok, max_len=cfg.max_seq_len)

    print("[4/6] encoding + HNSW…", flush=True)
    texts = [c.text for c in chunks]
    doc_ids = list(range(len(chunks)))
    vectors = encoder.encode(texts)
    hnsw = HNSWIndex(dim=vectors.shape[1], metric="cosine")
    store = VectorStore(hnsw)
    # Store chunk text + source in metadata for standalone inspection.
    meta = [{"text": c.text, "source": c.source, "chunk_idx": c.chunk_idx} for c in chunks]
    store.add_documents(texts=texts, embeddings=vectors, metadata=meta, ids=doc_ids)
    store.save(VECTORS_PATH)

    print("[5/6] BM25…", flush=True)
    bm25 = BM25Index()
    bm25.add(doc_ids, texts)
    bm25.save(BM25_PATH)

    print("[6/6] persist chunks…", flush=True)
    chunks_payload = [
        {
            "id": i,
            "text": c.text,
            "source": c.source,
            "chunk_idx": c.chunk_idx,
            "char_start": c.char_start,
            "char_end": c.char_end,
        }
        for i, c in enumerate(chunks)
    ]
    CHUNKS_PATH.write_text(json.dumps(chunks_payload, indent=2))

    stats = {
        "num_chunks": len(chunks),
        "num_docs": len({c.source for c in chunks}),
        "avg_chunk_chars": int(sum(len(c.text) for c in chunks) / max(len(chunks), 1)),
        "embed_dim": int(vectors.shape[1]),
        "vocab_size": int(tok.vocab_size),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    STATS_PATH.write_text(json.dumps(stats, indent=2))
    print("done. stats:", stats)
    return stats


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build COMPASS retrieval indexes.")
    parser.add_argument("--vocab-size", type=int, default=4000, help="BPE vocab size.")
    args = parser.parse_args(argv)
    build(vocab_size=args.vocab_size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
