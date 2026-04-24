"""COMPASS quickstart: build an index and run a couple of queries.

Run::

    python quickstart.py

This script skips training (uses random-init embed and RAG models) so you
can validate the whole pipeline in seconds. For real retrieval quality,
train the embedder via ``embed.train_embedder`` and save the checkpoint
at ``checkpoints/embed.pt`` before running.
"""

from __future__ import annotations

import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from scripts.build_index import build
from scripts.load_pipeline import load_pipeline


SAMPLE_QUERIES = (
    "How does the water cycle move water around the earth?",
    "What caused the French Revolution?",
    "Why do vaccines produce herd immunity?",
)


def main() -> None:
    print("== build ==")
    build(vocab_size=2000)
    print()
    loaded = load_pipeline()
    pipeline = loaded.pipeline
    for q in SAMPLE_QUERIES:
        print(f"\n[query] {q}")
        hits = pipeline.retrieve(q, k=3, use_reranker=False)
        for i, hit in enumerate(hits, start=1):
            text = " ".join(hit.text.split())
            snippet = text[:160] + "…" if len(text) > 160 else text
            print(f"  [{i}] rrf={hit.rrf_score:.4f} {snippet}")


if __name__ == "__main__":
    main()
