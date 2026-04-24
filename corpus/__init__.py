"""COMPASS document corpus.

A small set of hand-written passages across sciences, history, philosophy,
and practical knowledge. All content is original and synthetic; nothing is
copied from copyrighted sources. The corpus is intentionally small
(~10-20 KB) so the whole pipeline — tokenization, embedding, indexing,
retrieval, generation — runs end-to-end on a laptop.
"""

from .data import Document, load_corpus, corpus_stats

__all__ = ["Document", "load_corpus", "corpus_stats"]
