"""COMPASS vector database: hand-rolled HNSW + flat baseline + metadata store.

Public surface:
    HNSWIndex   - Approximate nearest neighbor index (Malkov & Yashunin 2016).
    FlatIndex   - Brute-force baseline for ground truth comparisons.
    VectorStore - Pairs an index with per-document metadata.
"""

from .flat import FlatIndex
from .hnsw import HNSWIndex
from .store import VectorStore

__all__ = ["HNSWIndex", "FlatIndex", "VectorStore"]
