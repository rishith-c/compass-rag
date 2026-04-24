"""Shared fixtures and test doubles for the retrieval tests.

We deliberately avoid pulling in the real ``embed/`` and ``vectordb/``
packages here — those have their own test suites, and coupling the retrieval
tests to them would turn a unit failure anywhere in the tree into a cascade.
Instead, we use tiny deterministic stand-ins that implement the minimal
protocols the retrieval layer depends on.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pytest


# Make the project root importable when tests run from any cwd.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


# ---------------------------------------------------------------------- embed


class FakeEmbedModel:
    """Deterministic hash-based embedder.

    Maps each token to a random unit vector (seeded by its hash) and averages
    the vectors for a text. Two texts that share many tokens end up with
    similar embeddings — good enough to exercise dense retrieval end-to-end
    without training anything.
    """

    def __init__(self, dim: int = 32) -> None:
        self.dim = dim
        self._cache: Dict[str, np.ndarray] = {}

    def _token_vec(self, token: str) -> np.ndarray:
        if token in self._cache:
            return self._cache[token]
        seed = int.from_bytes(hashlib.sha256(token.encode()).digest()[:8], "big")
        rng = np.random.default_rng(seed)
        vec = rng.normal(size=self.dim).astype(np.float32)
        vec /= max(float(np.linalg.norm(vec)), 1e-12)
        self._cache[token] = vec
        return vec

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            tokens = [t for t in text.lower().split() if t]
            if not tokens:
                # Zero vector is fine — cosine distance will treat it as neutral.
                continue
            acc = np.mean([self._token_vec(t) for t in tokens], axis=0)
            norm = float(np.linalg.norm(acc))
            if norm > 1e-12:
                acc /= norm
            out[i] = acc.astype(np.float32)
        return out


# --------------------------------------------------------------- vector store


class FakeVectorStore:
    """Brute-force cosine-similarity store.

    Keeps all vectors in a plain ``(N, D)`` array. ``search`` returns
    ``(doc_id, similarity)`` pairs sorted by similarity desc. No ANN tricks
    — we want exact, predictable behavior in tests.
    """

    def __init__(self) -> None:
        self._ids: List[int] = []
        self._vecs: List[np.ndarray] = []

    def add(self, doc_ids: Sequence[int], vectors: np.ndarray) -> None:
        vectors = np.asarray(vectors)
        if vectors.ndim != 2 or vectors.shape[0] != len(doc_ids):
            raise ValueError(f"bad shape: vectors={vectors.shape}, doc_ids={len(doc_ids)}")
        for doc_id, vec in zip(doc_ids, vectors):
            self._ids.append(int(doc_id))
            self._vecs.append(np.asarray(vec, dtype=np.float32))

    def search(self, query_vec: np.ndarray, k: int) -> List[Tuple[int, float]]:
        if not self._vecs:
            return []
        mat = np.stack(self._vecs)
        q = np.asarray(query_vec, dtype=np.float32)
        q_norm = max(float(np.linalg.norm(q)), 1e-12)
        m_norms = np.linalg.norm(mat, axis=1)
        m_norms = np.where(m_norms < 1e-12, 1.0, m_norms)
        sims = (mat @ q) / (m_norms * q_norm)
        k_eff = min(k, len(self._ids))
        top = np.argsort(-sims, kind="stable")[:k_eff]
        return [(self._ids[int(i)], float(sims[int(i)])) for i in top]


# ------------------------------------------------------------------ tokenizer


class FakeTokenizer:
    """Whitespace-splitting tokenizer with a tiny stable vocab.

    Used by the cross-encoder tests. Assigns ids via a hash mod vocab_size
    so the same string always encodes the same way across test runs.
    """

    pad_id = 0
    cls_id = 1
    sep_id = 2

    def __init__(self, vocab_size: int = 256) -> None:
        self.vocab_size = vocab_size

    def encode(self, text: str) -> List[int]:
        out: List[int] = []
        for tok in text.lower().split():
            h = int.from_bytes(hashlib.sha256(tok.encode()).digest()[:4], "big")
            # Reserve 0..2 for special tokens.
            out.append(3 + (h % (self.vocab_size - 3)))
        return out

    def decode(self, ids: List[int]) -> str:  # pragma: no cover - unused here
        return " ".join(f"<{i}>" for i in ids)


# ---------------------------------------------------------------------- corpus


@pytest.fixture
def toy_corpus() -> List[str]:
    return [
        "the quick brown fox jumps over the lazy dog",
        "a quick red fox leapt over a sleepy cat",
        "bread and butter for breakfast every morning",
        "espresso with a splash of warm milk at dawn",
        "python is a popular programming language for data science",
        "rust is a systems programming language focused on safety",
        "javascript runs in the browser and also on node",
        "machine learning models benefit from clean training data",
        "retrieval augmented generation combines search with language models",
        "the sleepy cat curled up by the warm fireplace",
    ]


@pytest.fixture
def toy_queries() -> List[str]:
    return [
        "quick fox jumping",
        "programming language safety",
        "coffee in the morning",
    ]


@pytest.fixture
def fake_embed_model() -> FakeEmbedModel:
    return FakeEmbedModel(dim=32)


@pytest.fixture
def fake_vector_store() -> FakeVectorStore:
    return FakeVectorStore()


@pytest.fixture
def fake_tokenizer() -> FakeTokenizer:
    return FakeTokenizer(vocab_size=256)
