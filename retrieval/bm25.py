"""Classic BM25 sparse retrieval, hand-rolled.

BM25 scores a document ``d`` against a query ``q`` as::

    BM25(q, d) = Σ_{term in q}  IDF(term) * tf(term, d) * (k1 + 1)
                 -----------------------------------------------
                   tf(term, d) + k1 * (1 - b + b * |d| / avgdl)

with Robertson-Spärck-Jones IDF (the version with the +1 smoothing inside
the log, also called "BM25+IDF" or "Lucene IDF")::

    IDF(t) = log(1 + (N - df(t) + 0.5) / (df(t) + 0.5))

where ``N`` is the corpus size, ``df(t)`` is the number of documents
containing ``t``, ``|d|`` is the token length of ``d``, and ``avgdl`` is the
mean token length across the corpus.

The index is additive (``add`` can be called multiple times), but statistics
(IDF, avgdl) are finalized lazily on the first ``search`` call and any
subsequent ``add`` invalidates them. This avoids O(N) recomputation per insert
while keeping query paths fast.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

__all__ = ["BM25Index", "tokenize"]


_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


def tokenize(text: str) -> List[str]:
    """Default tokenizer: lowercase alphanumeric runs.

    Kept simple on purpose — BM25 is robust to this choice, and the downstream
    tests rely on exact behavior. Swap in a smarter tokenizer by subclassing if
    needed.
    """
    return [m.group(0).lower() for m in _TOKEN_RE.finditer(text)]


@dataclass
class BM25Index:
    """In-memory BM25 index.

    Attributes:
        k1: Term-frequency saturation parameter. Typical range [1.2, 2.0].
        b: Length-normalization parameter in [0, 1]. 0 = no normalization,
            1 = full normalization by |d| / avgdl.
    """

    k1: float = 1.5
    b: float = 0.75

    # Populated by ``add``. Indexed by the *internal* row id, which is the
    # position inside ``_doc_ids``. External doc_ids (what the caller uses)
    # live in ``_doc_ids``.
    _doc_ids: List[int] = field(default_factory=list)
    _tfs: List[Dict[str, int]] = field(default_factory=list)
    _doc_lens: List[int] = field(default_factory=list)

    # Computed on demand and invalidated by ``add``. ``_idf`` stores
    # log-smoothed IDF per term; ``_avgdl`` is the mean doc length.
    _idf: Optional[Dict[str, float]] = None
    _avgdl: float = 0.0

    def __post_init__(self) -> None:  # type: ignore[override]
        if not 0.0 <= self.b <= 1.0:
            raise ValueError(f"b must be in [0, 1], got {self.b}")
        if self.k1 < 0:
            raise ValueError(f"k1 must be >= 0, got {self.k1}")

    # ------------------------------------------------------------------ add

    def add(self, doc_ids: Sequence[int], texts: Sequence[str]) -> None:
        """Add documents to the index.

        Args:
            doc_ids: External identifiers for each document. Must be unique.
            texts: Raw text for each document; tokenized here.
        """
        if len(doc_ids) != len(texts):
            raise ValueError(
                f"doc_ids ({len(doc_ids)}) and texts ({len(texts)}) must be the same length"
            )
        existing = set(self._doc_ids)
        for doc_id, text in zip(doc_ids, texts):
            doc_id = int(doc_id)
            if doc_id in existing:
                raise ValueError(f"duplicate doc_id {doc_id}")
            existing.add(doc_id)
            tokens = tokenize(text)
            tf: Dict[str, int] = {}
            for tok in tokens:
                tf[tok] = tf.get(tok, 0) + 1
            self._doc_ids.append(doc_id)
            self._tfs.append(tf)
            self._doc_lens.append(len(tokens))
        # New docs invalidate IDF and avgdl.
        self._idf = None
        self._avgdl = 0.0

    # ---------------------------------------------------------------- stats

    def _finalize(self) -> None:
        """Compute IDF and avgdl from the current set of documents."""
        n = len(self._doc_ids)
        if n == 0:
            self._idf = {}
            self._avgdl = 0.0
            return

        df: Dict[str, int] = {}
        for tf in self._tfs:
            for term in tf:
                df[term] = df.get(term, 0) + 1

        # Robertson-Spärck-Jones smoothing; the "+1 inside log" guarantees IDF >= 0
        # even for a term appearing in every document.
        idf: Dict[str, float] = {}
        for term, frequency in df.items():
            idf[term] = math.log(1.0 + (n - frequency + 0.5) / (frequency + 0.5))

        self._idf = idf
        self._avgdl = sum(self._doc_lens) / n

    @property
    def size(self) -> int:
        return len(self._doc_ids)

    @property
    def avgdl(self) -> float:
        if self._idf is None:
            self._finalize()
        return self._avgdl

    def idf(self, term: str) -> float:
        """Return IDF for ``term`` (0 if unseen)."""
        if self._idf is None:
            self._finalize()
        assert self._idf is not None  # for type checkers
        return self._idf.get(term.lower(), 0.0)

    # --------------------------------------------------------------- search

    def score(self, query_tokens: Sequence[str], doc_row: int) -> float:
        """Score a single document (by internal row index) against a query."""
        if self._idf is None:
            self._finalize()
        assert self._idf is not None

        if self.size == 0:
            return 0.0

        tf = self._tfs[doc_row]
        dl = self._doc_lens[doc_row]
        if dl == 0:
            return 0.0

        denom_len = 1.0 - self.b + self.b * (dl / max(self._avgdl, 1e-12))
        total = 0.0
        for term in query_tokens:
            term_tf = tf.get(term, 0)
            if term_tf == 0:
                continue
            idf = self._idf.get(term, 0.0)
            if idf == 0.0:
                continue
            numerator = term_tf * (self.k1 + 1.0)
            denominator = term_tf + self.k1 * denom_len
            total += idf * (numerator / denominator)
        return total

    def search(self, query: str, k: int) -> List[Tuple[int, float]]:
        """Return the top-``k`` ``(doc_id, score)`` pairs for ``query``.

        Zero-scoring documents are dropped; this means the return list may be
        shorter than ``k`` when the query has no overlap with the corpus.
        Results are sorted by score descending; ties are broken by internal
        row order (stable).
        """
        if k <= 0:
            raise ValueError(f"k must be positive, got {k}")
        if self.size == 0:
            return []
        if self._idf is None:
            self._finalize()

        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        # Dedup query tokens — repeating a term in the query would otherwise
        # multiply its contribution linearly (classical BM25 treats the query
        # as a *set* of terms).
        query_set = list(dict.fromkeys(query_tokens))

        # Score every doc; corpora that fit in memory don't warrant a posting-
        # list index. If this becomes a bottleneck we'll add one.
        scores = np.zeros(self.size, dtype=np.float64)
        for row in range(self.size):
            scores[row] = self.score(query_set, row)

        # argpartition for top-k then sort just those. Faster than full sort
        # for large corpora; argsort fallback when size is small.
        k_eff = min(k, self.size)
        if k_eff < self.size:
            top = np.argpartition(-scores, k_eff - 1)[:k_eff]
            top = top[np.argsort(-scores[top], kind="stable")]
        else:
            top = np.argsort(-scores, kind="stable")

        out: List[Tuple[int, float]] = []
        for row in top:
            score = float(scores[int(row)])
            if score <= 0.0:
                continue
            out.append((self._doc_ids[int(row)], score))
        return out

    # ----------------------------------------------------------- persistence

    def save(self, path: str | Path) -> None:
        """Serialize the index to ``path`` (JSON + numpy would be overkill here
        — everything fits in JSON)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "k1": self.k1,
            "b": self.b,
            "doc_ids": list(self._doc_ids),
            "tfs": self._tfs,
            "doc_lens": list(self._doc_lens),
        }
        with path.open("w", encoding="utf-8") as f:
            json.dump(payload, f)

    @classmethod
    def load(cls, path: str | Path) -> "BM25Index":
        """Deserialize an index previously written by :meth:`save`."""
        path = Path(path)
        with path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        if payload.get("version") != 1:
            raise ValueError(f"unsupported BM25Index version: {payload.get('version')!r}")
        idx = cls(k1=float(payload["k1"]), b=float(payload["b"]))
        idx._doc_ids = [int(x) for x in payload["doc_ids"]]
        idx._tfs = [{str(k): int(v) for k, v in tf.items()} for tf in payload["tfs"]]
        idx._doc_lens = [int(x) for x in payload["doc_lens"]]
        # Lazy finalize on first search/idf query.
        return idx
