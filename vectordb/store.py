"""VectorStore: an index + per-document metadata.

The store owns:
- An ANN index (HNSW or Flat) holding the embeddings.
- A metadata dict keyed by document id.

It does NOT compute embeddings; callers bring their own. This keeps the
retrieval layer decoupled from whichever embedder the rest of COMPASS uses.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import numpy as np

from .flat import FlatIndex
from .hnsw import HNSWIndex

IndexLike = Union[HNSWIndex, FlatIndex]
QueryResult = Tuple[int, float, Dict[str, Any]]


class VectorStore:
    """Thin wrapper pairing an ANN index with document metadata."""

    def __init__(self, index: IndexLike) -> None:
        self.index = index
        self._metadata: Dict[int, Dict[str, Any]] = {}

    # ---------------------------------------------------------------- writes
    def add_documents(
        self,
        texts: Iterable[str],
        embeddings: np.ndarray,
        metadata: Optional[Iterable[Dict[str, Any]]] = None,
        ids: Optional[Iterable[int]] = None,
    ) -> List[int]:
        """Store ``(text, embedding, metadata)`` triples.

        ``metadata`` is optional per-document JSON-serializable extras. The
        original ``text`` is also stored under the ``"text"`` key so
        :meth:`query` always returns enough to render the document.
        """
        texts = list(texts)
        embeddings = np.asarray(embeddings, dtype=np.float32)
        if embeddings.ndim != 2 or embeddings.shape[0] != len(texts):
            raise ValueError(
                f"embeddings shape {embeddings.shape} does not match "
                f"{len(texts)} texts"
            )

        if metadata is None:
            metadata_list: List[Dict[str, Any]] = [{} for _ in texts]
        else:
            metadata_list = [dict(m) for m in metadata]
            if len(metadata_list) != len(texts):
                raise ValueError(
                    f"metadata length {len(metadata_list)} does not match "
                    f"{len(texts)} texts"
                )

        assigned = self.index.add(embeddings, ids=ids)
        for aid, text, meta in zip(assigned, texts, metadata_list):
            # Copy so caller's dict can't mutate our store afterwards.
            record = dict(meta)
            record.setdefault("text", text)
            self._metadata[aid] = record
        return assigned

    # --------------------------------------------------------------- queries
    def query(
        self, embedding: np.ndarray, k: int, ef: Optional[int] = None
    ) -> List[QueryResult]:
        """Return up to ``k`` closest documents as ``(id, distance, meta)``."""
        if isinstance(self.index, HNSWIndex):
            ids, dists = self.index.search(embedding, k, ef=ef or 50)
        else:
            ids, dists = self.index.search(embedding, k)
        return [(aid, dist, self._metadata.get(aid, {})) for aid, dist in zip(ids, dists)]

    def get_metadata(self, doc_id: int) -> Dict[str, Any]:
        return dict(self._metadata.get(doc_id, {}))

    def __len__(self) -> int:
        return len(self.index)

    # ------------------------------------------------------------ persistence
    def save(self, path: str | Path) -> None:
        """Persist the index (as ``{path}.*``) plus metadata (``{path}.meta.json``)."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        self.index.save(p)
        kind = "hnsw" if isinstance(self.index, HNSWIndex) else "flat"
        payload = {
            "kind": kind,
            "metadata": {str(k): v for k, v in self._metadata.items()},
        }
        p.with_suffix(".meta.json").write_text(json.dumps(payload))

    @classmethod
    def load(cls, path: str | Path) -> "VectorStore":
        p = Path(path)
        payload = json.loads(p.with_suffix(".meta.json").read_text())
        kind = payload["kind"]
        if kind == "hnsw":
            index: IndexLike = HNSWIndex.load(p)
        elif kind == "flat":
            index = FlatIndex.load(p)
        else:
            raise ValueError(f"unknown index kind: {kind!r}")
        store = cls(index)
        store._metadata = {int(k): v for k, v in payload["metadata"].items()}
        return store
