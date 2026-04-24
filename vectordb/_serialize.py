"""Serialization helpers for HNSWIndex.

Split out to keep :mod:`vectordb.hnsw` focused on the algorithm. The on-disk
layout is two files::

    <path>.npz    numpy .npz holding the ``vectors`` array (N, dim) float32
    <path>.json   JSON metadata: ctor params, ids, per-node adjacency, entry
                   point, top level

The vectors on disk are whatever the storage has stored (normalized copies
for cosine, originals for l2). This matches what the index uses at runtime
so recall is preserved bit-for-bit across save/load.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from .node import Node

if TYPE_CHECKING:  # pragma: no cover - type hints only
    from .hnsw import HNSWIndex


def save_index(idx: "HNSWIndex", path: str | Path) -> None:
    """Write ``idx`` to ``{path}.npz`` + ``{path}.json``."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez(p.with_suffix(".npz"), vectors=idx._storage.data)
    meta = {
        "dim": idx.dim,
        "metric": idx.metric,
        "M": idx.M,
        "M_max0": idx.M_max0,
        "ef_construction": idx.ef_construction,
        "m_L": idx.m_L,
        "entry_point": idx._entry_point,
        "top_level": idx._top_level,
        "ids": idx._ids,
        "nodes": [idx._nodes[i].to_dict() for i in idx._ids],
    }
    p.with_suffix(".json").write_text(json.dumps(meta))


def load_index(cls, path: str | Path):
    """Inverse of :func:`save_index`. ``cls`` is :class:`HNSWIndex`."""
    p = Path(path)
    meta = json.loads(p.with_suffix(".json").read_text())
    idx = cls(
        dim=int(meta["dim"]),
        metric=str(meta["metric"]),
        M=int(meta["M"]),
        M_max0=int(meta["M_max0"]),
        ef_construction=int(meta["ef_construction"]),
    )
    vecs = np.load(p.with_suffix(".npz"))["vectors"].astype(np.float32)
    idx._storage.replace_backing(vecs)
    idx._ids = [int(x) for x in meta["ids"]]
    idx._id_to_row = {aid: row for row, aid in enumerate(idx._ids)}
    idx._identity_ids = all(aid == row for row, aid in enumerate(idx._ids))
    idx._nodes = {int(nd["id"]): Node.from_dict(nd) for nd in meta["nodes"]}
    idx._entry_point = (
        None if meta["entry_point"] is None else int(meta["entry_point"])
    )
    idx._top_level = int(meta["top_level"])
    return idx
