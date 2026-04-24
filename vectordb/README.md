# vectordb

Hand-rolled vector database for COMPASS-RAG. Implements HNSW (Hierarchical
Navigable Small World, Malkov & Yashunin 2016) from scratch on top of
numpy — no `faiss`, no `hnswlib`, no `annoy`.

## Modules

| File           | Role                                                           |
|----------------|----------------------------------------------------------------|
| `distance.py`  | `cosine_distance`, `l2_distance` (single-vs-single + batched). |
| `node.py`      | Immutable `Node` dataclass — per-level adjacency tuples.       |
| `hnsw.py`      | `HNSWIndex` — the graph.                                       |
| `flat.py`      | `FlatIndex` — brute-force baseline used for ground truth.      |
| `store.py`     | `VectorStore` — index + per-document metadata.                 |
| `benchmark.py` | `python -m vectordb.benchmark` — recall / speedup harness.     |
| `tests/`       | pytest suite.                                                  |

## Why HNSW

HNSW is the ANN algorithm that almost every production vector database
(pgvector, Weaviate, Qdrant, Milvus) reaches for first. Two reasons:

1. **Asymptotics**: search complexity is `O(log N)` expected, vs. `O(N)`
   for brute force. At N >= 10^6 this is the difference between a usable
   query latency and a laughable one.
2. **No training phase**: unlike IVF / PQ, the graph can be built
   incrementally. A new vector is inserted in `O(log N * M * ef)` time,
   with no "re-train the centroids" step.

## The algorithm in one paragraph

The graph is a stack of layers. Every point is in layer 0; each point
independently samples a maximum layer `ell` from an exponential
distribution (`floor(-ln U * 1/ln M)`), so higher layers are
exponentially sparser. Within each layer the point is connected to up
to `M` of its nearest neighbors; the top layer ends up holding only a
handful of "long-range" hubs. A query starts at the top-layer entry
point, greedily walks toward the query vector one layer at a time, and
switches to a beam search with a dynamic candidate list of size `ef` at
layer 0. The upper layers give you `O(log N)` hops to a decent starting
region; the bottom layer gives you the fine-grained ranking.

## The four subtleties that took longest to get right

### 1. The selection heuristic matters more than `M`

When connecting a new point, the naive choice is "keep the `M` closest
candidates from the `ef_construction` pool." That produces clusters of
redundant edges: every close-by point wants to link to the same few
neighbors, and the graph stops being navigable to distant regions.

The paper's **SELECT-NEIGHBORS-HEURISTIC** (Algorithm 4) fixes this:
walk candidates in ascending distance, and keep candidate `e` only if
`e` is closer to the query than to any already-selected neighbor. This
forces geometric diversity — the final connection set spans multiple
"directions" around the new point rather than piling into one cluster.
Recall@10 without the heuristic is noticeably worse on any realistic
dataset; with it, the ef=200 recall hits 0.93 on 10k x 128D Gaussians.

### 2. Reverse-edge pruning must use the same heuristic

When a new node `x` adds an edge to an existing neighbor `n`, `n` now
has `len(n.neighbors) + 1` edges at that level. If `n` is already at
capacity (`M` on levels > 0, `M_max0` on level 0) we have to throw one
out. The only sane choice is to re-run the heuristic from `n`'s
perspective over `n`'s full neighbor set — not to drop the farthest
edge. Otherwise you systematically lose the long-range edges that make
the graph navigable.

### 3. The entry point is always the current top-level node

When a new node is inserted with level > current top, the entry point
must be updated to the new node. Otherwise the top layer becomes
disconnected and later queries get stuck at a local minimum. This is
one line of code and easy to forget.

### 4. Bidirectional edges have to be kept consistent

Every outgoing edge from `x` to `n` must be matched by an incoming edge
on `n`. Our implementation calls `_add_reverse_edge` immediately after
setting the outgoing edges, and that method does the heuristic-prune
dance if `n` overflows. Missing this step quietly degrades recall by
~5-10% — the graph looks reasonable but paths only work one way.

## Parameters

`HNSWIndex(dim, metric, M=16, M_max0=32, ef_construction=200, seed=None)`:

- **M** — target out-degree on layers > 0. 16 is the paper's default and a
  good balance. Higher M -> better recall at query time, longer build.
- **M_max0** — out-degree cap at layer 0 (where most of the edges live).
  Typically 2 x M.
- **ef_construction** — size of the candidate beam used when adding new
  points. 200 is a common default; at 10k vectors this already gets
  you recall@10 > 0.9 without further tuning.
- **ef_search** — the equivalent beam size at query time. Exposed as the
  `ef` argument to `search()`. This is the main quality/latency dial.

## Persistence

`HNSWIndex.save(path)` writes two files:

- `{path}.npz` — `vectors` array (L2-normalized for cosine).
- `{path}.json` — `ids`, per-node `(id, level, neighbors)` tuples,
  entry point, top level, and the ctor parameters.

`VectorStore.save(path)` additionally writes `{path}.meta.json` holding
the per-document metadata dict.

## Benchmark results (10K x 128D random Gaussian, cosine)

```
Build time (HNSW, M=16, ef_c=200): ~32 s
Flat search:          0.19 ms/q
HNSW search (ef=200): 2.37 ms/q
Recall@10:            0.93
```

Recall@10 > 0.90 is met comfortably. The **wall-clock speedup** vs. a
BLAS-backed brute-force matmul is negative at this scale — a single
`V @ q` over 10k x 128 floats takes ~0.2 ms because it's one memory-
bandwidth-bound BLAS call, whereas our HNSW traverses ~100 hops in pure
Python and pays the interpreter tax on every one. HNSW's asymptotic win
materializes at N >= ~10^6 (where the BLAS scan becomes memory-bound on
a much larger array) or when the inner loop is compiled (Cython / Numba
/ C extension). This code trades speed for readability / hackability on
purpose; the retrieval layer never needs to beat BLAS at 10K scale to
be useful for COMPASS document RAG, where the interesting scaling axis
is corpus size, not single-query latency.

## Testing

```
pytest vectordb/tests/ -q
```

Covers:

- Distance functions match numpy reference to float32 precision.
- `FlatIndex.search` exactly matches `np.argsort` of distances.
- `HNSWIndex` returns self when the query equals an inserted vector.
- Recall@10 against `FlatIndex` > 0.85 on 1k x 64D Gaussians.
- `save` / `load` round-trip preserves top-k for both indexes.
- Cosine distance is 0 for identical vectors, 1 for orthogonal.
