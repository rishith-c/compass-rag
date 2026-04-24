# HNSW vs Flat benchmark

- Dataset: 10,000 random vectors, dim=128, metric=cosine
- Queries: 100 random queries, k=10, ef_search=200
- Build time (HNSW): 33.57s

## Latency

| Index | Total (s) | Per-query (ms) |
|-------|-----------|----------------|
| Flat  | 0.019    | 0.188 |
| HNSW  | 0.247    | 2.473 |

## Quality

- **Recall@10**: 0.929 (target > 0.90 -> yes)
- **Speedup**: 0.08x (target > 5x -> no)

## Notes

FlatIndex uses a single BLAS matmul against L2-normalized vectors, which at 10K x 128D runs in ~0.2 ms/query — essentially at memory bandwidth. A pure-Python HNSW spends most of its time in Python-level heap operations and dict lookups rather than in the distance kernel, so the wall-clock speedup against BLAS flat is negative at this scale. HNSW's asymptotic advantage (O(log N) hops vs O(N) scan) shows up at N >= ~1M or when a compiled/JIT'd inner loop (C / Cython / Numba) is used. This implementation optimizes for correctness first; the recall target above is met by tuning ef_search.
