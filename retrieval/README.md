# Retrieval Layer

First-stage and second-stage retrieval for COMPASS. Hand-rolled — no
`rank_bm25`, no `sentence-transformers`. The whole layer has a single
dependency on PyTorch (for the cross-encoder) and NumPy (for fast scoring).

## Structure

```
retrieval/
  chunking.py        # Chunk dataclass + paragraph/token splitters
  bm25.py            # BM25Index (from scratch)
  hybrid.py          # HybridRetriever + Reciprocal Rank Fusion
  reranker_model.py  # Cross-encoder transformer
  reranker.py        # Training + inference + CrossEncoderReranker
  pipeline.py        # End-to-end RetrievalPipeline
  tests/             # pytest suite
```

## Two-stage retrieval

The pipeline is a classic two-stage cascade:

1. **First stage (recall)** — a hybrid of dense ANN (bi-encoder + HNSW) and
   sparse BM25. Retrieves 20–60 candidates per query. Optimized for *recall*:
   we don't mind false positives; we just need the right doc to be in the set.
2. **Second stage (precision)** — a cross-encoder reranker scores each
   (query, candidate) pair jointly and returns the top-K. Optimized for
   *precision*: the final few have to be the best we've got.

## BM25

Standard Okapi BM25 with the Robertson-Spärck-Jones IDF variant (the
"BM25+1" log-smoothed version used by Lucene):

```
BM25(q, d) = Σ_{t in q}  IDF(t) · tf(t, d) · (k1 + 1)
             ----------------------------------------
                tf(t, d) + k1 · (1 - b + b · |d| / avgdl)
```

with

```
IDF(t) = log(1 + (N - df(t) + 0.5) / (df(t) + 0.5))
```

- `N` = number of documents
- `df(t)` = how many documents contain term `t`
- `tf(t, d)` = times term `t` appears in doc `d`
- `|d|` = doc length in tokens
- `avgdl` = average doc length across the corpus
- `k1` (default 1.5) = term-frequency saturation. Bigger values let repeated
  terms keep contributing; smaller values saturate faster.
- `b` (default 0.75) = length normalization. `b=0` ignores doc length;
  `b=1` fully normalizes. 0.75 is the long-standing Lucene default.

Query terms are **deduplicated** — classic BM25 treats the query as a set of
terms, not a multiset, and the implementation enforces this.

See `test_bm25.py::test_hand_computed_bm25_score` for the formula reproduced
against a 3-doc corpus.

## Reciprocal Rank Fusion

Cormack, Clarke & Büttcher (SIGIR 2009). For each document appearing in
retriever `r` at 1-indexed rank `rank_r`:

```
RRF_score(d) = Σ_r  1 / (K + rank_r),    K = 60
```

- Unknown to one retriever? That retriever contributes zero for that doc.
- `K = 60` is the paper's default. It dampens the influence of the top
  handful of ranks so a single retriever can't dominate the fused ordering.
- **Scale-invariant**: RRF only looks at ranks, not raw scores. This is why
  it generalizes across retrievers with wildly different score scales (BM25
  scores can be in [0, 30+], cosine similarities are in [-1, 1]).

When you want scale-sensitive fusion (e.g. you've calibrated both retrievers
and trust their scores), `HybridRetriever` also supports `fusion="weighted"`
which does min-max normalization per retriever and returns
`alpha * dense + (1 - alpha) * sparse`.

## Cross-encoder reranker

- Small transformer: `d_model=96`, `n_layer=2`, `n_head=4` (default).
- Input: `[CLS] query [SEP] doc [SEP]` with segment ids (0 for query, 1 for
  doc) and absolute position embeddings.
- Pooling: `[CLS]` position. BERT-style.
- Head: linear → scalar logit → sigmoid at inference.
- Training: binary cross-entropy with positive pairs (matched query/doc from
  the training set) and negative pairs (random mismatched query/doc).

`train_reranker(model, dataset, ...)` runs a standard AdamW + BCE loop.
Checkpointing is the caller's responsibility.

## End-to-end example

```python
from retrieval import (
    BM25Index,
    Chunk,
    CrossEncoderConfig,
    CrossEncoderModel,
    CrossEncoderReranker,
    RetrievalPipeline,
    chunk_by_paragraphs,
)

# Build indices — embed_model and vector_store come from the other agents.
bm25 = BM25Index(k1=1.5, b=0.75)
cfg = CrossEncoderConfig(vocab_size=tokenizer.vocab_size)
reranker = CrossEncoderReranker(CrossEncoderModel(cfg), tokenizer)

pipeline = RetrievalPipeline(
    embed_model=embed_model,
    tokenizer=tokenizer,
    vector_store=vector_store,
    bm25_index=bm25,
    reranker=reranker,
)

# Index documents.
for doc_text, source in corpus:
    chunks = chunk_by_paragraphs(doc_text, max_chars=800, source=source)
    pipeline.index(chunks)

# Query.
results = pipeline.retrieve(
    "how does BM25 length normalization work?",
    k=5,
    use_reranker=True,
    rerank_candidates=20,
)
for r in results:
    print(f"[{r.cross_score:.3f}] {r.source}: {r.text[:120]}...")
```

## Quality bar

- Every file under 300 lines.
- BM25 scores verified against a hand-computed example.
- RRF matches the Cormack et al. (2009) formula: `Σ 1 / (60 + rank)`,
  1-indexed.
- Full test suite (43 tests) runs in under a second on CPU.
- No external retrieval libraries — everything is stdlib + numpy + torch.

Run the suite:

```bash
cd /Users/rishith/Developer/compass-rag
python -m pytest retrieval/tests/ -q
```
