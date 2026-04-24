# COMPASS — A RAG + Agent Stack From Scratch

> Retrieval-augmented generation + tool-using agents, from first principles.
> No FAISS, no LangChain, no hidden services. Just PyTorch, NumPy, and a
> careful read of the original papers.

COMPASS is a small, legible implementation of the pieces that make up a
modern retrieval + agent system. Every layer — byte-level BPE, contrastive
sentence embeddings, HNSW, BM25, reciprocal-rank fusion, cross-encoder
reranking, a tiny LLaMA-style chat model, and a ReAct loop — is built in
this repo so you can read one file, understand one idea, and move on.

## What's inside

| Layer                 | Module              | What it is                                                                 |
| --------------------- | ------------------- | -------------------------------------------------------------------------- |
| Tokenizer             | `embed/tokenizer.py`| Byte-level BPE with `[CLS]`/`[SEP]`/`[PAD]`/`[UNK]` specials               |
| Sentence embedder     | `embed/model.py`    | Pre-norm BERT-style encoder, mean-pool, L2-normalised projections          |
| Contrastive training  | `embed/trainer.py`  | InfoNCE over synthetic paraphrase pairs                                    |
| Flat / HNSW index     | `vectordb/`         | Brute-force baseline + hand-rolled HNSW (Malkov & Yashunin 2016)           |
| Vector store          | `vectordb/store.py` | Index + per-document metadata, serialisable to JSON                        |
| Chunking              | `retrieval/chunking.py` | Paragraph and token-window strategies                                   |
| BM25                  | `retrieval/bm25.py` | Okapi BM25 with Robertson-Spärck-Jones IDF                                 |
| Hybrid retriever      | `retrieval/hybrid.py`| Reciprocal-rank fusion + weighted min-max fusion                          |
| Cross-encoder         | `retrieval/reranker.py` | Small bidirectional transformer scoring `(query, doc)` pairs            |
| Pipeline              | `retrieval/pipeline.py` | Compose chunk → embed → index → retrieve → rerank                        |
| Chat LM               | `rag/model.py`      | Tiny LLaMA-style decoder: RoPE + SwiGLU + RMSNorm                          |
| RAG generator         | `rag/generator.py`  | Prompt formatting + sampling + citation parsing                            |
| RAG trainer           | `rag/trainer.py`    | Masked CE on assistant tokens, AdamW + cosine LR                           |
| Tool abstractions     | `agent/tools.py`    | `Tool`, `ToolRegistry`, safe calculator, `search`, `respond`               |
| ReAct agent           | `agent/react.py`    | Thought / Action / Observation loop with robust parsing                    |
| Streamlit UI          | `app.py`, `ui/`     | Chat, agent, and index-comparison tabs                                      |
| CLI                   | `cli.py`            | `compass index build`, `compass query`, `compass chat`, `compass agent`    |

## Architecture

```
corpus ─► chunker ─► embedder ─┐
                               ├─► RRF fusion ─► (optional) cross-encoder rerank ─► RAG generator ─► cited answer
                               └─► BM25 ───────┘                                         ▲
                                                                                         │
                       ┌──────── ReAct loop ─────────────────────────────────────────────┘
                       │
                       └── user query ─► Thought → Action → Observation → (loop)
                                                   │
                                                   └─► search / calculator / respond
```

## Quickstart

```bash
git clone <this-repo> compass-rag
cd compass-rag
python -m venv .venv && source .venv/bin/activate
pip install -e .                 # or: pip install -r requirements.txt

# Build indexes over the demo corpus (tokenizer, embedder, HNSW, BM25).
compass index build

# One-shot retrieval.
compass query "how does the water cycle move water around the earth?" --k 5

# Retrieval + answer generation.
compass query "what is entropy?" --generate --k 5

# Interactive RAG chat (type 'exit' to quit).
compass chat

# Let the ReAct agent plan and call tools.
compass agent "Compute 0.07 * 1200 and tell me what the corpus says about climate change."

# Launch the Streamlit UI.
streamlit run app.py
```

The UI has three tabs:

1. **Chat with docs** — top-k retrieval and a cited answer. Click a citation
   pill to highlight the matching chunk.
2. **Agent mode** — runs the ReAct loop end-to-end and renders its trace as
   a vertical timeline.
3. **Index explorer** — corpus stats plus a side-by-side comparison of BM25,
   dense, and hybrid retrieval for any query.

## What it learns

- **Embedder recall** after training on ~5k synthetic paraphrases: the
  contrastive encoder pulls paraphrases of the same concept within one
  another's top-5 most of the time. See `benchmarks/` (room for
  expansion).
- **Training losses** for the embedder and RAG model are logged through
  the `log_fn` callbacks in `embed/trainer.py` and `rag/trainer.py`; wire
  those to TensorBoard, W&B, or plain Matplotlib.

## The three retrieval mechanisms

**Dense retrieval** encodes both query and passage into vectors and looks
for neighbours in cosine space. Strong at meaning — `"how do immune
cells remember infections"` matches a passage about memory B cells —
but weak on rare terms it has never seen during training.

**Sparse retrieval (BM25)** scores passages by term overlap with the query,
weighted by IDF and length-normalised. Strong at precise lexical match
(codes, names, numbers), weak at paraphrase.

**Cross-encoder reranking** jointly encodes `(query, passage)` and outputs
a scalar score. Slow but accurate. We use it as a second stage over the
top-K candidates from the hybrid retriever.

The default pipeline fuses dense + sparse via reciprocal-rank fusion:
`RRF(d) = Σ 1 / (60 + rank_r(d))`. Rank fusion is score-scale-invariant,
so it composes heterogeneous retrievers without calibration.

## The ReAct loop

Each iteration, the LLM emits:

```
Thought: <free-form reasoning>
Action: {"tool": "search", "args": {"query": "...", "k": 5}}
```

We parse the action, execute the tool, and feed the observation back in
as part of the next prompt:

```
Observation: [1] <top chunk> (source: ...)
             [2] ...
```

The loop ends when the LLM calls the terminal `respond` tool, or when we
hit `max_steps`. Parser failures don't crash the loop — malformed output
falls back to a synthetic `respond` action with the raw text.

## Honest limitations

- Corpus is a ~10 KB toy. Real retrieval systems live on millions of
  documents; HNSW here is verified against a brute-force flat index but
  not benchmarked at scale.
- The chat LM is tiny (~2M parameters). Without an external
  instruction-tuned base, the answers it generates are shaped by the
  synthetic training distribution — fine for demonstrating the pipeline,
  not a substitute for a frontier model.
- Cross-encoder reranker weights are randomly initialised unless you run
  `retrieval.train_reranker`; the fallback path still produces a
  reasonable ordering via lexical overlap.
- Streamlit, not React: the UI is readable and stable but single-user.
- The calculator is intentionally arithmetic-only. No `math.sqrt`, no
  `pow()`-as-function, no `np.*` — because adding any of those would
  mean shipping a larger sandbox to keep safe.

## License

MIT. Do what you like; attribution appreciated.
