# COMPASS

A retrieval-augmented generation system and tool-using agent, built from first principles.

## What this project does

COMPASS is a complete RAG pipeline where every layer is implemented from scratch: the tokenizer, the sentence embedder, the vector index, the sparse retriever, the reranker, the chat model, and the agent loop. There is no FAISS, no LangChain, and no hidden services. Just PyTorch, NumPy, and the original papers.

The goal is to make each part of a modern retrieval system visible and understandable. Most RAG tutorials glue together black-box APIs. COMPASS lets you open each box and see what is actually happening inside.

## How the pieces work together

The system has three main layers: indexing, retrieval, and generation.

**Indexing** starts with a corpus of documents. The chunker splits them into passages (by paragraph or by token window). Each chunk gets encoded into a dense vector by a contrastive sentence embedder (a pre-norm BERT-style encoder trained with InfoNCE on synthetic paraphrases). Those vectors go into an HNSW approximate nearest-neighbor index. At the same time, the raw text is indexed into a BM25 sparse index for keyword matching.

**Retrieval** combines both approaches. Dense retrieval finds passages that are semantically close to the query in embedding space, which handles paraphrases well ("how do immune cells remember infections" matches a passage about memory B cells). Sparse retrieval (BM25) finds passages with exact term overlap, which handles rare words, codes, and proper nouns. Reciprocal-rank fusion merges the two ranked lists without needing to calibrate their scores: `RRF(d) = sum(1 / (60 + rank_r(d)))`. Optionally, a cross-encoder reranker jointly encodes each (query, passage) pair for a more accurate second-stage ranking.

**Generation** takes the top-k retrieved chunks and formats them into a prompt for a small LLaMA-style decoder (RoPE, SwiGLU, RMSNorm). The generator streams tokens and parses citation markers (`[1]`, `[2]`) in the output so the UI can link answers back to source passages.

**The ReAct agent** adds tool use on top. Each iteration, the LM emits a thought and an action (as JSON). The agent parses the action, executes the tool (search, calculator, or respond), and feeds the observation back into the prompt. The loop ends when the LM calls `respond` or hits the step budget. Malformed output does not crash the loop. It falls back to a synthetic respond action with the raw text.

```
corpus --> chunker --> embedder --+
                                 +--> RRF fusion --> (optional) rerank --> RAG generator --> cited answer
                                 |
                       BM25 -----+
                                                                                ^
                                                                                |
                       ReAct loop: Thought --> Action --> Observation --> (loop) |
                                                 |
                                                 +--> search / calculator / respond
```

## Quickstart

Requires Python 3.10 or later. Works on macOS (CPU) out of the box.

```bash
git clone <repo-url> compass-rag && cd compass-rag

# Create a virtual environment (recommended)
python3 -m venv .venv && source .venv/bin/activate

# Install dependencies
pip install -e .
# or: pip install -r requirements.txt

# Build indexes over the demo corpus (trains tokenizer, encodes chunks, builds HNSW + BM25)
compass index build

# Run a one-shot retrieval query
compass query "how does the water cycle move water around the earth?" --k 5

# Retrieval plus answer generation
compass query "what is entropy?" --generate --k 5

# Interactive RAG chat (type 'exit' to quit)
compass chat

# Let the ReAct agent plan and call tools
compass agent "Compute 0.07 * 1200 and tell me what the corpus says about climate change."

# Launch the Streamlit dashboard
streamlit run app.py
```

There is also a quickstart script that skips training and runs the full pipeline in one command:

```bash
python quickstart.py
```

This uses randomly initialized models, so retrieval quality will be low. For real quality, train the embedder first (`embed.train_embedder`) and save the checkpoint to `checkpoints/embed.pt`.

## The Streamlit UI

The dashboard has three tabs:

1. **Chat with docs** runs top-k retrieval and shows a cited answer. Click a citation pill to highlight the matching chunk.
2. **Agent mode** runs the ReAct loop end-to-end and renders its execution trace as a vertical timeline.
3. **Index explorer** shows corpus statistics and a side-by-side comparison of BM25, dense, and hybrid retrieval for any query.

## Project structure

```
compass-rag/
├── app.py                     # Streamlit dashboard entry point
├── cli.py                     # `compass` CLI (index, query, chat, agent)
├── quickstart.py              # one-command pipeline demo
├── embed/                     # sentence embedding
│   ├── model.py               # pre-norm BERT encoder, mean-pool, L2 projection
│   ├── tokenizer.py           # byte-level BPE with special tokens
│   ├── trainer.py             # InfoNCE contrastive training
│   ├── loss.py                # contrastive loss function
│   ├── data.py                # synthetic paraphrase pair generation
│   ├── config.py              # embedding model configuration
│   └── templates.py           # prompt templates for paraphrase generation
├── vectordb/                  # vector index
│   ├── hnsw.py                # HNSW approximate nearest-neighbor (from paper)
│   ├── flat.py                # brute-force baseline for verification
│   ├── store.py               # index + per-document metadata, JSON serializable
│   ├── distance.py            # cosine, L2, inner product kernels
│   ├── node.py                # immutable graph node
│   └── _storage.py, _serialize.py
├── retrieval/                 # retrieval pipeline
│   ├── pipeline.py            # compose chunk, embed, index, retrieve, rerank
│   ├── bm25.py                # Okapi BM25 with Robertson IDF
│   ├── hybrid.py              # reciprocal-rank fusion + weighted fusion
│   ├── reranker.py            # cross-encoder second-stage reranker
│   ├── reranker_model.py      # small bidirectional transformer for (q, d) scoring
│   └── chunking.py            # paragraph and token-window strategies
├── rag/                       # generation
│   ├── model.py               # small LLaMA-style decoder (RoPE, SwiGLU, RMSNorm)
│   ├── generator.py           # prompt formatting, sampling, citation parsing
│   ├── trainer.py             # masked CE on assistant tokens, AdamW + cosine LR
│   ├── tokenizer.py           # RAG-specific tokenizer wrapper
│   ├── rope.py                # rotary positional embeddings
│   └── config.py              # model configuration
├── agent/                     # tool-using agent
│   ├── react.py               # ReAct loop with robust parsing
│   └── tools.py               # Tool, ToolRegistry, calculator, search, respond
├── corpus/                    # demo corpus data
├── scripts/                   # build_index.py, load_pipeline.py
├── ui/                        # Streamlit components and tabs
├── tests/                     # unit and integration tests
├── benchmarks/                # HNSW benchmark results
├── checkpoints/               # saved model weights (gitignored)
├── indexes/                   # serialized indexes (gitignored)
├── pyproject.toml
└── requirements.txt
```

## Screenshots / Demo

<!-- Add screenshot: the "Chat with docs" tab showing a query with citation pills and highlighted source chunks -->
<!-- Add screenshot: the "Agent mode" tab showing a ReAct execution trace timeline -->
<!-- Add screenshot: the "Index explorer" tab with side-by-side BM25 vs dense vs hybrid results -->
<!-- Add screenshot: terminal output from `compass query` showing ranked retrieval results -->

## Limitations

- The demo corpus is about 10 KB. Real retrieval systems serve millions of documents. The HNSW implementation is verified against a brute-force flat index but has not been benchmarked at scale.
- The chat LM is tiny (around 2M parameters). Without an instruction-tuned base model, answer quality reflects the synthetic training distribution. This is fine for demonstrating the pipeline, not a substitute for a frontier model.
- The cross-encoder reranker uses random weights unless you explicitly train it via `retrieval.train_reranker`. The fallback still produces a reasonable ordering through lexical overlap.
- The calculator tool is intentionally arithmetic-only. No `math.sqrt`, no `pow()`, no `numpy` functions. Expanding it would require a proper sandbox.
- The Streamlit UI is single-user.

## License

MIT
