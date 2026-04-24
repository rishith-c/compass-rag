"""COMPASS unified CLI.

Subcommands:
    compass index build      — chunk + embed + index the corpus
    compass query "..." --k  — one-shot retrieval + answer
    compass chat             — interactive REPL
    compass agent "..."      — run the ReAct agent on a task
    compass info             — print stats + paths

Implementation notes:
    - We import heavy dependencies lazily inside each subcommand so `compass
      info` stays fast even on CPUs that take a moment to import torch.
    - Exit codes follow POSIX conventions: 0 success, 1 user error, 2 runtime.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

# Make project-local packages importable when `cli.py` is invoked directly.
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))


def _cmd_index_build(args: argparse.Namespace) -> int:
    from scripts.build_index import build

    build(vocab_size=args.vocab_size)
    return 0


def _cmd_query(args: argparse.Namespace) -> int:
    from scripts.load_pipeline import load_pipeline

    loaded = load_pipeline()
    hits = loaded.pipeline.retrieve(args.query, k=args.k, use_reranker=False)
    if args.json:
        payload = [
            {
                "rank": i + 1,
                "doc_id": h.doc_id,
                "source": h.source,
                "text": h.text,
                "rrf_score": h.rrf_score,
                "dense_score": h.dense_score,
                "sparse_score": h.sparse_score,
            }
            for i, h in enumerate(hits)
        ]
        print(json.dumps(payload, indent=2))
        return 0

    if not hits:
        print("(no matches)")
        return 0
    for i, h in enumerate(hits, start=1):
        print(f"\n[{i}] rrf={h.rrf_score:.4f} source={h.source}")
        print(_wrap(h.text, width=100))

    if args.generate:
        from rag import RAGChatModel, RAGGenerator
        from rag.config import RAG_SMALL, RAGChatConfig
        from rag.tokenizer import RAGTokenizer

        tok = RAGTokenizer(loaded.tokenizer)
        cfg = RAGChatConfig(
            vocab_size=tok.vocab_size,
            max_seq_len=RAG_SMALL.max_seq_len,
            d_model=RAG_SMALL.d_model,
            n_layer=RAG_SMALL.n_layer,
            n_head=RAG_SMALL.n_head,
            d_ff=RAG_SMALL.d_ff,
        )
        model = RAGChatModel(cfg)
        rag = RAGGenerator(model, tok, temperature=0.8)
        gen = rag.generate(args.query, hits, max_tokens=160)
        print("\n--- answer ---")
        print(gen.answer or "(empty)")
        print(f"[tokens={gen.token_count} latency={gen.latency_s:.3f}s "
              f"cited={gen.cited_chunk_ids}]")
    return 0


def _cmd_chat(_args: argparse.Namespace) -> int:
    from scripts.load_pipeline import load_pipeline
    from rag import RAGChatModel, RAGGenerator
    from rag.config import RAG_SMALL, RAGChatConfig
    from rag.tokenizer import RAGTokenizer

    loaded = load_pipeline()
    tok = RAGTokenizer(loaded.tokenizer)
    cfg = RAGChatConfig(
        vocab_size=tok.vocab_size,
        max_seq_len=RAG_SMALL.max_seq_len,
        d_model=RAG_SMALL.d_model,
        n_layer=RAG_SMALL.n_layer,
        n_head=RAG_SMALL.n_head,
        d_ff=RAG_SMALL.d_ff,
    )
    model = RAGChatModel(cfg)
    rag = RAGGenerator(model, tok, temperature=0.8)

    print("COMPASS chat — type 'exit' to quit.")
    while True:
        try:
            query = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not query or query.lower() in {"exit", "quit"}:
            break
        hits = loaded.pipeline.retrieve(query, k=5, use_reranker=False)
        gen = rag.generate(query, hits, max_tokens=160)
        print(gen.answer or "(empty)")
        print(
            f"[tokens={gen.token_count} latency={gen.latency_s:.3f}s "
            f"cited={gen.cited_chunk_ids}]"
        )
    return 0


def _cmd_agent(args: argparse.Namespace) -> int:
    from scripts.load_pipeline import load_pipeline
    from rag import RAGChatModel, RAGGenerator
    from rag.config import RAG_SMALL, RAGChatConfig
    from rag.tokenizer import RAGTokenizer
    from agent import (
        ReActAgent,
        ToolRegistry,
        make_calculator_tool,
        make_respond_tool,
        make_search_tool,
    )

    loaded = load_pipeline()
    tok = RAGTokenizer(loaded.tokenizer)
    cfg = RAGChatConfig(
        vocab_size=tok.vocab_size,
        max_seq_len=RAG_SMALL.max_seq_len,
        d_model=RAG_SMALL.d_model,
        n_layer=RAG_SMALL.n_layer,
        n_head=RAG_SMALL.n_head,
        d_ff=RAG_SMALL.d_ff,
    )
    model = RAGChatModel(cfg)
    rag = RAGGenerator(model, tok, temperature=0.8)

    tools = ToolRegistry(
        [
            make_search_tool(loaded.pipeline),
            make_calculator_tool(),
            make_respond_tool(),
        ]
    )
    agent = ReActAgent(rag, tools, max_steps=args.max_steps, max_tokens_per_turn=192)
    trace = agent.run(args.task)

    for i, step in enumerate(trace.steps, start=1):
        print(f"\n--- step {i} ---")
        print(f"Thought: {step.thought}")
        print(f"Action:  {{\"tool\": \"{step.action_tool}\", \"args\": {step.action_args}}}")
        print(f"Observation: {step.observation}")
    print("\n--- final ---")
    print(trace.final_answer)
    print(
        f"[steps={len(trace.steps)} latency={trace.total_latency_s:.3f}s "
        f"stopped={trace.stopped_reason}]"
    )
    return 0


def _cmd_info(_args: argparse.Namespace) -> int:
    root = Path(__file__).resolve().parent
    stats_path = root / "indexes" / "stats.json"
    print(f"COMPASS root:     {root}")
    print(f"Index directory:  {root / 'indexes'}")
    print(f"Checkpoints:      {root / 'checkpoints'}")
    if stats_path.exists():
        stats = json.loads(stats_path.read_text())
        print("Index stats:")
        for k, v in stats.items():
            print(f"  {k:<16} {v}")
    else:
        print("No index yet. Run `compass index build`.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="compass", description="COMPASS CLI")
    sub = p.add_subparsers(dest="command", required=True)

    idx = sub.add_parser("index", help="Manage retrieval indexes.")
    idx_sub = idx.add_subparsers(dest="index_cmd", required=True)
    idx_build = idx_sub.add_parser("build", help="Build all indexes.")
    idx_build.add_argument("--vocab-size", type=int, default=4000)
    idx_build.set_defaults(handler=_cmd_index_build)

    q = sub.add_parser("query", help="Retrieve top-k chunks for a query.")
    q.add_argument("query", type=str)
    q.add_argument("--k", type=int, default=5)
    q.add_argument("--json", action="store_true", help="Emit results as JSON.")
    q.add_argument(
        "--generate",
        action="store_true",
        help="Also run the RAG generator on the retrieved chunks.",
    )
    q.set_defaults(handler=_cmd_query)

    chat = sub.add_parser("chat", help="Interactive RAG chat.")
    chat.set_defaults(handler=_cmd_chat)

    agent = sub.add_parser("agent", help="Run the ReAct agent on a task.")
    agent.add_argument("task", type=str)
    agent.add_argument("--max-steps", type=int, default=5)
    agent.set_defaults(handler=_cmd_agent)

    info = sub.add_parser("info", help="Print stats + paths.")
    info.set_defaults(handler=_cmd_info)

    return p


def _wrap(text: str, width: int = 100) -> str:
    """Simple greedy word-wrap for CLI output."""
    lines = []
    for paragraph in text.split("\n"):
        current = ""
        for word in paragraph.split():
            if len(current) + len(word) + 1 > width:
                lines.append(current)
                current = word
            else:
                current = f"{current} {word}".strip()
        if current:
            lines.append(current)
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    handler = getattr(args, "handler", None)
    if handler is None:
        parser.print_help()
        return 1
    try:
        return int(handler(args))
    except FileNotFoundError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print()
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
