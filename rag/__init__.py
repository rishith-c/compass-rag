"""RAG generation subsystem.

The generator wraps a tiny chat-style LM (the one in :mod:`rag.model`),
formats retrieved context into a structured prompt, samples an answer, and
parses inline citation markers back into chunk ids.

Public surface:
    RAGGenerator         — formats prompt, generates answer, parses citations
    GenerationResult     — immutable record returned by generate()
    RAGChatModel         — tiny LLaMA-style decoder with chat specials
    load_rag_model       — convenience loader
    RAGChatConfig        — hyperparameters
    CHAT_SPECIALS        — named chat-template special tokens
"""

from .config import CHAT_SPECIALS, RAGChatConfig
from .generator import GenerationResult, RAGGenerator, format_prompt, parse_citations
from .model import RAGChatModel, load_rag_model

__all__ = [
    "CHAT_SPECIALS",
    "RAGChatConfig",
    "GenerationResult",
    "RAGGenerator",
    "format_prompt",
    "parse_citations",
    "RAGChatModel",
    "load_rag_model",
]
