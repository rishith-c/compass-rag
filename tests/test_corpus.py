"""Corpus smoke tests."""

from __future__ import annotations

from corpus import corpus_stats, load_corpus


def test_corpus_has_expected_docs() -> None:
    docs = load_corpus()
    assert len(docs) >= 15
    # Every doc should be non-trivial prose.
    for d in docs:
        assert d.title
        assert d.content
        assert len(d.content.split()) > 40
        assert d.source


def test_corpus_stats_self_consistent() -> None:
    stats = corpus_stats()
    assert stats["num_docs"] == len(load_corpus())
    assert stats["total_chars"] > 0
    assert stats["avg_chars_per_doc"] > 0
