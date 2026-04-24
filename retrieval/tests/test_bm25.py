"""BM25 correctness tests.

Includes:
- Classic rare-term beats common-term ranking.
- Top-1 returns the most-matching document.
- Hand-computed score against the closed-form BM25 formula.
- Save/load roundtrip.
"""

from __future__ import annotations

import math

import pytest

from retrieval.bm25 import BM25Index, tokenize


def test_tokenizer_lowercases_and_splits_alnum() -> None:
    assert tokenize("Hello, world! 123") == ["hello", "world", "123"]
    assert tokenize("Python3 rocks.") == ["python3", "rocks"]
    assert tokenize("") == []


def test_empty_index_returns_empty_results() -> None:
    idx = BM25Index()
    assert idx.search("anything", k=5) == []


def test_rare_term_outranks_common_term() -> None:
    """A document containing a *rare* query term should rank above a document
    that only contains a *common* query term, even when the common term
    matches more often in the common doc. This is the hallmark of BM25's IDF
    weighting — the whole point of the formula."""
    idx = BM25Index()
    # 'the' is in every document (so IDF(the) ~ 0), 'quokka' is in exactly one.
    texts = [
        "the the the the the",                 # doc 0: just 'the's
        "the quokka sat on the fence quietly",  # doc 1: rare 'quokka'
        "the cat the cat the cat the cat",      # doc 2: just 'the'/'cat'
        "the dog the dog the dog",              # doc 3: just 'the'/'dog'
        "the bird the bird the bird",           # doc 4: just 'the'/'bird'
    ]
    idx.add(list(range(5)), texts)
    hits = idx.search("the quokka", k=5)

    assert hits[0][0] == 1, f"expected doc 1 (contains 'quokka') to rank first, got {hits}"


def test_top1_returns_best_match() -> None:
    idx = BM25Index()
    idx.add(
        [10, 11, 12],
        [
            "apples and oranges",
            "quantum mechanics is weird",
            "apples apples apples",
        ],
    )
    top = idx.search("apples", k=1)
    assert len(top) == 1
    # doc 12 has 3 occurrences of 'apples'; doc 10 has 1 — doc 12 should win.
    assert top[0][0] == 12


def test_hand_computed_bm25_score() -> None:
    """Reproduce the BM25 formula against a tiny corpus.

    Corpus (tokenized):
        doc 0: ['the', 'cat']                     dl=2
        doc 1: ['the', 'dog', 'sat']              dl=3
        doc 2: ['cat', 'cat', 'dog']              dl=3

    Query: 'cat'
        df(cat) = 2, N = 3
        IDF(cat) = log(1 + (3 - 2 + 0.5) / (2 + 0.5))
                 = log(1 + 1.5 / 2.5)
                 = log(1.6)

        avgdl = (2 + 3 + 3) / 3 = 8/3

        Scoring doc 2 (tf(cat) = 2, dl = 3):
            denom_len = 1 - b + b * 3 / (8/3) = 1 - 0.75 + 0.75 * 9/8
                      = 0.25 + 0.84375 = 1.09375
            num   = 2 * (1.5 + 1) = 5
            denom = 2 + 1.5 * 1.09375 = 3.640625
            score = IDF * num / denom
    """
    idx = BM25Index(k1=1.5, b=0.75)
    idx.add([0, 1, 2], ["the cat", "the dog sat", "cat cat dog"])

    # Force stats so we can read avgdl/idf back.
    _ = idx.search("cat", k=3)

    assert idx.size == 3
    assert math.isclose(idx.avgdl, 8 / 3, rel_tol=1e-9)

    expected_idf = math.log(1 + (3 - 2 + 0.5) / (2 + 0.5))
    assert math.isclose(idx.idf("cat"), expected_idf, rel_tol=1e-9)

    # Expected score for doc 2 on query 'cat'.
    avgdl = 8 / 3
    dl = 3
    tf = 2
    k1, b = 1.5, 0.75
    denom_len = 1 - b + b * dl / avgdl
    expected_score = expected_idf * (tf * (k1 + 1)) / (tf + k1 * denom_len)

    hits = idx.search("cat", k=3)
    doc2_score = dict(hits)[2]
    assert math.isclose(doc2_score, expected_score, rel_tol=1e-9)

    # Ranking: doc 2 (tf=2) > doc 0 (tf=1) > doc 1 (tf=0, filtered out).
    ranked_ids = [d for d, _ in hits]
    assert ranked_ids[0] == 2
    assert ranked_ids[1] == 0
    assert 1 not in ranked_ids  # zero-score docs are dropped


def test_repeated_query_term_is_deduped() -> None:
    """Repeating a query term shouldn't multiply its contribution linearly
    (classic BM25 treats the query as a set of terms)."""
    idx = BM25Index()
    idx.add([0, 1], ["cat cat cat", "dog dog dog"])
    once = dict(idx.search("cat", k=2))[0]
    twice = dict(idx.search("cat cat cat", k=2))[0]
    assert math.isclose(once, twice, rel_tol=1e-9)


def test_duplicate_doc_id_rejected() -> None:
    idx = BM25Index()
    idx.add([0], ["hello"])
    with pytest.raises(ValueError, match="duplicate doc_id"):
        idx.add([0], ["world"])


def test_search_k_must_be_positive() -> None:
    idx = BM25Index()
    idx.add([0], ["hello world"])
    with pytest.raises(ValueError, match="k must be positive"):
        idx.search("hello", k=0)


def test_invalid_hyperparams_rejected() -> None:
    with pytest.raises(ValueError, match="b must be in"):
        BM25Index(b=1.5)
    with pytest.raises(ValueError, match="k1 must be"):
        BM25Index(k1=-0.1)


def test_save_load_roundtrip(tmp_path) -> None:
    src = BM25Index(k1=1.2, b=0.6)
    src.add([0, 1, 2], ["the cat sat", "the dog barked", "cats and dogs"])

    path = tmp_path / "bm25.json"
    src.save(path)

    dst = BM25Index.load(path)
    assert dst.size == 3
    assert dst.k1 == 1.2
    assert dst.b == 0.6

    # Scores should match post-load.
    src_hits = dict(src.search("cat", k=3))
    dst_hits = dict(dst.search("cat", k=3))
    assert src_hits.keys() == dst_hits.keys()
    for key in src_hits:
        assert math.isclose(src_hits[key], dst_hits[key], rel_tol=1e-9)


def test_add_after_search_invalidates_idf() -> None:
    idx = BM25Index()
    idx.add([0], ["apple"])
    _ = idx.search("apple", k=1)  # force finalize
    idx.add([1], ["banana banana"])
    # After adding a new doc, IDF must be recomputed — the old 'apple' IDF
    # would no longer reflect the corpus size.
    hits = dict(idx.search("apple", k=2))
    assert 0 in hits
    assert hits[0] > 0.0
