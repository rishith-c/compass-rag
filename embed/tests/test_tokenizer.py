"""Tokenizer round-trip and batch-encoding tests."""

from __future__ import annotations

from embed.tokenizer import CLS_TOKEN, PAD_TOKEN, SEP_TOKEN, BPETokenizer


def _fit_tokenizer(vocab_size: int = 320) -> BPETokenizer:
    corpus = (
        "the quick brown fox jumps over the lazy dog. "
        "what is photosynthesis? tell me about photosynthesis. "
        "cooking pasta is great. i love cooking pasta. "
        "how do i start python programming? show me python programming."
    ) * 20
    tok = BPETokenizer()
    tok.train(corpus, vocab_size=vocab_size)
    return tok


def test_specials_registered_with_expected_names() -> None:
    tok = _fit_tokenizer()
    assert CLS_TOKEN in tok.special_tokens
    assert SEP_TOKEN in tok.special_tokens
    assert PAD_TOKEN in tok.special_tokens
    assert tok.pad_id == tok.special_tokens[PAD_TOKEN]


def test_round_trip_decoding_without_specials() -> None:
    tok = _fit_tokenizer()
    text = "hello world"
    ids = tok.encode(text, add_special=False)
    assert tok.decode(ids, skip_special=True) == text


def test_encode_with_specials_wraps_cls_sep() -> None:
    tok = _fit_tokenizer()
    ids = tok.encode("hi", add_special=True)
    assert ids[0] == tok.cls_id
    assert ids[-1] == tok.sep_id


def test_encode_batch_pads_and_masks() -> None:
    tok = _fit_tokenizer()
    ids, masks = tok.encode_batch(["hi", "hello world"], max_len=16)
    assert len(ids) == 2 and len(masks) == 2
    for row, mask in zip(ids, masks):
        assert len(row) == 16
        assert len(mask) == 16
        # Mask sum should equal count of non-pad tokens.
        non_pad_count = sum(1 for t in row if t != tok.pad_id)
        assert sum(mask) == non_pad_count


def test_encode_truncates_to_max_len() -> None:
    tok = _fit_tokenizer()
    long_text = "programming " * 30
    ids = tok.encode(long_text, add_special=True, max_len=12)
    assert len(ids) == 12
    assert ids[0] == tok.cls_id
    assert ids[-1] == tok.sep_id
