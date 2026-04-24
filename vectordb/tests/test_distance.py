"""Distance function tests against numpy reference implementations."""

from __future__ import annotations

import numpy as np
import pytest

from vectordb.distance import cosine_distance, get_distance_fn, l2_distance


@pytest.fixture(autouse=True)
def _seed():
    np.random.seed(0)


def _reference_cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b, axis=-1)
    denom = na * nb
    sim = np.where(denom > 0, (b @ a) / np.where(denom > 0, denom, 1.0), 0.0)
    return 1.0 - np.clip(sim, -1.0, 1.0)


def _reference_l2(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.linalg.norm(b - a, axis=-1)


def test_cosine_identical_is_zero():
    v = np.random.randn(64).astype(np.float32)
    assert cosine_distance(v, v) == pytest.approx(0.0, abs=1e-6)


def test_cosine_orthogonal_is_one():
    a = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    b = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    assert cosine_distance(a, b) == pytest.approx(1.0, abs=1e-6)


def test_cosine_opposite_is_two():
    a = np.array([1.0, 0.0], dtype=np.float32)
    b = np.array([-1.0, 0.0], dtype=np.float32)
    assert cosine_distance(a, b) == pytest.approx(2.0, abs=1e-6)


def test_cosine_zero_vector_safe():
    a = np.zeros(8, dtype=np.float32)
    b = np.random.randn(8).astype(np.float32)
    d = cosine_distance(a, b)
    assert np.isfinite(d)
    assert d == pytest.approx(1.0)


def test_cosine_batch_matches_reference():
    a = np.random.randn(32).astype(np.float32)
    b = np.random.randn(100, 32).astype(np.float32)
    got = np.asarray(cosine_distance(a, b))
    want = _reference_cosine(a, b)
    np.testing.assert_allclose(got, want, atol=1e-5)


def test_l2_identical_is_zero():
    v = np.random.randn(64).astype(np.float32)
    assert l2_distance(v, v) == pytest.approx(0.0, abs=1e-6)


def test_l2_batch_matches_reference():
    a = np.random.randn(32).astype(np.float32)
    b = np.random.randn(100, 32).astype(np.float32)
    got = np.asarray(l2_distance(a, b))
    want = _reference_l2(a, b)
    np.testing.assert_allclose(got, want, atol=1e-5)


def test_l2_single_returns_float():
    a = np.array([1.0, 2.0], dtype=np.float32)
    b = np.array([4.0, 6.0], dtype=np.float32)
    d = l2_distance(a, b)
    assert isinstance(d, float)
    assert d == pytest.approx(5.0)


def test_get_distance_fn_rejects_unknown():
    with pytest.raises(ValueError):
        get_distance_fn("manhattan")
