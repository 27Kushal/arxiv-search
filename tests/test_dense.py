"""Unit tests for exact dense cosine retrieval."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from search.dense import DenseIndex, l2_normalize


def test_l2_normalize_1d_and_2d():
    v = l2_normalize(np.array([3.0, 4.0]))
    assert v.dtype == np.float32
    assert np.allclose(v, [0.6, 0.8])

    m = l2_normalize(np.array([[3.0, 4.0], [0.0, 5.0]]))
    assert np.allclose(np.linalg.norm(m, axis=1), [1.0, 1.0])


def test_l2_normalize_zero_vector_safe():
    v = l2_normalize(np.zeros(4, dtype=np.float32))
    assert np.isfinite(v).all()
    assert np.allclose(v, 0.0)


def test_search_exact_cosine_order():
    docs = np.array([
        [1.0, 0.0],   # doc 0: angle 0 deg -> cos 1.0
        [0.0, 1.0],   # doc 1: angle 90 deg -> cos 0.0
        [-1.0, 0.0],  # doc 2: angle 180 deg -> cos -1.0
        [1.0, 1.0],   # doc 3: angle 45 deg -> cos ~0.7071
    ], dtype=np.float32)
    idx = DenseIndex(docs)
    results = idx.search(np.array([1.0, 0.0], dtype=np.float32), k=4)
    ids = [doc_id for doc_id, _ in results]
    scores = [score for _, score in results]
    assert ids == [0, 3, 1, 2]
    assert scores == pytest.approx([1.0, 1.0 / np.sqrt(2), 0.0, -1.0], abs=1e-5)


def test_search_handles_unnormalized_query():
    docs = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    idx = DenseIndex(docs)
    results = idx.search(np.array([10.0, 0.0], dtype=np.float32), k=1)
    assert results[0][0] == 0
    assert results[0][1] == pytest.approx(1.0, abs=1e-5)


def test_search_top_k_cutoff():
    rng = np.random.default_rng(0)
    docs = rng.standard_normal((50, 8)).astype(np.float32)
    idx = DenseIndex(docs)
    q = rng.standard_normal(8).astype(np.float32)
    results = idx.search(q, k=5)
    assert len(results) == 5
    scores = [s for _, s in results]
    assert scores == sorted(scores, reverse=True)


def test_search_k_exceeds_n_docs():
    docs = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    idx = DenseIndex(docs)
    results = idx.search(np.array([1.0, 0.0], dtype=np.float32), k=10)
    assert len(results) == 2
