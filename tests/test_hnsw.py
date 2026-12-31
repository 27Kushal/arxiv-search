"""Unit tests for hand-built HNSW index."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from search.dense import DenseIndex
from search.hnsw import HNSWIndex


def test_sample_level_distribution():
    idx = HNSWIndex(M=16, seed=0)
    levels = [idx._sample_level() for _ in range(2000)]
    assert min(levels) == 0
    assert all(isinstance(lv, int) and lv >= 0 for lv in levels)
    # Most nodes should stay on layer 0; only a small fraction reach higher layers
    frac_zero = sum(1 for lv in levels if lv == 0) / len(levels)
    assert frac_zero > 0.85


def test_search_layer_finds_nearest_on_chain():
    idx = HNSWIndex(M=4, ef_construction=10, seed=0)
    # Manually wire a tiny 4-node line graph on layer 0: 0 - 1 - 2 - 3
    idx.vectors = [
        np.array([1.0, 0.0], dtype=np.float32),
        np.array([0.8, 0.6], dtype=np.float32),
        np.array([0.6, 0.8], dtype=np.float32),
        np.array([0.0, 1.0], dtype=np.float32),
    ]
    idx.layers = [{0: [1], 1: [0, 2], 2: [1, 3], 3: [2]}]
    res = idx._search_layer(np.array([0.0, 1.0], dtype=np.float32), entry_id=0, ef=2, level=0)
    assert res[0][1] == 3
    assert res[0][0] == pytest.approx(0.0, abs=1e-5)
    assert len(res) == 2
    assert res[0][0] <= res[1][0]


def test_search_empty_index():
    idx = HNSWIndex()
    assert idx.search(np.array([1.0, 0.0], dtype=np.float32), k=5) == []


def test_single_and_small_exact_insert():
    idx = HNSWIndex(M=8, ef_construction=32, seed=1)
    assert idx.add(np.array([1.0, 0.0], dtype=np.float32)) == 0
    assert idx.add(np.array([0.0, 1.0], dtype=np.float32)) == 1
    assert idx.add(np.array([-1.0, 0.0], dtype=np.float32)) == 2

    hits = idx.search(np.array([2.0, 0.0], dtype=np.float32), k=10, ef_search=16)
    ids = [doc_id for doc_id, _ in hits]
    scores = [score for _, score in hits]
    assert ids == [0, 1, 2]
    assert scores == pytest.approx([1.0, 0.0, -1.0], abs=1e-5)


def test_recall_against_exact_dense():
    rng = np.random.default_rng(7)
    docs = rng.standard_normal((300, 16)).astype(np.float32)
    queries = rng.standard_normal((20, 16)).astype(np.float32)

    exact = DenseIndex(docs)
    hnsw = HNSWIndex(M=12, ef_construction=80, seed=7)
    for vec in docs:
        hnsw.add(vec)

    recalls = []
    for q in queries:
        true_ids = {i for i, _ in exact.search(q, k=10)}
        got_ids = {i for i, _ in hnsw.search(q, k=10, ef_search=64)}
        recalls.append(len(true_ids & got_ids) / 10)

    mean_recall = sum(recalls) / len(recalls)
    assert mean_recall >= 0.90, f"Expected >= 0.90 recall@10, got {mean_recall:.3f}"


def test_higher_ef_search_does_not_crash_and_respects_k():
    rng = np.random.default_rng(1)
    docs = rng.standard_normal((50, 8)).astype(np.float32)
    hnsw = HNSWIndex(M=8, ef_construction=40, seed=1)
    for vec in docs:
        hnsw.add(vec)
    hits = hnsw.search(docs[0], k=5, ef_search=2)  # ef_search < k should still return k
    assert len(hits) == 5
    assert hits[0][0] == 0
    scores = [s for _, s in hits]
    assert scores == sorted(scores, reverse=True)
