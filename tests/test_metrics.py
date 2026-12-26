"""Hand-worked unit tests for IR evaluation metrics."""
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from search.eval_metrics import (
    dcg_at_k,
    mean_reciprocal_rank,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank,
)


def test_dcg_hand_computed():
    # rels = [2, 0, 1] at ranks 1, 2, 3
    # (2^2 - 1)/log2(2) + (2^0 - 1)/log2(3) + (2^1 - 1)/log2(4)
    # = 3/1 + 0 + 1/2 = 3.5
    assert dcg_at_k([2, 0, 1], k=3) == pytest.approx(3.5)


def test_dcg_respects_k_cutoff():
    assert dcg_at_k([2, 1, 2], k=1) == pytest.approx(3.0)
    assert dcg_at_k([2, 1, 2], k=2) == pytest.approx(3.0 + 1.0 / math.log2(3))


def test_ndcg_perfect_and_zero():
    assert ndcg_at_k([2, 2, 1, 0], [2, 2, 1, 0], k=4) == pytest.approx(1.0)
    assert ndcg_at_k([0, 0, 0], [2, 1], k=3) == pytest.approx(0.0)
    assert ndcg_at_k([0, 0], [0, 0], k=2) == pytest.approx(0.0)


def test_ndcg_uses_full_ideal_rels():
    # Retrieved only found one rel=2 doc, missing another rel=2 doc in ideal_rels
    expected = 3.0 / (3.0 + 3.0 / math.log2(3))
    assert ndcg_at_k([2, 0], [2, 2], k=2) == pytest.approx(expected)


def test_ndcg_penalizes_bad_order():
    good = ndcg_at_k([2, 1, 0], [2, 1, 0], k=3)
    bad = ndcg_at_k([0, 1, 2], [2, 1, 0], k=3)
    assert bad < good


def test_reciprocal_rank_and_mrr():
    assert reciprocal_rank([2, 0, 1]) == pytest.approx(1.0)
    assert reciprocal_rank([0, 0, 1]) == pytest.approx(1.0 / 3)
    assert reciprocal_rank([0, 0, 0]) == pytest.approx(0.0)
    assert mean_reciprocal_rank([[2, 0], [0, 1], [0, 0]]) == pytest.approx((1.0 + 0.5 + 0.0) / 3)
    assert mean_reciprocal_rank([]) == pytest.approx(0.0)


def test_recall_at_k():
    rel_map = {"a": 2, "b": 1, "c": 0, "d": 2}  # 3 relevant docs: a, b, d
    assert recall_at_k(["a", "c", "x"], rel_map, k=3) == pytest.approx(1.0 / 3)
    assert recall_at_k(["a", "b", "d"], rel_map, k=2) == pytest.approx(2.0 / 3)
    assert recall_at_k(["a", "b", "d"], rel_map, k=10) == pytest.approx(1.0)
    assert recall_at_k(["a", "b"], {"x": 0}, k=5) == pytest.approx(0.0)
