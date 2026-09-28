import math

import pytest

from metrics import calibration, mrr_at_k, ndcg_at_k, rank, recall_at_k, threshold_sweep, topk_filter

QRELS = {"q1": {"a": 1, "c": 2}}
ROWS = [{"qid": "q1", "doc_ids": ["a", "b", "c", "d"], "scores": [0.9, 0.8, 0.2, 0.1]}]


def test_rank_sorts_by_score_and_keeps_ties_stable():
    assert rank(["a", "b", "c"], [0.1, 0.5, 0.5]) == ["b", "c", "a"]


def test_ndcg_perfect_and_graded():
    assert ndcg_at_k(["c", "a", "b"], QRELS["q1"]) == pytest.approx(1.0)
    expected = (1 + 2 / math.log2(4)) / (2 + 1 / math.log2(3))
    assert ndcg_at_k(["a", "b", "c"], QRELS["q1"]) == pytest.approx(expected)
    assert ndcg_at_k(["b", "d"], QRELS["q1"]) == 0.0


def test_mrr_and_recall():
    assert mrr_at_k(["b", "a"], QRELS["q1"]) == 0.5
    assert mrr_at_k(["b", "d"], QRELS["q1"]) == 0.0
    assert recall_at_k(["a", "b", "c"], QRELS["q1"], 2) == 0.5


def test_threshold_sweep_counts_kept_chunks():
    df = threshold_sweep(ROWS, QRELS, [0.5, 0.95]).set_index("threshold")
    assert df.loc[0.5, "avg_kept"] == 2  # a, b
    assert df.loc[0.5, "precision"] == 0.5
    assert df.loc[0.5, "recall"] == 0.5
    assert df.loc[0.95, "empty_rate"] == 1.0


def test_topk_filter():
    df = topk_filter(ROWS, QRELS, [3]).set_index("k")
    assert df.loc[3, "recall"] == 1.0 and df.loc[3, "precision"] == pytest.approx(2 / 3)


def test_failed_queries_are_skipped():
    rows = ROWS + [{"qid": "q2", "doc_ids": ["x"], "error": "boom"}]
    assert threshold_sweep(rows, QRELS, [0.5])["avg_kept"][0] == 2


def test_calibration_perfect_scores_have_zero_ece():
    rows = [{"qid": "q1", "doc_ids": ["a", "b"], "scores": [1.0, 0.0]}]
    _, ece = calibration(rows, {"q1": {"a": 1}})
    assert ece == pytest.approx(0.0)
