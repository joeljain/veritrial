import pytest

from src.evaluation.metrics import ndcg_at_k, recall_at_k, reciprocal_rank


def test_recall_counts_relevant_found_in_top_k():
    ranked = ["a", "b", "c"]
    relevant = {"a", "c", "z"}
    assert recall_at_k(ranked, relevant, 2) == pytest.approx(1 / 3)
    assert recall_at_k(ranked, relevant, 3) == pytest.approx(2 / 3)


def test_recall_is_zero_without_relevant_docs():
    assert recall_at_k(["a"], set(), 5) == 0.0


def test_reciprocal_rank_uses_first_hit():
    assert reciprocal_rank(["x", "a", "b"], {"a", "b"}) == 0.5
    assert reciprocal_rank(["x"], {"a"}) == 0.0


def test_ndcg_is_one_for_ideal_order():
    grades = {"a": 2, "b": 1}
    assert ndcg_at_k(["a", "b"], grades, 2) == pytest.approx(1.0)


def test_ndcg_penalises_wrong_order():
    grades = {"a": 2, "b": 1}
    assert 0.79 < ndcg_at_k(["b", "a"], grades, 2) < 0.80


def test_ndcg_is_zero_without_relevant_docs():
    assert ndcg_at_k(["a"], {"b": 0}, 3) == 0.0
