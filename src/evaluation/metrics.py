"""Ranking metrics for retrieval evaluation."""

from __future__ import annotations

import math


def recall_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    """Share of all relevant trials that appear in the top k."""
    if not relevant:
        return 0.0
    return len(set(ranked[:k]) & relevant) / len(relevant)


def reciprocal_rank(ranked: list[str], relevant: set[str]) -> float:
    """1 / rank of the first relevant trial (0 if none is found)."""
    for position, trial_id in enumerate(ranked, start=1):
        if trial_id in relevant:
            return 1.0 / position
    return 0.0


def _dcg(grades: list[int]) -> float:
    return sum((2**g - 1) / math.log2(i + 2) for i, g in enumerate(grades))


def ndcg_at_k(ranked: list[str], grades: dict[str, int], k: int) -> float:
    """Normalized discounted cumulative gain with graded labels.

    Unlabeled trials count as grade 0.
    """
    actual = _dcg([grades.get(t, 0) for t in ranked[:k]])
    ideal = _dcg(sorted(grades.values(), reverse=True)[:k])
    return actual / ideal if ideal > 0 else 0.0
