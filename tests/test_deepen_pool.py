import random

from src.evaluation.deepen_pool import new_candidates


def test_skips_existing_trials_and_deduplicates():
    result = new_candidates(
        [["a", "b", "c"], ["c", "d"]], existing=["a"], rng=random.Random(0)
    )
    assert sorted(result) == ["b", "c", "d"]


def test_nothing_new_when_everything_exists():
    assert new_candidates([["a"]], existing=["a"], rng=random.Random(0)) == []
