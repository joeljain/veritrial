import numpy as np
import pandas as pd

from src.retrieval.filters import eligible_mask, filter_ranking


def make_trials() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "nct_id": ["A", "B", "C", "D", "E"],
            "min_age_years": [18.0, 65.0, np.nan, 18.0, 18.0],
            "max_age_years": [np.nan, np.nan, 70.0, 50.0, 80.0],
            "sex": ["ALL", "ALL", "FEMALE", "FEMALE", "MALE"],
        }
    )


def test_female_patient_aged_52():
    mask = eligible_mask(make_trials(), 52, "FEMALE")
    assert list(mask) == [True, False, True, False, False]


def test_age_limits_are_inclusive_and_missing_means_no_limit():
    trials = make_trials()
    assert eligible_mask(trials, 65, "FEMALE")[1]  # B: min age 65
    assert eligible_mask(trials, 50, "FEMALE")[3]  # D: max age 50
    assert eligible_mask(trials, 99, "FEMALE")[0]  # A: no max age


def test_male_patient_drops_female_only_trials():
    mask = eligible_mask(make_trials(), 52, "MALE")
    assert list(mask) == [True, False, False, False, True]


def test_filter_ranking_keeps_order():
    assert filter_ranking(["D", "A", "C"], {"A", "C"}) == ["A", "C"]
