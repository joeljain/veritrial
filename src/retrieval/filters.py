"""Deterministic eligibility filters on structured trial fields."""

from __future__ import annotations

import pandas as pd


def eligible_mask(trials: pd.DataFrame, age: float, sex: str) -> pd.Series:
    """True for trials that do not explicitly exclude this patient.

    A missing limit means "no limit": a trial is dropped only on positive
    evidence that the patient's age or sex is excluded.
    """
    min_ok = trials["min_age_years"].isna() | (trials["min_age_years"] <= age)
    max_ok = trials["max_age_years"].isna() | (trials["max_age_years"] >= age)
    sex_ok = trials["sex"].isna() | trials["sex"].isin(["ALL", sex.upper()])
    return min_ok & max_ok & sex_ok


def filter_ranking(ranked: list[str], allowed_ids: set[str]) -> list[str]:
    """Keep the ranking order, drop trials that are not allowed."""
    return [trial_id for trial_id in ranked if trial_id in allowed_ids]
