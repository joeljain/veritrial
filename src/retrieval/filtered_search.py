"""Structured clinical and metadata filtering over candidate trial pools."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class TrialFilterSpec:
    """Filter constraints applied to retrieved clinical trial records."""

    age: int | None = None
    sex: str | None = None  # "MALE", "FEMALE", or "ALL"
    phases: tuple[str, ...] = ()
    statuses: tuple[str, ...] = ()
    required_biomarkers: tuple[str, ...] = ()
    excluded_biomarkers: tuple[str, ...] = ()
    location_query: str | None = None


def _trial_text_blob(trial: dict[str, Any]) -> str:
    parts: list[str] = []
    for key in ("nct_id", "title", "brief_title", "conditions", "eligibility_criteria", "summary"):
        val = trial.get(key)
        if isinstance(val, str):
            parts.append(val)
        elif isinstance(val, list):
            parts.extend(str(item) for item in val)
    return " ".join(parts).lower()


def _is_negated_mention(blob: str, token: str) -> bool:
    escaped = re.escape(token)
    pattern = re.compile(
        rf"\b(?:no|not|without|free\s+of|absence\s+of)\s+(?:prior\s+|history\s+of\s+)?{escaped}\b"
    )
    return pattern.search(blob) is not None


def matches_trial_filters(trial: dict[str, Any], spec: TrialFilterSpec) -> bool:
    """Return True if a trial record satisfies all active filter criteria."""
    # Age bounds check (in years if provided on trial)
    if spec.age is not None:
        min_age = trial.get("min_age_years")
        max_age = trial.get("max_age_years")
        if isinstance(min_age, (int, float)) and spec.age < min_age:
            return False
        if isinstance(max_age, (int, float)) and spec.age > max_age:
            return False

    # Sex check
    if spec.sex and spec.sex.upper() != "ALL":
        trial_sex = str(trial.get("sex", "ALL")).upper()
        if trial_sex not in {"ALL", "BOTH", spec.sex.upper()}:
            return False

    # Phase filter
    if spec.phases:
        allowed_phases = {p.upper() for p in spec.phases}
        raw_phase = str(trial.get("phase", "")).upper()
        if raw_phase and raw_phase not in allowed_phases:
            return False

    # Recruitment status filter
    if spec.statuses:
        allowed_statuses = {s.upper() for s in spec.statuses}
        raw_status = str(trial.get("overall_status", trial.get("status", ""))).upper()
        if raw_status and raw_status not in allowed_statuses:
            return False

    blob = _trial_text_blob(trial)

    # Required biomarkers / polarity
    for marker in spec.required_biomarkers:
        token = marker.strip().lower()
        if token and token not in blob:
            return False

    # Excluded biomarkers / contraindicated tokens (ignore negated mentions)
    for excl in spec.excluded_biomarkers:
        token = excl.strip().lower()
        if token and token in blob and not _is_negated_mention(blob, token):
            return False

    # Location filter
    if spec.location_query and spec.location_query.strip():
        loc_q = spec.location_query.strip().lower()
        locs = trial.get("locations", [])
        loc_blob = (
            " ".join(str(x) for x in locs).lower()
            if isinstance(locs, list)
            else str(locs).lower()
        )
        if loc_q not in loc_blob and loc_q not in blob:
            return False

    return True


def filter_trials(
    trials: list[dict[str, Any]],
    spec: TrialFilterSpec,
) -> list[dict[str, Any]]:
    """Filter a list of trial dicts according to TrialFilterSpec."""
    return [t for t in trials if matches_trial_filters(t, spec)]
