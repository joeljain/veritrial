"""Validated data contracts and citation verification for eligibility reasoning."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class PatientProfile(BaseModel):
    """Structured representation extracted from a plain-language patient case."""

    age: int | None = None
    sex: Literal["FEMALE", "MALE", "ALL"] | None = None
    setting: Literal["neoadjuvant", "adjuvant", "metastatic", "unknown"] = "unknown"
    biomarkers: dict[str, str] = Field(default_factory=dict)
    prior_lines: int | None = None
    prior_therapies: list[str] = Field(default_factory=list)
    ecog: int | None = None
    comorbidities: list[str] = Field(default_factory=list)


class CriterionVerdict(BaseModel):
    """Eligibility decision for one trial criterion with an exact text citation."""

    criterion_id: int
    kind: Literal["inclusion", "exclusion", "unknown"]
    verdict: Literal["MET", "NOT_MET", "UNKNOWN"]
    evidence_quote: str
    reason: str


def _normalize_ws(text: str) -> str:
    return " ".join(text.lower().split())


def verify_citation(verdict: CriterionVerdict, trial_text: str) -> CriterionVerdict:
    """Downgrade verdict to UNKNOWN if its quoted evidence is missing from trial_text."""
    if verdict.verdict == "UNKNOWN":
        return verdict
    quote = _normalize_ws(verdict.evidence_quote)
    if not quote or quote not in _normalize_ws(trial_text):
        return verdict.model_copy(
            update={
                "verdict": "UNKNOWN",
                "reason": f"Unverified citation downgraded: {verdict.reason}",
            }
        )
    return verdict
