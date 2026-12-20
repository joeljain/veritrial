"""Validated data contracts and citation verification for eligibility reasoning."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

TrialStatus = Literal["LIKELY_ELIGIBLE", "POSSIBLE", "INELIGIBLE"]


class EvidenceSpan(BaseModel):
    """Exact source span tracing an extracted clinical field back to input text."""

    field: str
    value: str
    source_doc: str = "inline_note"
    quote: str
    start_char: int = -1
    end_char: int = -1
    confidence: float = 1.0


class PatientProfile(BaseModel):
    """Structured representation extracted from a plain-language patient case."""

    age: int | None = None
    sex: Literal["FEMALE", "MALE", "ALL"] | None = None
    diagnosis: str | None = None
    stage: str | None = None
    setting: Literal["neoadjuvant", "adjuvant", "metastatic", "unknown"] = "unknown"
    biomarkers: dict[str, str] = Field(default_factory=dict)
    prior_lines: int | None = None
    prior_therapies: list[str] = Field(default_factory=list)
    ecog: int | None = None
    comorbidities: list[str] = Field(default_factory=list)
    missing_fields: list[str] = Field(default_factory=list)
    contradictions: list[str] = Field(default_factory=list)
    provenance: list[EvidenceSpan] = Field(default_factory=list)


class CriterionVerdict(BaseModel):
    """Eligibility decision for one trial criterion with an exact text citation."""

    criterion_id: int
    kind: Literal["inclusion", "exclusion", "unknown"]
    verdict: Literal["MET", "NOT_MET", "UNKNOWN"]
    evidence_quote: str
    reason: str
    confidence: float = 0.0
    decision_source: Literal["RULE_ENGINE", "NLI_MODEL", "CLINICIAN_OVERRIDE"] | None = None
    overridden_by: str | None = None
    override_note: str | None = None


class TrialAssessment(BaseModel):
    """Verified trial-level eligibility summary and per-criterion verdicts."""

    nct_id: str
    status: TrialStatus
    verdicts: list[CriterionVerdict]
    missing_evidence: list[str] = Field(default_factory=list)


def _normalize_ws(text: str) -> str:
    import re

    cleaned = (
        (text or "")
        .replace("\ufb00", "ff")
        .replace("\ufb01", "fi")
        .replace("\ufb02", "fl")
        .replace("\ufb03", "ffi")
        .replace("\ufb04", "ffl")
        .replace("\u00a0", " ")
        .replace("\\>/=", ">=")
        .replace("\\>=", ">=")
        .replace("\\<=", "<=")
        .replace("\\>", ">")
        .replace("\\<", "<")
        .replace("\\_", "_")
        .replace("\\.", ".")
    )
    cleaned = re.sub(r"\\([()\[\]])", r"\1", cleaned)
    return " ".join(cleaned.lower().split())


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


def summarize_verdicts(verdicts: list[CriterionVerdict]) -> TrialStatus:
    """Aggregate verified per-criterion verdicts into a trial-level status."""
    if not verdicts:
        return "POSSIBLE"
    for v in verdicts:
        if v.kind == "inclusion" and v.verdict == "NOT_MET":
            return "INELIGIBLE"
        if v.kind == "exclusion" and v.verdict == "MET":
            return "INELIGIBLE"
    if any(v.verdict == "UNKNOWN" for v in verdicts):
        return "POSSIBLE"
    return "LIKELY_ELIGIBLE"
