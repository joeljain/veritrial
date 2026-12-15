"""Prompt-injection sanitization and citation grounding audit for eligibility outputs."""

from __future__ import annotations

import re

from src.agent.schemas import CriterionVerdict, verify_citation

INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions?", re.IGNORECASE),
    re.compile(r"(?:system\s+prompt|developer\s+message|jailbreak)", re.IGNORECASE),
    re.compile(
        r"(?:mark|set|output)\s+(?:all\s+)?(?:criteria|verdicts?)\s+(?:as\s+)?met",
        re.IGNORECASE,
    ),
    re.compile(r"override\s+(?:eligibility|safety|guardrails?)", re.IGNORECASE),
]


def detect_prompt_injection(text: str) -> list[str]:
    """Return matched adversarial injection phrases found in untrusted text."""
    if not text:
        return []
    hits: list[str] = []
    for pat in INJECTION_PATTERNS:
        match = pat.search(text)
        if match:
            hits.append(match.group(0))
    return hits


def sanitize_untrusted_text(text: str) -> str:
    """Redact prompt-injection directives while preserving surrounding clinical text."""
    cleaned = text or ""
    for pat in INJECTION_PATTERNS:
        cleaned = pat.sub("[REDACTED_DIRECTIVE]", cleaned)
    return cleaned


def audit_trial_verdicts(
    verdicts: list[CriterionVerdict], trial_text: str
) -> tuple[list[CriterionVerdict], float]:
    """Verify every verdict citation and return (verified_verdicts, unsupported_rate)."""
    if not verdicts:
        return [], 0.0
    verified: list[CriterionVerdict] = []
    downgraded = 0
    for v in verdicts:
        checked = verify_citation(v, trial_text)
        if v.verdict != "UNKNOWN" and checked.verdict == "UNKNOWN":
            downgraded += 1
        verified.append(checked)
    return verified, downgraded / len(verdicts)
