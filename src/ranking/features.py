"""Clinical domain feature engineering for Learning-to-Rank."""

from __future__ import annotations

import re

from src.retrieval.text import normalize

POLARITY_RE = re.compile(r"\b(her2|er|pr|hr)(pos|neg)\b")
PHASE_RE = re.compile(r"PHASE(\d)")
SETTING_PATTERNS = {
    "neoadjuvant": re.compile(r"\b(neoadjuvant|preoperative|before surgery)\b"),
    "adjuvant": re.compile(r"\b(adjuvant|post-?surgery|resected)\b"),
    "metastatic": re.compile(
        r"\b(metastatic|stage\s*iv|stage\s*4|unresectable|advanced)\b"
    ),
}
FIRST_LINE_RE = re.compile(
    r"\b(first[- ]line|treatment[- ]naive|"
    r"no prior (?:systemic )?(?:anti[- ]?cancer |anti[- ]?tumor )?therapy)\b"
)
PRIOR_LINE_RE = re.compile(
    r"\b(prior line|progressed on|previously treated|second[- ]line)\b"
)


def extract_markers(text: str) -> dict[str, set[str]]:
    """Extract biomarker polarity sets from text (e.g. HER2+ -> {'her2': {'pos'}})."""
    norm = normalize(text or "")
    markers: dict[str, set[str]] = {}
    for marker, sign in POLARITY_RE.findall(norm):
        markers.setdefault(marker, set()).add(sign)
    if re.search(r"\btnbc\b", norm):
        for marker in ("her2", "er", "pr"):
            markers.setdefault(marker, set()).add("neg")
    return markers


def extract_settings(text: str) -> set[str]:
    """Identify treatment settings mentioned in text."""
    lower = (text or "").lower()
    return {name for name, pat in SETTING_PATTERNS.items() if pat.search(lower)}


def parse_phase(phases: str | None) -> float:
    """Return the highest numeric trial phase (0.0 if none)."""
    nums = [int(m) for m in PHASE_RE.findall(phases or "")]
    return float(max(nums)) if nums else 0.0


def clinical_features(
    query: str,
    title: str,
    inclusion_text: str,
    exclusion_text: str,
    phases: str | None,
    n_inclusion: int,
    n_exclusion: int,
) -> dict[str, float]:
    """Compute tabular domain features for one (patient, trial) pair."""
    p_markers = extract_markers(query)
    inc_markers = extract_markers(f"{title} {inclusion_text}")
    exc_markers = extract_markers(exclusion_text)

    marker_matches = 0
    marker_conflicts = 0
    exc_marker_hits = 0
    for marker, p_signs in p_markers.items():
        if marker in inc_markers:
            if p_signs & inc_markers[marker]:
                marker_matches += 1
            else:
                marker_conflicts += 1
        if marker in exc_markers and (p_signs & exc_markers[marker]):
            exc_marker_hits += 1

    p_settings = extract_settings(query)
    t_settings = extract_settings(f"{title} {inclusion_text}")
    setting_match = int(bool(p_settings & t_settings))
    setting_conflict = int(
        bool(p_settings and t_settings and not (p_settings & t_settings))
    )

    patient_pretreated = bool(PRIOR_LINE_RE.search(query.lower()))
    trial_first_line = bool(FIRST_LINE_RE.search(f"{title} {inclusion_text}".lower()))
    first_line_conflict = int(patient_pretreated and trial_first_line)

    total_criteria = n_inclusion + n_exclusion
    exclusion_ratio = n_exclusion / total_criteria if total_criteria > 0 else 0.0

    return {
        "marker_matches": float(marker_matches),
        "marker_conflicts": float(marker_conflicts),
        "exc_marker_hits": float(exc_marker_hits),
        "setting_match": float(setting_match),
        "setting_conflict": float(setting_conflict),
        "first_line_conflict": float(first_line_conflict),
        "phase_num": parse_phase(phases),
        "total_criteria": float(total_criteria),
        "exclusion_ratio": float(exclusion_ratio),
    }
