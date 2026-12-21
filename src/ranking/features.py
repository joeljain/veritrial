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
    r"\b(first[- ]line|treatment[- ]naive|previously\s+untreated|"
    r"did\s+not\s+receive\s+any\s+(?:prior\s+)?(?:systemic\s+)?therap(?:y|ies)|"
    r"no\s+prior\s+(?:systemic\s+)?(?:anti[- ]?cancer\s+|anti[- ]?tumor\s+)?therap(?:y|ies))\b"
)
PRIOR_LINE_RE = re.compile(
    r"\b((?:\d+|one|two|three|four|five)\s+prior\s+lines?|prior\s+line|progressed\s+on|previously\s+treated|second[- ]line)\b"
)

_HER2_LOW_RE = re.compile(r"\bher2[-\s]*(?:ultra\s*[-\s]*)?low\b", re.IGNORECASE)
_HER2_POS_RE = re.compile(r"\bher2\s*(?:\+|pos(?:itive)?|3\+)\b", re.IGNORECASE)
_EARLY_STAGE_RE = re.compile(
    r"\b(?:dcis|ductal\s+carcinoma\s+in\s+situ|early[-\s]?stage|non[-\s]?metastatic|"
    r"stage\s+(?:i|ii|iii|1|2|3)(?:\s*(?:,|or|/|to|-)\s*(?:i|ii|iii|1|2|3))*)\b",
    re.IGNORECASE,
)
_METASTATIC_RE = re.compile(
    r"\b(?:metastatic|stage\s*iv|stage\s*4|unresectable|inoperable|advanced)\b",
    re.IGNORECASE,
)
_BRAIN_MET_RE = re.compile(
    r"\b(?:(?:brain|cns|central\s+nervous\s+system|intracranial|leptomeningeal)\s+metastas(?:is|es|tic)?|"
    r"leptomeningeal\s+(?:disease|carcinomatosis|involvement))\b",
    re.IGNORECASE,
)
_BRAIN_MET_REQ_RE = re.compile(
    r"\b(?:with\s+(?:at\s+least\s+one\s+)?(?:progressive|new|active|measurable|confirmed|documented)?\s*"
    r"(?:or\s+new\s+)?brain\s+metastas(?:is|es)|"
    r"at\s+least\s+one\s+(?:progressive|new|measurable)\s+(?:or\s+new\s+)?brain\s+metastas(?:is|es)|"
    r"documented\s+brain\s+metastas(?:is|es))\b",
    re.IGNORECASE,
)
_SUPPORTIVE_CARE_RE = re.compile(
    r"\b(?:aimss|arthralgia|musculoskeletal\s+pain|hot\s+flash(?:es)?|lymphedema|"
    r"neuropathy\s+prevention|fatigue\s+management|insomnia|alopecia|scalp\s+cooling|"
    r"symptom\s+management|supportive\s+care|pain\s+management|acupuncture|yoga|"
    r"mindfulness|exercise\s+intervention|quality\s+of\s+life\s+intervention)\b",
    re.IGNORECASE,
)
_NEG_PREFIX_RE = re.compile(
    r"\b(?:no(?!\s+(?:more|fewer|less)\s+than\b)|not|never|without|denies|denied|negative\s+for|absence\s+of|absent|ruled\s+out|free\s+of|no\s+evidence\s+of)\b",
    re.IGNORECASE,
)
_MARKER_CLAUSE_RE = re.compile(
    r"[.!?\n;,]+|\b(?:but|however|except|although)\b",
    re.IGNORECASE,
)
_CLAUSE_BREAK_RE = re.compile(r"[.!?\n;]+|\b(?:but|however|except|although)\b", re.IGNORECASE)


def _is_negated_local(text: str, start: int) -> bool:
    chunk = text[max(0, start - 60) : start]
    breaks = list(_CLAUSE_BREAK_RE.finditer(chunk))
    if breaks:
        chunk = chunk[breaks[-1].end() :]
    return bool(_NEG_PREFIX_RE.search(chunk))


def _patient_negates_brain_mets(query: str) -> bool:
    negated = False
    affirmed = False
    for m in _BRAIN_MET_RE.finditer(query or ""):
        if _is_negated_local(query, m.start()):
            negated = True
        else:
            affirmed = True
    return negated and not affirmed


def extract_markers(text: str) -> dict[str, set[str]]:
    """Extract non-negated biomarker polarity sets from text (e.g. HER2+ -> {'her2': {'pos'}})."""
    markers: dict[str, set[str]] = {}
    for clause in _MARKER_CLAUSE_RE.split(text or ""):
        norm_clause = normalize(clause)
        if not norm_clause:
            continue
        for m in POLARITY_RE.finditer(norm_clause):
            prefix = norm_clause[max(0, m.start() - 60) : m.start()]
            if _NEG_PREFIX_RE.search(prefix):
                continue
            markers.setdefault(m.group(1), set()).add(m.group(2))
        for tm in re.finditer(r"\btnbc\b", norm_clause):
            prefix = norm_clause[max(0, tm.start() - 60) : tm.start()]
            if _NEG_PREFIX_RE.search(prefix):
                continue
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
    q_text = query or ""
    t_title = title or ""
    t_inc = inclusion_text or ""
    t_exc = exclusion_text or ""
    trial_inc_combined = f"{t_title} {t_inc}"

    p_markers = {k: set(v) for k, v in extract_markers(q_text).items()}
    inc_markers = extract_markers(trial_inc_combined)
    exc_markers = extract_markers(t_exc)

    # Derive patient HR polarity only when the trial explicitly specifies HR
    if ("hr" in inc_markers or "hr" in exc_markers) and "hr" not in p_markers:
        er_signs = p_markers.get("er", set())
        pr_signs = p_markers.get("pr", set())
        if "pos" in er_signs or "pos" in pr_signs:
            p_markers["hr"] = {"pos"}
        elif er_signs == {"neg"} and pr_signs == {"neg"}:
            p_markers["hr"] = {"neg"}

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

    # HER2-low / ultra-low conflict for HER2-positive patients
    patient_her2_pos = p_markers.get("her2") == {"pos"} and not _HER2_LOW_RE.search(q_text)
    trial_her2_low_only = bool(
        _HER2_LOW_RE.search(trial_inc_combined) and not _HER2_POS_RE.search(trial_inc_combined)
    )
    her2_low_conflict = int(patient_her2_pos and trial_her2_low_only)

    p_settings = extract_settings(q_text)
    t_settings = extract_settings(trial_inc_combined)
    setting_match = int(bool(p_settings & t_settings))
    setting_conflict = int(
        bool(p_settings and t_settings and not (p_settings & t_settings))
    )

    # Early-stage (DCIS / Stage I-III) trial vs metastatic patient
    trial_early_only = bool(
        _EARLY_STAGE_RE.search(trial_inc_combined) and not _METASTATIC_RE.search(trial_inc_combined)
    )
    early_stage_conflict = int(("metastatic" in p_settings) and trial_early_only)

    patient_pretreated = bool(PRIOR_LINE_RE.search(q_text.lower()))
    trial_first_line = bool(FIRST_LINE_RE.search(trial_inc_combined.lower()))
    first_line_conflict = int(patient_pretreated and trial_first_line)

    # Brain-metastasis targeted trial vs explicitly negated brain metastases
    trial_targets_brain_mets = bool(
        _BRAIN_MET_RE.search(t_title) or _BRAIN_MET_REQ_RE.search(t_inc)
    )
    brain_met_conflict = int(_patient_negates_brain_mets(q_text) and trial_targets_brain_mets)

    # Supportive-care / symptom-management trial when patient query seeks systemic cancer therapy
    supportive_care_mismatch = int(
        bool(_SUPPORTIVE_CARE_RE.search(t_title)) and not bool(_SUPPORTIVE_CARE_RE.search(q_text))
    )

    total_criteria = n_inclusion + n_exclusion
    exclusion_ratio = n_exclusion / total_criteria if total_criteria > 0 else 0.0

    return {
        "marker_matches": float(marker_matches),
        "marker_conflicts": float(marker_conflicts),
        "exc_marker_hits": float(exc_marker_hits),
        "her2_low_conflict": float(her2_low_conflict),
        "setting_match": float(setting_match),
        "setting_conflict": float(setting_conflict),
        "early_stage_conflict": float(early_stage_conflict),
        "first_line_conflict": float(first_line_conflict),
        "brain_met_conflict": float(brain_met_conflict),
        "supportive_care_mismatch": float(supportive_care_mismatch),
        "phase_num": parse_phase(phases),
        "total_criteria": float(total_criteria),
        "exclusion_ratio": float(exclusion_ratio),
    }
