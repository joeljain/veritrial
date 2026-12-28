"""Clean raw ClinicalTrials.gov records into tidy tables."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

RAW_FILE = Path("data/raw/breast_cancer_trials.jsonl")
TRIALS_OUT = Path("data/processed/trials.parquet")
CRITERIA_OUT = Path("data/processed/criteria.parquet")

HEADING = re.compile(
    r"^(?:\d+(?:\.\d+)*[.)]?\s+|[A-Z][.)]\s+)?"
    r"(?:key\s+|main\s+|general\s+|core\s+|study\s+|primary\s+)?"
    r"(inclusion|exclusion)\s+criteria"
    r"(?:\s+(?:for|in)\s+[^:.?!;]{1,60}?)?"
    r"(?:\s*\([^)]{1,40}\))?"
    r"(?:\s*(:)\s*(.*)|\s+(.*)|\s*$)",
    re.IGNORECASE,
)
_BOILERPLATE_INTRO = re.compile(
    r"^(?:(?:all|any|each|none)\s+of\b|"
    r"(?:the\s+)?following\b|"
    r"(?:patients?|subjects?|participants?|women|men|individuals?|candidates?)\s+"
    r"(?:must|should|are\s+eligible|meeting|with\s+any\s+of|who\s+meet)\b|"
    r"must\s+meet\b|to\s+be\s+eligible\b|note\s*:)",
    re.IGNORECASE,
)
_PHASE_DIVIDER = r"(?:[A-Z][A-Z0-9/-]*\s+){1,3}PHASE\s*_{3,}(?:[\s_]*L{3,}[LI\s_]*)?"
_GENERIC_DIVIDER = r"(?:_{4,}(?:[\s_]*L{3,}[LI\s_]*)?|[=]{4,}|[-]{6,}|~{4,})"
_DIVIDER_ONLY = re.compile(rf"^(?:{_PHASE_DIVIDER}|{_GENERIC_DIVIDER})\s*$")
_TRAILING_DIVIDER = re.compile(rf"(?:\s+{_PHASE_DIVIDER}|\s+{_GENERIC_DIVIDER})\s*$")
_STRAY_DIVIDER_GLYPHS = re.compile(r"(?:^|\s)[L]{6,}[LI]*(?=\s|$)")

_LIGATURES = {
    "\ufb00": "ff",
    "\ufb01": "fi",
    "\ufb02": "fl",
    "\ufb03": "ffi",
    "\ufb04": "ffl",
    "\u00a0": " ",
    "\u200b": "",
    "\ufeff": "",
}

BULLET = re.compile(r"^(?:\d+[.)]|[-*•])\s+")
PER_YEAR = {"year": 1, "month": 12, "week": 52, "day": 365}


def sanitize_criterion_text(text: str | None) -> str:
    """Repair ligatures/markdown escapes and strip decorative phase-divider banners."""
    if not text:
        return ""
    cleaned = text
    for src, dst in _LIGATURES.items():
        cleaned = cleaned.replace(src, dst)
    cleaned = (
        cleaned.replace("\\>/=", ">=")
        .replace("\\>=", ">=")
        .replace("\\<=", "<=")
        .replace("\\>", ">")
        .replace("\\<", "<")
        .replace("\\_", "_")
        .replace("\\.", ".")
    )
    cleaned = re.sub(r"\\([()\[\]])", r"\1", cleaned)
    cleaned = cleaned.strip()
    if not cleaned or _DIVIDER_ONLY.match(cleaned):
        return ""
    cleaned = _TRAILING_DIVIDER.sub("", cleaned)
    cleaned = _STRAY_DIVIDER_GLYPHS.sub(" ", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()
    if _DIVIDER_ONLY.match(cleaned):
        return ""
    return cleaned


def _parse_heading(line: str) -> tuple[str, str] | None:
    """Return (kind, remainder_text) if line is an inclusion/exclusion heading."""
    match = HEADING.match(line)
    if not match:
        return None
    kind = match.group(1).lower()
    has_colon = match.group(2) is not None
    remainder = (match.group(3) if has_colon else match.group(4)) or ""
    remainder = remainder.strip()
    if not remainder:
        return kind, ""
    if _BOILERPLATE_INTRO.match(remainder):
        return kind, ""
    if has_colon:
        return kind, remainder
    return None


def parse_age(value: str | None) -> float | None:
    """Convert strings like '18 Years' or '6 Months' into years."""
    if not value:
        return None
    match = re.match(r"(\d+)\s*(year|month|week|day)", value, re.IGNORECASE)
    if not match:
        return None
    return int(match.group(1)) / PER_YEAR[match.group(2).lower()]


_BOILERPLATE_LEADIN = re.compile(
    r"^(?:participants|subjects|patients|all\s+patients)\s+(?:must|should|are\s+required\s+to)\s+"
    r"(?:meet|satisfy|fulfill)\s+(?:all|each)(?:\s+of)?\s+the\s+following\b.*:$|"
    r"^(?:the\s+)?following\s+(?:inclusion|exclusion)\s+criteria\b.*:$",
    re.IGNORECASE,
)


def split_criteria(text: str | None) -> list[dict]:
    """Split eligibility text into sanitized records with inclusion/exclusion polarity."""
    if not text:
        return []
    rows: list[dict] = []
    kind = "unknown"
    current: dict | None = None
    for raw_line in text.splitlines():
        line = sanitize_criterion_text(raw_line)
        if not line:
            # Break continuation so headers/dividers do not merge into the prior bullet
            if raw_line.strip():
                current = None
            continue
        heading = _parse_heading(line)
        if heading is not None:
            kind, remainder = heading
            if remainder:
                current = {"kind": kind, "text": remainder}
                rows.append(current)
            else:
                current = None
        elif _BOILERPLATE_LEADIN.match(line):
            low = line.lower()
            if "inclusion" in low and "exclusion" not in low:
                kind = "inclusion"
            elif "exclusion" in low and "inclusion" not in low:
                kind = "exclusion"
            current = None
        elif BULLET.match(line):
            item_text = BULLET.sub("", line).strip()
            if not item_text:
                continue
            current = {"kind": kind, "text": item_text}
            rows.append(current)
        elif current is not None:
            current["text"] += " " + line  # a wrapped continuation line
        else:
            current = {"kind": kind, "text": line}
            rows.append(current)
    return rows


def extract_trial(study: dict) -> dict:
    """Pull the fields we need out of one nested trial record."""
    proto = study.get("protocolSection", {})
    ident = proto.get("identificationModule", {})
    status = proto.get("statusModule", {})
    elig = proto.get("eligibilityModule", {})
    return {
        "nct_id": ident.get("nctId"),
        "title": ident.get("briefTitle"),
        "status": status.get("overallStatus"),
        "conditions": "; ".join(proto.get("conditionsModule", {}).get("conditions", [])),
        "phases": "; ".join(proto.get("designModule", {}).get("phases", [])),
        "summary": proto.get("descriptionModule", {}).get("briefSummary"),
        "min_age_years": parse_age(elig.get("minimumAge")),
        "max_age_years": parse_age(elig.get("maximumAge")),
        "sex": elig.get("sex"),
        "criteria_text": elig.get("eligibilityCriteria"),
    }


def build_tables(raw_file: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stream the raw file and build the trials and criteria tables."""
    trial_rows: list[dict] = []
    criteria_rows: list[dict] = []
    with raw_file.open() as f:
        for line in f:
            trial = extract_trial(json.loads(line))
            if not trial["nct_id"]:
                continue
            trial_rows.append(trial)
            for i, criterion in enumerate(split_criteria(trial["criteria_text"])):
                criteria_rows.append(
                    {"nct_id": trial["nct_id"], "criterion_id": i, **criterion}
                )
    return pd.DataFrame(trial_rows), pd.DataFrame(criteria_rows)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    trials, criteria = build_tables(RAW_FILE)
    TRIALS_OUT.parent.mkdir(parents=True, exist_ok=True)
    trials.to_parquet(TRIALS_OUT)
    criteria.to_parquet(CRITERIA_OUT)
    no_criteria = int(trials["criteria_text"].isna().sum())
    logger.info("Trials: %d (without criteria text: %d)", len(trials), no_criteria)
    logger.info("Criteria rows: %d", len(criteria))
    logger.info("Criteria by kind:\n%s", criteria["kind"].value_counts().to_string())


if __name__ == "__main__":
    main()
