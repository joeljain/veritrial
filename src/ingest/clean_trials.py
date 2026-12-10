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
    r"^(?:key\s+|main\s+)?(inclusion|exclusion)\s+criteria\s*:?$", re.IGNORECASE
)
BULLET = re.compile(r"^(?:\d+[.)]|[-*•])\s+")
PER_YEAR = {"year": 1, "month": 12, "week": 52, "day": 365}


def parse_age(value: str | None) -> float | None:
    """Convert strings like '18 Years' or '6 Months' into years."""
    if not value:
        return None
    match = re.match(r"(\d+)\s*(year|month|week|day)", value, re.IGNORECASE)
    if not match:
        return None
    return int(match.group(1)) / PER_YEAR[match.group(2).lower()]


def split_criteria(text: str | None) -> list[dict]:
    """Split eligibility text into one record per criterion line."""
    if not text:
        return []
    rows: list[dict] = []
    kind = "unknown"
    current: dict | None = None
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        heading = HEADING.match(line)
        if heading:
            kind = heading.group(1).lower()
            current = None
        elif BULLET.match(line):
            current = {"kind": kind, "text": BULLET.sub("", line).strip()}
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
