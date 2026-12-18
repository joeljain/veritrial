"""ClinicalTrials.gov API v2 incremental trial ingestion and version tracking."""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path

import requests
from pydantic import BaseModel

CTGOV_V2_BASE = "https://clinicaltrials.gov/api/v2"


class SyncCheckpoint(BaseModel):
    """Tracks sync state, upstream version, and incremental cursor."""

    last_synced_at: str
    data_version: str = "unknown"
    api_version: str = "v2"
    query_expr: str = ""
    page_token: str | None = None
    total_fetched: int = 0


class NormalizedTrialRecord(BaseModel):
    """Normalized clinical trial record extracted from ClinicalTrials.gov v2 JSON."""

    nct_id: str
    brief_title: str = ""
    overall_status: str = ""
    phases: list[str] = []
    sex: str = "ALL"
    min_age_years: int = 0
    max_age_years: int = 120
    eligibility_criteria: str = ""
    conditions: list[str] = []
    interventions: list[str] = []
    locations: list[str] = []


def _parse_age_years(raw_age: str | None, default: int) -> int:
    if not raw_age:
        return default
    parts = raw_age.strip().split()
    try:
        val = float(parts[0])
    except (ValueError, IndexError):
        return default
    unit = parts[1].lower() if len(parts) > 1 else "years"
    if "month" in unit:
        return max(0, int(val / 12))
    if "week" in unit:
        return max(0, int(val / 52))
    if "day" in unit:
        return max(0, int(val / 365))
    return int(val)


def normalize_ctgov_study(study: dict[str, object]) -> NormalizedTrialRecord:
    """Flatten a single ClinicalTrials.gov v2 study payload into a normalized record."""
    ps = study.get("protocolSection")
    protocol = ps if isinstance(ps, dict) else {}

    id_mod = protocol.get("identificationModule")
    ident = id_mod if isinstance(id_mod, dict) else {}

    st_mod = protocol.get("statusModule")
    status = st_mod if isinstance(st_mod, dict) else {}

    des_mod = protocol.get("designModule")
    design = des_mod if isinstance(des_mod, dict) else {}

    elig_mod = protocol.get("eligibilityModule")
    elig = elig_mod if isinstance(elig_mod, dict) else {}

    cond_mod = protocol.get("conditionsModule")
    conds = cond_mod if isinstance(cond_mod, dict) else {}

    arms_mod = protocol.get("armsInterventionsModule")
    arms = arms_mod if isinstance(arms_mod, dict) else {}

    loc_mod = protocol.get("contactsLocationsModule")
    locs = loc_mod if isinstance(loc_mod, dict) else {}

    raw_phases = design.get("phases")
    phases = [str(p) for p in raw_phases] if isinstance(raw_phases, list) else []

    raw_conds = conds.get("conditions")
    conditions = [str(c) for c in raw_conds] if isinstance(raw_conds, list) else []

    raw_interventions = arms.get("interventions")
    interventions: list[str] = []
    if isinstance(raw_interventions, list):
        for item in raw_interventions:
            if isinstance(item, dict) and item.get("name"):
                interventions.append(str(item["name"]))

    raw_locs = locs.get("locations")
    locations: list[str] = []
    if isinstance(raw_locs, list):
        for loc in raw_locs:
            if isinstance(loc, dict):
                city = str(loc.get("city") or "").strip()
                country = str(loc.get("country") or "").strip()
                label = ", ".join(x for x in (city, country) if x)
                if label:
                    locations.append(label)

    return NormalizedTrialRecord(
        nct_id=str(ident.get("nctId") or ""),
        brief_title=str(ident.get("briefTitle") or ""),
        overall_status=str(status.get("overallStatus") or ""),
        phases=phases,
        sex=str(elig.get("sex") or "ALL"),
        min_age_years=_parse_age_years(
            str(elig["minimumAge"]) if elig.get("minimumAge") else None, 0
        ),
        max_age_years=_parse_age_years(
            str(elig["maximumAge"]) if elig.get("maximumAge") else None, 120
        ),
        eligibility_criteria=str(elig.get("eligibilityCriteria") or ""),
        conditions=conditions,
        interventions=interventions,
        locations=locations,
    )


def _request_with_retry(
    session: requests.Session,
    url: str,
    params: dict[str, str | int] | None = None,
    timeout: float = 20.0,
    max_retries: int = 3,
) -> requests.Response:
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            resp = session.get(url, params=params, timeout=timeout)
            resp.raise_for_status()
            return resp
        except requests.RequestException as exc:
            last_exc = exc
            if attempt < max_retries - 1:
                time.sleep(0.5 * (2**attempt))
    assert last_exc is not None
    raise last_exc


def fetch_ctgov_version(session: requests.Session | None = None) -> dict[str, str]:
    """Fetch upstream ClinicalTrials.gov API v2 version metadata."""
    sess = session or requests.Session()
    resp = _request_with_retry(sess, f"{CTGOV_V2_BASE}/version", timeout=10.0)
    payload = resp.json()
    if not isinstance(payload, dict):
        return {"data_version": "unknown", "api_version": "v2"}
    return {
        "data_version": str(payload.get("dataVersion") or "unknown"),
        "api_version": str(payload.get("apiVersion") or "v2"),
    }


def sync_trials_incremental(
    query_term: str,
    out_jsonl: Path,
    checkpoint_path: Path,
    page_size: int = 50,
    max_pages: int = 2,
    session: requests.Session | None = None,
) -> tuple[list[NormalizedTrialRecord], SyncCheckpoint]:
    """Incrementally fetch studies from ClinicalTrials.gov v2 and append snapshot records."""
    sess = session or requests.Session()
    version_info = fetch_ctgov_version(sess)

    prev_token: str | None = None
    prev_total = 0
    if checkpoint_path.exists():
        prior = SyncCheckpoint.model_validate_json(checkpoint_path.read_text())
        if prior.query_expr == query_term:
            prev_token = prior.page_token
            prev_total = prior.total_fetched

    records: list[NormalizedTrialRecord] = []
    next_token: str | None = prev_token
    pages_fetched = 0

    while pages_fetched < max_pages:
        params: dict[str, str | int] = {
            "query.term": query_term,
            "pageSize": page_size,
        }
        if next_token:
            params["pageToken"] = next_token

        resp = _request_with_retry(sess, f"{CTGOV_V2_BASE}/studies", params=params)
        body = resp.json()
        studies = body.get("studies") if isinstance(body, dict) else []
        if not isinstance(studies, list) or not studies:
            next_token = None
            break

        for st in studies:
            if isinstance(st, dict):
                norm = normalize_ctgov_study(st)
                if norm.nct_id:
                    records.append(norm)

        pages_fetched += 1
        raw_next = body.get("nextPageToken") if isinstance(body, dict) else None
        next_token = str(raw_next) if raw_next else None
        if not next_token:
            break

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("a", encoding="utf-8") as fh:
        synced_at = datetime.now(UTC).isoformat()
        for rec in records:
            row = rec.model_dump()
            row["synced_at"] = synced_at
            row["data_version"] = version_info["data_version"]
            fh.write(json.dumps(row) + "\n")

    checkpoint = SyncCheckpoint(
        last_synced_at=datetime.now(UTC).isoformat(),
        data_version=version_info["data_version"],
        api_version=version_info["api_version"],
        query_expr=query_term,
        page_token=next_token,
        total_fetched=prev_total + len(records),
    )
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_path.write_text(checkpoint.model_dump_json(indent=2))
    return records, checkpoint
