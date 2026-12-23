"""Export clinician criterion overrides as JSONL samples for active learning."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from src.service.security import redact_phi


def _redact_if_str(value: object) -> object:
    return redact_phi(value) if isinstance(value, str) else value


def export_override_dataset(db_path: Path, out_jsonl: Path) -> int:
    """Write PHI-redacted JSONL active-learning records from criterion_overrides; return row count."""
    if not db_path.exists():
        out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        out_jsonl.write_text("", encoding="utf-8")
        return 0

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            """
            SELECT
                o.override_id,
                o.audit_id,
                o.nct_id,
                o.criterion_id,
                o.verdict AS reviewed_verdict,
                o.overridden_by,
                o.override_note,
                o.created_at AS overridden_at,
                a.case_id,
                a.payload_json,
                c.query_text
            FROM criterion_overrides o
            JOIN audit_runs a ON o.audit_id = a.audit_id
            JOIN cases c ON a.case_id = c.case_id
            ORDER BY o.created_at ASC
            """
        ).fetchall()
    finally:
        conn.close()

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    records: list[str] = []
    for row in rows:
        quote = ""
        model_verdict = ""
        raw_payload = row["payload_json"]
        if isinstance(raw_payload, str):
            try:
                parsed = json.loads(raw_payload)
                if isinstance(parsed, dict) and isinstance(parsed.get("assessments"), list):
                    for assess in parsed["assessments"]:
                        if isinstance(assess, dict) and assess.get("nct_id") == row["nct_id"]:
                            for v in assess.get("verdicts", []):
                                if (
                                    isinstance(v, dict)
                                    and v.get("criterion_id") == row["criterion_id"]
                                ):
                                    quote = str(v.get("evidence_quote", ""))
                                    model_verdict = str(v.get("verdict", ""))
                                    break
            except json.JSONDecodeError:
                pass

        sample = {
            "override_id": row["override_id"],
            "case_id": row["case_id"],
            "audit_id": row["audit_id"],
            "nct_id": row["nct_id"],
            "criterion_id": row["criterion_id"],
            "query_text": _redact_if_str(row["query_text"]),
            "evidence_quote": redact_phi(quote),
            "model_verdict": model_verdict,
            "reviewed_verdict": row["reviewed_verdict"],
            "overridden_by": _redact_if_str(row["overridden_by"]),
            "override_note": _redact_if_str(row["override_note"]),
            "overridden_at": row["overridden_at"],
        }
        records.append(json.dumps(sample))

    out_jsonl.write_text("\n".join(records) + ("\n" if records else ""), encoding="utf-8")
    return len(records)
