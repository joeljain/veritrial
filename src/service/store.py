"""SQLite persistence layer for patient cases, documents, eligibility audits, and overrides."""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import UTC, datetime
from pathlib import Path

from src.agent.document_intake import IngestedDocument
from src.agent.schemas import PatientProfile, TrialAssessment

DEFAULT_DB_PATH = Path("data/clinicaltrial_navigator.sqlite")


class CaseAuditStore:
    """SQLite store for cases, documents, navigation audit runs, and reviewer overrides."""

    def __init__(self, db_path: Path = DEFAULT_DB_PATH) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS cases (
                    case_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    query_text TEXT NOT NULL,
                    profile_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS case_documents (
                    doc_id TEXT PRIMARY KEY,
                    case_id TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    extension TEXT NOT NULL,
                    sha256 TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    char_count INTEGER NOT NULL,
                    text_content TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (case_id) REFERENCES cases(case_id)
                );

                CREATE TABLE IF NOT EXISTS audit_runs (
                    audit_id TEXT PRIMARY KEY,
                    case_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    FOREIGN KEY (case_id) REFERENCES cases(case_id)
                );

                CREATE TABLE IF NOT EXISTS criterion_overrides (
                    override_id TEXT PRIMARY KEY,
                    audit_id TEXT NOT NULL,
                    nct_id TEXT NOT NULL,
                    criterion_id INTEGER NOT NULL,
                    verdict TEXT NOT NULL,
                    overridden_by TEXT NOT NULL,
                    override_note TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (audit_id) REFERENCES audit_runs(audit_id)
                );
                """
            )

    def ensure_case(
        self,
        query_text: str,
        profile: PatientProfile,
        case_id: str | None = None,
    ) -> str:
        """Create or update a patient case row and return its case_id."""
        now = datetime.now(UTC).isoformat()
        cid = case_id or f"case_{uuid.uuid4().hex[:10]}"
        profile_json = profile.model_dump_json()
        with self._connect() as conn:
            existing = conn.execute("SELECT case_id FROM cases WHERE case_id = ?", (cid,)).fetchone()
            if existing is None:
                conn.execute(
                    """
                    INSERT INTO cases (case_id, created_at, updated_at, query_text, profile_json)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (cid, now, now, query_text, profile_json),
                )
            else:
                conn.execute(
                    """
                    UPDATE cases
                    SET updated_at = ?, query_text = ?, profile_json = ?
                    WHERE case_id = ?
                    """,
                    (now, query_text, profile_json, cid),
                )
        return cid

    def save_documents(
        self,
        case_id: str,
        docs: list[IngestedDocument],
    ) -> tuple[list[dict[str, object]], list[str]]:
        """Persist unique documents for a case with auto-incremented version numbers."""
        now = datetime.now(UTC).isoformat()
        saved: list[dict[str, object]] = []
        warnings: list[str] = []

        with self._connect() as conn:
            for doc in docs:
                dup = conn.execute(
                    "SELECT doc_id, version FROM case_documents WHERE case_id = ? AND sha256 = ?",
                    (case_id, doc.sha256),
                ).fetchone()
                if dup is not None:
                    warnings.append(
                        f"Duplicate document skipped: {doc.filename} (matches v{dup['version']})"
                    )
                    continue

                prev = conn.execute(
                    "SELECT COALESCE(MAX(version), 0) AS max_v FROM case_documents WHERE case_id = ?",
                    (case_id,),
                ).fetchone()
                next_version = int(prev["max_v"]) + 1 if prev is not None else 1
                doc_id = f"doc_{uuid.uuid4().hex[:10]}"

                conn.execute(
                    """
                    INSERT INTO case_documents
                        (doc_id, case_id, filename, extension, sha256, version, char_count, text_content, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        doc_id,
                        case_id,
                        doc.filename,
                        doc.extension,
                        doc.sha256,
                        next_version,
                        doc.char_count,
                        doc.text,
                        now,
                    ),
                )
                saved.append(
                    {
                        "doc_id": doc_id,
                        "case_id": case_id,
                        "filename": doc.filename,
                        "extension": doc.extension,
                        "sha256": doc.sha256,
                        "version": next_version,
                        "char_count": doc.char_count,
                        "created_at": now,
                    }
                )

        return saved, warnings

    def list_case_documents(self, case_id: str) -> list[dict[str, object]]:
        """Return stored document versions for a case in chronological order."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT doc_id, case_id, filename, extension, sha256, version, char_count, created_at
                FROM case_documents
                WHERE case_id = ?
                ORDER BY version ASC, created_at ASC
                """,
                (case_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def save_audit_run(
        self,
        query_text: str,
        profile: PatientProfile,
        response_payload: dict[str, object],
        case_id: str | None = None,
    ) -> tuple[str, str]:
        """Persist a case and its full navigation/audit output; returns (case_id, audit_id)."""
        cid = self.ensure_case(query_text=query_text, profile=profile, case_id=case_id)
        now = datetime.now(UTC).isoformat()
        aid = f"audit_{uuid.uuid4().hex[:10]}"
        payload_json = json.dumps(response_payload, default=str)

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO audit_runs (audit_id, case_id, created_at, payload_json)
                VALUES (?, ?, ?, ?)
                """,
                (aid, cid, now, payload_json),
            )

        return cid, aid

    def get_case(self, case_id: str) -> dict[str, object] | None:
        """Fetch case metadata, documents, latest profile, and latest audit run."""
        with self._connect() as conn:
            case_row = conn.execute("SELECT * FROM cases WHERE case_id = ?", (case_id,)).fetchone()
            if case_row is None:
                return None

            audit_row = conn.execute(
                """
                SELECT * FROM audit_runs
                WHERE case_id = ?
                ORDER BY created_at DESC
                LIMIT 1
                """,
                (case_id,),
            ).fetchone()

            overrides = conn.execute(
                """
                SELECT o.* FROM criterion_overrides o
                JOIN audit_runs a ON o.audit_id = a.audit_id
                WHERE a.case_id = ?
                ORDER BY o.created_at ASC
                """,
                (case_id,),
            ).fetchall()

        latest_audit = json.loads(audit_row["payload_json"]) if audit_row else None
        latest_audit_id = str(audit_row["audit_id"]) if audit_row else None
        if isinstance(latest_audit, dict) and latest_audit_id and not latest_audit.get("audit_id"):
            latest_audit["audit_id"] = latest_audit_id
        override_list = [dict(r) for r in overrides]
        documents = self.list_case_documents(case_id)

        if isinstance(latest_audit, dict):
            if isinstance(latest_audit.get("results"), list):
                for item in latest_audit["results"]:
                    if not isinstance(item, dict):
                        continue
                    assessment = item.get("assessment")
                    if not isinstance(assessment, dict):
                        continue
                    nct = item.get("nct_id") or assessment.get("nct_id")
                    for ov in override_list:
                        if ov["nct_id"] == nct:
                            for v in assessment.get("verdicts", []):
                                if isinstance(v, dict) and v.get("criterion_id") == ov["criterion_id"]:
                                    v["verdict"] = ov["verdict"]
                                    v["source"] = "CLINICIAN_OVERRIDE"
                                    v["reason"] = "Override by " + str(ov["overridden_by"]) + ": " + str(ov["override_note"])
                                    v["overridden_by"] = ov["overridden_by"]
                                    v["override_note"] = ov["override_note"]
            elif isinstance(latest_audit.get("assessments"), list):
                for ov in override_list:
                    for item in latest_audit["assessments"]:
                        if isinstance(item, dict) and item.get("nct_id") == ov["nct_id"]:
                            for v in item.get("verdicts", []):
                                if isinstance(v, dict) and v.get("criterion_id") == ov["criterion_id"]:
                                    v["verdict"] = ov["verdict"]
                                    v["source"] = "CLINICIAN_OVERRIDE"
                                    v["reason"] = "Override by " + str(ov["overridden_by"]) + ": " + str(ov["override_note"])
                                    v["overridden_by"] = ov["overridden_by"]
                                    v["override_note"] = ov["override_note"]

        return {
            "case_id": case_row["case_id"],
            "created_at": case_row["created_at"],
            "updated_at": case_row["updated_at"],
            "query_text": case_row["query_text"],
            "profile": json.loads(case_row["profile_json"]),
            "documents": documents,
            "latest_audit": latest_audit,
            "overrides": override_list,
        }

    def record_override(
        self,
        audit_id: str,
        nct_id: str,
        criterion_id: int,
        verdict: str,
        overridden_by: str,
        override_note: str,
    ) -> dict[str, object]:
        """Record a human reviewer override on a criterion verdict."""
        if verdict not in {"MET", "NOT_MET", "UNKNOWN"}:
            raise ValueError(f"Invalid override verdict: {verdict}")
        oid = f"ov_{uuid.uuid4().hex[:10]}"
        now = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            audit_row = conn.execute(
                "SELECT audit_id FROM audit_runs WHERE audit_id = ?", (audit_id,)
            ).fetchone()
            if audit_row is None:
                raise KeyError(f"Audit run not found: {audit_id}")
            conn.execute(
                """
                INSERT INTO criterion_overrides
                    (override_id, audit_id, nct_id, criterion_id, verdict, overridden_by, override_note, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (oid, audit_id, nct_id, criterion_id, verdict, overridden_by, override_note, now),
            )
        return {
            "override_id": oid,
            "audit_id": audit_id,
            "nct_id": nct_id,
            "criterion_id": criterion_id,
            "verdict": verdict,
            "overridden_by": overridden_by,
            "override_note": override_note,
            "created_at": now,
        }

    @staticmethod
    def validate_assessment(raw: dict[str, object]) -> TrialAssessment:
        """Validate stored assessment dict back into typed TrialAssessment."""
        return TrialAssessment.model_validate(raw)
