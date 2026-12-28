"""FastAPI service exposing ClinicalTrial Navigator retrieval, eligibility audit, sync, and exports."""

from __future__ import annotations

import json
import logging
import os
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import (
    FastAPI,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse
from pydantic import BaseModel, Field

from src.agent.document_intake import (
    IngestedDocument,
    extract_document_text,
    merge_clinical_documents,
)
from src.agent.local_parser import parse_patient_deterministic
from src.agent.schemas import PatientProfile
from src.ingestion.ctgov_v2 import SyncCheckpoint, sync_trials_incremental
from src.reports.exporter import (
    export_csv_report,
    export_json_report,
    export_pdf_report,
)
from src.service.pipeline import ClinicalTrialNavigator, NavigationResponse
from src.service.security import Role, sanitize_clinical_input, verify_role
from src.service.store import CaseAuditStore

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Optionally preload retrieval/LTR/eligibility artifacts at boot to avoid first-request lag."""
    if (
        os.environ.get("VERITRIAL_PRELOAD", "0") == "1"
        and not os.environ.get("PYTEST_CURRENT_TEST")
        and get_navigator not in _app.dependency_overrides
    ):
        logger.info("Preloading VeriTrial models and trial indices during startup...")
        get_store()
        get_navigator()
        logger.info("VeriTrial preload complete.")
    yield


app = FastAPI(
    title="VeriTrial · ClinicalTrial Navigator API",
    version="1.2.1",
    description=(
        "Hybrid clinical trial retrieval, clinical-aware LTR/SHAP reranking, "
        "and neurosymbolic calibrated eligibility auditing."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_NAVIGATOR: ClinicalTrialNavigator | None = None
_STORE: CaseAuditStore | None = None
_NAVIGATOR_LOCK = threading.Lock()
_STORE_LOCK = threading.Lock()

_FILES_DEFAULT: list[UploadFile] = File(default=[])
_NOTE_DEFAULT: str | None = Form(default=None)
_CASE_ID_DEFAULT: str | None = Form(default=None)
_FORMAT_DEFAULT: Literal["json", "csv", "pdf"] = Query(default="json")


def get_navigator() -> ClinicalTrialNavigator:
    global _NAVIGATOR
    if _NAVIGATOR is None:
        with _NAVIGATOR_LOCK:
            if _NAVIGATOR is None:
                _NAVIGATOR = ClinicalTrialNavigator.from_artifacts()
    return _NAVIGATOR


def get_store() -> CaseAuditStore:
    global _STORE
    if _STORE is None:
        with _STORE_LOCK:
            if _STORE is None:
                db_override = os.environ.get("CTN_DB_PATH")
                _STORE = CaseAuditStore(
                    Path(db_override) if db_override else Path("data/clinicaltrial_navigator.sqlite")
                )
    return _STORE


class NavigateRequest(BaseModel):
    query: str = Field(..., min_length=3, max_length=120000)
    top_k: int = Field(default=5, ge=1, le=25)
    audit_top: int = Field(default=3, ge=0, le=10)
    case_id: str | None = Field(default=None, max_length=120)
    persist: bool = Field(default=True)


class OverrideRequest(BaseModel):
    audit_id: str = Field(..., min_length=3)
    nct_id: str = Field(..., min_length=3)
    criterion_id: int = Field(..., ge=0)
    verdict: Literal["MET", "NOT_MET", "UNKNOWN"]
    overridden_by: str = Field(..., min_length=2, max_length=120)
    override_note: str = Field(..., min_length=2, max_length=500)


class SyncRequest(BaseModel):
    query_term: str = Field(default="breast cancer", min_length=2, max_length=300)
    page_size: int = Field(default=25, ge=1, le=100)
    max_pages: int = Field(default=1, ge=1, le=10)


class IntakeResponse(BaseModel):
    case_id: str
    merged_text: str
    warnings: list[str]
    documents: list[dict[str, object]]
    patient_profile: PatientProfile


def _resolve_navigator() -> ClinicalTrialNavigator:
    override = app.dependency_overrides.get(get_navigator)
    if override is not None:
        return override()
    return get_navigator()


def _resolve_store() -> CaseAuditStore:
    override = app.dependency_overrides.get(get_store)
    if override is not None:
        return override()
    return get_store()


def _check_role(request: Request, min_role: Role) -> Role:
    return verify_role(min_role, request.headers.get("X-API-Key"))


DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>VeriTrial — ClinicalTrial Navigator</title>
  <style>
    body { font-family: system-ui, -apple-system, sans-serif; margin: 2rem; max-width: 960px; color: #111827; }
    textarea { width: 100%; height: 96px; padding: 0.75rem; font-size: 0.95rem; }
    button { margin-top: 0.5rem; padding: 0.55rem 1.1rem; font-weight: 600; cursor: pointer; }
    .card { border: 1px solid #e5e7eb; border-radius: 8px; padding: 1rem; margin-top: 1rem; }
    .badge { display: inline-block; padding: 0.15rem 0.5rem; border-radius: 4px; font-size: 0.8rem; font-weight: 600; background: #eef2ff; }
    pre { background: #f9fafb; padding: 0.75rem; overflow-x: auto; font-size: 0.85rem; }
  </style>
</head>
<body>
  <h1>VeriTrial · ClinicalTrial Navigator</h1>
  <p>Enter a patient clinical summary to retrieve candidate trials and audit eligibility criteria.</p>
  <textarea id="q">54-year-old woman with metastatic HER2-positive breast cancer after 1 prior line of therapy, ECOG 1.</textarea><br/>
  <button onclick="runNav()">Run Navigation</button>
  <div id="out"></div>
  <script>
    async function runNav() {
      const q = document.getElementById("q").value;
      const res = await fetch("/api/v1/navigate", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({query: q, top_k: 5})
      });
      const data = await res.json();
      document.getElementById("out").innerHTML =
        `<div class="card"><span class="badge">Case ${data.case_id || "-"} · Audit ${data.audit_id || "-"}</span><pre>${JSON.stringify(data, null, 2)}</pre></div>`;
    }
  </script>
</body>
</html>"""


@app.get("/", response_class=HTMLResponse)
def dashboard() -> str:
    return DASHBOARD_HTML


@app.get("/health")
def health() -> dict[str, object]:
    nav = _resolve_navigator()
    return {
        "status": "ok",
        "trials_indexed": len(nav.trials),
        "artifacts_loaded": nav.artifacts_loaded,
    }


@app.post("/api/v1/intake", response_model=IntakeResponse)
async def intake_documents(
    request: Request,
    files: list[UploadFile] = _FILES_DEFAULT,
    clinical_note: str | None = _NOTE_DEFAULT,
    case_id: str | None = _CASE_ID_DEFAULT,
) -> IntakeResponse:
    """Ingest clinical files/notes, sanitize injections, deduplicate, and persist case."""
    _check_role(request, Role.CLINICIAN)
    ingested: list[IngestedDocument] = []
    injection_warnings: list[str] = []
    try:
        for upload in files:
            raw = await upload.read()
            doc = extract_document_text(upload.filename or "uploaded_doc.txt", raw)
            cleaned_txt, hits = sanitize_clinical_input(doc.text)
            if hits:
                injection_warnings.append(
                    f"Filtered {len(hits)} prompt-injection pattern(s) in {doc.filename}."
                )
            ingested.append(
                doc.model_copy(update={"text": cleaned_txt, "char_count": len(cleaned_txt)})
            )

        if clinical_note and clinical_note.strip():
            cleaned_note, note_hits = sanitize_clinical_input(clinical_note.strip())
            if note_hits:
                injection_warnings.append(
                    f"Filtered {len(note_hits)} prompt-injection pattern(s) in clinical_note."
                )
            ingested.append(
                extract_document_text("clinical_note.txt", cleaned_note.encode("utf-8"))
            )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if not ingested:
        raise HTTPException(
            status_code=400,
            detail="Provide at least one clinical file or non-empty clinical_note.",
        )

    merged_text, merge_warnings = merge_clinical_documents(ingested)
    source_label = ingested[0].filename if len(ingested) == 1 else "multi_doc_bundle"
    profile = parse_patient_deterministic(merged_text, source_doc=source_label)

    store = _resolve_store()
    saved_case_id = store.ensure_case(
        query_text=merged_text,
        profile=profile,
        case_id=case_id,
    )
    saved_docs, store_warnings = store.save_documents(saved_case_id, ingested)

    return IntakeResponse(
        case_id=saved_case_id,
        merged_text=merged_text,
        warnings=[*injection_warnings, *merge_warnings, *store_warnings],
        documents=saved_docs,
        patient_profile=profile,
    )


@app.post("/api/v1/navigate", response_model=NavigationResponse)
def navigate(request: Request, req: NavigateRequest) -> NavigationResponse:
    _check_role(request, Role.CLINICIAN)
    clean_query, hits = sanitize_clinical_input(req.query)
    if len(clean_query.strip()) < 3:
        raise HTTPException(status_code=400, detail="Query too short after sanitization.")

    nav = _resolve_navigator()
    store = _resolve_store()
    nav_res = nav.navigate(clean_query, top_k=req.top_k, audit_top=req.audit_top)
    payload_dict: dict[str, object] = nav_res.model_dump()
    if hits:
        payload_dict["injection_warnings"] = [
            f"Filtered prompt-injection pattern: {h}" for h in hits
        ]

    if req.persist:
        assessments = [
            match.assessment.model_dump()
            for match in nav_res.results
            if match.assessment is not None
        ]
        payload_dict["assessments"] = assessments
        saved_case_id, saved_audit_id = store.save_audit_run(
            query_text=clean_query,
            profile=nav_res.patient_profile,
            response_payload=payload_dict,
            case_id=req.case_id,
        )
        payload_dict["case_id"] = saved_case_id
        payload_dict["audit_id"] = saved_audit_id

    return NavigationResponse.model_validate(payload_dict)


@app.get("/api/v1/cases/{case_id}")
def get_case_detail(request: Request, case_id: str) -> dict[str, object]:
    _check_role(request, Role.VIEWER)
    record = _resolve_store().get_case(case_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Case '{case_id}' not found.")
    return record


@app.post("/api/v1/audits/override")
def override_criterion(request: Request, req: OverrideRequest) -> dict[str, object]:
    _check_role(request, Role.CLINICIAN)
    try:
        return _resolve_store().record_override(
            audit_id=req.audit_id,
            nct_id=req.nct_id,
            criterion_id=req.criterion_id,
            verdict=req.verdict,
            overridden_by=req.overridden_by,
            override_note=req.override_note,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/v1/cases/{case_id}/report", response_model=None)
def export_case_report(
    request: Request,
    case_id: str,
    format: Literal["json", "csv", "pdf"] = _FORMAT_DEFAULT,
) -> JSONResponse | PlainTextResponse | Response:
    _check_role(request, Role.VIEWER)
    record = _resolve_store().get_case(case_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Case '{case_id}' not found.")

    if format == "json":
        raw_json = export_json_report(record)
        return Response(content=raw_json, media_type="application/json")

    if format == "pdf":
        pdf_bytes = export_pdf_report(record)
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={"Content-Disposition": f'attachment; filename="{case_id}_audit.pdf"'},
        )

    return PlainTextResponse(
        content=export_csv_report(record),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{case_id}_audit.csv"'},
    )


@app.post("/api/v1/trials/sync")
def sync_trials(request: Request, req: SyncRequest) -> dict[str, object]:
    _check_role(request, Role.CLINICIAN)
    ckpt_path = Path("data/processed/ctgov_v2_checkpoint.json")
    out_path = Path("data/processed/ctgov_v2_snapshot.jsonl")
    records, ckpt = sync_trials_incremental(
        query_term=req.query_term,
        out_jsonl=out_path,
        checkpoint_path=ckpt_path,
        page_size=req.page_size,
        max_pages=req.max_pages,
    )
    return {
        "fetched_count": len(records),
        "checkpoint": ckpt.model_dump(),
    }


@app.get("/api/v1/trials/sync/status")
def sync_status(request: Request) -> dict[str, object]:
    _check_role(request, Role.VIEWER)
    ckpt_path = Path("data/processed/ctgov_v2_checkpoint.json")
    if not ckpt_path.exists():
        return {"synced": False, "checkpoint": None}
    ckpt = SyncCheckpoint.model_validate_json(ckpt_path.read_text())
    return {"synced": True, "checkpoint": ckpt.model_dump()}
