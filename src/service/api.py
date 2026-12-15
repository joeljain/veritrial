"""FastAPI REST API and interactive browser dashboard for ClinicalTrial Navigator."""

from __future__ import annotations

from functools import lru_cache
from typing import Annotated, Literal

from fastapi import Depends, FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from src.service.pipeline import ClinicalTrialNavigator, NavigationResponse

app = FastAPI(
    title="ClinicalTrial Navigator API",
    description=(
        "Hybrid BM25+Dense retrieval, fine-tuned PyTorch cross-encoder reranking, "
        "and temperature-scaled criterion eligibility auditing."
    ),
    version="1.0.0",
)


class NavigateRequest(BaseModel):
    """Request payload for clinical trial search and eligibility auditing."""

    query: str = Field(..., min_length=5, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)
    audit_top: int = Field(default=3, ge=0, le=10)
    age_override: int | None = Field(default=None, ge=0, le=120)
    sex_override: Literal["FEMALE", "MALE", "ALL"] | None = None


@lru_cache(maxsize=1)
def _cached_navigator() -> ClinicalTrialNavigator:
    return ClinicalTrialNavigator.from_artifacts()


def get_navigator() -> ClinicalTrialNavigator:
    """FastAPI dependency returning the singleton ClinicalTrialNavigator."""
    return _cached_navigator()


DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>ClinicalTrial Navigator</title>
  <style>
    body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
           max-width: 960px; margin: 2rem auto; padding: 0 1rem; color: #1f2937; }
    h1 { margin-bottom: 0.25rem; }
    .sub { color: #4b5563; margin-bottom: 1.5rem; }
    textarea { width: 100%; height: 96px; padding: 0.75rem; font-size: 0.95rem;
               border: 1px solid #d1d5db; border-radius: 8px; }
    button { margin-top: 0.75rem; background: #2563eb; color: #fff; border: none;
             padding: 0.65rem 1.25rem; border-radius: 8px; font-weight: 600; cursor: pointer; }
    button:disabled { opacity: 0.6; cursor: wait; }
    .card { border: 1px solid #e5e7eb; border-radius: 10px; padding: 1rem 1.25rem;
            margin-top: 1rem; background: #f9fafb; }
    .badge { display: inline-block; padding: 0.15rem 0.55rem; border-radius: 999px;
             font-size: 0.78rem; font-weight: 700; margin-left: 0.5rem; }
    .LIKELY_ELIGIBLE { background: #dcfce7; color: #166534; }
    .POSSIBLE { background: #fef9c3; color: #854d0e; }
    .INELIGIBLE { background: #fee2e2; color: #991b1b; }
    .crit { font-size: 0.88rem; margin: 0.35rem 0; padding-left: 0.6rem;
            border-left: 3px solid #9ca3af; }
    pre { background: #111827; color: #f3f4f6; padding: 0.75rem; border-radius: 8px;
          overflow-x: auto; font-size: 0.82rem; }
  </style>
</head>
<body>
  <h1>ClinicalTrial Navigator</h1>
  <p class="sub">Hybrid Retrieval &rarr; Fine-Tuned PyTorch Cross-Encoder &rarr;
     Calibrated Criterion Classifier (<code>T=1.483</code>) &bull;
     <a href="/docs">OpenAPI Docs</a></p>
  <textarea id="q">52-year-old postmenopausal woman with stage II HER2-positive breast cancer planning neoadjuvant therapy, ECOG 0.</textarea>
  <br />
  <button id="btn" onclick="runSearch()">Find &amp; Audit Clinical Trials</button>
  <div id="out"></div>
  <script>
    async function runSearch() {
      const btn = document.getElementById("btn");
      const out = document.getElementById("out");
      btn.disabled = true;
      out.innerHTML = "<p>Running retrieval, neural reranking, and criterion calibration...</p>";
      try {
        const res = await fetch("/api/v1/navigate", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ query: document.getElementById("q").value, top_k: 5, audit_top: 3 })
        });
        const data = await res.json();
        let html = `<div class="card"><strong>Extracted Patient Profile</strong>
          <pre>${JSON.stringify(data.patient_profile, null, 2)}</pre>
          <small>Latency: ${data.latency_ms.total_ms} ms | Filtered pool: ${data.total_candidates_after_filter}</small></div>`;
        for (const t of data.results) {
          const st = t.assessment ? t.assessment.status : "UNAUDITED";
          html += `<div class="card"><strong>#${t.rank} ${t.nct_id}</strong> &mdash; ${t.title}
            <span class="badge ${st}">${st}</span>
            <div><small>Phase: ${t.phases} | Rerank score: ${t.rerank_score}</small></div>`;
          if (t.assessment) {
            for (const v of t.assessment.verdicts.slice(0, 6)) {
              html += `<div class="crit"><strong>[${v.verdict}]</strong> (${v.kind}) "${v.evidence_quote}" &mdash; <em>${v.reason}</em></div>`;
            }
          }
          html += `</div>`;
        }
        out.innerHTML = html;
      } catch (e) {
        out.innerHTML = `<p style="color:#b91c1c">Error: ${e}</p>`;
      } finally {
        btn.disabled = false;
      }
    }
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    """Serve the interactive ClinicalTrial Navigator web dashboard."""
    return DASHBOARD_HTML


@app.get("/health")
def health(nav: Annotated[ClinicalTrialNavigator, Depends(get_navigator)]) -> dict[str, object]:
    """Return service status, corpus count, and loaded ML model flags."""
    return {
        "status": "ok",
        "trials_indexed": len(nav.trials),
        "artifacts_loaded": nav.artifacts_loaded,
    }


@app.post("/api/v1/navigate", response_model=NavigationResponse)
def navigate_trials(
    req: NavigateRequest,
    nav: Annotated[ClinicalTrialNavigator, Depends(get_navigator)],
) -> NavigationResponse:
    """Rank clinical trials and run calibrated criterion-level eligibility auditing."""
    return nav.navigate(
        query=req.query,
        top_k=req.top_k,
        audit_top=req.audit_top,
        age_override=req.age_override,
        sex_override=req.sex_override,
    )
