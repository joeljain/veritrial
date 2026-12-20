# VeriTrial — Explainable Clinical Trial Matching & Eligibility Audit Engine

> **Clinical decision-support workspace with calibrated abstention and human-in-the-loop auditing.**

VeriTrial is an end-to-end oncology clinical trial matching and eligibility audit platform. It ingests unstructured patient documents, extracts structured clinical profiles, ranks candidate trials with **LightGBM LambdaRank**, explains rankings via **SHAP feature attributions**, audits individual inclusion/exclusion criteria with **temperature-scaled probability calibration**, and persists human clinician overrides into **PHI-redacted** audit reports.

---

## Key Capabilities

* **Multi-File Clinical Intake & Deduplication:** Ingests PDF, DOCX, TXT, CSV, XLSX, JSON, and image files alongside free-text clinical notes. Automatically detects and skips duplicate uploads while flagging missing clinical fields.
* **Learning-to-Rank & Explainability:** Ranks oncology trials using **LightGBM LambdaRank** and surfaces per-trial **SHAP** feature attributions so reviewers can inspect why a trial was ranked high or low.
* **Calibrated Eligibility Auditing & Strict Abstention:** Evaluates inclusion/exclusion criteria with temperature-scaled confidence scores (`T=1.48`) and exact evidence quotes. Missing or unverified facts remain `UNKNOWN` and are never silently promoted to `MET`.
* **Human-in-the-Loop (HITL) Overrides:** Clinicians can override any criterion verdict (`MET`, `NOT_MET`, `UNKNOWN`) with reviewer attribution and rationale, updating both the active UI and the persisted case audit log in real time.
* **Side-by-Side Comparison & PHI-Safe Exports:** Compare multiple trials side by side and export complete case audits as **JSON**, **CSV**, or **PDF** with automated PHI redaction (`[REDACTED_EMAIL]`, `[REDACTED_PHONE]`, `[REDACTED_MRN]`).

---

## System Architecture

```text
┌─────────────────────────────────────────────────────────────┐
│                React + TypeScript Workbench                 │
│  Intake & Profile │ Trial Ranking & SHAP │ Audit & Exports  │
└─────────────────────────────┬───────────────────────────────┘
                              │ REST API (JSON / Multipart)
┌─────────────────────────────▼───────────────────────────────┐
│                      FastAPI Backend                        │
│  • Document Ingestion & Deduplication                       │
│  • Structured Clinical Profile Extraction                   │
│  • LightGBM LambdaRank + SHAP Explainer                     │
│  • Calibrated Criterion Auditor (Strict UNKNOWN Guardrail)  │
│  • Override Persistence & PHI-Redacted Export Engine        │
└─────────────────────────────┬───────────────────────────────┘
                              │
             ┌────────────────┴────────────────┐
             ▼                                 ▼
   Case & Audit Store                    MLflow Tracking
 (Overrides, Docs, Reports)          (Eval Metrics & Runs)
```

---

## Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **Backend & API** | Python, FastAPI, Uvicorn, Pydantic |
| **Machine Learning** | LightGBM (LambdaRank), SHAP, Temperature Scaling Calibration, MLflow |
| **Frontend** | React, TypeScript, Vite |
| **Testing & Quality** | Pytest (86 end-to-end & unit tests) |
| **Safety & Compliance** | Automated PHI Redaction, Strict Abstention Guardrails, Persistent Audit Trails |

---

## Quick Start

### 1. Backend Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

### 2. Frontend Setup
```bash
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173`. Connection settings (`Backend API URL` and optional `X-API-Key`) are configurable via the **⚙ Settings** popover in the top-right header.

### 3. Run Tests
```bash
.venv/bin/pytest -q
```

---

## Safety & Clinical Disclaimer

VeriTrial is a **clinical decision-support and audit prototype**, not a certified medical device. All automated eligibility verdicts require human clinician verification, and unverified criteria strictly abstain as `UNKNOWN` until explicitly overridden by a reviewer.
