# ClinicalTrial Navigator

An end-to-end clinical trial retrieval, neural reranking, and calibrated eligibility auditing system built in Python 3.13 and PyTorch.

## Architecture

1. **Structured Parsing & Safety (`src/agent/`):** Sanitizes untrusted clinical notes against prompt-injection directives and extracts a Pydantic-validated `PatientProfile` using a local `Qwen2.5-1.5B-Instruct` LoRA/QLoRA adapter with a deterministic clinical fallback (zero external API keys required).
2. **Hybrid Retrieval & Filtering (`src/retrieval/`):** Combines BM25 lexical search with dense semantic embeddings via Reciprocal Rank Fusion (RRF), followed by deterministic age and sex eligibility filtering.
3. **Fine-Tuned Neural Reranking (`src/models/train_reranker.py`):** Mines domain-specific hard negatives (biomarker polarity flips, setting mismatches, and first-line therapy conflicts) from unlabeled cases and fine-tunes the top 4 encoder layers of `BAAI/bge-reranker-base` in PyTorch using Leave-One-Patient-Out cross-validation (LOGO-CV).
4. **Calibrated Criterion Eligibility Auditing (`src/models/train_eligibility.py`, `src/models/calibration.py`):** Evaluates individual inclusion/exclusion criteria (`MET` / `NOT_MET` / `UNKNOWN`) with a PyTorch `CriterionEntailmentNet`, applies post-hoc temperature scaling ($T = 1.483$), abstains as `UNKNOWN` below confidence $\tau = 0.65$, and verifies every evidence quote against the raw trial text.
5. **Serving & Observability (`src/service/`):** Exposes a FastAPI REST API (`/api/v1/navigate`, `/health`, `/docs`) and interactive browser dashboard with per-stage latency telemetry, MLflow experiment tracking, Docker packaging, and GitHub Actions CI.

## Verified Evaluation Results

### Whole-Trial Ranking (Leave-One-Patient-Out CV, $k = 10$)

| Model | Macro Recall@10 | Macro nDCG@10 | Macro MRR | Notes |
| :--- | :---: | :---: | :---: | :--- |
| `LightGBM LambdaMART` (ablation) | 0.271 | 0.328 | 0.667 | SHAP showed over-indexing on `marker_conflicts` (`0.499`) with 2 query groups/fold |
| `BAAI/bge-reranker-base` (zero-shot) | 0.391 | 0.489 | 0.833 | Strong neural baseline (`0` unjudged top-10) |
| `BAAI/bge-reranker-base` (PyTorch FT) | **0.394** | **0.506** | **0.833** | Top-4 layer fine-tuning with 57 mined weak pairs (`+0.126` nDCG on `c02`) |

### Criterion-Level Eligibility Calibration (Held-Out `c03`, $n = 152$)

| Metric | Uncalibrated ($T = 1.000$) | Temperature-Scaled ($T = 1.483$) |
| :--- | :---: | :---: |
| Argmax Accuracy | 0.967 | 0.967 |
| Expected Calibration Error (ECE) | 0.0308 | **0.0154** (-50%) |
| Brier Score | 0.0625 | **0.0599** |
| Selective Accuracy ($\tau = 0.65$) | — | **0.973** (48.0% coverage) |

## Quickstart

```bash
# 1. Create environment and install dependencies
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Run linter and full test suite (56 tests)
ruff check .
python -m pytest

# 3. Launch the FastAPI server and web dashboard
uvicorn src.service.api:app --reload
```

Open `http://127.0.0.1:8000` for the interactive dashboard or `http://127.0.0.1:8000/docs` for Swagger API documentation.

### Docker

```bash
docker build -t clinicaltrial-navigator .
docker run -p 8000:8000 clinicaltrial-navigator
```
