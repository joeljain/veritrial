# VeriTrial

Clinical trial eligibility, ranking, abstention, and audit OS built with FastAPI, SQLite, LightGBM/SHAP, React/TypeScript, Docker Compose, and GitHub Actions CI.

## Highlights

- **Eligibility & Abstention:** `MET`, `NOT_MET`, and `UNKNOWN` verdicts with grounded evidence quotes and PHI redaction before export.
- **Ranking & Explainability:** Retrieval + LightGBM learning-to-rank with SHAP feature contributions.
- **Auditability & Exports:** `CaseAuditStore` persistence, deduplicated reviewer overrides, and JSON/CSV/PDF report parity.
- **Isolated Research Sidecar:** Computer vision / imaging logic stays isolated in `src/vision/imaging_sidecar.py`.

## Baseline Benchmark (`veritrial-baseline`, `top_k=10`)

```bash
mkdir -p artifacts
.venv/bin/python -m src.eval.cli \
  --run-name veritrial-baseline \
  --top-k 10 \
  --export-jsonl artifacts/overrides_eval.jsonl
```

| Metric | Value |
| :--- | :--- |
| Recall@10 | `1.0` |
| MRR | `1.0` |
| nDCG@10 | `0.8886` |
| Criterion F1 | `0.8571` |
| Selective Coverage | `0.75` |
| Selective Accuracy | `1.0` |
| ECE | `0.25` |
| Brier Score | `0.128` |
| OCR CER / WER | `0.0` / `0.0` |
| Citation Accuracy | `1.0` |
| Exported Overrides | `9` (`artifacts/overrides_eval.jsonl`) |

## Verification

```bash
.venv/bin/python -m pytest -q
docker compose config --quiet
```

- **Test Suite:** `80 passed`
- **Compose Config:** Validated via `docker compose config --quiet`
- **CI:** `.github/workflows/ci.yml`

## Architecture & MLOps Loop

```mermaid
flowchart LR
    A[Trial Corpus] --> B[FastAPI Retrieval] --> C[LightGBM + SHAP] --> D[Calibration & Abstention] --> E[CI & PHI Gate]
```

## Calibration & MLOps Gates
- Calibration: `src/eval/calibration.py`
- Override export: `scripts/retrain_from_overrides.py` (9 -> 5 unique)
- CI gate: `scripts/check_regression_gate.py`

## Pair Generation & Retraining Audit
- `scripts/build_reranker_pairs.py` builds `807` query-trial rows across `120` queries (`243` rows flagged with `is_hard_negative_override == 1.0` from `artifacts/hard_negatives.jsonl`).
- `scripts/retrain_lambdarank_real.py` runs a group-split LambdaRank check (`96` train / `24` val queries); `artifacts/` is gitignored, and the current audit records `delta_val: 0.0` (unverified lift until override feature hydration changes the split).
