# VeriTrial Data Provenance & Leakage Audit

**Frozen Baseline:** `v0.5.0-baseline` (`54385db`)

## 1. Internal Datasets & Label Sources

| Artifact | Rows | Unique Entities | Label Source | Known Issues / Audit Flags |
| :--- | :---: | :--- | :--- | :--- |
| `data/processed/trials.parquet` | 3,373 | 3,373 trials | ClinicalTrials.gov API v2 | Clean corpus snapshot |
| `data/processed/criteria.parquet` | 62,711 | 3,373 trials | Parsed from `trials.parquet` (`30,450` inclusion, `29,815` exclusion, `2,446` unknown) | Sanitized ligatures/dividers |
| `eval/label_sheet.csv` | 179 labeled / 284 total | 3 cases (`c01`–`c03`), 176 trials | Internal manual relevance labels (`0`: 150, `1`: 20, `2`: 9) | **Underpowered:** only 3 labeled patients |
| `artifacts/reranker_pairs.jsonl` | 807 | 500 trials | Weak/synthetic hard-negative pairs for CrossEncoder fine-tuning | **Leakage:** 30 trials overlap with `eval/label_sheet.csv` |
| `models/eligibility_classifier.pt` | — | — | Trained via `weak_criterion_label()` heuristics | Weak-supervision baseline; fails on negation |
| `artifacts/neurosymbolic_benchmark.json` | 42 | 3 synthetic patients | Internal diagnostic regression suite | **Not a held-out benchmark** (regression gate only) |
| `data/processed/qlora_patient_sft.jsonl` | 16 | 16 notes | Synthetic SFT examples for optional LoRA parser | Disabled in production (`lora_adapter: false`) |
| `artifacts/overrides_eval.jsonl` | 9 | — | Synthetic clinician override export test | CI smoke test only |

## 2. Remediation Plan

1. **Eligibility Evaluation:** Replace the 42-criterion internal suite as a headline metric with a strict patient-grouped `dev` / locked `test` split from `ncbi/TrialGPT-Criterion-Annotations` (Hugging Face), plus a locked hand-labeled metastatic breast cancer set.
2. **Ranking Evaluation:** Run component ablations (`BM25 → Dense → Hybrid → CrossEncoder → Guardrails → LTR`) on **TREC Clinical Trials 2021/2022** so zero training trials leak into evaluation.
