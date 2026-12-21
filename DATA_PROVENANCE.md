# VeriTrial Data Provenance, Leakage Audit & Benchmark Summary

**Frozen Baseline:** `v0.5.0-baseline` (`54385db`)

## 1. Internal Datasets & Label Sources

| Artifact | Rows | Unique Entities | Label Source | Audit Status / Notes |
| :--- | :---: | :--- | :--- | :--- |
| `data/processed/trials.parquet` | 3,373 | 3,373 trials | ClinicalTrials.gov API v2 | Static snapshot (not live-refreshed) |
| `data/processed/criteria.parquet` | 62,711 | 3,373 trials | Parsed from `trials.parquet` (`30,450` inc, `29,815` exc, `2,446` unk) | Sanitized ligatures/dividers |
| `eval/label_sheet.csv` | 179 labeled / 284 total | 3 cases (`c01`-`c03`), 176 trials | Internal manual relevance (`0`: 150, `1`: 20, `2`: 9) | Underpowered (3 patients only) |
| `artifacts/reranker_pairs.jsonl` | 807 | 500 trials | Weak/synthetic hard-negative pairs | **Leakage:** 30 trials overlap with `eval/label_sheet.csv` |
| `models/eligibility_classifier.pt` | - | - | `weak_criterion_label()` heuristics (`v0.5.0`) | Baseline only (`0.2611` Macro-F1 on locked TrialGPT) |
| `models/eligibility_classifier_v2.pt` | - | `26` dev patients (`503` rows) | `ncbi/TrialGPT-Criterion-Annotations` (`dev` split) | Production default (`0.6564` Macro-F1 on locked test) |
| `models/reranker-minilm-ft/` | - | - | Fine-tuned MiniLM CrossEncoder | **Quarantined / invalid:** `105/105` float32 tensors contain `NaN` |
| `models/reranker-bge-ft/` | - | - | Fine-tuned `bge-reranker-base` | Opt-in only; negative transfer on TREC 2021 & 2022 |
| `models/ltr_lambdamart.txt` | - | `3` cases (`c01`-`c03`) | LightGBM LambdaMART (`18` features) | Opt-in only; regressed in oncology CV (`-0.2042`) & TREC (`-0.0268` / `-0.1035`) |
| `artifacts/neurosymbolic_benchmark.json` | 42 | 3 synthetic patients | Internal diagnostic regression suite | Regression gate only (not held-out benchmark) |
| `data/processed/qlora_patient_sft.jsonl` | 16 | 16 notes | Synthetic SFT examples for optional LoRA parser | Disabled in production (`lora_adapter: false`) |

## 2. Completed External Benchmarks (`eval/benchmarks/`)

1. **Eligibility (`trialgpt_test_LOCKED_results.json`):** Patient-grouped split from `ncbi/TrialGPT-Criterion-Annotations` (`dev=503` rows / `26` patients; locked `test=511` rows / `27` unseen patients; `0` overlap). Evaluated once after freezing `v2` checkpoint and thresholds (`MET >= 0.85`, `NOT_MET >= 0.40`).
2. **Ranking (`trec_ct_ablation_results.json`):** Full-corpus **TREC Clinical Trials 2021** (`75` topics, dev) and **2022** (`50` topics, locked test) over `375,580` documents in external-content SQLite FTS5 (`0` missing qrels docs). Schema caveat: `clinicaltrials/2021` lacks structured `phases` (`phase_num=0.0` in TREC LTR) and FTS5 `bm25()` scores were negated to match `rank_bm25` sign.
3. **Quarantine Audit:** `ce_minilm_ft` is preserved under `quarantined_invalid_runs` inside `eval/benchmarks/trec_ct_ablation_results.json` for audit transparency.

## 3. Remaining Recommended Work

* Build and lock a blind hand-labeled metastatic breast cancer criterion set (`100`+ unseen criteria from `data/processed/criteria.parquet`) to benchmark oncology-specific deterministic rules outside general-medicine TrialGPT.
* Fit post-hoc temperature/Platt calibration on held-out dev folds (separate from class-weighted training) to reduce `v2` raw `ECE` below `0.2297`.
