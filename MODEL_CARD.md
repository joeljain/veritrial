# VeriTrial Model Card (`v1.1` Documentation Audit)

**System:** VeriTrial — Neurosymbolic Clinical Trial Matching & Eligibility Audit Engine
**Primary Neural Artifact:** `models/eligibility_classifier_v2.pt` (`CriterionEntailmentNet v2`)
**Retrieval Default:** BM25 (SQLite FTS5) + `BAAI/bge-small-en-v1.5` Hybrid RRF (`k=60`) + additive clinical-compatibility adjustments
**Status:** Research prototype (**not** a certified medical device)

## 1. Intended Use & Out-of-Scope Uses

* **Intended use:** Research and portfolio demonstration of reproducible clinical trial retrieval, criterion-level eligibility auditing, calibrated abstention, and clinician-in-the-loop override tracking on synthetic or properly licensed, de-identified data.
* **Out-of-scope uses:** Autonomous clinical decision-making, trial enrollment without licensed clinician verification, certified medical-device workflows, or unreviewed export of real Protected Health Information (PHI).
* **Privacy boundary:** `src/service/security.py` applies **Safe Harbor-oriented regex redaction** for direct identifiers (names, DOBs, MRNs, phones, emails, addresses); it is not a certified HIPAA de-identification pipeline.

## 2. Model Architecture & Training (`eligibility_classifier_v2.pt`)

* **Architecture:** `CriterionEntailmentNet` (`src/models/train_eligibility.py`) over frozen `BAAI/bge-small-en-v1.5` embeddings (`embed_dim=384`). Input (`1,545` dims) concatenates `[u, v, |u - v|, u * v, extra_9]`, where `extra_9` encodes criterion kind (3-dim one-hot) plus 6 domain interaction flags (marker match/conflict, setting match/conflict, first-line conflict, prior-therapy hit). Head: `Linear(1545, 128) -> LayerNorm(128) -> GELU -> Dropout(0.2) -> Linear(128, 3)`.
* **Classes:** `['NOT_MET', 'UNKNOWN', 'MET']`
* **Optimization:** `AdamW(lr=1e-3, weight_decay=1e-2)`, `batch_size=32`, `epochs=18`, `seed=42`, inverse-frequency class-weighted cross-entropy (`[0.6761, 0.9162, 2.3287]` on `503` dev rows: `NOT_MET=248`, `UNKNOWN=183`, `MET=72`).
* **Runtime defaults:** `temperature=1.0`, asymmetric abstention thresholds `MET >= 0.85`, `NOT_MET >= 0.40`, deterministic rule layer with `use_abstention_guard=True` for oncology safety.
* **CPU latency:** `9.84 ms/criterion` (`186.2 ms/patient`) for `v2` neurosymbolic evaluation (`eval/benchmarks/trialgpt_test_LOCKED_results.json`).

## 3. Data Provenance & Split Integrity

* **Eligibility benchmark:** `ncbi/TrialGPT-Criterion-Annotations` (`1,015` total rows, `53` patients), patient-grouped split (`eval/trialgpt/split_manifest.json`) with **`0` patient overlap**:
  * `trialgpt_dev.parquet`: `504` raw rows (`503` valid after dropping `1` null `criterion_text` row), `26` patients.
  * `trialgpt_test_LOCKED.parquet`: `511` valid rows, `27` unseen patients (`NOT_MET=258`, `UNKNOWN=165`, `MET=88`).
* **Retrieval benchmark:** Full-corpus TREC Clinical Trials 2021 (`75` topics, dev) and 2022 (`50` topics, locked test) over `375,580` indexed trials in external-content SQLite FTS5 (`0` missing qrels docs).
* **Known data caveats (`DATA_PROVENANCE.md`):**
  * `artifacts/reranker_pairs.jsonl` (`807` pairs) overlaps `30` trials with `eval/label_sheet.csv` (fine-tuned rerankers disabled by default).
  * `eval/label_sheet.csv` covers only `3` internal cases (`c01`-`c03`, `179` labeled / `284` total rows).
  * `clinicaltrials/2021` omits structured `phases` (`phase_num=0.0` in TREC LTR) and FTS5 `bm25()` scores were negated to match `rank_bm25` sign.

## 4. Quantitative Evaluation

### A. Eligibility Auditing — Locked `test_LOCKED` (`n=511`, `27` patients, `2,000` bootstrap resamples)

| Variant | Macro-F1 (95% CI) | Acc | False-`MET` (95% CI) | Cov | Sel-Acc | Macro-F1 excl. N/A (`n=478`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `v0.5` NLI-only (weak labels) | 0.2446 `[0.2008, 0.2881]` | 0.3464 | 0.0047 `[0.0000, 0.0126]` | 0.0274 | 0.8571 | 0.2261 |
| `v0.5` Neurosymbolic (baseline) | 0.2611 `[0.2202, 0.3013]` | 0.3444 | 0.0047 `[0.0000, 0.0126]` | 0.0450 | 0.6957 | 0.2465 |
| `v2` NLI-only (`T=1.00`) | **0.6581** `[0.6131, 0.7000]` | **0.6908** | 0.0142 `[0.0000, 0.0334]` | 0.6380 | **0.7791** | 0.6663 |
| `v2` Hard Rules + NLI (guard off) | 0.6564 `[0.6145, 0.6949]` | 0.6869 | 0.0142 `[0.0000, 0.0334]` | **0.6458** | 0.7727 | **0.6724** |
| GPT-4 Reference (TrialGPT) | 0.8875 `[0.8334, 0.9322]` | 0.8806 | 0.0047 `[0.0000, 0.0121]` | 0.6086 | 0.9550 | 0.8776 |

* `v2` hard rules + NLI beat `v0.5` baseline by **`+0.3953` Macro-F1** (`95% CI [0.3590, 0.4326]`, `p(>0)=1.0`).
* On general-medicine TrialGPT, non-`UNKNOWN` rule hits fired rarely (`3.91%` rule coverage) and scored **`9` correct / `5` wrong**; delta vs. `v2` NLI-only was `-0.0017` (`95% CI [-0.0137, 0.0105]`).
* GPT-4 reference led `v2` hard rules + NLI by **`+0.2311` Macro-F1** (`95% CI [0.1698, 0.2850]`). Local `v2` avoids external API calls (~`180.0` in / `44.9` out est. tokens/criterion via `chars/4` heuristic; API pricing/latency not executed).

### B. Full-Corpus Retrieval Ablation — TREC CT 2021 / 2022 (`375,580` trials)

| Stage | 2021 `NDCG@10` (`cNDCG@10`) | 2022 `NDCG@10` (`cNDCG@10`) | Est. CPU Latency / q | Default |
| :--- | :---: | :---: | :---: | :---: |
| `bm25` (FTS5 Top-100) | 0.3634 (0.4151) | 0.3707 (0.3831) | ~739-815 ms | First stage |
| `dense_bge_small` | 0.3920 (**0.4773**) | 0.4592 (**0.4783**) | ~35.4 ms pre-indexed (~3.7 s cold) | Component |
| `hybrid_rrf` (`k=60`) | **0.4194** (0.4675) | **0.4613** (0.4668) | **+0.044 ms** | **Yes** |
| `ce_bge_base` | 0.3546 (0.4448) | 0.4585 (0.4678) | +5,125.5 ms | Opt-in only |
| `ce_bge_ft` | 0.3481 (0.4396) | 0.4582 (0.4663) | +4,969.9 ms | Opt-in only |
| `ltr_lambdamart` | 0.3277 (0.4160) | 0.3550 (0.3763) | +10.6 ms (excl. CE) | Opt-in only |

* **Quarantined run:** `ce_minilm_ft` (`models/reranker-minilm-ft/model.safetensors`) had `105/105` float32 tensors containing `NaN` (`3,000/3,000` `NaN` scores); preserved only under `quarantined_invalid_runs` in `eval/benchmarks/trec_ct_ablation_results.json`.

## 5. Calibration Audit (`v1.1`, `v2_nli_only`)

![TrialGPT v2 Reliability Diagram and Risk-Coverage Curve](docs/assets/trialgpt_v2_oof_calibration_and_risk.png)

> **Disclosure:** `T_oof` was fitted strictly on `trialgpt_dev` (zero test labels used). Because `test_LOCKED` had already been inspected during the rejected in-sample `T_dev=0.3970` check, the test columns below are reported as a **post-hoc calibration audit**, not a fresh blind test.

| Setting | Dev Fit Method | `T` | Test NLL (Δ 95% CI) | Test 10-bin ECE (Δ 95% CI) | Test Brier (Δ 95% CI) | Test AURC | Macro-F1 `@(0.85/0.40)` | False-`MET` | Abstain |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Raw baseline *(active)* | None | `1.0000` | 1.0825 | 0.2297 | 0.4942 | 0.1986 | **0.6581** | 6/423 (1.42%) | 0.3620 |
| In-sample dev *(rejected)* | `trialgpt_dev` in-sample | `0.3970` | 2.5099 (`[+1.1114, +1.7435]`) | 0.2806 (`[+0.0402, +0.0628]`) | 0.5674 (`[+0.0553, +0.0938]`) | 0.2019 | 0.6691 | 10/423 (2.36%) | 0.3425 |
| **5-fold OOF dev** *(audit)* | Patient-grouped OOF (`T_k: 1.8935..3.7772`) | `2.5082` | **0.7211** (`[-0.4819, -0.2364]`) | **0.0462** (`[-0.1886, -0.1318]`) | **0.4144** (`[-0.1082, -0.0538]`) | 0.1973 | 0.5536 | 0/423 (0.00%) | 0.4227 |

* **Why in-sample `T=0.3970` failed:** `v2` was trained on `trialgpt_dev`, so raw dev loss was already near zero (`NLL=0.0102`, `Brier=0.0005`), pushing LBFGS to sharpen logits (`T < 1.0`) and worsen unseen-patient calibration and False-`MET` count.
* **Why runtime remains at `T=1.00`:** `T_oof=2.5082` cut ECE nearly 5x (`0.2297 -> 0.0462`, matching OOF dev ECE `0.0463`) and yielded `0/423` False-`MET` on this post-hoc audit split, but thresholds (`MET >= 0.85`, `NOT_MET >= 0.40`) were selected on uncalibrated `T=1.00` scores. Adopting `T_oof` without re-tuning thresholds on calibrated OOF dev logits pushes ~`6.1%` more rows into abstention and drops Macro-F1 (`0.6581 -> 0.5536`).

## 6. Key Limitations & Next Steps

1. **Frontier LLM accuracy gap:** `v2` trails GPT-4 reference by `0.2311` Macro-F1 on TrialGPT.
2. **Domain mismatch & small test cohort:** Locked TrialGPT covers `27` general-medicine patients, whereas `data/processed/trials.parquet` (`3,373` trials) targets oncology. A blind, qualified-reviewer metastatic breast cancer criterion set (HER2+, TNBC, HR+/HER2-low) remains unbuilt future work.
3. **Oncology abstention guardrail tradeoff:** `use_abstention_guard=True` stays on in oncology production because disabling it caused `v2` to dismiss unmentioned live-attenuated vaccine exclusions as `NOT_MET` (`p=0.88`, `p=0.94`) on the golden oncology note.
4. **Legacy UI attribution naming:** The `shap_contributions` API field reports exact additive score contributions summing to `rerank_score` in the default non-LTR path (not TreeSHAP values).
5. **Re-thresholding & staleness:** `eval/eligibility_calibration.json` reflects an older validation split (`T=1.4829`, `val_accuracy=0.9671`) rather than `v2`. Re-tuning `(t_met, t_nm)` strictly on calibrated OOF dev logits is needed before switching runtime `T` to `2.5082`.

## 7. Reproducibility Scripts

* Locked TrialGPT benchmark: `scripts/eval_trialgpt_final.py` (refuses overwrite without `--allow-rerun`)
* Calibration audits: `scripts/calibrate_trialgpt_v2.py`, `scripts/oof_calibrate_trialgpt_v2.py`
* Leakage & regression checks: `scripts/audit_data_leakage.py`, `scripts/check_regression_gate.py`
* Full-corpus TREC benchmark: `scripts/eval_trec_ct.py`
