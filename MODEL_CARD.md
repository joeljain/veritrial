# VeriTrial Model Card (`v1.2.0`)

**System:** VeriTrial — Neurosymbolic Clinical Trial Matching & Eligibility Audit Engine
**Primary Neural Artifact:** `models/eligibility_classifier_v2_1.pt` (`CriterionEntailmentNet v2.1`, OOF-calibrated weights from `v2`)
**Retrieval Default:** BM25 (SQLite FTS5) + `BAAI/bge-small-en-v1.5` Hybrid RRF (`k=60`) + additive clinical-compatibility adjustments
**Status:** Research prototype (**not** a certified medical device)

## 1. Intended Use & Out-of-Scope Uses

* **Intended use:** Research and portfolio demonstration of reproducible clinical trial retrieval, criterion-level eligibility auditing, calibrated abstention, and clinician-in-the-loop override tracking on synthetic or properly licensed, de-identified data.
* **Out-of-scope uses:** Autonomous clinical decision-making, trial enrollment without licensed clinician verification, certified medical-device workflows, or unreviewed export of real Protected Health Information (PHI).
* **Privacy boundary:** `src/service/security.py` applies **Safe Harbor-oriented regex redaction** for direct identifiers (names, DOBs, MRNs, phones, emails, addresses); it is not a certified HIPAA de-identification pipeline.

## 2. Model Architecture & Training (`eligibility_classifier_v2_1.pt`)

* **Architecture:** `CriterionEntailmentNet` (`src/models/train_eligibility.py`) over frozen `BAAI/bge-small-en-v1.5` embeddings (`embed_dim=384`). Input (`1,545` dims) concatenates `[u, v, |u - v|, u * v, extra_9]`, where `extra_9` encodes criterion kind (3-dim one-hot) plus 6 domain interaction flags (marker match/conflict, setting match/conflict, first-line conflict, prior-therapy hit). Head: `Linear(1545, 128) -> LayerNorm(128) -> GELU -> Dropout(0.2) -> Linear(128, 3)`.
* **Classes:** `['NOT_MET', 'UNKNOWN', 'MET']`
* **Optimization:** `AdamW(lr=1e-3, weight_decay=1e-2)`, `batch_size=32`, `epochs=18`, `seed=42`, inverse-frequency class-weighted cross-entropy (`[0.6761, 0.9162, 2.3287]` on `503` dev rows: `NOT_MET=248`, `UNKNOWN=183`, `MET=72`).
* **Runtime defaults (`v1.2.0`):** `temperature=2.508249` (fitted strictly on 5-fold patient-grouped OOF dev logits), asymmetric abstention thresholds `MET >= 0.76`, `NOT_MET >= 0.35` (selected on calibrated OOF dev logits via `scripts/build_eligibility_v2_1.py`), deterministic rule layer with `use_abstention_guard=True` for oncology safety.
* **CPU latency:** `9.84 ms/criterion` (`186.2 ms/patient`) for `v2` neurosymbolic evaluation (`eval/benchmarks/trialgpt_test_LOCKED_results.json`).

## 3. Data Provenance & Split Integrity

* **Eligibility benchmark (general medicine):** `ncbi/TrialGPT-Criterion-Annotations` (`1,015` total rows, `53` patients), patient-grouped split (`eval/trialgpt/split_manifest.json`) with **`0` patient overlap**:
  * `trialgpt_dev.parquet`: `504` raw rows (`503` valid after dropping `1` null `criterion_text` row), `26` patients.
  * `trialgpt_test_LOCKED.parquet`: `511` valid rows, `27` unseen patients (`NOT_MET=258`, `UNKNOWN=165`, `MET=88`).
* **Target-domain oncology diagnostic (`oncology_blind_v1`):** `100` pairs (`10` synthetic breast oncology vignettes x `10` criteria across `36` untouched trials from `data/processed/trials.parquet`, **`0` NCT overlap** with all `719` previously used NCTs). Labeled blindly without model/rule outputs via an **AI-assisted silver-standard annotation pass** under `eval/benchmarks/ONCOLOGY_BLIND_RUBRIC.md` (`UNKNOWN=69`, `NOT_MET=17`, `MET=14`).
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

### B. Target-Domain Oncology Diagnostic — `oncology_blind_v1` (`n=100`, `10` patients, `36` unseen NCTs)

> **Disclosure:** AI-assisted silver-standard labels (blind to model and rule outputs) rather than independent clinician adjudication. No thresholds or model weights were retuned on this set.

| Variant | Macro-F1 | Acc | False-`MET` | Cov | Sel-Acc | 10-bin ECE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `v0.5` NLI-only | 0.4720 | 0.7200 | 3/86 (0.0349) | 0.1000 | 0.6000 | 0.2666 |
| `v0.5` Neurosymbolic | **0.5252** | **0.7400** | 3/86 (0.0349) | 0.1200 | **0.6667** | — |
| `v2` NLI-only (`T=1.00`, `0.85/0.40`) | 0.2654 | 0.4400 | 5/86 (0.0581) | 0.3900 | 0.1282 | 0.4612 |
| `v2` Neurosymbolic (`guard=True`) | 0.4098 | 0.6100 | **0/86 (0.0000)** | 0.3000 | 0.3000 | — |
| `v2.1` NLI-only (`T=2.5082`, `0.76/0.35`) | 0.2759 | 0.4700 | 2/86 (0.0233) | 0.3600 | 0.1389 | 0.2713 |
| **`v2.1` Neurosymbolic (`guard=True`, active)** | 0.4098 | 0.6100 | **0/86 (0.0000)** | 0.3000 | 0.3000 | — |
| `v2.1` Neurosymbolic (`guard=False`) | 0.3550 | 0.5100 | 2/86 (0.0233) | 0.4000 | 0.2250 | — |

* **Paired calibration transfer (`v2.1` - `v2`, NLI-only, 2,000-resample patient-cluster 95% CI):** `delta_ece_10bin = -0.1899` (`[-0.2185, -0.1493]`), `delta_brier = -0.2228` (`[-0.2771, -0.1744]`), `delta_nll = -1.0726` (`[-1.3490, -0.8166]`), `delta_false_met = -0.0349` (`[-0.0879, +0.0000]`).
* **Paired neurosymbolic lift (`v2.1` NS - `v2.1` NLI-only):** `delta_macro_f1 = +0.1339` (`[+0.0259, +0.2519]`), `delta_accuracy = +0.1400` (`[+0.0500, +0.2400]`), `delta_selective_accuracy = +0.1611` (`[+0.0187, +0.3143]`). Layer-1 rules fired on `32%` of criteria with `5/5` (`100.0%`) deterministic non-`UNKNOWN` precision and `20/27` (`74.1%`) abstention-guard precision, achieving `100.0%` (`4/4`) inclusion selective accuracy and `0/86` False-`MET`.
* **Root-cause diagnosis of `v2`/`v2.1` vs. `v0.5` gap (`-0.1154` Macro-F1, `[-0.2123, -0.0184]`):** `25/31` (`80.6%`) of `v2.1` NLI's non-`UNKNOWN` errors are `UNKNOWN -> NOT_MET` on unmentioned exclusion criteria (`25/34 = 73.5%` of `NOT_MET` calls; exclusion slice `Sel-Acc = 0.1923` vs. inclusion `1.0000` with rules). This directly reflects TrialGPT's closed-world exclusion labeling convention vs. VeriTrial's open-world oncology safety rubric.

### C. Full-Corpus Retrieval Ablation — TREC CT 2021 / 2022 (`375,580` trials)

| Stage | 2021 `NDCG@10` (`cNDCG@10`) | 2022 `NDCG@10` (`cNDCG@10`) | Est. CPU Latency / q | Default |
| :--- | :---: | :---: | :---: | :---: |
| `bm25` (FTS5 Top-100) | 0.3634 (0.4151) | 0.3707 (0.3831) | ~739-815 ms | First stage |
| `dense_bge_small` | 0.3920 (**0.4773**) | 0.4592 (**0.4783**) | ~35.4 ms pre-indexed (~3.7 s cold) | Component |
| `hybrid_rrf` (`k=60`) | **0.4194** (0.4675) | **0.4613** (0.4668) | **+0.044 ms** | **Yes** |
| `ce_bge_base` | 0.3546 (0.4448) | 0.4585 (0.4678) | +5,125.5 ms | Opt-in only |
| `ce_bge_ft` | 0.3481 (0.4396) | 0.4582 (0.4663) | +4,969.9 ms | Opt-in only |
| `ltr_lambdamart` | 0.3277 (0.4160) | 0.3550 (0.3763) | +10.6 ms (excl. CE) | Opt-in only |

* **Quarantined run:** `ce_minilm_ft` (`models/reranker-minilm-ft/model.safetensors`) had `105/105` float32 tensors containing `NaN` (`3,000/3,000` `NaN` scores); preserved only under `quarantined_invalid_runs` in `eval/benchmarks/trec_ct_ablation_results.json`.

## 5. Calibration Audit (`v2` vs. `v2.1` OOF Calibration)

![TrialGPT v2 Reliability Diagram and Risk-Coverage Curve](docs/assets/trialgpt_v2_oof_calibration_and_risk.png)

> **Disclosure:** `T_oof` and `v2.1` thresholds (`MET >= 0.76`, `NOT_MET >= 0.35`) were fitted strictly on `trialgpt_dev` OOF logits (zero test or oncology labels used). Because `test_LOCKED` had previously been inspected during the rejected in-sample `T_dev=0.3970` check, the TrialGPT test columns below are reported as a **post-hoc calibration audit**, whereas `oncology_blind_v1` (Section 4B) verifies out-of-domain calibration transfer.

| Setting | Dev Fit Method | `T` | Test NLL (Δ 95% CI) | Test 10-bin ECE (Δ 95% CI) | Test Brier (Δ 95% CI) | Test AURC | Macro-F1 `@(0.85/0.40)` | False-`MET` | Abstain |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Raw `v2` *(prior default)* | None | `1.0000` | 1.0825 | 0.2297 | 0.4942 | 0.1986 | **0.6581** | 6/423 (1.42%) | 0.3620 |
| In-sample dev *(rejected)* | `trialgpt_dev` in-sample | `0.3970` | 2.5099 (`[+1.1114, +1.7435]`) | 0.2806 (`[+0.0402, +0.0628]`) | 0.5674 (`[+0.0553, +0.0938]`) | 0.2019 | 0.6691 | 10/423 (2.36%) | 0.3425 |
| **5-fold OOF dev (`v2.1` `T_oof`)** | Patient-grouped OOF (`T_k: 1.8935..3.7772`) | `2.5082` | **0.7211** (`[-0.4819, -0.2364]`) | **0.0462** (`[-0.1886, -0.1318]`) | **0.4144** (`[-0.1082, -0.0538]`) | 0.1973 | 0.5536 | 0/423 (0.00%) | 0.4227 |

* **Why `v2.1` was shipped in `v1.2.0`:** `T_oof=2.5082` cut ECE nearly 5x on TrialGPT (`0.2297 -> 0.0462`) and `-41.2%` under domain shift on `oncology_blind_v1` (`0.4612 -> 0.2713`). Re-tuning thresholds strictly on calibrated OOF dev logits (`MET >= 0.76`, `NOT_MET >= 0.35`) restores calibrated operating points without touching any held-out test labels.

## 6. Key Limitations & Next Steps

1. **Closed-world vs. open-world exclusion gap (`v3` priority):** `v2.1` over-predicts `NOT_MET` on unmentioned oncology exclusions (`25/31` NLI errors in `oncology_blind_v1`). Training `v3` with explicit open-world exclusion abstention examples (separate from `oncology_blind_v1` NCTs) is the highest-leverage next step.
2. **Independent clinician adjudication:** `oncology_blind_v1` uses an AI-assisted silver-standard label pass over `10` synthetic vignettes; an independent dual-clinician review (with inter-annotator Cohen's kappa) on unseen oncology trials remains needed for clinical-grade claims.
3. **Frontier LLM accuracy gap:** `v2` trails GPT-4 reference by `0.2311` Macro-F1 on TrialGPT.
4. **Legacy UI attribution naming:** The `shap_contributions` API field reports exact additive score contributions summing to `rerank_score` in the default non-LTR path (not TreeSHAP values).
5. **Legacy calibration file:** `eval/eligibility_calibration.json` reflects the older `v0.5` validation split (`T=1.4829`); active `v2.1` calibration metadata is embedded directly inside `models/eligibility_classifier_v2_1.pt`.

## 7. Reproducibility Scripts

* Locked TrialGPT benchmark: `scripts/eval_trialgpt_final.py` (refuses overwrite without `--allow-rerun`)
* Calibration audits & `v2.1` build: `scripts/calibrate_trialgpt_v2.py`, `scripts/oof_calibrate_trialgpt_v2.py`, `scripts/build_eligibility_v2_1.py`
* Oncology target-domain diagnostic: `scripts/sample_oncology_blind.py`, `scripts/annotate_oncology_blind.py`, `scripts/eval_oncology_blind.py`
* Leakage & regression checks: `scripts/audit_data_leakage.py`, `scripts/check_regression_gate.py`
* Full-corpus TREC benchmark: `scripts/eval_trec_ct.py`
