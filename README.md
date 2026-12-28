# VeriTrial - Neurosymbolic Clinical Trial Matching & Eligibility Audit Engine

> Clinical decision-support prototype combining hybrid retrieval, deterministic oncology guardrails, calibrated abstention, and human-in-the-loop auditing.

VeriTrial ingests unstructured patient notes and clinical documents, extracts structured clinical profiles, ranks candidate trials via **BM25 + Dense (`BAAI/bge-small-en-v1.5`) Hybrid RRF (`k=60`)** with transparent **additive clinical-compatibility adjustments**, audits inclusion/exclusion criteria with a **neurosymbolic rule + calibrated NLI engine** (`models/eligibility_classifier_v2_1.pt` using leak-free OOF temperature scaling `T_oof=2.5082` and dev-tuned asymmetric thresholds `MET >= 0.76`, `NOT_MET >= 0.35`), and exports clinician-overridden audit reports with **Safe Harbor-oriented regex PHI redaction**.

Heavyweight ranking stages that failed to justify their latency or regressed out-of-domain (**CrossEncoder**, **fine-tuned CrossEncoder**, and **LightGBM LambdaMART**) are **disabled by default** and retained behind explicit opt-in flags for reproducibility.

## Architecture & Active Defaults

```mermaid
flowchart TD
    A["Patient Note / Clinical Docs"] --> B["Intake & Marker Parser<br/>(document_intake.py, extract_markers)"]
    B --> C["Hybrid Retrieval (Default)<br/>SQLite FTS5 BM25 + bge-small-en-v1.5"]
    C --> D["Reciprocal Rank Fusion (k=60)<br/>+ Additive Compatibility Guardrails"]
    D --> E["Neurosymbolic Eligibility Audit"]
    E --> E1["Layer 1: Deterministic Clinical Rules<br/>(use_abstention_guard=True)"]
    E1 -->|Unresolved| E2["Layer 2: CriterionEntailmentNet v2.1<br/>(T_oof=2.5082; MET >= 0.76, NOT_MET >= 0.35)"]
    E1 -->|Rule verdict| F["Evidence-Verified Audit Verdict<br/>(MET / NOT_MET / UNKNOWN)"]
    E2 --> F
    F --> G["React + TypeScript Workbench<br/>& Clinician Overrides (SQLite)"]
    G --> H["PHI-Redacted Export<br/>(JSON / CSV / PDF)"]
```

See [`MODEL_CARD.md`](MODEL_CARD.md) for architecture details, data caveats, OOF calibration analysis, and oncology domain-shift diagnostics.

1. **Frontend:** React + TypeScript workbench (intake, profile extraction, trial ranking, additive score drawer, clinician overrides, exports).
2. **Backend (`src.service.api:app`):** FastAPI service handling multi-file intake, deduplication, and deterministic profile parsing.
3. **Retrieval & Guardrails:** BM25 + `bge-small-en-v1.5` Hybrid RRF (`k=60`) plus additive clinical-compatibility adjustments.
4. **Neurosymbolic Eligibility:**
   * Layer 1: Deterministic clinical rules (`use_abstention_guard=True` by default for oncology safety).
   * Layer 2: `CriterionEntailmentNet v2.1` (`models/eligibility_classifier_v2_1.pt`, `T_oof=2.5082`, asymmetric `MET >= 0.76`, `NOT_MET >= 0.35`, with fallback to `v2` / `v0.5` if absent).
5. **Audit & Storage:** Evidence-quote verification, clinician override persistence in SQLite, and Safe Harbor-oriented regex-redacted JSON/CSV/PDF exports.

## Verified Benchmarks

Tracked JSON reports live in [`eval/benchmarks/`](eval/benchmarks/).

### 1. Eligibility Auditing - Locked `ncbi/TrialGPT-Criterion-Annotations` Test

Patient-grouped split with **0 patient overlap**: dev (`n=503`, `26` patients) and locked test (`n=511`, `27` unseen patients). Asymmetric thresholds (`MET >= 0.85`, `NOT_MET >= 0.40`) were selected on dev 5-fold GroupCV before unlocking test once. Source: [`eval/benchmarks/trialgpt_test_LOCKED_results.json`](eval/benchmarks/trialgpt_test_LOCKED_results.json).

| Variant | Macro-F1 (95% CI) | Acc | False-`MET` (95% CI) | Cov | Sel-Acc | Macro-F1 excl. N/A (`n=478`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `v0.5` NLI-only (weak labels) | 0.2446 `[0.201, 0.288]` | 34.6% | 0.47% `[0.000, 0.013]` | 2.7% | 85.7% | 0.2261 |
| `v0.5` Neurosymbolic (baseline) | 0.2611 `[0.220, 0.301]` | 34.4% | 0.47% `[0.000, 0.013]` | 4.5% | 69.6% | 0.2465 |
| `v2` NLI-only (real labels) | **0.6581** `[0.613, 0.700]` | **69.1%** | 1.42% `[0.000, 0.033]` | 63.8% | **77.9%** | 0.6663 |
| `v2` Hard Rules + NLI (guard off) | 0.6564 `[0.615, 0.695]` | 68.7% | 1.42% `[0.000, 0.033]` | **64.6%** | 77.3% | **0.6724** |
| GPT-4 Reference (TrialGPT) | 0.8875 `[0.833, 0.932]` | 88.1% | 0.47% `[0.000, 0.012]` | 60.9% | 95.5% | 0.8776 |

* **Paired patient-cluster bootstrap deltas:** `v2` hard rules + NLI beat `v0.5` baseline by **`+0.3953` Macro-F1** (`95% CI [0.359, 0.4326]`, `p(>0)=1.0`); GPT-4 led `v2` by **`+0.2311`** (`95% CI [0.1698, 0.285]`). Hard rules vs. `v2` NLI-only was `-0.0017` (`95% CI [-0.0137, 0.0105]`) on general-medicine notes (`3.91%` rule fire rate).
* **OOF Calibration & `v2.1` Runtime (`v1.2.0`):** In-sample dev temperature scaling (`T=0.3970`) failed (test ECE worsened `0.2297 -> 0.2806`, False-`MET` `6 -> 10`). Leak-free 5-fold patient-grouped OOF scaling on dev (`T_oof=2.5082`) cut post-hoc test **10-bin ECE `0.2297 -> 0.0462`** (`95% CI [-0.1886, -0.1318]`), **NLL `1.0825 -> 0.7211`**, and **Brier `0.4942 -> 0.4144`**. Re-tuning thresholds strictly on calibrated OOF dev logits (`MET >= 0.76`, `NOT_MET >= 0.35`) produced the shipped **`models/eligibility_classifier_v2_1.pt`** runtime artifact (`scripts/build_eligibility_v2_1.py`).

![TrialGPT v2 Reliability Diagram and Risk-Coverage Curve](docs/assets/trialgpt_v2_oof_calibration_and_risk.png)

* **Cost/latency frontier:** Local `v2` neurosymbolic ran at **`9.84 ms/criterion`** (`186.2 ms/patient`), vs. ~`180.0` input + `44.9` output estimated tokens/criterion for GPT-4 (`chars/4` heuristic; live API pricing/latency not executed).

### 2. Target-Domain Oncology Diagnostic - `oncology_blind_v1` (`n=100`, Zero Trial Overlap)

Pre-registered target-domain breast oncology benchmark (`10` synthetic vignettes x `10` criteria across `36` untouched trials; **`0` NCT overlap** with all `719` previously used NCTs; `50` inclusion / `50` exclusion; `69 UNKNOWN`, `17 NOT_MET`, `14 MET`). **Provenance disclosure:** labels in `eval/benchmarks/oncology_blind_v1_sheet.csv` were produced blindly without model/rule outputs via an **AI-assisted silver-standard pass** following [`eval/benchmarks/ONCOLOGY_BLIND_RUBRIC.md`](eval/benchmarks/ONCOLOGY_BLIND_RUBRIC.md), not independent board-certified oncologist review. Source: [`eval/benchmarks/oncology_blind_v1_results.json`](eval/benchmarks/oncology_blind_v1_results.json).

| Variant | Macro-F1 | Acc | False-`MET` | Cov | Sel-Acc | 10-bin ECE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `v0.5` NLI-only | 0.4720 | 72.0% | 3/86 (3.49%) | 10.0% | 60.0% | 0.2666 |
| `v0.5` Neurosymbolic | **0.5252** | **74.0%** | 3/86 (3.49%) | 12.0% | **66.7%** | — |
| `v2` NLI-only (`T=1.00`) | 0.2654 | 44.0% | 5/86 (5.81%) | 39.0% | 12.8% | 0.4612 |
| `v2` Neurosymbolic (`guard=True`) | 0.4098 | 61.0% | **0/86 (0.00%)** | 30.0% | 30.0% | — |
| `v2.1` NLI-only (`T_oof=2.5082`) | 0.2759 | 47.0% | 2/86 (2.33%) | 36.0% | 13.9% | 0.2713 |
| **`v2.1` Neurosymbolic (`guard=True`, default)** | 0.4098 | 61.0% | **0/86 (0.00%)** | 30.0% | 30.0% | — |
| `v2.1` Neurosymbolic (`guard=False`) | 0.3550 | 51.0% | 2/86 (2.33%) | 40.0% | 22.5% | — |

* **Calibration holds under domain shift (`v2.1` vs. `v2` NLI-only, 2,000-resample patient-cluster 95% CI):** 10-bin ECE dropped **`-0.1899`** (`[-0.2185, -0.1493]`), Brier **`-0.2228`** (`[-0.2771, -0.1744]`), and NLL **`-1.0726`** (`[-1.3490, -0.8166]`), while cutting NLI-only False-`MET` from `5/86` to `2/86`.
* **Neurosymbolic rules & guard carry oncology safety:** Adding Layer-1 rules (`use_abstention_guard=True`, `32%` fire rate, **`5/5` = `100%`** deterministic non-`UNKNOWN` rule precision, `20/27` = `74.1%` guard precision) lifted `v2.1` by **`+0.1339` Macro-F1** (`[+0.0259, +0.2519]`), **`+14.0 pp` Accuracy** (`[+5.0, +24.0]`), **`+16.1 pp` Selective Acc** (`[+1.9, +31.4]`), **`100%` inclusion Selective Acc (`4/4`)**, and **`0/86` False-`MET`**. Disabling the guard dropped Macro-F1 by `0.0548` and reintroduced `2/86` False-`MET`.
* **Exposed domain-shift failure mode (closed-world vs. open-world exclusions):** `v2` / `v2.1` trailed `v0.5` overall (`Macro-F1 -0.1154`, `[-0.2123, -0.0184]`) because **`25/31` (`80.6%`)** of `v2.1` NLI's non-`UNKNOWN` errors were **`UNKNOWN -> NOT_MET`** on unmentioned exclusion criteria (`25/34` = `73.5%` of `NOT_MET` calls). TrialGPT's general-medicine training labels assume closed-world exclusions (silent = `NOT_MET`), whereas clinical-safety oncology screening requires open-world abstention (silent = `UNKNOWN`). We intentionally did **not** retune `v2.1` thresholds on `oncology_blind_v1` to keep the diagnostic leak-free; fixing this cleanly requires open-world exclusion training data in `v3`.

### 3. Retrieval & Ranking Ablation - Full-Corpus TREC CT 2021/2022

Evaluated across **`375,580` indexed trials** (`clinicaltrials/2021` in external-content SQLite FTS5, `0` missing qrels docs), reranking BM25 Top-100 (`R@100(e)=0.2134` in 2021, `0.2235` in 2022) and CrossEncoder/LTR over Top-24 of Hybrid RRF on CPU. Source: [`eval/benchmarks/trec_ct_ablation_results.json`](eval/benchmarks/trec_ct_ablation_results.json).

| Stage | 2021 `NDCG@10` (`cNDCG@10`) | 2021 `P@10(e)` / `MRR(e)` | 2022 `NDCG@10` (`cNDCG@10`) | 2022 `P@10(e)` / `MRR(e)` | Est. CPU Latency / q |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `bm25` (FTS5 Top-100) | 0.3634 (0.4151) | 0.2493 / 0.4450 | 0.3707 (0.3831) | 0.2720 / 0.5066 | ~739-815 ms |
| `dense_bge_small` | 0.3920 (**0.4773**) | 0.2640 / **0.5168** | 0.4592 (**0.4783**) | **0.3640** / 0.6262 | ~35 ms pre-indexed (~3.7 s cold) |
| **`hybrid_rrf` (`k=60`, default)** | **0.4194** (0.4675) | **0.2880** / 0.5067 | **0.4613** (0.4668) | 0.3600 / 0.6219 | **+0.044 ms** |
| `ce_bge_base` *(opt-in)* | 0.3546 (0.4448) | 0.2440 / 0.4378 | 0.4585 (0.4678) | 0.3540 / 0.6320 | +5,126 ms |
| `ce_bge_ft` *(opt-in)* | 0.3481 (0.4396) | 0.2413 / 0.4170 | 0.4582 (0.4663) | 0.3460 / 0.6374 | +4,970 ms |
| `ltr_lambdamart` *(opt-in)* | 0.3277 (0.4160) | 0.2253 / 0.3834 | 0.3550 (0.3763) | 0.2760 / 0.4920 | +10.6 ms (excl. CE) |

* **`hybrid_rrf` beat BM25 significantly** in both 2021 (`+0.0560`, `95% CI [0.0303, 0.0816]`) and locked 2022 (`+0.0906`, `[0.0444, 0.1360]`). `dense_bge_small` slightly edged `hybrid_rrf` on condensed `cNDCG@10` (`0.4773` vs. `0.4675`; `0.4783` vs. `0.4668`), while `hybrid_rrf` led on `Judg@10` (`0.851` vs. `0.753`; `0.968` vs. `0.932`).
* **Cut/flagged stages:** `ce_bge_base` dropped raw `NDCG@10` on 2021 (`-0.0648`, `95% CI [-0.1016, -0.0291]`) and tied 2022 (`-0.0028`) at ~`5.1 s/q`. `ce_bge_ft` trailed `ce_bge_base` on both years and compressed score variance ~4.3x. `ltr_lambdamart` regressed in TREC (`-0.0268` / `-0.1035` vs. `ce_bge_base`; note `phase_num=0.0` and negated FTS5 `bm25()` in TREC) and in 3-case oncology CV (`0.4890 -> 0.2848`, 8/18 features at `0.0` SHAP importance).
* **Quarantined invalid run:** `ce_minilm_ft` is excluded from reported tables; all `105/105` float32 tensors in `models/reranker-minilm-ft/model.safetensors` contained `NaN`, producing `3,000/3,000` `NaN` scores where Python Timsort silently kept `hybrid_rrf` order.

## Configuration Flags

| Env Variable | Default | Purpose |
| :--- | :---: | :--- |
| `VERITRIAL_DEVICE` | `cpu` | Execution device (`cpu` avoids PyTorch `2.15.0` / macOS `14.6` MPS `NSInvalidArgumentException`) |
| `VERITRIAL_RANKING_MODE` | `hybrid_rrf` | Set `cross_encoder` (or `VERITRIAL_USE_CROSS_ENCODER=1`) to enable CrossEncoder reranking |
| `VERITRIAL_USE_FT_RERANKER` | `0` | Set `1` (with CrossEncoder active) to load `models/reranker-bge-ft` |
| `VERITRIAL_USE_LTR` | `0` | Set `1` to blend `models/ltr_lambdamart.txt` (`0.80` base + `0.20` sigmoid LTR + guardrails) |
| `VERITRIAL_RERANK_POOL` | `24` | Candidate pool depth scored with clinical-compatibility guardrails |

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn src.service.api:app --reload --port 8000
```

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`. Or run `docker compose up --build` (backend on port `8000` `/health`, frontend on `5173`).

```bash
make ci-local
npm --prefix frontend run build
```

## Known Limitations & Safety Disclaimer

* **Research prototype, not a certified medical device.** Automated eligibility verdicts require clinician review before any enrollment decision.
* **Privacy scope:** `src/service/security.py` implements **Safe Harbor-oriented regex redaction** for direct identifiers (names, DOBs, MRNs, phones, emails, addresses); it is not a certified HIPAA-compliant de-identification system and should be reviewed before exporting real patient data.
* **Closed-world vs. open-world exclusion gap:** `v2.1` resolves probability miscalibration (`ECE 0.4612 -> 0.2713` on oncology, `0.2297 -> 0.0462` on TrialGPT) and achieves `0/86` False-`MET` with Layer-1 rules active, but still over-predicts `NOT_MET` on unmentioned oncology exclusion criteria (`25/31` NLI errors) due to TrialGPT's closed-world exclusion training convention.
* **Benchmark provenance:** Locked TrialGPT evaluations are largely general medicine, and `oncology_blind_v1` (`n=100`, `10` synthetic vignettes) is an AI-assisted silver-standard diagnostic rather than an independent clinician-labeled gold set. `tests/test_golden_audit_benchmark.py` and `eval/benchmarks/neurosymbolic_benchmark.json` are internal regression gates, not held-out benchmarks.
* **Attribution semantics:** Score breakdowns in the UI (`shap_contributions` API field, retained for schema compatibility) report exact **additive score contributions** summing to `rerank_score` (not TreeSHAP values in the default non-LTR path).
