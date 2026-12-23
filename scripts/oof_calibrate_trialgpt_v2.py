"""Step 1b (v1.1): 5-fold patient-grouped OOF temperature scaling strictly on TrialGPT dev."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scripts.calibrate_trialgpt_v2 import (
    coverage_risk_points,
    decision_summary,
    encode_split,
    filter_valid,
    prob_metrics,
    reliability_bins,
    try_plot,
)
from scripts.eval_trialgpt_final import DEV_PATH, TEST_PATH, V2_CKPT, ci_95, fast_metrics, load_nli
from src.models.calibration import TemperatureScaler, softmax_np
from src.models.train_eligibility import LABELS, train_classifier
from src.retrieval.dense import make_encoder

OUT_JSON = Path("artifacts/trialgpt_v2_oof_calibration_results.json")
OUT_CSV = Path("artifacts/trialgpt_v2_oof_coverage_risk.csv")
OUT_PNG = Path("artifacts/trialgpt_v2_oof_calibration_and_risk.png")


def assign_patient_folds(patients: list[str], n_folds: int = 5, seed: int = 42) -> np.ndarray:
    unique_pats = sorted(set(patients))
    rng = np.random.default_rng(seed)
    shuffled = [str(p) for p in rng.permutation(unique_pats)]
    pat_to_fold = {p: i % n_folds for i, p in enumerate(shuffled)}
    return np.array([pat_to_fold[p] for p in patients], dtype=np.int64)


def rdict(d: dict) -> dict:
    return {k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in d.items()}


def main() -> None:
    dev_df, dev_dropped = filter_valid(pd.read_parquet(DEV_PATH))
    test_df, test_dropped = filter_valid(pd.read_parquet(TEST_PATH))
    overlap = set(dev_df["patient_id"].astype(str)) & set(test_df["patient_id"].astype(str))
    assert not overlap, f"Patient leakage detected: {sorted(overlap)[:5]}"

    encoder = make_encoder()
    v2_model, ckpt = load_nli(V2_CKPT)
    labels = list(ckpt.get("labels", LABELS))
    assert labels == LABELS, f"Label order mismatch: {labels} vs {LABELS}"
    l2i = {lbl: i for i, lbl in enumerate(labels)}
    idx_nm, idx_unk, idx_met = l2i["NOT_MET"], l2i["UNKNOWN"], l2i["MET"]
    embed_dim = int(ckpt["embed_dim"])
    epochs = int(ckpt.get("epochs", 18))
    thr = ckpt.get("thresholds", {"MET": 0.85, "NOT_MET": 0.40})
    t_met, t_nm = float(thr["MET"]), float(thr["NOT_MET"])

    X_dev, y_dev_str, dev_pats = encode_split(dev_df, encoder)
    X_test, y_test_str, test_pats = encode_split(test_df, encoder)
    y_dev = np.array([l2i[y] for y in y_dev_str], dtype=np.int64)
    y_test = np.array([l2i[y] for y in y_test_str], dtype=np.int64)

    dev_counts = np.bincount(y_dev, minlength=len(LABELS)).astype(np.float64)
    computed_weights = [round(float(len(y_dev) / (len(LABELS) * max(c, 1.0))), 4) for c in dev_counts]
    ckpt_weights = ckpt.get("class_weights")
    print(f"DEV class counts: {dict(zip(LABELS, [int(c) for c in dev_counts]))}")
    print(f"Weights -> computed={computed_weights} | ckpt={ckpt_weights} | epochs={epochs}")

    n_folds = 5
    fold_ids = assign_patient_folds(dev_pats, n_folds=n_folds, seed=42)
    oof_logits = np.zeros((len(y_dev), len(LABELS)), dtype=np.float32)
    fold_summaries: list[dict] = []

    for fold in range(n_folds):
        val_mask = fold_ids == fold
        tr_mask = ~val_mask
        tr_pats = set(np.array(dev_pats)[tr_mask].tolist())
        va_pats = set(np.array(dev_pats)[val_mask].tolist())
        assert not (tr_pats & va_pats), f"Fold {fold} patient leakage!"

        fold_model, losses = train_classifier(
            X_dev[tr_mask], y_dev[tr_mask], embed_dim=embed_dim, epochs=epochs, lr=1e-3
        )
        with torch.no_grad():
            val_logits = fold_model(torch.tensor(X_dev[val_mask], dtype=torch.float32)).numpy()
        oof_logits[val_mask] = val_logits

        t_fold = float(TemperatureScaler().fit(val_logits, y_dev[val_mask]))
        f_raw = prob_metrics(softmax_np(val_logits, temperature=1.0), y_dev[val_mask])
        f_cal = prob_metrics(softmax_np(val_logits, temperature=t_fold), y_dev[val_mask])
        f_cnt = dict(zip(LABELS, [int(c) for c in np.bincount(y_dev[val_mask], minlength=len(LABELS))]))
        fold_summaries.append({
            "fold": fold, "val_patients": len(va_pats), "val_rows": int(val_mask.sum()),
            "val_class_counts": f_cnt, "train_loss_last": round(float(losses[-1]), 4),
            "fold_T": round(t_fold, 4), "raw_nll": round(f_raw["nll"], 4),
            "raw_ece": round(f_raw["ece_10bin"], 4), "cal_nll": round(f_cal["nll"], 4),
            "cal_ece": round(f_cal["ece_10bin"], 4),
        })
        print(f"  Fold {fold}: pats={len(va_pats)}, n={int(val_mask.sum())}, T_k={t_fold:.4f}, NLL {f_raw['nll']:.4f}->{f_cal['nll']:.4f}, ECE {f_raw['ece_10bin']:.4f}->{f_cal['ece_10bin']:.4f}")

    t_oof = float(TemperatureScaler().fit(oof_logits, y_dev))
    assert np.isfinite(t_oof) and t_oof > 0.0, f"Invalid T_oof: {t_oof}"

    oof_raw_p = softmax_np(oof_logits, temperature=1.0)
    oof_cal_p = softmax_np(oof_logits, temperature=t_oof)
    oof_raw_pm, oof_cal_pm = prob_metrics(oof_raw_p, y_dev), prob_metrics(oof_cal_p, y_dev)
    _, oof_raw_dec = decision_summary(oof_raw_p, y_dev, labels, t_met, t_nm)
    _, oof_cal_dec = decision_summary(oof_cal_p, y_dev, labels, t_met, t_nm)

    with torch.no_grad():
        test_logits = v2_model(torch.tensor(X_test, dtype=torch.float32)).numpy()
    raw_p = softmax_np(test_logits, temperature=1.0)
    cal_p = softmax_np(test_logits, temperature=t_oof)
    raw_pm, cal_pm = prob_metrics(raw_p, y_test), prob_metrics(cal_p, y_test)
    raw_arr, raw_dec = decision_summary(raw_p, y_test, labels, t_met, t_nm)
    cal_arr, cal_dec = decision_summary(cal_p, y_test, labels, t_met, t_nm)

    pat_to_idx: dict[str, list[int]] = {}
    for i, p in enumerate(test_pats):
        pat_to_idx.setdefault(p, []).append(i)
    pat_arrays = [np.array(pat_to_idx[p], dtype=np.int64) for p in sorted(pat_to_idx)]
    rng = np.random.default_rng(42)
    n_boot = 2000
    keys = (*raw_pm.keys(), "macro_f1", "accuracy", "false_met_rate", "selective_coverage", "abstention_rate", "selective_accuracy")
    b_raw, b_cal, b_d = ({k: [] for k in keys} for _ in range(3))

    for _ in range(n_boot):
        idx = np.concatenate([pat_arrays[j] for j in rng.integers(0, len(pat_arrays), size=len(pat_arrays))])
        yb = y_test[idx]
        rpm, cpm = prob_metrics(raw_p[idx], yb), prob_metrics(cal_p[idx], yb)
        rdm = fast_metrics(yb, raw_arr[idx], idx_nm, idx_unk, idx_met)
        cdm = fast_metrics(yb, cal_arr[idx], idx_nm, idx_unk, idx_met)
        rdm["abstention_rate"] = 1.0 - rdm["selective_coverage"]
        cdm["abstention_rate"] = 1.0 - cdm["selective_coverage"]
        for k in keys:
            rv = rpm[k] if k in rpm else rdm[k]
            cv = cpm[k] if k in cpm else cdm[k]
            b_raw[k].append(rv); b_cal[k].append(cv); b_d[k].append(cv - rv)

    raw_bins, cal_bins = reliability_bins(raw_p, y_test, 10), reliability_bins(cal_p, y_test, 10)
    raw_curve, cal_curve = coverage_risk_points(raw_p, y_test, 20), coverage_risk_points(cal_p, y_test, 20)
    plotted = try_plot(raw_bins, cal_bins, raw_curve, cal_curve, raw_dec, cal_dec, t_oof, OUT_PNG)

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["mode", "temperature", "target_coverage", "k", "actual_coverage", "risk_error_rate", "selective_accuracy", "min_confidence"])
        for tag, temp, curve in (("raw", 1.0, raw_curve), ("oof_calibrated", round(t_oof, 4), cal_curve)):
            for pt in curve:
                w.writerow([tag, temp, pt["target_coverage"], pt["k"], pt["actual_coverage"], pt["risk_error_rate"], pt["selective_accuracy"], pt["min_confidence"]])

    fold_temps = [fs["fold_T"] for fs in fold_summaries]
    payload = {
        "evaluation_status": "post_hoc_calibration_audit_dev_only_fit",
        "note": "T_oof was fitted strictly on 5-fold patient-grouped OOF logits inside trialgpt_dev. test_LOCKED was already viewed during the earlier in-sample T=0.3970 audit and is reported here as a post-hoc audit.",
        "dev_rows": len(dev_df), "dev_dropped": dev_dropped, "dev_patients": len(set(dev_pats)),
        "test_rows": len(test_df), "test_dropped": test_dropped, "test_patients": len(pat_arrays),
        "patient_overlap_dev_test": len(overlap), "n_folds": n_folds, "epochs_per_fold": epochs,
        "dev_class_counts": dict(zip(LABELS, [int(c) for c in dev_counts])),
        "computed_class_weights": computed_weights, "ckpt_class_weights": ckpt_weights,
        "fold_summaries": fold_summaries, "fold_T_min_max": [round(min(fold_temps), 4), round(max(fold_temps), 4)],
        "fitted_oof_temperature": round(t_oof, 4), "thresholds": {"MET": t_met, "NOT_MET": t_nm},
        "bootstrap_resamples": n_boot,
        "oof_dev_metrics": {"raw_T_1": {**rdict(oof_raw_pm), **rdict(oof_raw_dec)}, "calibrated_T_oof": {**rdict(oof_cal_pm), **rdict(oof_cal_dec)}},
        "test_posthoc_raw_T_1": {**rdict(raw_pm), **rdict(raw_dec), "ci_95": {k: ci_95(v) for k, v in b_raw.items()}, "reliability_bins": raw_bins, "coverage_risk_curve": raw_curve},
        "test_posthoc_calibrated_T_oof": {**rdict(cal_pm), **rdict(cal_dec), "ci_95": {k: ci_95(v) for k, v in b_cal.items()}, "reliability_bins": cal_bins, "coverage_risk_curve": cal_curve},
        "paired_delta_calibrated_minus_raw": {
            k: {
                "point_delta": round(float((cal_pm[k] if k in cal_pm else cal_dec[k]) - (raw_pm[k] if k in raw_pm else raw_dec[k])), 4),
                "mean_boot_delta": round(float(np.mean(v)), 4),
                "ci_95": ci_95(v),
                "p_lt_0": round(float(np.mean(np.asarray(v) < 0.0)), 4),
            } for k, v in b_d.items()
        },
        "plot_saved": str(OUT_PNG) if plotted else None,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(f"\nPOOLED OOF T_oof={t_oof:.4f} (per-fold range: {min(fold_temps):.4f}..{max(fold_temps):.4f})")
    print(f"OOF DEV  NLL: {oof_raw_pm['nll']:.4f}->{oof_cal_pm['nll']:.4f} | ECE: {oof_raw_pm['ece_10bin']:.4f}->{oof_cal_pm['ece_10bin']:.4f} | Brier: {oof_raw_pm['brier']:.4f}->{oof_cal_pm['brier']:.4f}")
    print(f"TEST (post-hoc) NLL:   {raw_pm['nll']:.4f}->{cal_pm['nll']:.4f} (delta CI {payload['paired_delta_calibrated_minus_raw']['nll']['ci_95']})")
    print(f"TEST (post-hoc) ECE:   {raw_pm['ece_10bin']:.4f}->{cal_pm['ece_10bin']:.4f} (delta CI {payload['paired_delta_calibrated_minus_raw']['ece_10bin']['ci_95']})")
    print(f"TEST (post-hoc) Brier: {raw_pm['brier']:.4f}->{cal_pm['brier']:.4f} (delta CI {payload['paired_delta_calibrated_minus_raw']['brier']['ci_95']})")
    print(f"TEST (post-hoc) AURC:  {raw_pm['aurc']:.4f}->{cal_pm['aurc']:.4f} (delta CI {payload['paired_delta_calibrated_minus_raw']['aurc']['ci_95']})")
    print(f"TEST @ ({t_met}/{t_nm}) RAW: Macro-F1={raw_dec['macro_f1']:.4f}, False-MET={raw_dec['false_met_count']}/{raw_dec['non_met_total']} ({raw_dec['false_met_rate']:.4f}), Abstain={raw_dec['abstention_rate']:.4f}, SelAcc={raw_dec['selective_accuracy']:.4f}")
    print(f"TEST @ ({t_met}/{t_nm}) OOF: Macro-F1={cal_dec['macro_f1']:.4f}, False-MET={cal_dec['false_met_count']}/{cal_dec['non_met_total']} ({cal_dec['false_met_rate']:.4f}), Abstain={cal_dec['abstention_rate']:.4f}, SelAcc={cal_dec['selective_accuracy']:.4f}")
    print(f"Saved: {OUT_JSON}, {OUT_CSV}, plot={OUT_PNG if plotted else 'skipped'}")


if __name__ == "__main__":
    main()
