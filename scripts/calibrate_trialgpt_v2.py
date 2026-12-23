"""Step 1 (v1.1): Fit temperature T strictly on TrialGPT dev, evaluate once on locked test."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scripts.eval_trialgpt import map_label
from scripts.eval_trialgpt_final import (
    DEV_PATH,
    TEST_PATH,
    V2_CKPT,
    apply_asymmetric,
    ci_95,
    fast_metrics,
    load_nli,
)
from src.models.calibration import (
    TemperatureScaler,
    brier_score,
    expected_calibration_error,
    softmax_np,
)
from src.models.train_eligibility import LABELS, pair_interaction_features
from src.retrieval.dense import make_encoder
from src.service.pipeline import _encode_batch

OUT_JSON = Path("artifacts/trialgpt_v2_calibration_results.json")
OUT_CSV = Path("artifacts/trialgpt_v2_coverage_risk.csv")
OUT_PNG = Path("artifacts/trialgpt_v2_calibration_and_risk.png")


def filter_valid(df_raw: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    required = ["patient_id", "note", "criterion_type", "criterion_text", "expert_eligibility"]
    mask = pd.Series(True, index=df_raw.index)
    for col in required:
        mask &= df_raw[col].notna()
    mask &= df_raw["note"].map(lambda x: isinstance(x, str) and bool(x.strip()))
    mask &= df_raw["criterion_text"].map(lambda x: isinstance(x, str) and bool(x.strip()))
    return df_raw[mask].reset_index(drop=True), int((~mask).sum())


def encode_split(df: pd.DataFrame, encoder) -> tuple[np.ndarray, list[str], list[str]]:
    notes = [str(v).strip() for v in df["note"].tolist()]
    kinds = [str(v).strip().lower() for v in df["criterion_type"].tolist()]
    criteria = [str(v).strip() for v in df["criterion_text"].tolist()]
    patients = [str(v) for v in df["patient_id"].tolist()]
    y_true = [map_label(v) for v in df["expert_eligibility"].tolist()]

    unique_notes = sorted(set(notes))
    note_vecs = dict(zip(unique_notes, _encode_batch(encoder, unique_notes)))
    crit_vecs = _encode_batch(encoder, criteria)
    u = np.stack([note_vecs[n] for n in notes])
    extra = np.stack(
        [pair_interaction_features(n, k, c) for n, k, c in zip(notes, kinds, criteria)]
    )
    X = np.concatenate([u, crit_vecs, np.abs(u - crit_vecs), u * crit_vecs, extra], axis=1)
    return X.astype(np.float32), y_true, patients


def nll_score(probs: np.ndarray, y_idx: np.ndarray) -> float:
    p = np.clip(probs[np.arange(len(y_idx)), y_idx], 1e-12, 1.0)
    return float(-np.mean(np.log(p)))


def aurc_score(probs: np.ndarray, y_idx: np.ndarray) -> float:
    conf = probs.max(axis=1)
    errs = (probs.argmax(axis=1) != y_idx).astype(np.float64)
    order = np.argsort(-conf, kind="mergesort")
    cum_risk = np.cumsum(errs[order]) / np.arange(1, len(y_idx) + 1)
    return float(cum_risk.mean())


def reliability_bins(probs: np.ndarray, y_idx: np.ndarray, n_bins: int = 10) -> list[dict]:
    conf = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == y_idx).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        mask = (conf >= lo) & (conf <= hi) if i == 0 else (conf > lo) & (conf <= hi)
        cnt = int(mask.sum())
        rows.append(
            {
                "bin_low": round(lo, 2),
                "bin_high": round(hi, 2),
                "count": cnt,
                "mean_conf": round(float(conf[mask].mean()), 4) if cnt else None,
                "mean_acc": round(float(correct[mask].mean()), 4) if cnt else None,
            }
        )
    return rows


def coverage_risk_points(probs: np.ndarray, y_idx: np.ndarray, steps: int = 20) -> list[dict]:
    conf = probs.max(axis=1)
    errs = (probs.argmax(axis=1) != y_idx).astype(np.float64)
    order = np.argsort(-conf, kind="mergesort")
    sorted_conf = conf[order]
    sorted_errs = errs[order]
    cum_errs = np.cumsum(sorted_errs)
    n = len(y_idx)
    points = []
    for cov in np.linspace(1.0 / steps, 1.0, steps):
        k = max(1, int(round(float(cov) * n)))
        risk = float(cum_errs[k - 1] / k)
        points.append(
            {
                "target_coverage": round(float(cov), 2),
                "k": k,
                "actual_coverage": round(k / n, 4),
                "risk_error_rate": round(risk, 4),
                "selective_accuracy": round(1.0 - risk, 4),
                "min_confidence": round(float(sorted_conf[k - 1]), 4),
            }
        )
    return points


def prob_metrics(probs: np.ndarray, y_idx: np.ndarray) -> dict[str, float]:
    return {
        "ece_10bin": expected_calibration_error(probs, y_idx, n_bins=10),
        "brier": brier_score(probs, y_idx),
        "nll": nll_score(probs, y_idx),
        "aurc": aurc_score(probs, y_idx),
    }


def decision_summary(
    probs: np.ndarray,
    y_idx: np.ndarray,
    labels: list[str],
    t_met: float,
    t_nm: float,
) -> tuple[np.ndarray, dict[str, float | int]]:
    l2i = {l: i for i, l in enumerate(labels)}
    idx_nm, idx_unk, idx_met = l2i["NOT_MET"], l2i["UNKNOWN"], l2i["MET"]
    preds = apply_asymmetric(probs, labels, t_met=t_met, t_nm=t_nm)
    p_arr = np.array([l2i[v] for v in preds], dtype=np.int64)
    m = fast_metrics(y_idx, p_arr, idx_nm, idx_unk, idx_met)
    non_met = y_idx != idx_met
    m["false_met_count"] = int((p_arr[non_met] == idx_met).sum())
    m["non_met_total"] = int(non_met.sum())
    m["abstention_rate"] = float((p_arr == idx_unk).mean())
    return p_arr, m


def try_plot(
    raw_bins: list[dict],
    cal_bins: list[dict],
    raw_curve: list[dict],
    cal_curve: list[dict],
    raw_op: dict,
    cal_op: dict,
    temp_dev: float,
    out_path: Path,
) -> bool:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), dpi=160)

    # Panel A: Reliability diagram
    ax = axes[0]
    ax.plot([0, 1], [0, 1], "--", color="#666666", linewidth=1, label="Perfect calibration")
    rx = [b["mean_conf"] for b in raw_bins if b["count"] > 0]
    ry = [b["mean_acc"] for b in raw_bins if b["count"] > 0]
    cx = [b["mean_conf"] for b in cal_bins if b["count"] > 0]
    cy = [b["mean_acc"] for b in cal_bins if b["count"] > 0]
    ax.plot(rx, ry, "o-", color="#c0392b", label="Raw (T=1.00)")
    ax.plot(cx, cy, "s-", color="#1f6feb", label=f"Calibrated (T={temp_dev:.2f})")
    ax.set_xlabel("Mean top-1 confidence")
    ax.set_ylabel("Empirical accuracy")
    ax.set_title("Reliability Diagram (TrialGPT test_LOCKED)")
    ax.set_xlim(0.3, 1.02)
    ax.set_ylim(0.2, 1.02)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    # Panel B: Risk-coverage curve
    ax = axes[1]
    rc_x = [p["actual_coverage"] for p in raw_curve]
    rc_y = [p["risk_error_rate"] for p in raw_curve]
    cc_x = [p["actual_coverage"] for p in cal_curve]
    cc_y = [p["risk_error_rate"] for p in cal_curve]
    ax.plot(rc_x, rc_y, "o-", markersize=3.5, color="#c0392b", label="Raw (T=1.00)")
    ax.plot(cc_x, cc_y, "s-", markersize=3.5, color="#1f6feb", label=f"Calibrated (T={temp_dev:.2f})")
    ax.scatter(
        [raw_op["selective_coverage"]],
        [1.0 - raw_op["selective_accuracy"]],
        marker="D",
        s=65,
        color="#c0392b",
        edgecolor="black",
        zorder=5,
        label="Raw @ (0.85/0.40)",
    )
    ax.scatter(
        [cal_op["selective_coverage"]],
        [1.0 - cal_op["selective_accuracy"]],
        marker="D",
        s=65,
        color="#1f6feb",
        edgecolor="black",
        zorder=5,
        label="Cal @ (0.85/0.40)",
    )
    ax.set_xlabel("Coverage (non-abstained fraction)")
    ax.set_ylabel("Risk (1 - selective accuracy)")
    ax.set_title("Risk-Coverage Curve (TrialGPT test_LOCKED)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return True


def main() -> None:
    dev_raw = pd.read_parquet(DEV_PATH)
    test_raw = pd.read_parquet(TEST_PATH)
    dev_df, dev_dropped = filter_valid(dev_raw)
    test_df, test_dropped = filter_valid(test_raw)

    overlap = set(dev_df["patient_id"].astype(str)) & set(test_df["patient_id"].astype(str))
    assert not overlap, f"Patient leakage detected: {sorted(overlap)[:5]}"

    encoder = make_encoder()
    model, ckpt = load_nli(V2_CKPT)
    labels = list(ckpt.get("labels", LABELS))
    l2i = {l: i for i, l in enumerate(labels)}
    idx_nm, idx_unk, idx_met = l2i["NOT_MET"], l2i["UNKNOWN"], l2i["MET"]
    thr = ckpt.get("thresholds", {"MET": 0.85, "NOT_MET": 0.40})
    t_met, t_nm = float(thr["MET"]), float(thr["NOT_MET"])

    X_dev, y_dev_str, dev_pats = encode_split(dev_df, encoder)
    X_test, y_test_str, test_pats = encode_split(test_df, encoder)
    y_dev = np.array([l2i[y] for y in y_dev_str], dtype=np.int64)
    y_test = np.array([l2i[y] for y in y_test_str], dtype=np.int64)

    with torch.no_grad():
        dev_logits = model(torch.tensor(X_dev, dtype=torch.float32)).numpy()
        test_logits = model(torch.tensor(X_test, dtype=torch.float32)).numpy()

    # Fit temperature strictly on dev split
    scaler = TemperatureScaler()
    t_dev = float(scaler.fit(dev_logits, y_dev))
    assert np.isfinite(t_dev) and t_dev > 0.0, f"Invalid fitted temperature: {t_dev}"

    dev_raw_probs = softmax_np(dev_logits, temperature=1.0)
    dev_cal_probs = softmax_np(dev_logits, temperature=t_dev)
    dev_raw_pm = prob_metrics(dev_raw_probs, y_dev)
    dev_cal_pm = prob_metrics(dev_cal_probs, y_dev)

    # Evaluate once on locked test split
    raw_probs = softmax_np(test_logits, temperature=1.0)
    cal_probs = softmax_np(test_logits, temperature=t_dev)
    raw_pm = prob_metrics(raw_probs, y_test)
    cal_pm = prob_metrics(cal_probs, y_test)

    raw_p_arr, raw_dec = decision_summary(raw_probs, y_test, labels, t_met, t_nm)
    cal_p_arr, cal_dec = decision_summary(cal_probs, y_test, labels, t_met, t_nm)

    # 2000-resample patient-cluster bootstrap CIs (same seed=42 convention)
    pat_to_idx: dict[str, list[int]] = {}
    for i, p in enumerate(test_pats):
        pat_to_idx.setdefault(p, []).append(i)
    pat_arrays = [np.array(pat_to_idx[p], dtype=np.int64) for p in sorted(pat_to_idx)]
    rng = np.random.default_rng(42)
    n_boot = 2000

    boot_raw: dict[str, list[float]] = {k: [] for k in (*raw_pm.keys(), "macro_f1", "accuracy", "false_met_rate", "selective_coverage", "abstention_rate", "selective_accuracy")}
    boot_cal: dict[str, list[float]] = {k: [] for k in boot_raw}
    boot_delta: dict[str, list[float]] = {k: [] for k in boot_raw}

    for _ in range(n_boot):
        idx = np.concatenate([pat_arrays[j] for j in rng.integers(0, len(pat_arrays), size=len(pat_arrays))])
        yb = y_test[idx]
        r_pm = prob_metrics(raw_probs[idx], yb)
        c_pm = prob_metrics(cal_probs[idx], yb)
        r_dm = fast_metrics(yb, raw_p_arr[idx], idx_nm, idx_unk, idx_met)
        c_dm = fast_metrics(yb, cal_p_arr[idx], idx_nm, idx_unk, idx_met)
        r_dm["abstention_rate"] = 1.0 - r_dm["selective_coverage"]
        c_dm["abstention_rate"] = 1.0 - c_dm["selective_coverage"]
        for k in boot_raw:
            rv = r_pm[k] if k in r_pm else r_dm[k]
            cv = c_pm[k] if k in c_pm else c_dm[k]
            boot_raw[k].append(rv)
            boot_cal[k].append(cv)
            boot_delta[k].append(cv - rv)

    raw_bins = reliability_bins(raw_probs, y_test, n_bins=10)
    cal_bins = reliability_bins(cal_probs, y_test, n_bins=10)
    raw_curve = coverage_risk_points(raw_probs, y_test, steps=20)
    cal_curve = coverage_risk_points(cal_probs, y_test, steps=20)

    plotted = try_plot(raw_bins, cal_bins, raw_curve, cal_curve, raw_dec, cal_dec, t_dev, OUT_PNG)

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["mode", "temperature", "target_coverage", "k", "actual_coverage", "risk_error_rate", "selective_accuracy", "min_confidence"])
        for pt in raw_curve:
            w.writerow(["raw", 1.0, pt["target_coverage"], pt["k"], pt["actual_coverage"], pt["risk_error_rate"], pt["selective_accuracy"], pt["min_confidence"]])
        for pt in cal_curve:
            w.writerow(["calibrated", round(t_dev, 4), pt["target_coverage"], pt["k"], pt["actual_coverage"], pt["risk_error_rate"], pt["selective_accuracy"], pt["min_confidence"]])

    def round_dict(d: dict) -> dict:
        return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()}

    payload = {
        "dev_rows": len(dev_df),
        "dev_dropped": dev_dropped,
        "dev_patients": len(set(dev_pats)),
        "test_rows": len(test_df),
        "test_dropped": test_dropped,
        "test_patients": len(pat_arrays),
        "patient_overlap_dev_test": len(overlap),
        "ckpt_temperature": float(ckpt.get("temperature", 1.0)),
        "fitted_dev_temperature": round(t_dev, 4),
        "thresholds": {"MET": t_met, "NOT_MET": t_nm},
        "bootstrap_resamples": n_boot,
        "dev_metrics": {
            "raw_T_1": round_dict(dev_raw_pm),
            "calibrated_T_dev": round_dict(dev_cal_pm),
        },
        "test_locked_raw_T_1": {
            **round_dict(raw_pm),
            **round_dict(raw_dec),
            "ci_95": {k: ci_95(v) for k, v in boot_raw.items()},
            "reliability_bins": raw_bins,
            "coverage_risk_curve": raw_curve,
        },
        "test_locked_calibrated_T_dev": {
            **round_dict(cal_pm),
            **round_dict(cal_dec),
            "ci_95": {k: ci_95(v) for k, v in boot_cal.items()},
            "reliability_bins": cal_bins,
            "coverage_risk_curve": cal_curve,
        },
        "paired_delta_calibrated_minus_raw": {
            k: {
                "delta": round(float(np.mean(v)), 4),
                "point_delta": round(
                    (cal_pm[k] if k in cal_pm else float(cal_dec[k]))
                    - (raw_pm[k] if k in raw_pm else float(raw_dec[k])),
                    4,
                ),
                "ci_95": ci_95(v),
                "p_lt_0": round(float(np.mean(np.asarray(v) < 0.0)), 4),
            }
            for k, v in boot_delta.items()
        },
        "plot_saved": str(OUT_PNG) if plotted else None,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(f"DEV: n={len(dev_df)}, patients={len(set(dev_pats))}, overlap_with_test={len(overlap)}")
    print(f"FITTED T_dev={t_dev:.4f} (ckpt T={ckpt.get('temperature', 1.0)})")
    print(f"DEV  NLL: {dev_raw_pm['nll']:.4f} -> {dev_cal_pm['nll']:.4f} | ECE: {dev_raw_pm['ece_10bin']:.4f} -> {dev_cal_pm['ece_10bin']:.4f} | Brier: {dev_raw_pm['brier']:.4f} -> {dev_cal_pm['brier']:.4f}")
    print(f"TEST NLL: {raw_pm['nll']:.4f} -> {cal_pm['nll']:.4f} (delta CI {payload['paired_delta_calibrated_minus_raw']['nll']['ci_95']})")
    print(f"TEST ECE: {raw_pm['ece_10bin']:.4f} -> {cal_pm['ece_10bin']:.4f} (delta CI {payload['paired_delta_calibrated_minus_raw']['ece_10bin']['ci_95']})")
    print(f"TEST Brier: {raw_pm['brier']:.4f} -> {cal_pm['brier']:.4f} (delta CI {payload['paired_delta_calibrated_minus_raw']['brier']['ci_95']})")
    print(f"TEST AURC: {raw_pm['aurc']:.4f} -> {cal_pm['aurc']:.4f} (delta CI {payload['paired_delta_calibrated_minus_raw']['aurc']['ci_95']})")
    print(f"TEST @ ({t_met}/{t_nm}) RAW: Macro-F1={raw_dec['macro_f1']:.4f}, False-MET={raw_dec['false_met_count']}/{raw_dec['non_met_total']} ({raw_dec['false_met_rate']:.4f}), Abstain={raw_dec['abstention_rate']:.4f}, SelAcc={raw_dec['selective_accuracy']:.4f}")
    print(f"TEST @ ({t_met}/{t_nm}) CAL: Macro-F1={cal_dec['macro_f1']:.4f}, False-MET={cal_dec['false_met_count']}/{cal_dec['non_met_total']} ({cal_dec['false_met_rate']:.4f}), Abstain={cal_dec['abstention_rate']:.4f}, SelAcc={cal_dec['selective_accuracy']:.4f}")
    print(f"Saved: {OUT_JSON}, {OUT_CSV}, plot={OUT_PNG if plotted else 'skipped (matplotlib not installed)'}")


if __name__ == "__main__":
    main()
