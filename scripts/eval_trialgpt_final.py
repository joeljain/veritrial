"""Step 7a: One-shot locked evaluation on TrialGPT test split with patient-cluster bootstrap CIs."""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scripts.eval_trialgpt import map_label, summarize
from src.eligibility.rule_engine import evaluate_criterion_rule, extract_clinical_facts
from src.models.calibration import apply_abstention, softmax_np
from src.models.train_eligibility import LABELS, CriterionEntailmentNet, pair_interaction_features
from src.retrieval.dense import make_encoder
from src.service.pipeline import ELIGIBILITY_CKPT, _encode_batch

V2_CKPT = Path("models/eligibility_classifier_v2.pt")
DEV_PATH = Path("eval/trialgpt/trialgpt_dev.parquet")
TEST_PATH = Path("eval/trialgpt/trialgpt_test_LOCKED.parquet")
OUT_JSON = Path("artifacts/trialgpt_test_LOCKED_results.json")
OUT_ERRS = Path("artifacts/trialgpt_test_LOCKED_errors.jsonl")


def apply_asymmetric(probs: np.ndarray, labels: list[str], t_met: float, t_nm: float) -> list[str]:
    idx_met = labels.index("MET")
    idx_nm = labels.index("NOT_MET")
    out: list[str] = []
    for prob in probs:
        am = int(prob.argmax())
        if am == idx_met and float(prob[idx_met]) < t_met:
            out.append("UNKNOWN")
        elif am == idx_nm and float(prob[idx_nm]) < t_nm:
            out.append("UNKNOWN")
        else:
            out.append(labels[am])
    return out


def ece_brier(probs: np.ndarray, y_idx: np.ndarray, n_bins: int = 10) -> dict[str, float]:
    y_onehot = np.eye(probs.shape[1], dtype=np.float64)[y_idx]
    brier = float(np.mean(np.sum((probs.astype(np.float64) - y_onehot) ** 2, axis=1)))
    conf = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == y_idx).astype(np.float64)
    ece = 0.0
    n = len(y_idx)
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        mask = (conf >= lo) & (conf <= hi) if b == 0 else (conf > lo) & (conf <= hi)
        if mask.any():
            ece += (float(mask.sum()) / n) * abs(float(correct[mask].mean()) - float(conf[mask].mean()))
    return {"ece_10bin": round(ece, 4), "brier": round(brier, 4)}


def fast_metrics(y_arr: np.ndarray, p_arr: np.ndarray, idx_nm: int, idx_unk: int, idx_met: int) -> dict[str, float]:
    acc = float((y_arr == p_arr).mean())
    f1s: list[float] = []
    for cls_i in (idx_nm, idx_unk, idx_met):
        tp = int(((y_arr == cls_i) & (p_arr == cls_i)).sum())
        fp = int(((y_arr != cls_i) & (p_arr == cls_i)).sum())
        fn = int(((y_arr == cls_i) & (p_arr != cls_i)).sum())
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    non_met = y_arr != idx_met
    false_met = float((p_arr[non_met] == idx_met).mean()) if non_met.any() else 0.0
    ans = p_arr != idx_unk
    cov = float(ans.mean())
    sel_acc = float((y_arr[ans] == p_arr[ans]).mean()) if ans.any() else 0.0
    return {
        "macro_f1": float(np.mean(f1s)),
        "accuracy": acc,
        "false_met_rate": false_met,
        "selective_coverage": cov,
        "selective_accuracy": sel_acc,
    }


def ci_95(vals: list[float]) -> list[float]:
    arr = np.asarray(vals, dtype=np.float64)
    return [round(float(np.percentile(arr, 2.5)), 4), round(float(np.percentile(arr, 97.5)), 4)]


def confusion_matrix(y_true: list[str], y_pred: list[str], labels: list[str]) -> dict[str, dict[str, int]]:
    cm = {t: {p: 0 for p in labels} for t in labels}
    for t, p in zip(y_true, y_pred):
        cm[t][p] = cm[t].get(p, 0) + 1
    return cm


def load_nli(ckpt_path: Path) -> tuple[CriterionEntailmentNet, dict]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model = CriterionEntailmentNet(embed_dim=int(ckpt["embed_dim"]))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--allow-rerun", action="store_true")
    parser.add_argument("--n-boot", type=int, default=2000)
    args = parser.parse_args()

    if OUT_JSON.exists() and not args.allow_rerun:
        raise SystemExit(
            f"Locked test result already exists at {OUT_JSON}. Pass --allow-rerun only for audit reproduction."
        )

    dev_df = pd.read_parquet(DEV_PATH)
    df_raw = pd.read_parquet(TEST_PATH)
    dev_pats = set(dev_df["patient_id"].astype(str))
    test_pats_raw = set(df_raw["patient_id"].astype(str))
    overlap = dev_pats & test_pats_raw
    assert not overlap, f"Patient leakage detected: {sorted(overlap)[:5]}"

    null_counts = df_raw[["note", "criterion_type", "criterion_text", "expert_eligibility", "gpt4_eligibility"]].isna().sum().to_dict()
    valid_mask = (
        df_raw["note"].notna()
        & df_raw["criterion_type"].notna()
        & df_raw["criterion_text"].notna()
        & df_raw["expert_eligibility"].notna()
        & df_raw["gpt4_eligibility"].notna()
        & df_raw["criterion_text"].map(lambda x: isinstance(x, str) and bool(x.strip()))
        & df_raw["note"].map(lambda x: isinstance(x, str) and bool(x.strip()))
    )
    dropped = int((~valid_mask).sum())
    df = df_raw[valid_mask].reset_index(drop=True)

    notes = [str(v).strip() for v in df["note"].tolist()]
    kinds = [str(v).strip().lower() for v in df["criterion_type"].tolist()]
    criteria = [str(v).strip() for v in df["criterion_text"].tolist()]
    patients = [str(v) for v in df["patient_id"].tolist()]
    y_true = [map_label(v) for v in df["expert_eligibility"].tolist()]
    raw_true = [str(v).strip().lower() for v in df["expert_eligibility"].tolist()]
    gpt4_preds = [map_label(v) for v in df["gpt4_eligibility"].tolist()]

    gpt4_exps = ["" if pd.isna(v) else str(v) for v in df["gpt4_explanation"].tolist()]
    approx_in_tokens = [round((len(n) + len(c)) / 4.0, 1) for n, c in zip(notes, criteria)]
    approx_out_tokens = [round(len(e) / 4.0, 1) for e in gpt4_exps]

    t_load = time.perf_counter()
    encoder = make_encoder()
    v05_model, v05_ckpt = load_nli(ELIGIBILITY_CKPT)
    v2_model, v2_ckpt = load_nli(V2_CKPT)
    load_ms = round((time.perf_counter() - t_load) * 1000, 1)

    labels = list(v2_ckpt.get("labels", LABELS))
    assert labels == list(v05_ckpt.get("labels", LABELS)), "Label order mismatch between checkpoints"
    label_to_idx = {l: i for i, l in enumerate(labels)}
    idx_nm, idx_unk, idx_met = label_to_idx["NOT_MET"], label_to_idx["UNKNOWN"], label_to_idx["MET"]

    t_enc = time.perf_counter()
    unique_notes = sorted(set(notes))
    note_vecs = dict(zip(unique_notes, _encode_batch(encoder, unique_notes)))
    crit_vecs = _encode_batch(encoder, criteria)
    u = np.stack([note_vecs[n] for n in notes])
    extra = np.stack([pair_interaction_features(n, k, c) for n, k, c in zip(notes, kinds, criteria)])
    X = np.concatenate([u, crit_vecs, np.abs(u - crit_vecs), u * crit_vecs, extra], axis=1).astype(np.float32)
    X_t = torch.tensor(X, dtype=torch.float32)
    encode_ms = round((time.perf_counter() - t_enc) * 1000, 1)

    t0 = time.perf_counter()
    with torch.no_grad():
        v05_logits = v05_model(X_t).numpy()
    v05_temp = float(v05_ckpt["temperature"])
    v05_probs = softmax_np(v05_logits, temperature=v05_temp)
    v05_nli_preds = apply_abstention(v05_probs, labels, threshold=0.65)
    v05_nli_ms = round((time.perf_counter() - t0) * 1000, 1)

    t1 = time.perf_counter()
    with torch.no_grad():
        v2_logits = v2_model(X_t).numpy()
    v2_temp = float(v2_ckpt.get("temperature", 1.0))
    v2_probs = softmax_np(v2_logits, temperature=v2_temp)
    v2_thr = v2_ckpt.get("thresholds", {"MET": 0.85, "NOT_MET": 0.40})
    t_met, t_nm = float(v2_thr["MET"]), float(v2_thr["NOT_MET"])
    v2_nli_preds = apply_asymmetric(v2_probs, labels, t_met=t_met, t_nm=t_nm)
    v2_nli_ms = round((time.perf_counter() - t1) * 1000, 1)

    t2 = time.perf_counter()
    facts_cache = {n: extract_clinical_facts(n) for n in unique_notes}
    v05_ns_preds: list[str] = []
    v05_rule_hits = 0
    for i, (n, k, c) in enumerate(zip(notes, kinds, criteria)):
        dec = evaluate_criterion_rule(facts_cache[n], k, c, use_abstention_guard=True)
        if dec is not None:
            v05_rule_hits += 1
            v05_ns_preds.append(dec.verdict)
        else:
            v05_ns_preds.append(v05_nli_preds[i])
    rule_on_ms = round((time.perf_counter() - t2) * 1000, 1)

    t3 = time.perf_counter()
    v2_ns_preds: list[str] = []
    v2_ns_sources: list[str] = []
    v2_rule_hits = 0
    v2_rule_non_unk = Counter()
    for i, (n, k, c) in enumerate(zip(notes, kinds, criteria)):
        dec = evaluate_criterion_rule(facts_cache[n], k, c, use_abstention_guard=False)
        if dec is not None:
            v2_rule_hits += 1
            v2_ns_preds.append(dec.verdict)
            v2_ns_sources.append(f"RULE:{dec.rule_id}")
            if dec.verdict != "UNKNOWN":
                v2_rule_non_unk["correct" if dec.verdict == y_true[i] else "wrong"] += 1
        else:
            v2_ns_preds.append(v2_nli_preds[i])
            v2_ns_sources.append("NLI_V2")
    rule_off_ms = round((time.perf_counter() - t3) * 1000, 1)

    variant_preds = {
        "v0_5_nli_only": v05_nli_preds,
        "v0_5_neurosymbolic_baseline": v05_ns_preds,
        "v2_nli_only": v2_nli_preds,
        "v2_hard_rules_plus_nli": v2_ns_preds,
        "gpt4_reference": gpt4_preds,
    }

    y_arr = np.array([label_to_idx[y] for y in y_true], dtype=np.int64)
    p_arrs = {k: np.array([label_to_idx[v] for v in preds], dtype=np.int64) for k, preds in variant_preds.items()}

    pat_to_idx: dict[str, list[int]] = {}
    for i, p in enumerate(patients):
        pat_to_idx.setdefault(p, []).append(i)
    unique_test_pats = sorted(pat_to_idx)
    pat_arrays = [np.array(pat_to_idx[p], dtype=np.int64) for p in unique_test_pats]

    rng = np.random.default_rng(42)
    boot_indices = [
        np.concatenate([pat_arrays[j] for j in rng.integers(0, len(pat_arrays), size=len(pat_arrays))])
        for _ in range(args.n_boot)
    ]

    metric_keys = ("macro_f1", "accuracy", "false_met_rate", "selective_coverage", "selective_accuracy")
    boot_store: dict[str, dict[str, list[float]]] = {
        name: {mk: [] for mk in metric_keys} for name in variant_preds
    }
    for bidx in boot_indices:
        yb = y_arr[bidx]
        for name, pa in p_arrs.items():
            m = fast_metrics(yb, pa[bidx], idx_nm, idx_unk, idx_met)
            for mk in metric_keys:
                boot_store[name][mk].append(m[mk])

    cis: dict[str, dict[str, list[float]]] = {
        name: {mk: ci_95(boot_store[name][mk]) for mk in metric_keys} for name in variant_preds
    }

    delta_pairs = [
        ("v2_hard_rules_plus_nli", "v0_5_neurosymbolic_baseline"),
        ("v2_hard_rules_plus_nli", "v2_nli_only"),
        ("v2_nli_only", "v0_5_nli_only"),
        ("gpt4_reference", "v2_hard_rules_plus_nli"),
    ]
    paired_deltas: dict[str, dict[str, object]] = {}
    for a, b in delta_pairs:
        key = f"{a}_minus_{b}"
        paired_deltas[key] = {}
        for mk in ("macro_f1", "accuracy", "false_met_rate", "selective_coverage"):
            diffs = [x - y for x, y in zip(boot_store[a][mk], boot_store[b][mk])]
            pt = round(
                fast_metrics(y_arr, p_arrs[a], idx_nm, idx_unk, idx_met)[mk]
                - fast_metrics(y_arr, p_arrs[b], idx_nm, idx_unk, idx_met)[mk],
                4,
            )
            paired_deltas[key][mk] = {
                "delta": pt,
                "ci_95": ci_95(diffs),
                "p_gt_0": round(float(np.mean(np.asarray(diffs) > 0.0)), 4),
            }

    keep_na = [i for i, rt in enumerate(raw_true) if rt != "not applicable"]
    y_no_na = [y_true[i] for i in keep_na]
    k_no_na = [kinds[i] for i in keep_na]

    report = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "split": "test_LOCKED",
        "rows_before_null_filter": len(df_raw),
        "dropped_missing_rows": dropped,
        "null_counts": {k: int(v) for k, v in null_counts.items()},
        "rows": len(df),
        "patients": len(unique_test_pats),
        "patient_overlap_with_dev": 0,
        "bootstrap_resamples": args.n_boot,
        "gold_distribution": {cls: y_true.count(cls) for cls in LABELS},
        "v2_config": {"temperature": v2_temp, "t_met": t_met, "t_nm": t_nm, "use_abstention_guard": False},
        "latency_ms": {
            "model_load_once_ms": load_ms,
            "shared_encode_total_ms": encode_ms,
            "v0_5_nli_total_ms": round(encode_ms + v05_nli_ms, 1),
            "v0_5_ns_total_ms": round(encode_ms + v05_nli_ms + rule_on_ms, 1),
            "v2_nli_total_ms": round(encode_ms + v2_nli_ms, 1),
            "v2_ns_total_ms": round(encode_ms + v2_nli_ms + rule_off_ms, 1),
            "v2_ns_ms_per_criterion": round((encode_ms + v2_nli_ms + rule_off_ms) / len(df), 2),
            "v2_ns_ms_per_patient": round((encode_ms + v2_nli_ms + rule_off_ms) / len(unique_test_pats), 1),
        },
        "gpt4_approx_tokens_per_criterion": {
            "mean_input_tokens_est": round(float(np.mean(approx_in_tokens)), 1),
            "mean_output_tokens_est": round(float(np.mean(approx_out_tokens)), 1),
            "note": "Character-count heuristic (chars/4) from TrialGPT note+criterion_text and gpt4_explanation; API latency/dollar pricing not executed locally.",
        },
        "calibration_raw_probs": {
            "v0_5_nli": ece_brier(v05_probs, y_arr),
            "v2_nli": ece_brier(v2_probs, y_arr),
        },
        "results_all_rows": {
            name: {**summarize(y_true, preds, kinds), "ci_95": cis[name]}
            for name, preds in variant_preds.items()
        },
        "results_excl_not_applicable": {
            "n": len(keep_na),
            **{
                name: summarize(y_no_na, [preds[i] for i in keep_na], k_no_na)
                for name, preds in variant_preds.items()
            },
        },
        "paired_patient_cluster_deltas": paired_deltas,
        "rule_coverage": {
            "v0_5_guard_on": round(v05_rule_hits / len(df), 4),
            "v2_guard_off": round(v2_rule_hits / len(df), 4),
            "v2_non_unknown_rule_accuracy_counts": dict(v2_rule_non_unk),
        },
        "confusion_matrices": {
            name: confusion_matrix(y_true, preds, list(LABELS))
            for name, preds in variant_preds.items()
        },
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    with OUT_ERRS.open("w", encoding="utf-8") as f:
        for i in range(len(df)):
            if v2_ns_preds[i] != y_true[i]:
                f.write(
                    json.dumps(
                        {
                            "annotation_id": int(df.iloc[i]["annotation_id"]),
                            "patient_id": patients[i],
                            "kind": kinds[i],
                            "gold": y_true[i],
                            "raw_gold": raw_true[i],
                            "pred": v2_ns_preds[i],
                            "source": v2_ns_sources[i],
                            "gpt4": gpt4_preds[i],
                            "criterion_text": criteria[i][:220],
                        }
                    )
                    + "\n"
                )

    print("=== LOCKED TEST SUMMARY (n=" + str(len(df)) + ", patients=" + str(len(unique_test_pats)) + ", patient_overlap=0) ===")
    print("variant                     | Macro-F1 (95% CI)       | Acc   | False-MET (95% CI)     | Cov   | Sel-Acc")
    for name in variant_preds:
        r = report["results_all_rows"][name]
        c = r["ci_95"]
        print(
            f"{name:27s} | {r['macro_f1']:.4f} [{c['macro_f1'][0]:.3f},{c['macro_f1'][1]:.3f}] "
            f"| {r['accuracy']:.3f} | {r['false_met_rate']:.4f} [{c['false_met_rate'][0]:.3f},{c['false_met_rate'][1]:.3f}] "
            f"| {r['selective_coverage']:.3f} | {r['selective_accuracy']:.3f}"
        )

    print("\n=== PAIRED PATIENT-CLUSTER BOOTSTRAP DELTAS (Macro-F1 & False-MET) ===")
    for k, d in paired_deltas.items():
        mf = d["macro_f1"]
        fm = d["false_met_rate"]
        print(f"  {k}:")
        print(f"    macro_f1:       {mf['delta']:+.4f} CI95={mf['ci_95']} p(>0)={mf['p_gt_0']}")
        print(f"    false_met_rate: {fm['delta']:+.4f} CI95={fm['ci_95']} p(>0)={fm['p_gt_0']}")

    print("\n=== CALIBRATION & LATENCY ===")
    print("Calibration (raw probs):", json.dumps(report["calibration_raw_probs"]))
    print("Rule coverage:", json.dumps(report["rule_coverage"]))
    print("Latency (ms):", json.dumps(report["latency_ms"]))
    print("GPT-4 token estimate:", json.dumps(report["gpt4_approx_tokens_per_criterion"]))

    print("\n=== EXCLUDING 'not applicable' SLICE (n=" + str(len(keep_na)) + ") ===")
    for name in variant_preds:
        r = report["results_excl_not_applicable"][name]
        print(f"  {name:27s}: macro_f1={r['macro_f1']:.4f} acc={r['accuracy']:.3f} false_met={r['false_met_rate']:.4f} cov={r['selective_coverage']:.3f}")

    print(f"\nSaved full locked report to {OUT_JSON}")
    print(f"Saved locked error dump to {OUT_ERRS}")


if __name__ == "__main__":
    main()
