"""Evaluate VeriTrial (NLI-only & Neurosymbolic) vs GPT-4 on TrialGPT-Criterion-Annotations."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.eligibility.rule_engine import evaluate_criterion_rule, extract_clinical_facts
from src.models.calibration import apply_abstention, softmax_np
from src.models.train_eligibility import LABELS, CriterionEntailmentNet, pair_interaction_features
from src.retrieval.dense import make_encoder
from src.service.pipeline import ELIGIBILITY_CKPT, _encode_batch

LABEL_MAP = {
    "included": "MET",
    "excluded": "MET",
    "not included": "NOT_MET",
    "not excluded": "NOT_MET",
    "not enough information": "UNKNOWN",
    "not applicable": "UNKNOWN",
}


def map_label(raw: str) -> str:
    return LABEL_MAP.get(str(raw).strip().lower(), "UNKNOWN")


def macro_f1(y_true: list[str], y_pred: list[str]) -> float:
    f1s: list[float] = []
    for cls in LABELS:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == cls and p == cls)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != cls and p == cls)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == cls and p != cls)
        denom = 2 * tp + fp + fn
        f1s.append((2 * tp / denom) if denom > 0 else 0.0)
    return round(float(np.mean(f1s)), 4)


def per_class_f1(y_true: list[str], y_pred: list[str]) -> dict[str, float]:
    out: dict[str, float] = {}
    for cls in LABELS:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == cls and p == cls)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != cls and p == cls)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == cls and p != cls)
        denom = 2 * tp + fp + fn
        out[cls] = round((2 * tp / denom) if denom > 0 else 0.0, 4)
    return out


def summarize(y_true: list[str], y_pred: list[str], kinds: list[str]) -> dict[str, object]:
    n = len(y_true)
    acc = round(sum(t == p for t, p in zip(y_true, y_pred)) / n, 4)
    non_met = [(t, p) for t, p in zip(y_true, y_pred) if t != "MET"]
    false_met = round(sum(p == "MET" for _, p in non_met) / len(non_met), 4) if non_met else 0.0
    answered = [(t, p) for t, p in zip(y_true, y_pred) if p != "UNKNOWN"]
    cov = round(len(answered) / n, 4)
    sel_acc = round(sum(t == p for t, p in answered) / len(answered), 4) if answered else 0.0

    inc_idx = [i for i, k in enumerate(kinds) if k == "inclusion"]
    exc_idx = [i for i, k in enumerate(kinds) if k == "exclusion"]
    inc_acc = round(sum(y_true[i] == y_pred[i] for i in inc_idx) / len(inc_idx), 4) if inc_idx else 0.0
    exc_acc = round(sum(y_true[i] == y_pred[i] for i in exc_idx) / len(exc_idx), 4) if exc_idx else 0.0

    return {
        "n": n,
        "accuracy": acc,
        "macro_f1": macro_f1(y_true, y_pred),
        "per_class_f1": per_class_f1(y_true, y_pred),
        "false_met_rate": false_met,
        "selective_coverage": cov,
        "selective_accuracy": sel_acc,
        "inclusion_accuracy": inc_acc,
        "exclusion_accuracy": exc_acc,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    args = parser.parse_args()

    split_file = (
        Path("eval/trialgpt/trialgpt_dev.parquet")
        if args.split == "dev"
        else Path("eval/trialgpt/trialgpt_test_LOCKED.parquet")
    )
    df = pd.read_parquet(split_file)
    total_before_filter = len(df)
    valid_mask = (
        df["note"].notna()
        & df["criterion_type"].notna()
        & df["criterion_text"].notna()
        & df["expert_eligibility"].notna()
        & df["criterion_text"].map(lambda x: isinstance(x, str) and bool(x.strip()))
        & df["note"].map(lambda x: isinstance(x, str) and bool(x.strip()))
    )
    dropped_rows = int((~valid_mask).sum())
    df = df[valid_mask].reset_index(drop=True)

    notes = [str(v).strip() for v in df["note"].tolist()]
    kinds = [str(v).strip().lower() for v in df["criterion_type"].tolist()]
    criteria = [str(v).strip() for v in df["criterion_text"].tolist()]
    y_true = [map_label(v) for v in df["expert_eligibility"].tolist()]
    gpt4_preds = ["" if pd.isna(v) else map_label(v) for v in df["gpt4_eligibility"].tolist()]

    encoder = make_encoder()
    ckpt = torch.load(ELIGIBILITY_CKPT, map_location="cpu", weights_only=True)
    model = CriterionEntailmentNet(embed_dim=int(ckpt["embed_dim"]))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    temperature = float(ckpt["temperature"])
    labels = list(ckpt.get("labels", LABELS))

    t0 = time.perf_counter()
    unique_notes = sorted(set(notes))
    note_vecs = dict(zip(unique_notes, _encode_batch(encoder, unique_notes)))
    crit_vecs = _encode_batch(encoder, criteria)
    u = np.stack([note_vecs[n] for n in notes])
    extra = np.stack([pair_interaction_features(n, k, c) for n, k, c in zip(notes, kinds, criteria)])
    feats = np.concatenate([u, crit_vecs, np.abs(u - crit_vecs), u * crit_vecs, extra], axis=1).astype(np.float32)
    with torch.no_grad():
        logits = model(torch.tensor(feats, dtype=torch.float32)).numpy()
    base_probs = softmax_np(logits, temperature=temperature)
    nli_preds = apply_abstention(base_probs, labels, threshold=0.65)
    nli_ms = round((time.perf_counter() - t0) * 1000, 1)

    t1 = time.perf_counter()
    facts_cache = {n: extract_clinical_facts(n) for n in unique_notes}
    ns_preds: list[str] = []
    ns_sources: list[str] = []
    rule_hits = 0
    for i, (n, k, c) in enumerate(zip(notes, kinds, criteria)):
        dec = evaluate_criterion_rule(facts_cache[n], k, c)
        if dec is not None:
            rule_hits += 1
            ns_preds.append(dec.verdict)
            ns_sources.append("RULE_ENGINE")
        else:
            ns_preds.append(nli_preds[i])
            ns_sources.append("NLI_MODEL")
    rule_ms = round((time.perf_counter() - t1) * 1000, 1)

    report = {
        "split": args.split,
        "rows": len(df),
        "rows_before_null_filter": total_before_filter,
        "dropped_missing_rows": dropped_rows,
        "patients": int(df["patient_id"].nunique()),
        "gold_distribution": {cls: y_true.count(cls) for cls in LABELS},
        "neural_nli_only": {**summarize(y_true, nli_preds, kinds), "total_ms": nli_ms},
        "neurosymbolic_v0_5_baseline": {
            **summarize(y_true, ns_preds, kinds),
            "rule_engine_coverage": round(rule_hits / len(df), 4),
            "total_ms": round(nli_ms + rule_ms, 1),
        },
        "gpt4_reference": summarize(y_true, gpt4_preds, kinds),
    }

    out_json = Path(f"artifacts/trialgpt_{args.split}_baseline.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    err_path = Path(f"artifacts/trialgpt_{args.split}_errors.jsonl")
    with err_path.open("w", encoding="utf-8") as f:
        for i in range(len(df)):
            if ns_preds[i] != y_true[i]:
                f.write(
                    json.dumps(
                        {
                            "annotation_id": int(df.iloc[i]["annotation_id"]),
                            "patient_id": str(df.iloc[i]["patient_id"]),
                            "kind": kinds[i],
                            "gold": y_true[i],
                            "pred": ns_preds[i],
                            "source": ns_sources[i],
                            "gpt4": gpt4_preds[i],
                            "criterion_text": criteria[i][:220],
                        }
                    )
                    + "\n"
                )

    print(json.dumps(report, indent=2))
    print(f"\nSaved errors to {err_path}")


if __name__ == "__main__":
    main()
