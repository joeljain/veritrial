"""Build calibrated CriterionEntailmentNet v2.1 checkpoint strictly from trialgpt_dev OOF."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scripts.calibrate_trialgpt_v2 import decision_summary, encode_split, filter_valid, prob_metrics
from scripts.eval_trialgpt_final import DEV_PATH, V2_CKPT, load_nli
from scripts.oof_calibrate_trialgpt_v2 import assign_patient_folds
from src.models.calibration import TemperatureScaler, softmax_np
from src.models.train_eligibility import LABELS, train_classifier
from src.retrieval.dense import make_encoder

V2_1_CKPT = Path("models/eligibility_classifier_v2_1.pt")


def select_oof_thresholds(
    probs: np.ndarray,
    y: np.ndarray,
    max_false_met: float = 0.015,
    min_not_met: float = 0.35,
) -> tuple[float, float, dict]:
    """Select (t_met, t_nm) strictly on OOF dev probabilities maximizing Macro-F1 under a False-MET cap."""
    candidates: list[tuple[float, float, float, float, dict]] = []
    for tm in np.round(np.arange(0.45, 0.96, 0.01), 2):
        for tn in np.round(np.arange(min_not_met, 0.71, 0.05), 2):
            _, d = decision_summary(probs, y, LABELS, float(tm), float(tn))
            if d["false_met_rate"] <= max_false_met:
                candidates.append((d["macro_f1"], -d["false_met_rate"], float(tm), float(tn), d))
    if not candidates:
        raise RuntimeError(f"No threshold pair satisfies False-MET <= {max_false_met:.4f}")
    candidates.sort(key=lambda r: (r[0], r[1], -r[2], -r[3]), reverse=True)
    _, _, tm, tn, summary = candidates[0]
    return tm, tn, summary


def build_v2_1(
    source_ckpt: Path = V2_CKPT,
    out_ckpt: Path = V2_1_CKPT,
    max_false_met: float = 0.015,
    n_folds: int = 5,
    seed: int = 42,
) -> dict:
    """Create weights_only-safe v2.1 checkpoint using v2 weights + dev OOF temperature & thresholds."""
    dev_df, dropped = filter_valid(pd.read_parquet(DEV_PATH))
    enc = make_encoder()
    _, ckpt = load_nli(source_ckpt)
    l2i = {lbl: i for i, lbl in enumerate(LABELS)}

    X_dev, y_str, pats = encode_split(dev_df, enc)
    y_dev = np.array([l2i[y] for y in y_str], dtype=np.int64)
    folds = assign_patient_folds(pats, n_folds=n_folds, seed=seed)

    oof_logits = np.zeros((len(y_dev), len(LABELS)), dtype=np.float32)
    for k in range(n_folds):
        va = folds == k
        model_k, _ = train_classifier(
            X_dev[~va],
            y_dev[~va],
            embed_dim=int(ckpt["embed_dim"]),
            epochs=int(ckpt.get("epochs", 18)),
            lr=1e-3,
        )
        with torch.no_grad():
            oof_logits[va] = model_k(torch.tensor(X_dev[va], dtype=torch.float32)).numpy()

    t_oof = float(TemperatureScaler().fit(oof_logits, y_dev))
    probs_raw = softmax_np(oof_logits, temperature=1.0)
    probs_cal = softmax_np(oof_logits, temperature=t_oof)

    t_met, t_nm, cal_dec = select_oof_thresholds(probs_cal, y_dev, max_false_met=max_false_met)
    _, raw_dec = decision_summary(probs_raw, y_dev, LABELS, 0.85, 0.40)

    new_ckpt = {
        "state_dict": ckpt["state_dict"],
        "embed_dim": int(ckpt["embed_dim"]),
        "labels": [str(x) for x in ckpt.get("labels", LABELS)],
        "epochs": int(ckpt.get("epochs", 18)),
        "temperature": float(round(t_oof, 6)),
        "thresholds": {"MET": float(t_met), "NOT_MET": float(t_nm)},
        "version": "v2.1",
        "source_checkpoint": source_ckpt.name,
        "calibration_method": f"{n_folds}fold_patient_oof_trialgpt_dev",
        "max_false_met_cap": float(max_false_met),
    }
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(new_ckpt, out_ckpt)

    return {
        "out_ckpt": str(out_ckpt),
        "dev_rows": int(len(y_dev)),
        "dropped_rows": int(dropped),
        "temperature": new_ckpt["temperature"],
        "thresholds": new_ckpt["thresholds"],
        "oof_dev_raw": {**prob_metrics(probs_raw, y_dev), **raw_dec},
        "oof_dev_calibrated": {**prob_metrics(probs_cal, y_dev), **cal_dec},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-false-met", type=float, default=0.015)
    parser.add_argument("--out", type=Path, default=V2_1_CKPT)
    args = parser.parse_args()
    summary = build_v2_1(out_ckpt=args.out, max_false_met=args.max_false_met)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
