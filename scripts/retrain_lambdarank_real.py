"""Real train/val LightGBM LambdaRank retraining with hard-negative overrides."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

try:
    import lightgbm as lgb
except ImportError as exc:  # pragma: no cover
    raise SystemExit("lightgbm is required to run real retraining") from exc

from src.eval.calibration import calibrate_and_report


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def _sha256_file(path: Path) -> str | None:
    if not path.exists():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _extract_xy_groups(rows: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    excluded = {"query_id", "qid", "group_id", "nct_id", "trial_id", "doc_id", "label", "relevance", "y", "split", "source"}
    feature_keys = sorted({k for r in rows for k, v in r.items() if k not in excluded and isinstance(v, (int, float))})
    if not feature_keys:
        raise ValueError("No numeric feature columns found in dataset rows; inspect schema first.")

    groups_map: dict[str, list[dict[str, Any]]] = {}
    for idx, r in enumerate(rows):
        gid = str(r.get("query_id") or r.get("qid") or r.get("group_id") or f"q_{idx}")
        groups_map.setdefault(gid, []).append(r)

    X_list: list[list[float]] = []
    y_list: list[float] = []
    groups: list[int] = []
    for gid in sorted(groups_map.keys()):
        g_rows = groups_map[gid]
        groups.append(len(g_rows))
        for r in g_rows:
            X_list.append([float(r.get(k, 0.0) or 0.0) for k in feature_keys])
            raw_y = r.get("label", r.get("relevance", r.get("y", 0)))
            y_list.append(float(raw_y or 0.0))

    return (
        np.asarray(X_list, dtype=np.float64),
        np.asarray(y_list, dtype=np.float64),
        np.asarray(groups, dtype=np.int32),
        feature_keys,
    )


def _ndcg_at_k(rels: list[float], k: int = 10) -> float:
    gains = [(2.0**r - 1.0) / math.log2(i + 2.0) for i, r in enumerate(rels[:k])]
    ideal = sorted(rels, reverse=True)
    idcg = sum((2.0**r - 1.0) / math.log2(i + 2.0) for i, r in enumerate(ideal[:k]))
    return float(sum(gains) / idcg) if idcg > 0 else 0.0


def _mrr_at_k(rels: list[float], k: int = 10) -> float:
    for i, r in enumerate(rels[:k], start=1):
        if r > 0:
            return 1.0 / i
    return 0.0


def _recall_at_k(rels: list[float], k: int = 10) -> float:
    total_pos = sum(1 for r in rels if r > 0)
    if total_pos == 0:
        return 0.0
    return float(sum(1 for r in rels[:k] if r > 0) / total_pos)


def _eval_grouped(scores: np.ndarray, y: np.ndarray, groups: np.ndarray, k: int = 10) -> dict[str, float]:
    ndcgs, mrrs, recalls = [], [], []
    probs_all, labels_all = [], []
    offset = 0
    for g in groups:
        g_int = int(g)
        s = scores[offset : offset + g_int]
        t = y[offset : offset + g_int]
        offset += g_int
        order = np.argsort(-s)
        ordered_y = [float(t[i]) for i in order]
        ndcgs.append(_ndcg_at_k(ordered_y, k))
        mrrs.append(_mrr_at_k(ordered_y, k))
        recalls.append(_recall_at_k(ordered_y, k))

        p = 1.0 / (1.0 + np.exp(-np.clip(s, -20.0, 20.0)))
        probs_all.extend(float(v) for v in p)
        labels_all.extend(int(v > 0) for v in t)

    cal = calibrate_and_report(probs_all, labels_all)
    return {
        "ndcg_at_10": round(float(np.mean(ndcgs)), 6) if ndcgs else 0.0,
        "mrr": round(float(np.mean(mrrs)), 6) if mrrs else 0.0,
        "recall_at_10": round(float(np.mean(recalls)), 6) if recalls else 0.0,
        "ece": round(float(cal["ece_calibrated"]), 6),
        "brier": round(float(cal["brier_calibrated"]), 6),
        "temperature": round(float(cal["temperature"]), 4),
    }


def _fit_ranker(X: np.ndarray, y: np.ndarray, groups: np.ndarray, seed: int) -> lgb.LGBMRanker:
    y_int = np.clip(np.rint(y), 0, 3).astype(np.int32)
    model = lgb.LGBMRanker(
        objective="lambdarank",
        n_estimators=80,
        learning_rate=0.05,
        num_leaves=15,
        min_child_samples=1,
        random_state=seed,
        verbose=-1,
    )
    model.fit(X, y_int, group=groups.tolist())
    return model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-pairs", type=Path, required=True)
    parser.add_argument("--hard-negatives", type=Path, default=Path("artifacts/hard_negatives.jsonl"))
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("artifacts/real_retrain_report.json"))
    args = parser.parse_args()

    base_rows = _load_jsonl(args.train_pairs)
    if len(base_rows) < 10:
        raise SystemExit(f"Need at least 10 labeled rows in {args.train_pairs}; got {len(base_rows)}")

    # Split by query_id so validation groups never leak into training
    qids = sorted({str(r.get("query_id", "")) for r in base_rows})
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(qids))
    split_idx = max(1, int(len(qids) * (1.0 - args.val_fraction)))
    train_qids = {qids[i] for i in perm[:split_idx]}
    val_qids = {qids[i] for i in perm[split_idx:]}

    train_rows = [r for r in base_rows if str(r.get("query_id", "")) in train_qids]
    val_rows = [r for r in base_rows if str(r.get("query_id", "")) in val_qids]

    X_tr, y_tr, g_tr, feat_cols = _extract_xy_groups(train_rows)
    X_va, y_va, g_va, _ = _extract_xy_groups(val_rows)

    base_model = _fit_ranker(X_tr, y_tr, g_tr, seed=args.seed)
    before_metrics = _eval_grouped(base_model.predict(X_va), y_va, g_va)

    hard_rows = _load_jsonl(args.hard_negatives)
    hard_ncts = {str(r.get("nct_id", "")) for r in hard_rows if r.get("nct_id")}

    augmented_rows = list(train_rows)
    used_hard_negatives = 0
    for r in hard_rows:
        if any(k in r for k in feat_cols):
            row_copy = dict(r)
            row_copy.setdefault("label", 0)
            augmented_rows.append(row_copy)
            used_hard_negatives += 1

    # Also mark matching hard-negative NCT IDs in training pairs when present
    flagged_train_rows = 0
    for r in augmented_rows:
        if str(r.get("nct_id", "")) in hard_ncts and r.get("is_hard_negative_override") != 1.0:
            r["is_hard_negative_override"] = 1.0
            flagged_train_rows += 1

    X_aug, y_aug, g_aug, _ = _extract_xy_groups(augmented_rows)
    retrained_model = _fit_ranker(X_aug, y_aug, g_aug, seed=args.seed)
    after_metrics = _eval_grouped(retrained_model.predict(X_va), y_va, g_va)

    report = {
        "seed": args.seed,
        "val_fraction": args.val_fraction,
        "counts": {
            "train_queries": len(train_qids),
            "val_queries": len(val_qids),
            "train_rows": len(train_rows),
            "val_rows": len(val_rows),
            "hard_negatives_loaded": len(hard_rows),
            "hard_negatives_merged": used_hard_negatives,
            "train_rows_flagged_from_overrides": flagged_train_rows,
        },
        "hashes": {
            "train_pairs_sha256": _sha256_file(args.train_pairs),
            "hard_negatives_sha256": _sha256_file(args.hard_negatives),
        },
        "before_val": before_metrics,
        "after_val": after_metrics,
        "delta_val": {
            k: round(after_metrics[k] - before_metrics[k], 6)
            for k in ("ndcg_at_10", "mrr", "recall_at_10", "ece", "brier")
        },
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
