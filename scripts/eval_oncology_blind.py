"""One-shot locked evaluation for oncology_blind_v1 comparing v0.5, v2, and v2.1."""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from scripts.calibrate_trialgpt_v2 import decision_summary, prob_metrics
from scripts.sample_oncology_blind import OUT_MANIFEST, OUT_SHEET, load_excluded_ncts
from src.eligibility.rule_engine import evaluate_criterion_rule, extract_clinical_facts
from src.models.calibration import apply_abstention, softmax_np
from src.models.train_eligibility import LABELS, CriterionEntailmentNet, pair_interaction_features
from src.retrieval.dense import make_encoder
from src.service.pipeline import ELIGIBILITY_CKPT, ELIGIBILITY_V2_1_CKPT, ELIGIBILITY_V2_CKPT, _encode_batch

OUT_RESULTS = Path("eval/benchmarks/oncology_blind_v1_results.json")
VALID_LABELS = set(LABELS)
L2I = {lbl: idx for idx, lbl in enumerate(LABELS)}


def _call_rule_engine(facts: Any, kind: str, text: str, use_abstention_guard: bool) -> Any:
    sig = inspect.signature(evaluate_criterion_rule)
    if "use_abstention_guard" in sig.parameters:
        return evaluate_criterion_rule(facts, kind, text, use_abstention_guard=use_abstention_guard)
    return evaluate_criterion_rule(facts, kind, text)


def load_eligibility_ckpt(ckpt_path: Path) -> tuple[CriterionEntailmentNet, dict[str, Any]]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model = CriterionEntailmentNet(embed_dim=int(ckpt["embed_dim"]))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def encode_oncology_pairs(df: pd.DataFrame, encoder: Any) -> np.ndarray:
    notes = df["patient_note"].astype(str).tolist()
    crits = df["criterion_text"].astype(str).tolist()
    kinds = df["kind"].astype(str).tolist()

    # Encode unique patient notes once for speed and exact determinism
    unique_notes = list(dict.fromkeys(notes))
    note_vecs = np.asarray(_encode_batch(encoder, unique_notes), dtype=np.float32)
    note_map = {txt: note_vecs[i] for i, txt in enumerate(unique_notes)}
    u = np.stack([note_map[t] for t in notes], axis=0)
    v = np.asarray(_encode_batch(encoder, crits), dtype=np.float32)
    extra = np.stack(
        [pair_interaction_features(n, k, c) for n, k, c in zip(notes, kinds, crits)],
        axis=0,
    ).astype(np.float32)
    return np.concatenate([u, v, np.abs(u - v), u * v, extra], axis=1).astype(np.float32)


def predict_nli_probs_and_labels(
    model: CriterionEntailmentNet,
    ckpt: dict[str, Any],
    X: np.ndarray,
    default_threshold: float = 0.65,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    temperature = float(ckpt.get("temperature", 1.0))
    ckpt_labels = list(ckpt.get("labels", LABELS))
    raw_thr = ckpt.get("thresholds")
    with torch.no_grad():
        logits = model(torch.tensor(X, dtype=torch.float32)).numpy()
    probs = softmax_np(logits, temperature=temperature)

    if isinstance(raw_thr, dict) and "MET" in raw_thr and "NOT_MET" in raw_thr:
        t_met = float(raw_thr["MET"])
        t_nm = float(raw_thr["NOT_MET"])
        idx_met = ckpt_labels.index("MET")
        idx_nm = ckpt_labels.index("NOT_MET")
        preds_str: list[str] = []
        for row in probs:
            am = int(np.argmax(row))
            if am == idx_met and float(row[idx_met]) < t_met:
                preds_str.append("UNKNOWN")
            elif am == idx_nm and float(row[idx_nm]) < t_nm:
                preds_str.append("UNKNOWN")
            else:
                preds_str.append(ckpt_labels[am])
        thr_meta: dict[str, Any] = {"MET": t_met, "NOT_MET": t_nm}
    else:
        preds_str = apply_abstention(probs, ckpt_labels, threshold=default_threshold)
        thr_meta = {"uniform": default_threshold}

    preds_idx = np.array([L2I[p] for p in preds_str], dtype=np.int64)
    # Reorder probability columns if checkpoint label order ever differs from LABELS
    if ckpt_labels != list(LABELS):
        order = [ckpt_labels.index(lbl) for lbl in LABELS]
        probs = probs[:, order]
    return probs, preds_idx, {"temperature": temperature, "thresholds": thr_meta}


def compute_decision_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    idx_nm, idx_unk, idx_met = L2I["NOT_MET"], L2I["UNKNOWN"], L2I["MET"]
    f1s: list[float] = []
    for cls_idx in (idx_nm, idx_unk, idx_met):
        tp = int(np.sum((y_true == cls_idx) & (y_pred == cls_idx)))
        fp = int(np.sum((y_true != cls_idx) & (y_pred == cls_idx)))
        fn = int(np.sum((y_true == cls_idx) & (y_pred != cls_idx)))
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)

    non_met_mask = y_true != idx_met
    non_met_total = int(np.sum(non_met_mask))
    false_met_count = int(np.sum(non_met_mask & (y_pred == idx_met)))
    answered_mask = y_pred != idx_unk
    answered_total = int(np.sum(answered_mask))

    return {
        "macro_f1": float(np.mean(f1s)),
        "accuracy": float(np.mean(y_true == y_pred)),
        "false_met_rate": float(false_met_count / non_met_total) if non_met_total else 0.0,
        "false_met_count": false_met_count,
        "non_met_total": non_met_total,
        "selective_coverage": float(answered_total / len(y_true)) if len(y_true) else 0.0,
        "abstention_rate": float(1.0 - (answered_total / len(y_true))) if len(y_true) else 0.0,
        "selective_accuracy": (
            float(np.mean(y_true[answered_mask] == y_pred[answered_mask])) if answered_total else 0.0
        ),
    }


def apply_rule_layer(
    df: pd.DataFrame,
    nli_preds: np.ndarray,
    use_abstention_guard: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run Layer-1 deterministic rules ahead of NLI predictions; return (combined, rule_mask, rule_preds)."""
    facts_cache: dict[str, Any] = {}
    combined = nli_preds.copy()
    rule_mask = np.zeros(len(df), dtype=bool)
    rule_preds = np.full(len(df), -1, dtype=np.int64)

    for i, r in enumerate(df.itertuples(index=False)):
        pid = str(r.patient_id)
        if pid not in facts_cache:
            facts_cache[pid] = extract_clinical_facts(str(r.patient_note))
        safe_kind = str(r.kind) if str(r.kind) in ("inclusion", "exclusion", "unknown") else "unknown"
        hit = _call_rule_engine(facts_cache[pid], safe_kind, str(r.criterion_text), use_abstention_guard)
        if hit is not None:
            rule_mask[i] = True
            rule_preds[i] = L2I[str(hit.verdict)]
            combined[i] = rule_preds[i]
    return combined, rule_mask, rule_preds


def rule_layer_audit(y_true: np.ndarray, rule_mask: np.ndarray, rule_preds: np.ndarray) -> dict[str, Any]:
    idx_unk = L2I["UNKNOWN"]
    fired = int(np.sum(rule_mask))
    non_unk_mask = rule_mask & (rule_preds != idx_unk)
    unk_mask = rule_mask & (rule_preds == idx_unk)
    non_unk_hits = int(np.sum(non_unk_mask))
    non_unk_correct = int(np.sum(non_unk_mask & (rule_preds == y_true)))
    unk_hits = int(np.sum(unk_mask))
    unk_correct = int(np.sum(unk_mask & (rule_preds == y_true)))
    return {
        "rule_fire_count": fired,
        "rule_fire_rate": float(fired / len(y_true)) if len(y_true) else 0.0,
        "non_unknown_hits": non_unk_hits,
        "non_unknown_correct": non_unk_correct,
        "non_unknown_precision": float(non_unk_correct / non_unk_hits) if non_unk_hits else None,
        "abstention_guard_hits": unk_hits,
        "abstention_guard_correct": unk_correct,
        "abstention_guard_precision": float(unk_correct / unk_hits) if unk_hits else None,
    }


def cluster_bootstrap(
    patient_ids: np.ndarray,
    metric_fn,
    n_resamples: int = 2000,
    seed: int = 42,
) -> dict[str, list[float]]:
    rng = np.random.default_rng(seed)
    unique_pats = np.unique(patient_ids)
    pat_to_idx = {p: np.where(patient_ids == p)[0] for p in unique_pats}

    samples: dict[str, list[float]] = {}
    for _ in range(n_resamples):
        drawn = rng.choice(unique_pats, size=len(unique_pats), replace=True)
        idx = np.concatenate([pat_to_idx[p] for p in drawn])
        vals = metric_fn(idx)
        for k, v in vals.items():
            samples.setdefault(k, []).append(float(v))

    return {
        k: [float(np.percentile(vs, 2.5)), float(np.percentile(vs, 97.5))]
        for k, vs in samples.items()
    }


def evaluate_oncology_benchmark(
    sheet_path: Path,
    annotator_type: str,
    encoder: Any | None = None,
    checkpoints: dict[str, Path] | None = None,
    n_bootstrap: int = 2000,
    allow_partial: bool = False,
    check_leakage: bool = True,
) -> dict[str, Any]:
    df = pd.read_csv(sheet_path, dtype=str).fillna("")
    labeled_mask = df["gold_label"].isin(VALID_LABELS)
    if not allow_partial and int(labeled_mask.sum()) != len(df):
        missing = len(df) - int(labeled_mask.sum())
        raise ValueError(
            f"Blind sheet {sheet_path} has {missing}/{len(df)} unlabeled rows. "
            "Finish blind annotation before unlocking evaluation."
        )
    df = df.loc[labeled_mask].reset_index(drop=True)
    if df.empty:
        raise ValueError("No valid labeled rows found.")

    if check_leakage:
        excluded = load_excluded_ncts()
        overlap = set(df["nct_id"]) & excluded
        if overlap:
            raise ValueError(f"Leakage detected: {len(overlap)} NCTs overlap excluded sets: {sorted(overlap)[:5]}")

    y_true = np.array([L2I[lbl] for lbl in df["gold_label"]], dtype=np.int64)
    pats = df["patient_id"].to_numpy()
    kinds = df["kind"].to_numpy()

    enc = encoder if encoder is not None else make_encoder()
    X = encode_oncology_pairs(df, enc)

    ckpts = checkpoints or {
        "v0_5": ELIGIBILITY_CKPT,
        "v2": ELIGIBILITY_V2_CKPT,
        "v2_1": ELIGIBILITY_V2_1_CKPT,
    }

    supports_guard_toggle = "use_abstention_guard" in inspect.signature(evaluate_criterion_rule).parameters
    variant_store: dict[str, dict[str, Any]] = {}
    results: dict[str, Any] = {}

    for ver_name, ckpt_path in ckpts.items():
        if not ckpt_path.exists():
            continue
        model, ckpt = load_eligibility_ckpt(ckpt_path)
        probs, nli_preds, meta = predict_nli_probs_and_labels(model, ckpt, X)

        # 1. NLI-only variant
        nli_key = f"{ver_name}_nli_only"
        nli_dec = compute_decision_metrics(y_true, nli_preds)
        nli_prob = prob_metrics(probs, y_true)
        nli_ci = cluster_bootstrap(
            pats,
            lambda idx, p=probs, yp=nli_preds: {
                **{k: compute_decision_metrics(y_true[idx], yp[idx])[k] for k in ("macro_f1", "accuracy", "false_met_rate", "selective_accuracy")},
                **prob_metrics(p[idx], y_true[idx]),
            },
            n_resamples=n_bootstrap,
        )
        variant_store[nli_key] = {"probs": probs, "preds": nli_preds}
        results[nli_key] = {
            "checkpoint": str(ckpt_path),
            **meta,
            **nli_dec,
            **nli_prob,
            "ci_95": nli_ci,
            "by_kind": {
                k: compute_decision_metrics(y_true[kinds == k], nli_preds[kinds == k])
                for k in ("inclusion", "exclusion")
                if np.any(kinds == k)
            },
        }

        # 2. Full neurosymbolic runtime variant (guard ON)
        ns_preds, rule_mask, rule_preds = apply_rule_layer(df, nli_preds, use_abstention_guard=True)
        ns_key = f"{ver_name}_neurosymbolic"
        ns_dec = compute_decision_metrics(y_true, ns_preds)
        nli_unresolved = ~rule_mask
        unresolved_prob = prob_metrics(probs[nli_unresolved], y_true[nli_unresolved]) if np.any(nli_unresolved) else {}
        ns_ci = cluster_bootstrap(
            pats,
            lambda idx, yp=ns_preds: {
                k: compute_decision_metrics(y_true[idx], yp[idx])[k]
                for k in ("macro_f1", "accuracy", "false_met_rate", "selective_accuracy")
            },
            n_resamples=n_bootstrap,
        )
        variant_store[ns_key] = {"probs": probs, "preds": ns_preds, "unresolved_mask": nli_unresolved}
        results[ns_key] = {
            "checkpoint": str(ckpt_path),
            **meta,
            "use_abstention_guard": True,
            **ns_dec,
            "unresolved_nli_prob_metrics": unresolved_prob,
            "rule_audit": rule_layer_audit(y_true, rule_mask, rule_preds),
            "ci_95": ns_ci,
            "by_kind": {
                k: compute_decision_metrics(y_true[kinds == k], ns_preds[kinds == k])
                for k in ("inclusion", "exclusion")
                if np.any(kinds == k)
            },
        }

        # 3. Optional guard-off ablation for v2_1
        if ver_name == "v2_1" and supports_guard_toggle:
            off_preds, off_mask, off_rule_preds = apply_rule_layer(df, nli_preds, use_abstention_guard=False)
            results["v2_1_neurosymbolic_guard_off"] = {
                "checkpoint": str(ckpt_path),
                **meta,
                "use_abstention_guard": False,
                **compute_decision_metrics(y_true, off_preds),
                "rule_audit": rule_layer_audit(y_true, off_mask, off_rule_preds),
            }

    # Paired bootstrap comparisons (before-and-after on shipped system)
    paired_deltas: dict[str, Any] = {}

    def _add_delta(name: str, key_a: str, key_b: str, include_probs: bool) -> None:
        if key_a not in variant_store or key_b not in variant_store:
            return
        pa, ya = variant_store[key_a]["probs"], variant_store[key_a]["preds"]
        pb, yb = variant_store[key_b]["probs"], variant_store[key_b]["preds"]

        def _delta_fn(idx: np.ndarray) -> dict[str, float]:
            da = compute_decision_metrics(y_true[idx], ya[idx])
            db = compute_decision_metrics(y_true[idx], yb[idx])
            out = {
                f"delta_{k}": da[k] - db[k]
                for k in ("macro_f1", "accuracy", "false_met_rate", "selective_accuracy")
            }
            if include_probs:
                pma = prob_metrics(pa[idx], y_true[idx])
                pmb = prob_metrics(pb[idx], y_true[idx])
                for k in ("ece_10bin", "brier", "nll", "aurc"):
                    out[f"delta_{k}"] = pma[k] - pmb[k]
            return out

        all_idx = np.arange(len(y_true))
        paired_deltas[name] = {
            "point_estimate": _delta_fn(all_idx),
            "ci_95": cluster_bootstrap(pats, _delta_fn, n_resamples=n_bootstrap),
        }

    _add_delta("v2_1_minus_v2_nli_only", "v2_1_nli_only", "v2_nli_only", include_probs=True)
    _add_delta("v2_1_minus_v2_neurosymbolic", "v2_1_neurosymbolic", "v2_neurosymbolic", include_probs=False)
    _add_delta("v2_1_minus_v0_5_neurosymbolic", "v2_1_neurosymbolic", "v0_5_neurosymbolic", include_probs=False)
    _add_delta("v2_1_neurosymbolic_minus_nli_only", "v2_1_neurosymbolic", "v2_1_nli_only", include_probs=False)

    manifest = json.loads(OUT_MANIFEST.read_text(encoding="utf-8")) if OUT_MANIFEST.exists() else {}
    return {
        "benchmark_id": "oncology_blind_v1",
        "annotator_type": annotator_type,
        "sheet_path": str(sheet_path),
        "labeled_csv_sha256": hashlib.sha256(sheet_path.read_bytes()).hexdigest(),
        "blind_unlabeled_csv_sha256": manifest.get("blind_unlabeled_csv_sha256"),
        "n_pairs": int(len(df)),
        "n_patients": int(df["patient_id"].nunique()),
        "n_ncts": int(df["nct_id"].nunique()),
        "gold_label_counts": {k: int(v) for k, v in df["gold_label"].value_counts().items()},
        "kind_counts": {k: int(v) for k, v in df["kind"].value_counts().items()},
        "overlap_with_excluded_ncts": 0,
        "n_bootstrap": int(n_bootstrap),
        "variants": results,
        "paired_deltas": paired_deltas,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sheet", type=Path, default=OUT_SHEET)
    parser.add_argument("--out", type=Path, default=OUT_RESULTS)
    parser.add_argument(
        "--annotator-type",
        required=True,
        choices=["independent_clinician", "dual_reviewed", "author_blind", "ai_assisted_blind"],
        help="Disclose who performed blind labeling.",
    )
    parser.add_argument("--n-bootstrap", type=int, default=2000)
    args = parser.parse_args()

    payload = evaluate_oncology_benchmark(
        sheet_path=args.sheet,
        annotator_type=args.annotator_type,
        n_bootstrap=args.n_bootstrap,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote locked oncology results to {args.out}")
    for name, m in payload["variants"].items():
        ece = m.get("ece_10bin")
        ece_str = f" ECE={ece:.4f}" if isinstance(ece, float) else ""
        print(
            f"  {name:30s} F1={m['macro_f1']:.4f} Acc={m['accuracy']:.4f} "
            f"FMet={m['false_met_count']}/{m['non_met_total']} ({m['false_met_rate']:.4f}) "
            f"SelAcc={m['selective_accuracy']:.4f}{ece_str}"
        )


if __name__ == "__main__":
    main()
