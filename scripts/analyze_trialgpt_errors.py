"""Step 5: Diagnose TrialGPT dev failures by source, confusion matrix, rule reason, and evidence presence."""

from __future__ import annotations

import ast
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scripts.eval_trialgpt import map_label
from src.eligibility.rule_engine import evaluate_criterion_rule, extract_clinical_facts
from src.models.calibration import apply_abstention, softmax_np
from src.models.train_eligibility import LABELS, CriterionEntailmentNet, pair_interaction_features
from src.retrieval.dense import make_encoder
from src.service.pipeline import ELIGIBILITY_CKPT, _encode_batch


def confusion_matrix(y_true: list[str], y_pred: list[str], labels: list[str]) -> dict[str, dict[str, int]]:
    cm: dict[str, dict[str, int]] = {t: {p: 0 for p in labels} for t in labels}
    for t, p in zip(y_true, y_pred):
        cm[t][p] = cm[t].get(p, 0) + 1
    return cm


def parse_sent_ids(val: object) -> list[int]:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return []
    s = str(val).strip()
    if not s:
        return []
    try:
        parsed = ast.literal_eval(s)
        return list(parsed) if isinstance(parsed, (list, tuple)) else []
    except Exception:
        return []


def main() -> None:
    df = pd.read_parquet("eval/trialgpt/trialgpt_dev.parquet")
    valid_mask = (
        df["note"].notna()
        & df["criterion_type"].notna()
        & df["criterion_text"].notna()
        & df["expert_eligibility"].notna()
        & df["criterion_text"].map(lambda x: isinstance(x, str) and bool(x.strip()))
        & df["note"].map(lambda x: isinstance(x, str) and bool(x.strip()))
    )
    df = df[valid_mask].reset_index(drop=True)

    notes = [str(v).strip() for v in df["note"].tolist()]
    kinds = [str(v).strip().lower() for v in df["criterion_type"].tolist()]
    criteria = [str(v).strip() for v in df["criterion_text"].tolist()]
    y_true = [map_label(v) for v in df["expert_eligibility"].tolist()]
    raw_true = [str(v).strip().lower() for v in df["expert_eligibility"].tolist()]
    gpt4_preds = [map_label(v) for v in df["gpt4_eligibility"].tolist()]
    expert_sents = [parse_sent_ids(v) for v in df["expert_sentences"].tolist()]

    encoder = make_encoder()
    ckpt = torch.load(ELIGIBILITY_CKPT, map_location="cpu", weights_only=True)
    model = CriterionEntailmentNet(embed_dim=int(ckpt["embed_dim"]))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    temperature = float(ckpt["temperature"])
    labels = list(ckpt.get("labels", LABELS))

    unique_notes = sorted(set(notes))
    note_vecs = dict(zip(unique_notes, _encode_batch(encoder, unique_notes)))
    crit_vecs = _encode_batch(encoder, criteria)
    u = np.stack([note_vecs[n] for n in notes])
    extra = np.stack([pair_interaction_features(n, k, c) for n, k, c in zip(notes, kinds, criteria)])
    feats = np.concatenate([u, crit_vecs, np.abs(u - crit_vecs), u * crit_vecs, extra], axis=1).astype(np.float32)
    with torch.no_grad():
        logits = model(torch.tensor(feats, dtype=torch.float32)).numpy()
    probs = softmax_np(logits, temperature=temperature)
    max_probs = probs.max(axis=1)
    nli_raw = [labels[int(idx)] for idx in probs.argmax(axis=1)]
    nli_abstained = apply_abstention(probs, labels, threshold=0.65)

    facts_cache = {n: extract_clinical_facts(n) for n in unique_notes}
    ns_preds: list[str] = []
    ns_sources: list[str] = []
    rule_reasons: list[str] = []
    rule_outcomes: Counter[str] = Counter()
    rule_errors: list[dict] = []
    rule_non_unk_stats = Counter()
    nli_fallback_err_buckets: Counter[str] = Counter()
    exc_not_met_evidence = Counter()

    for i, (n, k, c) in enumerate(zip(notes, kinds, criteria)):
        dec = evaluate_criterion_rule(facts_cache[n], k, c)
        if dec is not None:
            reason = str(getattr(dec, "reason", ""))
            ns_preds.append(dec.verdict)
            ns_sources.append("RULE_ENGINE")
            rule_reasons.append(reason)
            rule_outcomes[f"{dec.verdict} (ok={dec.verdict == y_true[i]})"] += 1
            if dec.verdict != "UNKNOWN":
                rule_non_unk_stats["correct" if dec.verdict == y_true[i] else "wrong"] += 1
            if dec.verdict != y_true[i]:
                rule_errors.append({
                    "annotation_id": int(df.iloc[i]["annotation_id"]),
                    "patient_id": str(df.iloc[i]["patient_id"]),
                    "kind": k,
                    "gold": y_true[i],
                    "raw_gold": raw_true[i],
                    "pred": dec.verdict,
                    "reason": reason,
                    "has_expert_sents": bool(expert_sents[i]),
                    "expert_sents": expert_sents[i],
                    "criterion_text": c[:200],
                })
        else:
            ns_preds.append(nli_abstained[i])
            ns_sources.append("NLI_MODEL")
            rule_reasons.append("")
            if nli_abstained[i] != y_true[i]:
                nli_fallback_err_buckets[f"{k}:{y_true[i]}->{nli_abstained[i]}"] += 1

        if k == "exclusion" and y_true[i] == "NOT_MET":
            has_ev = "has_cited_sent" if expert_sents[i] else "no_cited_sent"
            exc_not_met_evidence[f"{has_ev}|pred={ns_preds[i]}"] += 1

    print("=== 1. CONFUSION MATRICES (rows=gold, cols=pred) ===")
    for name, preds in [
        ("neural_raw_argmax (no abstention)", nli_raw),
        ("neural_abstained (thr=0.65)", nli_abstained),
        ("neurosymbolic_v0_5", ns_preds),
        ("gpt4_reference", gpt4_preds),
    ]:
        print(f"\n[{name}]")
        cm = confusion_matrix(y_true, preds, list(LABELS))
        for g in LABELS:
            print(f"  gold={g:7s} -> {cm[g]}")

    print("\n=== 2. NLI PROBABILITY DISTRIBUTION (AFTER TEMPERATURE SCALING) ===")
    print(f"Temperature: {temperature:.4f} | Label order: {labels}")
    for q in (10, 25, 50, 75, 90, 95, 99):
        print(f"  max_prob p{q:02d}: {float(np.percentile(max_probs, q)):.4f}")
    print(f"  mean class probs: { {lbl: round(float(probs[:, j].mean()), 4) for j, lbl in enumerate(labels)} }")
    print(f"  raw argmax counts: {dict(Counter(nli_raw))}")

    print("\n=== 3. RULE ENGINE BREAKDOWN ===")
    print("Rule outcomes:", dict(rule_outcomes.most_common()))
    print("Rule non-UNKNOWN accuracy counts:", dict(rule_non_unk_stats))
    by_pair = Counter(f"{e['kind']}:{e['gold']}->{e['pred']}" for e in rule_errors)
    print("Rule error pairs:", dict(by_pair.most_common()))

    print("\n=== 4. ALL NON-UNKNOWN RULE ENGINE ERRORS (inspect directly) ===")
    non_unk_errs = [e for e in rule_errors if e["pred"] != "UNKNOWN"]
    print(f"Total non-UNKNOWN rule errors: {len(non_unk_errs)}")
    for e in non_unk_errs:
        print(f"  [id={e['annotation_id']} {e['kind']}] gold={e['gold']}({e['raw_gold']}) pred={e['pred']} | reason={e['reason']}")
        print(f"    criterion: {e['criterion_text']}")

    print("\n=== 5. TOP RULE ENGINE FALSE-ABSTENTION (pred=UNKNOWN) REASONS ===")
    unk_err_reasons = Counter(e["reason"].split(":")[0][:50] for e in rule_errors if e["pred"] == "UNKNOWN")
    print("Total rule->UNKNOWN mismatches:", sum(unk_err_reasons.values()))
    for r, cnt in unk_err_reasons.most_common(12):
        print(f"  {cnt:3d}x  {r}")

    print("\n=== 6. NLI FALLBACK ERROR BUCKETS (kind:gold->pred) ===")
    for k, cnt in nli_fallback_err_buckets.most_common(12):
        print(f"  {cnt:3d}x  {k}")

    print("\n=== 7. EXCLUSION gold=NOT_MET: DID EXPERT CITE SENTENCE EVIDENCE? ===")
    for k, cnt in sorted(exc_not_met_evidence.items()):
        print(f"  {cnt:3d}x  {k}")

    print("\n=== 8. VERITRIAL INCLUSION & EXCLUSION BREAKDOWN BY RAW TRIALGPT LABEL ===")
    raw_vs_pred: dict[str, Counter[str]] = defaultdict(Counter)
    for rt, p in zip(raw_true, ns_preds):
        raw_vs_pred[rt][p] += 1
    for rt in sorted(raw_vs_pred):
        print(f"  {rt:24s} -> {dict(raw_vs_pred[rt])}")

    out_path = Path("artifacts/trialgpt_dev_error_analysis.json")
    out_path.write_text(
        json.dumps(
            {
                "rule_outcomes": dict(rule_outcomes),
                "rule_non_unk_stats": dict(rule_non_unk_stats),
                "non_unk_rule_errors": non_unk_errs,
                "unk_rule_error_reasons": dict(unk_err_reasons.most_common()),
                "nli_fallback_err_buckets": dict(nli_fallback_err_buckets.most_common()),
                "exc_not_met_evidence": dict(exc_not_met_evidence),
                "raw_argmax_counts": dict(Counter(nli_raw)),
                "temperature": temperature,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"\nSaved full analysis to {out_path}")


if __name__ == "__main__":
    main()
