"""Build grouped query-trial feature pairs from trials.parquet and embeddings."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


def _tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]{3,}", (text or "").lower())}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=Path, default=Path("data/processed/trials.parquet"))
    parser.add_argument("--criteria", type=Path, default=Path("data/processed/criteria.parquet"))
    parser.add_argument("--embeddings", type=Path, default=Path("data/processed/trial_embeddings.npy"))
    parser.add_argument("--hard-negatives", type=Path, default=Path("artifacts/hard_negatives.jsonl"))
    parser.add_argument("--queries", type=int, default=120)
    parser.add_argument("--candidates-per-query", type=int, default=12)
    parser.add_argument("--output", type=Path, default=Path("artifacts/reranker_pairs.jsonl"))
    args = parser.parse_args()

    trials = pd.read_parquet(args.trials).reset_index(drop=True)
    criteria = pd.read_parquet(args.criteria)
    emb = np.load(args.embeddings, mmap_mode="r") if args.embeddings.exists() else None

    hard_ncts: set[str] = set()
    if args.hard_negatives.exists():
        for line in args.hard_negatives.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if row.get("nct_id"):
                    hard_ncts.add(str(row["nct_id"]))

    crit_counts = criteria.groupby("nct_id").size().to_dict() if "nct_id" in criteria.columns else {}

    n_trials = len(trials)
    n_queries = min(args.queries, n_trials)
    k_cand = min(args.candidates_per_query, max(2, n_trials - 1))

    rng = np.random.default_rng(42)
    query_indices = np.linspace(0, n_trials - 1, num=n_queries, dtype=int)

    # Precompute normalized embeddings if shape matches
    norm_emb = None
    if emb is not None and emb.ndim == 2 and emb.shape[0] == n_trials:
        norms = np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12
        norm_emb = emb / norms

    rows_out: list[str] = []
    for q_idx, t_idx in enumerate(query_indices):
        q_row = trials.iloc[int(t_idx)]
        q_id = f"q_{q_idx:04d}"
        q_cond = str(q_row.get("conditions") or "")
        q_tokens = _tokens(f"{q_cond} {q_row.get('title') or ''}")

        # Sample 1 positive-like neighbor (same/overlapping condition if available) + distractors
        cand_pool = rng.choice(n_trials, size=min(k_cand * 2, n_trials), replace=False)
        scored_cands: list[tuple[int, int]] = []
        for c_idx in cand_pool:
            c_idx = int(c_idx)
            c_row = trials.iloc[c_idx]
            c_nct = str(c_row.get("nct_id") or "")
            c_tokens = _tokens(f"{c_row.get('conditions') or ''} {c_row.get('title') or ''}")
            overlap = len(q_tokens & c_tokens)

            if c_idx == int(t_idx):
                rel = 2
            elif c_nct in hard_ncts:
                rel = 0
            elif overlap >= 2:
                rel = 1
            else:
                rel = 0
            scored_cands.append((c_idx, rel))

        # Ensure hard-negative NCTs from reviewer overrides appear in candidate groups
        forced_idx = [
            i for i, nct in enumerate(trials["nct_id"].astype(str)) if nct in hard_ncts
        ][:2]
        positives = [x for x in scored_cands if x[1] > 0][:3]
        negatives = [x for x in scored_cands if x[1] == 0][: max(1, k_cand - len(positives))]
        group = positives + negatives + [(i, 0) for i in forced_idx if i != int(t_idx)]

        for c_idx, rel in group:
            c_row = trials.iloc[c_idx]
            c_nct = str(c_row.get("nct_id") or "")
            c_tokens = _tokens(f"{c_row.get('conditions') or ''} {c_row.get('title') or ''}")
            union_len = len(q_tokens | c_tokens) or 1
            jaccard = len(q_tokens & c_tokens) / union_len

            cos_sim = 0.0
            if norm_emb is not None:
                cos_sim = float(np.dot(norm_emb[int(t_idx)], norm_emb[c_idx]))

            min_age = float(c_row.get("min_age_years") or 0.0)
            max_age = float(c_row.get("max_age_years") or 100.0)
            age_span = max(0.0, max_age - min_age)
            n_criteria = float(crit_counts.get(c_nct, 0))
            is_hard_neg = 1.0 if c_nct in hard_ncts else 0.0

            rec = {
                "query_id": q_id,
                "nct_id": c_nct,
                "jaccard_overlap": round(jaccard, 6),
                "embedding_cosine": round(cos_sim, 6),
                "criteria_count": n_criteria,
                "age_span_years": age_span,
                "is_hard_negative_override": is_hard_neg,
                "label": int(rel),
            }
            rows_out.append(json.dumps(rec))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(rows_out) + "\n", encoding="utf-8")
    print(f"Wrote {len(rows_out)} rows across {n_queries} queries to {args.output}")


if __name__ == "__main__":
    main()
