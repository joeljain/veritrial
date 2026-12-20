"""Build tabular feature matrices combining retrieval signals and clinical features."""

from __future__ import annotations

import pandas as pd

from src.ranking.features import clinical_features
from src.retrieval.bm25_search import BM25Searcher
from src.retrieval.rerank import Scorer, trial_text

FEATURE_COLS = [
    "bm25_score",
    "bm25_rr",
    "dense_rr",
    "hybrid_rr",
    "rerank_score",
    "marker_matches",
    "marker_conflicts",
    "exc_marker_hits",
    "her2_low_conflict",
    "setting_match",
    "setting_conflict",
    "early_stage_conflict",
    "first_line_conflict",
    "brain_met_conflict",
    "supportive_care_mismatch",
    "phase_num",
    "total_criteria",
    "exclusion_ratio",
]


def _as_int(val: object, default: int) -> int:
    if val is None or val == "":
        return default
    return int(float(str(val)))

def summarize_criteria(criteria: pd.DataFrame) -> dict[str, dict[str, object]]:
    """Aggregate inclusion/exclusion texts and line counts per trial."""
    summary: dict[str, dict[str, object]] = {}
    for nct_id, grp in criteria.groupby("nct_id"):
        inc = grp.loc[grp["kind"] == "inclusion", "text"].dropna().tolist()
        exc = grp.loc[grp["kind"] == "exclusion", "text"].dropna().tolist()
        summary[str(nct_id)] = {
            "inc_text": " ".join(inc),
            "exc_text": " ".join(exc),
            "n_inc": len(inc),
            "n_exc": len(exc),
        }
    return summary


def _reciprocal_ranks(ranked: list[str]) -> dict[str, float]:
    return {nct_id: 1.0 / rank for rank, nct_id in enumerate(ranked, start=1)}


def build_feature_table(
    pairs: pd.DataFrame,
    trials: pd.DataFrame,
    criteria_summary: dict[str, dict[str, object]],
    bm25: BM25Searcher,
    dense_ranker,
    hybrid_ranker,
    scorer: Scorer,
) -> pd.DataFrame:
    """Compute all 14 LTR features for (case_id, query, nct_id) rows."""
    trial_lookup = trials.drop_duplicates("nct_id").set_index("nct_id")
    texts = {
        n: trial_text(t, c, k)
        for n, t, c, k in zip(
            trials["nct_id"],
            trials["title"],
            trials["conditions"],
            trials["criteria_text"],
        )
    }

    rows: list[dict[str, object]] = []
    for (case_id, query), grp in pairs.groupby(["case_id", "query"], sort=False):
        q = str(query)
        bm25_df = bm25.search(q, k=len(trials))
        bm25_scores = dict(zip(bm25_df["nct_id"], bm25_df["score"]))
        bm25_rr = _reciprocal_ranks(list(bm25_df["nct_id"])[:100])
        dense_rr = _reciprocal_ranks(dense_ranker(q))
        hybrid_rr = _reciprocal_ranks(hybrid_ranker(q))

        nct_ids = list(grp["nct_id"])
        ce_scores = scorer([(q, texts[n]) for n in nct_ids])

        for row, ce_score in zip(grp.itertuples(index=False), ce_scores):
            nct_id = str(row.nct_id)
            trial = trial_lookup.loc[nct_id]
            crit = criteria_summary.get(
                nct_id, {"inc_text": "", "exc_text": "", "n_inc": 0, "n_exc": 0}
            )
            dom = clinical_features(
                query=q,
                title=str(trial["title"] or ""),
                inclusion_text=str(crit["inc_text"]),
                exclusion_text=str(crit["exc_text"]),
                phases=str(trial["phases"]),
                n_inclusion=_as_int(crit["n_inc"], 0),
                n_exclusion=_as_int(crit["n_exc"], 0),
            )
            record: dict[str, object] = {
                "case_id": str(case_id),
                "query": q,
                "nct_id": nct_id,
                "bm25_score": float(bm25_scores.get(nct_id, 0.0)),
                "bm25_rr": float(bm25_rr.get(nct_id, 0.0)),
                "dense_rr": float(dense_rr.get(nct_id, 0.0)),
                "hybrid_rr": float(hybrid_rr.get(nct_id, 0.0)),
                "rerank_score": float(ce_score),
                **dom,
            }
            if hasattr(row, "label") and str(row.label) != "":
                record["label"] = _as_int(row.label, 0)
            rows.append(record)

    return pd.DataFrame(rows)
