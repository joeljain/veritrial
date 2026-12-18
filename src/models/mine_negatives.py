"""Mine domain-guided hard negatives and silver positives from unlabeled cases."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.evaluation.run_eval import CASES_FILE, TRIALS_FILE, VALID
from src.ranking.dataset import summarize_criteria
from src.ranking.features import clinical_features
from src.retrieval.bm25_search import BM25Searcher
from src.retrieval.rerank import trial_text

CRITERIA_FILE = Path("data/processed/criteria.parquet")


def is_hard_negative(feats: dict[str, float]) -> bool:
    """True when a high-BM25 trial violates a key clinical constraint."""
    return (
        feats["marker_conflicts"] > 0
        or feats["exc_marker_hits"] > 0
        or feats["setting_conflict"] > 0
        or feats["first_line_conflict"] > 0
    )



def _as_int(val: object, default: int) -> int:
    if val is None or val == "":
        return default
    return int(float(str(val)))


def mine_weak_pairs(
    cases: list[dict],
    trials: pd.DataFrame,
    criteria_summary: dict[str, dict[str, object]],
    bm25: BM25Searcher,
    exclude_case_ids: set[str],
    top_k: int = 30,
) -> pd.DataFrame:
    """Build weak training pairs (label 1.0 or 0.0) from non-gold cases."""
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
    for case in cases:
        cid = str(case["id"])
        if cid in exclude_case_ids:
            continue
        query = str(case["query"])
        hits = bm25.search(query, k=top_k)
        for rank, nct_id in enumerate(hits["nct_id"], start=1):
            trial = trial_lookup.loc[nct_id]
            crit = criteria_summary.get(
                nct_id, {"inc_text": "", "exc_text": "", "n_inc": 0, "n_exc": 0}
            )
            feats = clinical_features(
                query=query,
                title=str(trial["title"] or ""),
                inclusion_text=str(crit["inc_text"]),
                exclusion_text=str(crit["exc_text"]),
                phases=trial["phases"],
                n_inclusion=_as_int(crit["n_inc"], 0),
                n_exclusion=_as_int(crit["n_exc"], 0),
            )
            if is_hard_negative(feats):
                rows.append(
                    {
                        "case_id": cid,
                        "query": query,
                        "nct_id": nct_id,
                        "text": texts[nct_id],
                        "target": 0.0,
                        "source": "hard_negative",
                    }
                )
            elif rank <= 5 and feats["marker_matches"] >= 1 and feats["setting_match"] >= 1:
                rows.append(
                    {
                        "case_id": cid,
                        "query": query,
                        "nct_id": nct_id,
                        "text": texts[nct_id],
                        "target": 1.0,
                        "source": "silver_positive",
                    }
                )
    return pd.DataFrame(rows)


def main() -> None:
    cases = json.loads(CASES_FILE.read_text())
    sheet = pd.read_csv("eval/label_sheet.csv", dtype=str, keep_default_na=False)
    gold_cases = {str(c) for c, g in sheet.groupby("case_id") if g["label"].isin(VALID).all()}
    trials = pd.read_parquet(TRIALS_FILE).reset_index(drop=True)
    crit_summary = summarize_criteria(pd.read_parquet(CRITERIA_FILE))
    bm25 = BM25Searcher(trials)

    mined = mine_weak_pairs(cases, trials, crit_summary, bm25, exclude_case_ids=gold_cases)
    print(f"Mined {len(mined)} weak pairs from {mined['case_id'].nunique()} unlabeled cases:")
    print(mined["source"].value_counts().to_string())


if __name__ == "__main__":
    main()
