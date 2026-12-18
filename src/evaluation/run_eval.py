"""Score retrievers against the labeled gold set."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pandas as pd

from src.evaluation.metrics import ndcg_at_k, recall_at_k, reciprocal_rank
from src.retrieval.bm25_search import BM25Searcher
from src.retrieval.filters import eligible_mask, filter_ranking
from src.retrieval.fusion import reciprocal_rank_fusion

CASES_FILE = Path("eval/cases.json")
SHEET_FILE = Path("eval/label_sheet.csv")
TRIALS_FILE = Path("data/processed/trials.parquet")
INDEX_FILE = Path("data/processed/trial_embeddings.npy")
VALID = {"0", "1", "2"}
K = 10
DEPTH = 100

Ranker = Callable[[str], list[str]]


def load_grades(sheet: pd.DataFrame) -> dict[str, dict[str, int]]:
    """Map case id to {trial id: grade}, using labeled rows only."""
    labeled = sheet[sheet["label"].isin(VALID)]
    return {
        str(case_id): {str(n): int(float(str(g))) for n, g in zip(grp["nct_id"], grp["label"])}
        for case_id, grp in labeled.groupby("case_id")
    }


def score_ranking(ranked: list[str], grades: dict[str, int], k: int = K) -> dict:
    """Metrics for one ranked list against one case's grades."""
    relevant = {t for t, g in grades.items() if g >= 1}
    return {
        "recall": recall_at_k(ranked, relevant, k),
        "ndcg": ndcg_at_k(ranked, grades, k),
        "mrr": reciprocal_rank(ranked, relevant),
        "unjudged": sum(1 for t in ranked[:k] if t not in grades),
    }


def build_rankers(trials: pd.DataFrame) -> dict[str, Ranker]:
    """Return a ranking function per retriever (dense ones need the index file)."""
    bm25 = BM25Searcher(trials)

    def bm25_rank(query: str) -> list[str]:
        return list(bm25.search(query, k=DEPTH)["nct_id"])

    rankers: dict[str, Ranker] = {"bm25": bm25_rank}
    if INDEX_FILE.exists():
        from src.retrieval.dense import DenseSearcher, load_embeddings, make_encoder

        embeddings = load_embeddings(INDEX_FILE, len(trials))
        dense = DenseSearcher(trials, embeddings, make_encoder())

        def dense_rank(query: str) -> list[str]:
            return list(dense.search(query, k=DEPTH)["nct_id"])

        def hybrid_rank(query: str) -> list[str]:
            return reciprocal_rank_fusion([bm25_rank(query), dense_rank(query)])[:DEPTH]

        rankers["dense"] = dense_rank
        rankers["hybrid"] = hybrid_rank
    return rankers


def make_row(case_id, qname, rname, n_relevant, ranked, grades) -> dict:
    head = {"case": case_id, "query": qname, "retriever": rname, "relevant": n_relevant}
    return {**head, **score_ranking(ranked, grades)}


def main() -> None:
    cases = json.loads(CASES_FILE.read_text())
    sheet = pd.read_csv(SHEET_FILE, dtype=str, keep_default_na=False)
    grades = load_grades(sheet)
    complete = {c for c, g in sheet.groupby("case_id") if g["label"].isin(VALID).all()}
    trials = pd.read_parquet(TRIALS_FILE).reset_index(drop=True)
    rankers = build_rankers(trials)

    rows, skipped = [], 0
    for case in cases:
        case_grades = grades.get(case["id"], {})
        n_relevant = sum(1 for g in case_grades.values() if g >= 1)
        if case["id"] not in complete or n_relevant == 0:
            skipped += 1
            continue
        allowed = None
        if "age" in case and "sex" in case:
            mask = eligible_mask(trials, case["age"], case["sex"])
            allowed = set(trials.loc[mask, "nct_id"])
        queries = {"long": case["query"]}
        if "short_query" in case:
            queries["short"] = case["short_query"]
        for qname, query in queries.items():
            for rname, rank in rankers.items():
                ranked = rank(query)
                rows.append(make_row(case["id"], qname, rname, n_relevant, ranked, case_grades))
                if allowed is not None:
                    kept = filter_ranking(ranked, allowed)
                    rows.append(
                        make_row(case["id"], qname, rname + "+filter", n_relevant, kept, case_grades)
                    )

    print(f"Metrics at k={K}. Skipped {skipped} cases (unfinished or no relevant trial).\n")
    print(pd.DataFrame(rows).to_string(index=False, float_format="{:.3f}".format))


if __name__ == "__main__":
    main()
