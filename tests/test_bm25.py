import pandas as pd

from src.retrieval.bm25_search import BM25Searcher, tokenize


def make_trials() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "nct_id": ["A", "B", "C"],
            "title": ["HER2 positive study", "Radiation study", "Hormone therapy study"],
            "conditions": ["breast cancer", "breast cancer", "breast cancer"],
            "summary": ["drug for her2 tumors", "radiation after surgery", "tamoxifen use"],
            "criteria_text": ["her2 positive", "prior surgery", "postmenopausal"],
            "status": ["RECRUITING"] * 3,
        }
    )


def test_tokenize_lowercases_and_splits():
    assert tokenize("HER2-positive Stage II") == ["her2", "positive", "stage", "ii"]


def test_rare_term_finds_the_right_trial():
    results = BM25Searcher(make_trials()).search("her2", k=3)
    assert results.iloc[0]["nct_id"] == "A"


def test_returns_at_most_k_results():
    assert len(BM25Searcher(make_trials()).search("breast cancer", k=2)) == 2
