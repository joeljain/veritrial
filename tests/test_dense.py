import numpy as np
import pandas as pd
import pytest

from src.retrieval.dense import DenseSearcher, load_embeddings

VOCAB = ["her2", "tnbc", "radiation"]


def fake_encoder(texts: list[str]) -> np.ndarray:
    vectors = np.array([[t.lower().count(w) for w in VOCAB] for t in texts], dtype=float)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.maximum(norms, 1e-9)


def make_trials() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "nct_id": ["A", "B", "C"],
            "title": ["her2 study", "tnbc study", "radiation study"],
            "status": ["RECRUITING"] * 3,
        }
    )


def test_returns_the_most_similar_trial_first():
    trials = make_trials()
    embeddings = fake_encoder(list(trials["title"]))
    result = DenseSearcher(trials, embeddings, fake_encoder).search("tnbc", k=2)
    assert result.iloc[0]["nct_id"] == "B"
    assert len(result) == 2


def test_stale_index_is_rejected(tmp_path):
    path = tmp_path / "emb.npy"
    np.save(path, np.zeros((5, 3)))
    with pytest.raises(ValueError):
        load_embeddings(path, expected_rows=7)
