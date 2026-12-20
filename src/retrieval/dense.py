"""Dense retrieval with a small sentence-embedding model."""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from src.retrieval.bm25_search import build_documents

logger = logging.getLogger(__name__)

MODEL_NAME = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
MAX_TOKENS = 256
CHUNK = 256
TRIALS_FILE = Path("data/processed/trials.parquet")
INDEX_FILE = Path("data/processed/trial_embeddings.npy")

Encoder = Callable[[list[str]], np.ndarray]


def make_encoder(model_name: str = MODEL_NAME) -> Encoder:
    """Load the model and return a function that embeds a list of texts."""
    from sentence_transformers import SentenceTransformer

    try:
        model = SentenceTransformer(model_name, device="cpu", local_files_only=True)
    except Exception:
        model = SentenceTransformer(model_name, device="cpu")
    model.max_seq_length = MAX_TOKENS

    def encode(texts: list[str]) -> np.ndarray:
        return model.encode(
            texts, batch_size=16, normalize_embeddings=True, show_progress_bar=False
        )

    return encode


def load_embeddings(path: Path, expected_rows: int) -> np.ndarray:
    """Load saved embeddings and refuse a stale index."""
    embeddings = np.load(path)
    if embeddings.shape[0] != expected_rows:
        raise ValueError(
            f"Index has {embeddings.shape[0]} rows but the corpus has {expected_rows}. "
            "Rebuild it with: python -m src.retrieval.dense"
        )
    return embeddings


class DenseSearcher:
    def __init__(self, trials: pd.DataFrame, embeddings: np.ndarray, encoder: Encoder):
        self.trials = trials.reset_index(drop=True)
        self.embeddings = embeddings
        self.encoder = encoder

    def search(self, query: str, k: int = 10) -> pd.DataFrame:
        vector = self.encoder([QUERY_PREFIX + query])[0]
        scores = self.embeddings @ vector  # cosine similarity: vectors are normalized
        top = scores.argsort()[::-1][:k]
        result = self.trials.iloc[top][["nct_id", "title", "status"]].copy()
        result["score"] = scores[top]
        return result


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # hide per-request noise
    trials = pd.read_parquet(TRIALS_FILE).reset_index(drop=True)
    docs = build_documents(trials)
    encoder = make_encoder()
    chunks = []
    for start in range(0, len(docs), CHUNK):
        chunks.append(encoder(docs[start : start + CHUNK]))
        logger.info("Encoded %d / %d", min(start + CHUNK, len(docs)), len(docs))
    np.save(INDEX_FILE, np.vstack(chunks).astype(np.float32))
    logger.info("Saved embeddings to %s", INDEX_FILE)


if __name__ == "__main__":
    main()
