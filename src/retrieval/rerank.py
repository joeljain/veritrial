"""Rerank a candidate list with a cross-encoder."""

from __future__ import annotations

from collections.abc import Callable

MODEL_NAME = "BAAI/bge-reranker-base"
MAX_LENGTH = 512

Scorer = Callable[[list[tuple[str, str]]], list[float]]


def make_scorer(model_name: str = MODEL_NAME) -> Scorer:
    """Load a cross-encoder on the CPU and return a pair-scoring function."""
    from sentence_transformers import CrossEncoder

    try:
        model = CrossEncoder(
            model_name, device="cpu", max_length=MAX_LENGTH, local_files_only=True
        )
    except Exception:
        model = CrossEncoder(model_name, device="cpu", max_length=MAX_LENGTH)

    def score(pairs: list[tuple[str, str]]) -> list[float]:
        scores = model.predict(pairs, batch_size=8, show_progress_bar=False)
        return [float(s) for s in scores]

    return score


def trial_text(title: object, conditions: object, criteria: object) -> str:
    """Searchable text for one trial: title, conditions, then eligibility criteria."""
    parts = [p for p in (title, conditions, criteria) if isinstance(p, str) and p]
    return " | ".join(parts)


def rerank(
    query: str, ranked: list[str], texts: dict[str, str], scorer: Scorer, top: int = 50
) -> list[str]:
    """Reorder the top candidates by cross-encoder score; keep the tail as it was."""
    head, tail = ranked[:top], ranked[top:]
    scores = scorer([(query, texts[trial_id]) for trial_id in head])
    order = sorted(range(len(head)), key=lambda i: -scores[i])
    return [head[i] for i in order] + tail
