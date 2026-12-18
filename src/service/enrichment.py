"""Enrichment helpers attaching filtered search, SHAP contributions, and abstention guards."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.eligibility.abstention import apply_selective_abstention
from src.ranking.shap_explainer import compute_rank_contributions
from src.retrieval.filtered_search import TrialFilterSpec, filter_trials


def apply_pipeline_filters(
    trials: list[dict[str, Any]],
    profile: dict[str, Any],
) -> list[dict[str, Any]]:
    """Filter candidate trial dicts using patient profile age and sex constraints."""
    age = profile.get("age")
    sex = profile.get("sex")
    spec = TrialFilterSpec(
        age=int(age) if isinstance(age, (int, float)) else None,
        sex=str(sex) if isinstance(sex, str) and sex else None,
    )
    return filter_trials(trials, spec)


def attach_shap_contributions(
    results: list[dict[str, Any]],
    feature_matrix: np.ndarray | None = None,
    feature_names: list[str] | None = None,
    ranker_model: Any = None,
) -> list[dict[str, Any]]:
    """Attach per-trial SHAP contribution dicts to result items."""
    if not results:
        return results

    if feature_matrix is None:
        scores = np.array(
            [
                [
                    float(r.get("score", 0.0)),
                    float(r.get("bm25_score", 0.0)),
                    float(r.get("dense_score", 0.0)),
                ]
                for r in results
            ],
            dtype=float,
        )
        names = feature_names or ["score", "bm25_score", "dense_score"]
    else:
        scores = feature_matrix
        names = feature_names or [f"f_{i}" for i in range(scores.shape[1])]

    contribs = compute_rank_contributions(ranker_model, scores, names)
    enriched: list[dict[str, Any]] = []
    for item, shap_map in zip(results, contribs, strict=False):
        updated = dict(item)
        updated["shap_contributions"] = shap_map
        enriched.append(updated)
    return enriched


def guard_assessment_verdicts(
    assessment: dict[str, Any],
    min_met_confidence: float = 0.70,
    min_not_met_confidence: float = 0.70,
) -> dict[str, Any]:
    """Run selective abstention across all criterion verdicts in a TrialAssessment dict."""
    verdicts = assessment.get("verdicts")
    if not isinstance(verdicts, list):
        return assessment

    guarded: list[dict[str, Any]] = []
    for raw_v in verdicts:
        if not isinstance(raw_v, dict):
            continue
        v = dict(raw_v)
        label = str(v.get("verdict", "UNKNOWN")).upper()
        if label not in {"MET", "NOT_MET", "UNKNOWN"}:
            label = "UNKNOWN"
        conf = float(v.get("confidence", 0.0))
        quote = str(v.get("evidence_quote", "")).strip()

        calibrated = apply_selective_abstention(
            predicted_verdict=label,  # type: ignore[arg-type]
            probability=conf,
            has_evidence_quote=bool(quote),
            min_met_confidence=min_met_confidence,
            min_not_met_confidence=min_not_met_confidence,
        )
        v["verdict"] = calibrated.verdict
        v["confidence"] = calibrated.calibrated_probability
        v["abstained"] = calibrated.abstained
        if calibrated.abstention_reason:
            v["abstention_reason"] = calibrated.abstention_reason
        guarded.append(v)

    updated = dict(assessment)
    updated["verdicts"] = guarded
    return updated
