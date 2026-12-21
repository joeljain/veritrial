"""End-to-end clinical trial navigation pipeline uniting retrieval, DL, LTR, SHAP, and rules."""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import torch
from pydantic import BaseModel, Field

from src.agent.local_parser import DEFAULT_ADAPTER_DIR, parse_patient_local
from src.agent.safety import audit_trial_verdicts, detect_prompt_injection
from src.agent.schemas import (
    CriterionVerdict,
    PatientProfile,
    TrialAssessment,
    summarize_verdicts,
)
from src.eligibility.rule_engine import evaluate_criterion_rule, extract_clinical_facts
from src.models.calibration import apply_abstention, softmax_np
from src.models.train_eligibility import (
    LABELS,
    CriterionEntailmentNet,
    pair_interaction_features,
    weak_criterion_label,
)
from src.ranking.dataset import FEATURE_COLS, summarize_criteria
from src.ranking.features import clinical_features
from src.ranking.shap_explainer import compute_rank_contributions
from src.retrieval.bm25_search import BM25Searcher
from src.retrieval.dense import DenseSearcher, load_embeddings, make_encoder
from src.retrieval.filters import eligible_mask, filter_ranking
from src.retrieval.fusion import reciprocal_rank_fusion
from src.retrieval.rerank import MAX_LENGTH, Scorer, trial_text

logger = logging.getLogger(__name__)

TRIALS_FILE = Path("data/processed/trials.parquet")
CRITERIA_FILE = Path("data/processed/criteria.parquet")
INDEX_FILE = Path("data/processed/trial_embeddings.npy")
FT_RERANKER_DIR = Path("models/reranker-bge-ft")
ELIGIBILITY_CKPT = Path("models/eligibility_classifier.pt")
LTR_MODEL_FILE = Path("models/ltr_lambdamart.txt")

# Transparent clinical compatibility guardrail weights blended with neural/LTR ranking
# so incompatible settings, receptors, CNS requirements, or supportive-care studies
# never outrank clinically compatible oncology trials.
CLINICAL_COMPAT_WEIGHTS: dict[str, float] = {
    "marker_matches": 0.18,
    "setting_match": 0.12,
    "marker_conflicts": -0.45,
    "exc_marker_hits": -0.35,
    "her2_low_conflict": -0.45,
    "setting_conflict": -0.35,
    "early_stage_conflict": -0.40,
    "first_line_conflict": -0.30,
    "brain_met_conflict": -0.45,
    "supportive_care_mismatch": -0.50,
}


class TrialMatch(BaseModel):
    """Ranked clinical trial candidate with SHAP attributions and optional criterion audit."""

    rank: int
    nct_id: str
    title: str
    phases: str
    overall_status: str = ""
    conditions: str
    rerank_score: float
    raw_rerank_score: float | None = None
    shap_contributions: dict[str, float] = Field(default_factory=dict)
    assessment: TrialAssessment | None = None
    unsupported_claim_rate: float = 0.0


class NavigationResponse(BaseModel):
    """Full structured response returned by the ClinicalTrialNavigator service."""

    case_id: str | None = None
    audit_id: str | None = None
    query: str
    patient_profile: PatientProfile
    injection_warnings: list[str] = Field(default_factory=list)
    total_candidates_after_filter: int
    latency_ms: dict[str, float]
    artifacts_loaded: dict[str, bool]
    results: list[TrialMatch]


CriterionEvaluator = Callable[[str, str, pd.DataFrame, str], tuple[TrialAssessment, float]]


def _encode_batch(encoder, texts: list[str]) -> np.ndarray:
    if hasattr(encoder, "encode"):
        vecs = encoder.encode(texts, show_progress_bar=False)
    else:
        vecs = encoder(texts)
    return np.asarray(vecs, dtype=np.float32)


def _load_ltr_booster(model_path: Path = LTR_MODEL_FILE) -> Any | None:
    if not model_path.exists():
        return None
    try:
        import lightgbm as lgb

        booster = lgb.Booster(model_file=str(model_path))
        if booster.num_feature() != len(FEATURE_COLS):
            logger.warning(
                "LTR model feature count (%d) != expected (%d); ignoring %s",
                booster.num_feature(),
                len(FEATURE_COLS),
                model_path,
            )
            return None
        return booster
    except (ImportError, OSError, RuntimeError, ValueError):
        logger.warning("Failed to load LightGBM LTR model from %s", model_path, exc_info=True)
        return None


def make_calibrated_criterion_evaluator(
    encoder,
    ckpt_path: Path = ELIGIBILITY_CKPT,
    threshold: float = 0.65,
) -> tuple[CriterionEvaluator, bool]:
    """Load trained PyTorch CriterionEntailmentNet + temperature scaler if available."""
    model: CriterionEntailmentNet | None = None
    temperature = 1.0
    labels = list(LABELS)
    calibrated_loaded = False

    if ckpt_path.exists():
        try:
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            model = CriterionEntailmentNet(embed_dim=int(ckpt["embed_dim"]))
            model.load_state_dict(ckpt["state_dict"])
            model.eval()
            temperature = float(ckpt["temperature"])
            labels = list(ckpt.get("labels", LABELS))
            calibrated_loaded = True
        except (OSError, RuntimeError, KeyError, ValueError):
            logger.warning("Failed to load eligibility checkpoint; using rule fallback", exc_info=True)
            model = None

    def evaluate(
        nct_id: str,
        patient_query: str,
        criteria_rows: pd.DataFrame,
        raw_trial_text: str,
    ) -> tuple[TrialAssessment, float]:
        rows = [
            (
                int(getattr(r, "criterion_id", idx)),
                str(r.kind or "unknown"),
                str(r.text or "").strip(),
            )
            for idx, r in enumerate(criteria_rows.itertuples(index=False))
            if str(r.text or "").strip()
        ]
        if not rows:
            return TrialAssessment(nct_id=nct_id, status="POSSIBLE", verdicts=[]), 0.0

        facts = extract_clinical_facts(patient_query)
        verdict_slots: list[CriterionVerdict | None] = [None] * len(rows)
        neural_indices: list[int] = []

        # Layer 1: Deterministic neurosymbolic clinical rule engine + abstention guards
        for i, (cid, kind, text) in enumerate(rows):
            safe_kind = kind if kind in ("inclusion", "exclusion", "unknown") else "unknown"
            rule_hit = evaluate_criterion_rule(facts, safe_kind, text)
            if rule_hit is not None:
                verdict_slots[i] = CriterionVerdict(
                    criterion_id=cid,
                    kind=safe_kind,  # type: ignore[arg-type]
                    verdict=rule_hit.verdict,
                    evidence_quote=text,
                    confidence=float(rule_hit.confidence),
                    decision_source="RULE_ENGINE",
                    reason=rule_hit.reason,
                )
            else:
                neural_indices.append(i)

        # Layer 2: Calibrated neural classifier only for unresolved semantic criteria
        if neural_indices:
            sub_rows = [rows[i] for i in neural_indices]
            if model is not None:
                q_vec = _encode_batch(encoder, [patient_query])[0]
                t_vecs = _encode_batch(encoder, [text for _, _, text in sub_rows])
                u = np.repeat(q_vec[None, :], len(sub_rows), axis=0)
                extra = np.stack(
                    [pair_interaction_features(patient_query, kind, text) for _, kind, text in sub_rows]
                )
                features = np.concatenate(
                    [u, t_vecs, np.abs(u - t_vecs), u * t_vecs, extra], axis=1
                ).astype(np.float32)
                with torch.no_grad():
                    logits = model(torch.tensor(features, dtype=torch.float32)).numpy()
                probs = softmax_np(logits, temperature=temperature)
                preds = apply_abstention(probs, labels, threshold=threshold)

                for slot_idx, (cid, kind, text), pred, prob_row in zip(
                    neural_indices, sub_rows, preds, probs
                ):
                    conf = float(np.max(prob_row))
                    safe_kind = kind if kind in ("inclusion", "exclusion", "unknown") else "unknown"
                    verdict_slots[slot_idx] = CriterionVerdict(
                        criterion_id=cid,
                        kind=safe_kind,  # type: ignore[arg-type]
                        verdict=pred,  # type: ignore[arg-type]
                        evidence_quote=text,
                        confidence=float(conf),
                        decision_source="NLI_MODEL",
                        reason=f"Calibrated {pred} (p={conf:.2f}, T={temperature:.2f})",
                    )
            else:
                for slot_idx, (cid, kind, text) in zip(neural_indices, sub_rows):
                    pred = weak_criterion_label(patient_query, kind, text)
                    safe_kind = kind if kind in ("inclusion", "exclusion", "unknown") else "unknown"
                    verdict_slots[slot_idx] = CriterionVerdict(
                        criterion_id=cid,
                        kind=safe_kind,  # type: ignore[arg-type]
                        verdict=pred,  # type: ignore[arg-type]
                        evidence_quote=text,
                        confidence=0.80,
                        decision_source="RULE_ENGINE",
                        reason=f"Deterministic clinical rule -> {pred}",
                    )

        verdicts = [v for v in verdict_slots if v is not None]
        verified, unsupported_rate = audit_trial_verdicts(verdicts, raw_trial_text)
        status = summarize_verdicts(verified)
        return TrialAssessment(nct_id=nct_id, status=status, verdicts=verified), unsupported_rate

    return evaluate, calibrated_loaded


class ClinicalTrialNavigator:
    """Production orchestrator combining retrieval, clinical-aware LTR/SHAP, and auditing."""

    def __init__(
        self,
        trials: pd.DataFrame,
        criteria: pd.DataFrame,
        bm25: BM25Searcher,
        dense: DenseSearcher | None,
        scorer: Scorer,
        criterion_eval: CriterionEvaluator,
        artifacts_loaded: dict[str, bool],
        ltr_model: Any | None = None,
    ) -> None:
        self.trials = trials.reset_index(drop=True)
        self.trial_lookup = self.trials.drop_duplicates("nct_id").set_index("nct_id")
        self.crit_by_trial = {
            str(nct): grp for nct, grp in criteria.groupby("nct_id", sort=False)
        }
        self.criteria_summary = summarize_criteria(criteria) if not criteria.empty else {}
        self.texts = {
            str(n): trial_text(t, c, k)
            for n, t, c, k in zip(
                self.trials["nct_id"],
                self.trials["title"],
                self.trials["conditions"],
                self.trials["criteria_text"],
            )
        }
        self.bm25 = bm25
        self.dense = dense
        self.scorer = scorer
        self.criterion_eval = criterion_eval
        self.ltr_model = ltr_model
        self.artifacts_loaded = dict(artifacts_loaded)
        self.artifacts_loaded.setdefault("ltr_lambdamart", ltr_model is not None)

    @classmethod
    def from_artifacts(
        cls,
        trials_path: Path = TRIALS_FILE,
        criteria_path: Path = CRITERIA_FILE,
        index_path: Path = INDEX_FILE,
        reranker_dir: Path = FT_RERANKER_DIR,
        eligibility_ckpt: Path = ELIGIBILITY_CKPT,
        ltr_model_path: Path = LTR_MODEL_FILE,
    ) -> ClinicalTrialNavigator:
        """Load processed parquet tables, embeddings, and trained ML checkpoints."""
        from sentence_transformers import CrossEncoder

        trials = pd.read_parquet(trials_path).reset_index(drop=True)
        criteria = pd.read_parquet(criteria_path)
        bm25 = BM25Searcher(trials)

        encoder = make_encoder()
        dense: DenseSearcher | None = None
        if index_path.exists():
            embeddings = load_embeddings(index_path, len(trials))
            dense = DenseSearcher(trials, embeddings, encoder)

        reranker_model = str(reranker_dir) if reranker_dir.exists() else "BAAI/bge-reranker-base"
        device = os.environ.get("VERITRIAL_DEVICE") or (
            "mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu"
        )
        try:
            ce = CrossEncoder(
                reranker_model, device=device, max_length=MAX_LENGTH, local_files_only=True
            )
        except Exception:
            ce = CrossEncoder(reranker_model, device=device, max_length=MAX_LENGTH)
        ce.model.float()

        def score_pairs(pairs: list[tuple[str, str]]) -> list[float]:
            preds = ce.predict(pairs, batch_size=16, show_progress_bar=False)
            return [float(s) for s in preds]

        crit_eval, cal_loaded = make_calibrated_criterion_evaluator(encoder, eligibility_ckpt)
        ltr_model = _load_ltr_booster(ltr_model_path)
        artifacts = {
            "dense_index": dense is not None,
            "reranker_finetuned": reranker_dir.exists(),
            "ltr_lambdamart": ltr_model is not None,
            "eligibility_calibrated": cal_loaded,
            "lora_adapter": (DEFAULT_ADAPTER_DIR / "adapter_config.json").exists(),
        }
        return cls(
            trials,
            criteria,
            bm25,
            dense,
            score_pairs,
            crit_eval,
            artifacts,
            ltr_model=ltr_model,
        )

    def _score_and_explain_pool(
        self,
        query: str,
        pool: list[str],
        bm25_scores: dict[str, float],
        bm25_rr: dict[str, float],
        dense_rr: dict[str, float],
        hybrid_rr: dict[str, float],
    ) -> list[tuple[str, float, float, dict[str, float]]]:
        """Compute clinical-aware ranking scores and faithful per-trial feature attributions."""
        if not pool:
            return []

        ce_scores = [float(s) for s in self.scorer([(query, self.texts[nct]) for nct in pool])]
        feat_rows: list[dict[str, float]] = []
        compat_deltas: list[dict[str, float]] = []

        for nct_id, ce_score in zip(pool, ce_scores):
            row = self.trial_lookup.loc[nct_id]
            crit = self.criteria_summary.get(
                nct_id, {"inc_text": "", "exc_text": "", "n_inc": 0, "n_exc": 0}
            )
            dom = clinical_features(
                query=query,
                title=str(row["title"] or ""),
                inclusion_text=str(crit["inc_text"]),
                exclusion_text=str(crit["exc_text"]),
                phases=str(row["phases"] or ""),
                n_inclusion=int(crit["n_inc"]),
                n_exclusion=int(crit["n_exc"]),
            )
            rec: dict[str, float] = {
                "bm25_score": float(bm25_scores.get(nct_id, 0.0)),
                "bm25_rr": float(bm25_rr.get(nct_id, 0.0)),
                "dense_rr": float(dense_rr.get(nct_id, 0.0)),
                "hybrid_rr": float(hybrid_rr.get(nct_id, 0.0)),
                "rerank_score": ce_score,
                **dom,
            }
            feat_rows.append(rec)
            deltas = {
                k: round(rec[k] * w, 4)
                for k, w in CLINICAL_COMPAT_WEIGHTS.items()
                if rec.get(k, 0.0) != 0.0
            }
            compat_deltas.append(deltas)

        feat_matrix = np.array(
            [[row[col] for col in FEATURE_COLS] for row in feat_rows], dtype=float
        )

        ltr_tree_shaps: list[dict[str, float]] | None = None
        ltr_scores: np.ndarray | None = None
        if self.ltr_model is not None:
            try:
                raw_ltr = np.asarray(self.ltr_model.predict(feat_matrix), dtype=float)
                ltr_scores = raw_ltr
                ltr_tree_shaps = compute_rank_contributions(
                    self.ltr_model, feat_matrix, FEATURE_COLS
                )
            except (RuntimeError, TypeError, ValueError):
                logger.warning("LTR inference failed; falling back to CE + clinical guardrail", exc_info=True)
                ltr_scores = None
                ltr_tree_shaps = None

        scored: list[tuple[str, float, float, dict[str, float]]] = []
        for i, nct_id in enumerate(pool):
            ce_score = ce_scores[i]
            clinical_adj = sum(compat_deltas[i].values())
            if ltr_scores is not None and ltr_tree_shaps is not None:
                # Blend normalized LightGBM LTR signal + CrossEncoder + clinical guardrail
                ltr_prob = float(1.0 / (1.0 + np.exp(-np.clip(ltr_scores[i], -20.0, 20.0))))
                final_score = 0.80 * ce_score + 0.20 * ltr_prob + clinical_adj
                combined_shap: dict[str, float] = {
                    k: round(float(v), 4)
                    for k, v in ltr_tree_shaps[i].items()
                    if abs(float(v)) >= 1e-4
                }
                for feat_k, delta_v in compat_deltas[i].items():
                    combined_shap[feat_k] = round(combined_shap.get(feat_k, 0.0) + delta_v, 4)
                combined_shap.setdefault("rerank_score", round(ce_score, 4))
            else:
                final_score = ce_score + clinical_adj
                combined_shap = {
                    "rerank_score": round(ce_score, 4),
                    "hybrid_rr": round(feat_rows[i]["hybrid_rr"], 4),
                    **compat_deltas[i],
                }
            # Sort attributions by absolute impact descending for crisp SHAP drawer display
            ordered_shap = dict(
                sorted(combined_shap.items(), key=lambda kv: -abs(kv[1]))
            )
            scored.append((nct_id, final_score, ce_score, ordered_shap))

        scored.sort(key=lambda item: (-item[1], -item[2]))
        return scored

    def navigate(
        self,
        query: str,
        top_k: int = 5,
        audit_top: int = 3,
        age_override: int | None = None,
        sex_override: Literal["FEMALE", "MALE", "ALL"] | None = None,
    ) -> NavigationResponse:
        """Run the full end-to-end clinical trial search and eligibility audit pipeline."""
        t0 = time.perf_counter()
        warnings = detect_prompt_injection(query)
        profile = parse_patient_local(query)
        if age_override is not None:
            profile = profile.model_copy(update={"age": age_override})
        if sex_override is not None:
            profile = profile.model_copy(update={"sex": sex_override})
        t_parse = time.perf_counter()

        bm25_df = self.bm25.search(query, k=100)
        bm25_ids = list(bm25_df["nct_id"])
        bm25_scores = dict(zip(bm25_df["nct_id"], bm25_df["score"]))
        bm25_rr = {nct: 1.0 / rank for rank, nct in enumerate(bm25_ids, start=1)}

        dense_rr: dict[str, float] = {}
        if self.dense is not None:
            dense_ids = list(self.dense.search(query, k=100)["nct_id"])
            dense_rr = {nct: 1.0 / rank for rank, nct in enumerate(dense_ids, start=1)}
            fused = reciprocal_rank_fusion([bm25_ids, dense_ids])[:100]
        else:
            fused = bm25_ids
        hybrid_rr = {nct: 1.0 / rank for rank, nct in enumerate(fused, start=1)}

        if profile.age is not None or profile.sex is not None:
            age_val = profile.age if profile.age is not None else 50
            sex_val = profile.sex if profile.sex is not None else "ALL"
            mask = eligible_mask(self.trials, age_val, sex_val)
            allowed = set(self.trials.loc[mask, "nct_id"])
            candidates = filter_ranking(fused, allowed)
        else:
            candidates = fused
        t_retrieve = time.perf_counter()

        rerank_pool = max(top_k, int(os.environ.get("VERITRIAL_RERANK_POOL", "24")))
        pool = candidates[:rerank_pool]
        ranked_pool = self._score_and_explain_pool(
            query, pool, bm25_scores, bm25_rr, dense_rr, hybrid_rr
        )
        t_rerank = time.perf_counter()

        results: list[TrialMatch] = []
        for idx, (nct_id, score, raw_ce, shap_map) in enumerate(ranked_pool[:top_k], start=1):
            row = self.trial_lookup.loc[nct_id]
            assessment: TrialAssessment | None = None
            unsupported_rate = 0.0
            if idx <= audit_top:
                crit_df = self.crit_by_trial.get(nct_id, pd.DataFrame())
                raw_crit = str(row["criteria_text"] or "")
                assessment, unsupported_rate = self.criterion_eval(
                    nct_id, query, crit_df, raw_crit
                )
            results.append(
                TrialMatch(
                    rank=idx,
                    nct_id=nct_id,
                    title=str(row["title"] or ""),
                    phases=str(row["phases"] or "NA"),
                    overall_status=str(row["status"] or "") if "status" in row.index else "",
                    conditions=str(row["conditions"] or ""),
                    rerank_score=round(score, 4),
                    raw_rerank_score=round(raw_ce, 4),
                    shap_contributions=shap_map,
                    assessment=assessment,
                    unsupported_claim_rate=round(unsupported_rate, 4),
                )
            )
        t_audit = time.perf_counter()

        return NavigationResponse(
            query=query,
            patient_profile=profile,
            injection_warnings=warnings,
            total_candidates_after_filter=len(candidates),
            latency_ms={
                "parse_ms": round((t_parse - t0) * 1000, 1),
                "retrieve_ms": round((t_retrieve - t_parse) * 1000, 1),
                "rerank_ms": round((t_rerank - t_retrieve) * 1000, 1),
                "eligibility_ms": round((t_audit - t_rerank) * 1000, 1),
                "total_ms": round((t_audit - t0) * 1000, 1),
            },
            artifacts_loaded=self.artifacts_loaded,
            results=results,
        )
