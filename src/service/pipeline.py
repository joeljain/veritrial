"""End-to-end clinical trial navigation pipeline uniting retrieval, DL, and calibration."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import Literal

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


class TrialMatch(BaseModel):
    """Ranked clinical trial candidate with optional criterion-level audit."""

    rank: int
    nct_id: str
    title: str
    phases: str
    conditions: str
    rerank_score: float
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
    """Production orchestrator combining retrieval, reranking, and calibrated auditing."""

    def __init__(
        self,
        trials: pd.DataFrame,
        criteria: pd.DataFrame,
        bm25: BM25Searcher,
        dense: DenseSearcher | None,
        scorer: Scorer,
        criterion_eval: CriterionEvaluator,
        artifacts_loaded: dict[str, bool],
    ) -> None:
        self.trials = trials.reset_index(drop=True)
        self.trial_lookup = self.trials.drop_duplicates("nct_id").set_index("nct_id")
        self.crit_by_trial = {
            str(nct): grp for nct, grp in criteria.groupby("nct_id", sort=False)
        }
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
        self.artifacts_loaded = artifacts_loaded

    @classmethod
    def from_artifacts(
        cls,
        trials_path: Path = TRIALS_FILE,
        criteria_path: Path = CRITERIA_FILE,
        index_path: Path = INDEX_FILE,
        reranker_dir: Path = FT_RERANKER_DIR,
        eligibility_ckpt: Path = ELIGIBILITY_CKPT,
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
        ce = CrossEncoder(reranker_model, device="cpu", max_length=MAX_LENGTH)
        ce.model.float()

        def score_pairs(pairs: list[tuple[str, str]]) -> list[float]:
            preds = ce.predict(pairs, batch_size=16, show_progress_bar=False)
            return [float(s) for s in preds]

        crit_eval, cal_loaded = make_calibrated_criterion_evaluator(encoder, eligibility_ckpt)
        artifacts = {
            "dense_index": dense is not None,
            "reranker_finetuned": reranker_dir.exists(),
            "eligibility_calibrated": cal_loaded,
            "lora_adapter": (DEFAULT_ADAPTER_DIR / "adapter_config.json").exists(),
        }
        return cls(trials, criteria, bm25, dense, score_pairs, crit_eval, artifacts)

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

        bm25_ids = list(self.bm25.search(query, k=100)["nct_id"])
        if self.dense is not None:
            dense_ids = list(self.dense.search(query, k=100)["nct_id"])
            fused = reciprocal_rank_fusion([bm25_ids, dense_ids])[:100]
        else:
            fused = bm25_ids

        if profile.age is not None or profile.sex is not None:
            age_val = profile.age if profile.age is not None else 50
            sex_val = profile.sex if profile.sex is not None else "ALL"
            mask = eligible_mask(self.trials, age_val, sex_val)
            allowed = set(self.trials.loc[mask, "nct_id"])
            candidates = filter_ranking(fused, allowed)
        else:
            candidates = fused
        t_retrieve = time.perf_counter()

        pool = candidates[:50]
        if pool:
            scores = self.scorer([(query, self.texts[nct]) for nct in pool])
            order = sorted(range(len(pool)), key=lambda i: -scores[i])
            ranked_pool = [(pool[i], float(scores[i])) for i in order]
        else:
            ranked_pool = []
        t_rerank = time.perf_counter()

        results: list[TrialMatch] = []
        for idx, (nct_id, score) in enumerate(ranked_pool[:top_k], start=1):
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
                    conditions=str(row["conditions"] or ""),
                    rerank_score=round(score, 4),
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
