"""CI-safe tests verifying blind oncology evaluator lock guards and metrics."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from scripts.eval_oncology_blind import evaluate_oncology_benchmark
from src.models.train_eligibility import LABELS, CriterionEntailmentNet


class _StubEncoder:
    def __init__(self, dim: int = 8) -> None:
        self.dim = dim

    def encode(self, texts: list[str], **_kwargs) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            rng = np.random.default_rng(abs(hash(t)) % (2**32))
            v = rng.normal(size=self.dim).astype(np.float32)
            out[i] = v / (float(np.linalg.norm(v)) or 1.0)
        return out


def _make_ckpt(path: Path, temperature: float, thresholds: dict[str, float]) -> None:
    torch.manual_seed(7)
    model = CriterionEntailmentNet(embed_dim=8)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "embed_dim": 8,
            "labels": list(LABELS),
            "temperature": temperature,
            "thresholds": thresholds,
        },
        path,
    )


def test_eval_oncology_blind_refuses_unlabeled_sheet(tmp_path: Path) -> None:
    sheet = tmp_path / "sheet.csv"
    pd.DataFrame(
        [
            {
                "pair_id": "onc_001",
                "patient_id": "p1",
                "nct_id": "NCT99990001",
                "kind": "inclusion",
                "criterion_text": "Age >= 18 years.",
                "patient_note": "55-year-old woman with HER2+ breast cancer.",
                "gold_label": "",
            }
        ]
    ).to_csv(sheet, index=False)

    with pytest.raises(ValueError, match="unlabeled rows"):
        evaluate_oncology_benchmark(sheet, annotator_type="author_blind", encoder=_StubEncoder(), n_bootstrap=20)


def test_eval_oncology_blind_runs_paired_v2_vs_v2_1_audit(tmp_path: Path) -> None:
    sheet = tmp_path / "labeled.csv"
    rows = [
        ("onc_001", "p1", "NCT99990001", "inclusion", "Age >= 18 years.", "55-year-old woman with HER2+ metastatic breast cancer. ECOG PS 1.", "MET"),
        ("onc_002", "p1", "NCT99990001", "exclusion", "Receipt of live, attenuated vaccine within 30 days.", "55-year-old woman with HER2+ metastatic breast cancer. ECOG PS 1.", "UNKNOWN"),
        ("onc_003", "p2", "NCT99990002", "inclusion", "Diagnosis of Stage I-II early breast cancer.", "62-year-old woman with metastatic TNBC.", "NOT_MET"),
        ("onc_004", "p2", "NCT99990002", "exclusion", "Pregnant or breastfeeding.", "62-year-old man with metastatic prostate cancer.", "NOT_MET"),
    ]
    pd.DataFrame(
        rows,
        columns=["pair_id", "patient_id", "nct_id", "kind", "criterion_text", "patient_note", "gold_label"],
    ).to_csv(sheet, index=False)

    c_v2 = tmp_path / "v2.pt"
    c_v2_1 = tmp_path / "v2_1.pt"
    _make_ckpt(c_v2, temperature=1.0, thresholds={"MET": 0.85, "NOT_MET": 0.40})
    _make_ckpt(c_v2_1, temperature=2.508249, thresholds={"MET": 0.76, "NOT_MET": 0.35})

    res = evaluate_oncology_benchmark(
        sheet_path=sheet,
        annotator_type="independent_clinician",
        encoder=_StubEncoder(),
        checkpoints={"v2": c_v2, "v2_1": c_v2_1},
        n_bootstrap=40,
        check_leakage=False,
    )
    assert res["n_pairs"] == 4
    assert res["n_patients"] == 2
    assert "v2_1_minus_v2_nli_only" in res["paired_deltas"]
    assert "delta_ece_10bin" in res["paired_deltas"]["v2_1_minus_v2_nli_only"]["point_estimate"]
    assert res["variants"]["v2_1_neurosymbolic"]["rule_audit"]["rule_fire_count"] >= 1
