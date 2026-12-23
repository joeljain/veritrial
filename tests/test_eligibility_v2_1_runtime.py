"""Verify calibrated v2.1 runtime loading, reason labels, and oncology safety invariants."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from src.models.train_eligibility import LABELS, CriterionEntailmentNet
from src.retrieval.dense import make_encoder
from src.service.pipeline import (
    ELIGIBILITY_V2_1_CKPT,
    ELIGIBILITY_V2_CKPT,
    make_calibrated_criterion_evaluator,
)
from tests.test_golden_audit_benchmark import GOLDEN_SYNTHETIC_NOTE


class _StubEncoder:
    """Deterministic offline stub encoder for CI runs without HF cache or /models/."""

    def __init__(self, dim: int = 8) -> None:
        self.dim = dim

    def encode(self, texts: list[str], **_kwargs) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            rng = np.random.default_rng(abs(hash(t)) % (2**32))
            vec = rng.normal(size=self.dim).astype(np.float32)
            norm = float(np.linalg.norm(vec)) or 1.0
            out[i] = vec / norm
        return out


def _save_synthetic_ckpt(path: Path, temperature: float, thresholds: dict[str, float]) -> None:
    torch.manual_seed(42)
    model = CriterionEntailmentNet(embed_dim=8)
    # Bias final layer strongly toward NOT_MET so semantic row produces a non-UNKNOWN NLI verdict
    with torch.no_grad():
        model.net[-1].weight.zero_()
        model.net[-1].bias.copy_(torch.tensor([3.0, -1.0, -1.0]))
    torch.save(
        {
            "state_dict": model.state_dict(),
            "embed_dim": 8,
            "labels": list(LABELS),
            "temperature": temperature,
            "thresholds": thresholds,
            "version": "v2.1" if temperature > 1.0 else "v2",
        },
        path,
    )


def test_ci_safe_calibrated_vs_uncalibrated_runtime_contract(tmp_path: Path) -> None:
    enc = _StubEncoder(dim=8)
    cal_ckpt = tmp_path / "elig_v2_1.pt"
    raw_ckpt = tmp_path / "elig_v2.pt"
    _save_synthetic_ckpt(cal_ckpt, temperature=2.508249, thresholds={"MET": 0.76, "NOT_MET": 0.35})
    _save_synthetic_ckpt(raw_ckpt, temperature=1.0, thresholds={"MET": 0.85, "NOT_MET": 0.40})

    criteria = pd.DataFrame(
        [
            {
                "criterion_id": 0,
                "kind": "exclusion",
                "text": "Receipt of live, attenuated vaccine within 30 days prior to enrollment.",
            },
            {
                "criterion_id": 1,
                "kind": "inclusion",
                "text": "Willingness to comply with protocol-specified follow-up visits.",
            },
        ]
    )

    ev_cal, loaded_cal = make_calibrated_criterion_evaluator(enc, cal_ckpt)
    assert loaded_cal is True
    a_cal, _ = ev_cal("NCT99999999", GOLDEN_SYNTHETIC_NOTE, criteria, "")
    by_id_cal = {v.criterion_id: v for v in a_cal.verdicts}
    assert by_id_cal[0].verdict == "UNKNOWN"
    assert by_id_cal[1].decision_source == "NLI_MODEL"
    assert "Calibrated" in by_id_cal[1].reason and "T=2.51" in by_id_cal[1].reason

    ev_raw, loaded_raw = make_calibrated_criterion_evaluator(enc, raw_ckpt)
    assert loaded_raw is True
    a_raw, _ = ev_raw("NCT99999999", GOLDEN_SYNTHETIC_NOTE, criteria, "")
    by_id_raw = {v.criterion_id: v for v in a_raw.verdicts}
    assert by_id_raw[1].decision_source == "NLI_MODEL"
    assert "Uncalibrated" in by_id_raw[1].reason and "T=1.00" in by_id_raw[1].reason


@pytest.mark.skipif(
    not ELIGIBILITY_V2_1_CKPT.exists(),
    reason="Local models/eligibility_classifier_v2_1.pt not tracked in CI",
)
def test_local_v2_1_checkpoint_metadata_and_oncology_guards() -> None:
    ckpt = torch.load(ELIGIBILITY_V2_1_CKPT, map_location="cpu", weights_only=True)
    assert ckpt["version"] == "v2.1"
    assert ckpt["temperature"] > 2.0
    assert 0.70 <= ckpt["thresholds"]["MET"] <= 0.85
    assert 0.34 <= ckpt["thresholds"]["NOT_MET"] <= 0.50

    enc = make_encoder()
    ev_v2_1, loaded = make_calibrated_criterion_evaluator(enc, ELIGIBILITY_V2_1_CKPT)
    assert loaded is True
    criteria = pd.DataFrame(
        [
            {
                "criterion_id": 0,
                "kind": "exclusion",
                "text": "Receipt of live, attenuated vaccine within 30 days prior to enrollment.",
            },
            {
                "criterion_id": 1,
                "kind": "inclusion",
                "text": "Availability of archived FFPE tumor tissue for biomarker testing.",
            },
        ]
    )
    assessment, _ = ev_v2_1("NCT99999999", GOLDEN_SYNTHETIC_NOTE, criteria, "")
    by_id = {v.criterion_id: v for v in assessment.verdicts}
    assert by_id[0].verdict == "UNKNOWN"
    assert by_id[1].verdict == "UNKNOWN"
    assert ELIGIBILITY_V2_CKPT.exists()
