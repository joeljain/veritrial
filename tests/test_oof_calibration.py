"""Unit test for deterministic patient-grouped fold assignment."""

from __future__ import annotations

from scripts.oof_calibrate_trialgpt_v2 import assign_patient_folds


def test_assign_patient_folds_disjoint_and_deterministic() -> None:
    patients = [f"p{i % 13:02d}" for i in range(65)]
    f1 = assign_patient_folds(patients, n_folds=5, seed=42)
    f2 = assign_patient_folds(patients, n_folds=5, seed=42)
    assert (f1 == f2).all()
    assert set(f1.tolist()) == {0, 1, 2, 3, 4}
    seen: dict[str, int] = {}
    for p, f in zip(patients, f1.tolist()):
        assert seen.setdefault(p, f) == f
