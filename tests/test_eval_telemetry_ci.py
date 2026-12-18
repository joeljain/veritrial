from pathlib import Path

from src.eval.benchmark import evaluate_suite
from src.eval.mlflow_tracker import log_benchmark_run
from src.service.telemetry import PipelineTelemetry


def test_benchmark_suite_and_mlflow_payload() -> None:
    summary = evaluate_suite(
        retrieved_ids=["NCT001", "NCT002", "NCT003"],
        relevant_ids={"NCT001", "NCT003"},
        relevances=[2.0, 0.0, 1.0],
        y_true=[True, False, True, False],
        y_pred=[True, False, True, True],
        probs=[0.92, 0.15, 0.85, 0.78],
        labels=[1, 0, 1, 0],
        correct=[True, True, False],
        abstained=[False, False, True],
        ocr_ref="HER2-positive breast cancer",
        ocr_hyp="HER2-positive breast cancer",
        cited_spans=["HER2-positive breast cancer"],
        source_text="Patient has HER2-positive breast cancer with ECOG 1.",
        k=3,
    )
    assert summary.recall_at_k > 0.0
    assert summary.mrr == 1.0
    assert summary.ndcg_at_k > 0.5
    assert summary.criterion_f1 > 0.5
    assert 0.0 <= summary.ece <= 1.0
    assert 0.0 <= summary.brier_score <= 1.0
    assert summary.selective_coverage < 1.0
    assert summary.ocr_cer == 0.0
    assert summary.citation_accuracy == 1.0

    logged = log_benchmark_run("baseline_eval", {"top_k": 3}, summary)
    assert logged["metrics"]["mrr"] == 1.0


def test_telemetry_and_ci_workflow_exists() -> None:
    telem = PipelineTelemetry()
    with telem.stage("retrieval"):
        _ = sum(i * i for i in range(1000))
    assert "retrieval" in telem.stage_ms
    assert telem.total_ms() >= 0.0
    assert telem.peak_memory_mb >= 0.0
    assert Path(".github/workflows/ci.yml").exists()
