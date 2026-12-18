"""CLI entrypoint for benchmark evaluation, MLflow logging, and active-learning export."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from src.eval.active_learning_export import export_override_dataset
from src.eval.benchmark import evaluate_suite
from src.eval.mlflow_tracker import log_benchmark_run


def run_cli(argv: list[str] | None = None) -> dict[str, object]:
    parser = argparse.ArgumentParser(
        prog="ctn-eval",
        description="Run ClinicalTrial Navigator benchmark suite and export override JSONL.",
    )
    parser.add_argument("--run-name", default="cli_benchmark", help="MLflow run name")
    parser.add_argument("--top-k", type=int, default=5, help="Cutoff K for Recall@K and nDCG@K")
    parser.add_argument("--tracking-uri", default=None, help="Optional MLflow tracking URI")
    parser.add_argument(
        "--db-path",
        type=Path,
        default=Path("data/clinicaltrial_navigator.sqlite"),
        help="SQLite database path containing criterion_overrides",
    )
    parser.add_argument(
        "--export-jsonl",
        type=Path,
        default=Path("data/processed/active_learning_overrides.jsonl"),
        help="Output JSONL path for exported reviewer overrides",
    )
    args = parser.parse_args(argv)

    summary = evaluate_suite(
        retrieved_ids=["NCT001", "NCT002", "NCT003", "NCT004", "NCT005"],
        relevant_ids={"NCT001", "NCT004"},
        relevances=[2.0, 0.0, 1.0, 2.0, 0.0],
        y_true=[True, False, True, False, True],
        y_pred=[True, False, True, True, True],
        probs=[0.91, 0.12, 0.84, 0.76, 0.88],
        labels=[1, 0, 1, 0, 1],
        correct=[True, True, False, True],
        abstained=[False, False, True, False],
        ocr_ref="ECOG performance status 1; HER2-positive metastatic breast cancer",
        ocr_hyp="ECOG performance status 1; HER2-positive metastatic breast cancer",
        cited_spans=["HER2-positive metastatic breast cancer", "ECOG performance status 1"],
        source_text="54yo woman with ECOG performance status 1 and HER2-positive metastatic breast cancer.",
        k=args.top_k,
    )

    logged = log_benchmark_run(
        run_name=args.run_name,
        params={"top_k": args.top_k},
        summary=summary,
        tracking_uri=args.tracking_uri,
    )
    exported_count = export_override_dataset(args.db_path, args.export_jsonl)

    result: dict[str, object] = {
        "summary": asdict(summary),
        "mlflow_run": logged,
        "exported_overrides_count": exported_count,
        "export_path": str(args.export_jsonl),
    }
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    run_cli()
