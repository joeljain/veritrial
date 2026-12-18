"""MLflow run tracking helper with safe no-op fallback when MLflow is absent."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from src.eval.benchmark import BenchmarkSummary


def log_benchmark_run(
    run_name: str,
    params: dict[str, Any],
    summary: BenchmarkSummary,
    tracking_uri: str | None = None,
) -> dict[str, Any]:
    """Log evaluation parameters and metrics to MLflow if installed; always return payload."""
    metrics = {
        k: float(v)
        for k, v in asdict(summary).items()
        if isinstance(v, (int, float))
    }
    try:
        import mlflow

        if tracking_uri:
            mlflow.set_tracking_uri(tracking_uri)
        with mlflow.start_run(run_name=run_name):
            for key, val in params.items():
                mlflow.log_param(key, str(val))
            mlflow.log_metrics(metrics)
    except (ImportError, RuntimeError, ValueError, OSError):
        pass
    return {"run_name": run_name, "params": params, "metrics": metrics}
