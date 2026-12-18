from pathlib import Path

from src.eval.cli import run_cli


def test_eval_cli_runs_benchmark_and_exports_overrides(tmp_path: Path) -> None:
    missing_db = tmp_path / "nonexistent.sqlite"
    out_jsonl = tmp_path / "overrides.jsonl"

    payload = run_cli(
        [
            "--run-name",
            "test_cli_run",
            "--top-k",
            "3",
            "--db-path",
            str(missing_db),
            "--export-jsonl",
            str(out_jsonl),
        ]
    )
    assert payload["exported_overrides_count"] == 0
    assert out_jsonl.exists()
    summary = payload["summary"]
    assert isinstance(summary, dict)
    assert summary["mrr"] == 1.0
