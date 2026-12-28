.PHONY: test syntax leakage ci-local calibration-audit oncology-eval build-frontend dev

PYTHON := .venv/bin/python
PYTEST := .venv/bin/pytest

test:
	HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=. $(PYTEST) -q

syntax:
	$(PYTHON) -m py_compile src/reports/exporter.py src/service/store.py src/service/api.py src/service/pipeline.py src/eval/calibration.py scripts/retrain_from_overrides.py scripts/check_regression_gate.py scripts/calibrate_trialgpt_v2.py scripts/oof_calibrate_trialgpt_v2.py scripts/build_eligibility_v2_1.py scripts/sample_oncology_blind.py scripts/eval_oncology_blind.py

leakage:
	PYTHONPATH=. $(PYTHON) scripts/audit_data_leakage.py

calibration-audit:
	HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=. $(PYTHON) -m scripts.oof_calibrate_trialgpt_v2

oncology-eval:
	HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=. $(PYTHON) -m scripts.eval_oncology_blind --annotator-type ai_assisted_blind

ci-local: syntax test
	mkdir -p artifacts
	HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=. $(PYTHON) -m src.eval.cli --run-name ci-gate --top-k 10 --export-jsonl artifacts/overrides_eval.jsonl > artifacts/eval_summary.json
	PYTHONPATH=. $(PYTHON) scripts/retrain_from_overrides.py --input artifacts/overrides_eval.jsonl --output artifacts/hard_negatives.jsonl
	PYTHONPATH=. $(PYTHON) scripts/check_regression_gate.py --metrics-json artifacts/eval_summary.json --export-jsonl artifacts/overrides_eval.jsonl

build-frontend:
	npm --prefix frontend run build

dev:
	bash scripts/dev_stack.sh
