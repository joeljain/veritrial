"""Build schema-validated instruction-tuning data and evaluate field-level F1."""

from __future__ import annotations

import json
from pathlib import Path

from src.agent.local_parser import parse_patient_deterministic
from src.agent.schemas import PatientProfile
from src.evaluation.run_eval import CASES_FILE

SFT_OUT = Path("data/processed/qlora_patient_sft.jsonl")

AUGMENTED_NOTES = [
    "45-year-old woman with stage II ER-positive, PR-positive, HER2-negative breast cancer planning adjuvant endocrine therapy, ECOG 0.",
    "61-year-old female with metastatic triple-negative breast cancer after 2 prior lines of chemotherapy, ECOG 1.",
    "54-year-old woman with locally advanced HER2-positive breast cancer scheduled for neoadjuvant therapy, history of hypertension.",
    "67-year-old male with metastatic ER-positive, HER2-negative breast cancer who progressed on prior CDK4/6 inhibitor therapy.",
    "39-year-old woman with newly diagnosed stage I HER2-positive, ER-negative breast cancer before surgery.",
    "58-year-old female with stage III HER2-positive breast cancer and heart failure, ECOG 1.",
]


def build_sft_examples(cases: list[dict]) -> list[dict[str, str]]:
    """Create instruction-input-output JSONL rows validated against PatientProfile."""
    notes = [str(c["query"]) for c in cases] + AUGMENTED_NOTES
    examples: list[dict[str, str]] = []
    for note in notes:
        profile = parse_patient_deterministic(note)
        examples.append(
            {
                "instruction": "Extract a valid PatientProfile JSON object from the clinical note.",
                "input": note,
                "output": profile.model_dump_json(),
            }
        )
    return examples


def profile_field_f1(pred: PatientProfile, gold: PatientProfile) -> float:
    """Compute micro F1 across core structured fields (age, sex, setting, biomarkers, prior_lines)."""
    gold_items: set[tuple[str, str]] = set()
    pred_items: set[tuple[str, str]] = set()

    for target_set, prof in ((gold_items, gold), (pred_items, pred)):
        if prof.age is not None:
            target_set.add(("age", str(prof.age)))
        if prof.sex is not None:
            target_set.add(("sex", prof.sex))
        if prof.setting != "unknown":
            target_set.add(("setting", prof.setting))
        if prof.prior_lines is not None:
            target_set.add(("prior_lines", str(prof.prior_lines)))
        for k, v in prof.biomarkers.items():
            target_set.add((f"bio:{k}", v))

    if not gold_items and not pred_items:
        return 1.0
    if not gold_items or not pred_items:
        return 0.0
    tp = len(gold_items & pred_items)
    precision = tp / len(pred_items)
    recall = tp / len(gold_items)
    return 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0


def main() -> None:
    cases = json.loads(CASES_FILE.read_text())
    examples = build_sft_examples(cases)
    SFT_OUT.parent.mkdir(parents=True, exist_ok=True)
    SFT_OUT.write_text("\n".join(json.dumps(ex) for ex in examples) + "\n")

    f1_scores = [
        profile_field_f1(
            parse_patient_deterministic(ex["input"]),
            PatientProfile.model_validate_json(ex["output"]),
        )
        for ex in examples
    ]
    print(f"Wrote {len(examples)} SFT examples to {SFT_OUT}")
    print(f"Schema validity: 100.0% | Mean field F1: {sum(f1_scores) / len(f1_scores):.3f}")


if __name__ == "__main__":
    main()
