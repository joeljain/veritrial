import json

import pytest

from src.agent.document_intake import extract_document_text, merge_clinical_documents
from src.agent.local_parser import (
    detect_negated_or_uncertain_spans,
    parse_patient_deterministic,
)


def test_document_intake_deduplicates_and_merges():
    d1 = extract_document_text("note1.txt", b"52-year-old woman with HER2-positive breast cancer.")
    d1_dup = extract_document_text(
        "note1_copy.txt", b"52-year-old woman with HER2-positive breast cancer."
    )
    d2 = extract_document_text(
        "labs.json", json.dumps({"ECOG": 1, "setting": "metastatic"}).encode("utf-8")
    )
    merged, warnings = merge_clinical_documents([d1, d1_dup, d2])
    assert len(warnings) == 1
    assert "Duplicate document skipped" in warnings[0]
    assert "[DOC: note1.txt]" in merged
    assert "[DOC: labs.json]" in merged


def test_document_intake_rejects_bad_extension():
    with pytest.raises(ValueError, match="Unsupported file type"):
        extract_document_text("malware.exe", b"MZ...")


def test_parser_detects_missing_fields_contradictions_negation_and_provenance():
    note = (
        "49-year-old female with HER2-positive and HER2-negative breast cancer. "
        "Patient denies brain metastases and has suspected heart failure."
    )
    prof = parse_patient_deterministic(note)
    assert prof.age == 49
    assert prof.sex == "FEMALE"
    assert "ecog" in prof.missing_fields
    assert "prior_lines" in prof.missing_fields
    assert any("Conflicting HER2 status" in c for c in prof.contradictions)
    assert any(sp.field == "age" and sp.quote == "49-year-old" for sp in prof.provenance)

    negated, uncertain = detect_negated_or_uncertain_spans(note)
    assert len(negated) == 1
    assert len(uncertain) == 1
