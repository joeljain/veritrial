"""Zero-API-key structured patient parser with provenance, missing-field, and conflict checks."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

from src.agent.safety import sanitize_untrusted_text
from src.agent.schemas import EvidenceSpan, PatientProfile
from src.eligibility.rule_engine import is_term_negated
from src.ranking.features import PRIOR_LINE_RE, extract_markers, extract_settings

logger = logging.getLogger(__name__)

DEFAULT_ADAPTER_DIR = Path("models/qwen-patient-parser-lora")
AGE_RE = re.compile(r"\b(\d{2})[- ]year[- ]old\b", re.IGNORECASE)
ECOG_RE = re.compile(
    r"\bECOG\s*(?:PS|performance\s*status)?\s*[:=]?\s*([0-4])\b", re.IGNORECASE
)
LINES_NUM_RE = re.compile(
    r"\b(\d+|zero|no|one|single|two|three|four|five)\s+prior\s+lines?\b", re.IGNORECASE
)
_LINE_WORDS = {"zero": 0, "no": 0, "one": 1, "single": 1, "two": 2, "three": 3, "four": 4, "five": 5}
NEGATION_RE = re.compile(
    r"\b(?:no|not|denies|without|negative\s+for|ruled\s+out|absent)\b",
    re.IGNORECASE,
)
UNCERTAINTY_RE = re.compile(
    r"\b(?:possible|suspected|equivocal|uncertain|query|pending|rule\s+out|likely)\b",
    re.IGNORECASE,
)


def _find_span(
    text: str, field: str, value: str, pattern: re.Pattern[str], source_doc: str = "inline_note"
) -> EvidenceSpan | None:
    match = pattern.search(text)
    if not match:
        return None
    return EvidenceSpan(
        field=field,
        value=value,
        source_doc=source_doc,
        quote=match.group(0),
        start_char=match.start(),
        end_char=match.end(),
        confidence=1.0,
    )


def detect_negated_or_uncertain_spans(
    text: str, source_doc: str = "inline_note"
) -> tuple[list[EvidenceSpan], list[EvidenceSpan]]:
    """Identify negated and uncertain clinical clauses with character spans."""
    negated: list[EvidenceSpan] = []
    uncertain: list[EvidenceSpan] = []
    for sentence_match in re.finditer(r"[^.!?\n]+[.!?\n]?", text):
        sent = sentence_match.group(0).strip()
        if not sent:
            continue
        start = sentence_match.start()
        end = sentence_match.end()
        if NEGATION_RE.search(sent):
            negated.append(
                EvidenceSpan(
                    field="negation",
                    value=sent,
                    source_doc=source_doc,
                    quote=sent,
                    start_char=start,
                    end_char=end,
                    confidence=0.9,
                )
            )
        if UNCERTAINTY_RE.search(sent):
            uncertain.append(
                EvidenceSpan(
                    field="uncertainty",
                    value=sent,
                    source_doc=source_doc,
                    quote=sent,
                    start_char=start,
                    end_char=end,
                    confidence=0.85,
                )
            )
    return negated, uncertain


def enrich_profile_diagnostics(
    profile: PatientProfile, clean_text: str, source_doc: str = "inline_note"
) -> PatientProfile:
    """Attach missing-field alerts, clinical contradictions, and character provenance spans."""
    missing: list[str] = []
    if profile.age is None:
        missing.append("age")
    if profile.sex is None:
        missing.append("sex")
    if profile.setting == "unknown":
        missing.append("setting")
    if not profile.biomarkers:
        missing.append("biomarkers")
    if profile.ecog is None:
        missing.append("ecog")
    if profile.prior_lines is None:
        missing.append("prior_lines")

    contradictions: list[str] = list(profile.contradictions)
    raw_markers = extract_markers(clean_text)
    for marker, signs in sorted(raw_markers.items()):
        if "pos" in signs and "neg" in signs:
            contradictions.append(
                f"Conflicting {marker.upper()} status in clinical text (both positive and negative mentioned)."
            )

    lower = clean_text.lower()
    if profile.sex == "MALE" and re.search(r"\b(pregnant|pregnancy)\b", lower):
        contradictions.append("Contradictory sex/pregnancy mention (MALE with pregnancy term).")

    settings = extract_settings(clean_text)
    if "neoadjuvant" in settings and "metastatic" in settings:
        contradictions.append("Conflicting disease setting (neoadjuvant vs metastatic).")

    spans: list[EvidenceSpan] = list(profile.provenance)
    if not spans:
        if profile.age is not None:
            sp = _find_span(clean_text, "age", str(profile.age), AGE_RE, source_doc)
            if sp:
                spans.append(sp)
        if profile.sex is not None:
            sp = _find_span(
                clean_text,
                "sex",
                profile.sex,
                re.compile(r"\b(woman|women|female|man|men|male)\b", re.IGNORECASE),
                source_doc,
            )
            if sp:
                spans.append(sp)
        if profile.ecog is not None:
            sp = _find_span(clean_text, "ecog", str(profile.ecog), ECOG_RE, source_doc)
            if sp:
                spans.append(sp)
        for marker, sign in profile.biomarkers.items():
            sp = _find_span(
                clean_text,
                f"biomarker:{marker}",
                sign,
                re.compile(
                    rf"\b{re.escape(marker)}[\s\-+]*(?:positive|negative|\+|\-)?",
                    re.IGNORECASE,
                ),
                source_doc,
            )
            if sp:
                spans.append(sp)

    return profile.model_copy(
        update={
            "missing_fields": missing,
            "contradictions": contradictions,
            "provenance": spans,
        }
    )


def parse_patient_deterministic(query: str, source_doc: str = "inline_note") -> PatientProfile:
    """Extract structured PatientProfile fields deterministically without external APIs."""
    clean = sanitize_untrusted_text(query)
    lower = clean.lower()

    age_match = AGE_RE.search(clean)
    age = int(age_match.group(1)) if age_match else None

    sex: str | None = None
    if re.search(r"\b(woman|women|female|she|her)\b", lower):
        sex = "FEMALE"
    elif re.search(r"\b(man|men|male|he|his)\b", lower):
        sex = "MALE"

    settings = extract_settings(clean)
    setting = next(iter(sorted(settings)), "unknown")

    raw_markers = extract_markers(clean)
    biomarkers = {
        marker.upper(): ("+" if "pos" in signs else "-")
        for marker, signs in sorted(raw_markers.items())
    }

    lines_match = LINES_NUM_RE.search(clean)
    if lines_match:
        tok = lines_match.group(1).lower()
        prior_lines: int | None = int(tok) if tok.isdigit() else _LINE_WORDS.get(tok)
    elif PRIOR_LINE_RE.search(lower):
        prior_lines = 1
    else:
        prior_lines = None

    ecog_match = ECOG_RE.search(clean)
    ecog = int(ecog_match.group(1)) if ecog_match else None

    comorbidities: list[str] = []
    for term in ("heart failure", "brain metastases", "diabetes", "hypertension"):
        for m in re.finditer(rf"\b{re.escape(term)}\b", clean, re.IGNORECASE):
            if not is_term_negated(clean, m.start()):
                comorbidities.append(term)
                break

    base = PatientProfile(
        age=age,
        sex=sex,  # type: ignore[arg-type]
        setting=setting,  # type: ignore[arg-type]
        biomarkers=biomarkers,
        prior_lines=prior_lines,
        ecog=ecog,
        comorbidities=comorbidities,
    )
    return _populate_diagnosis_and_stage(enrich_profile_diagnostics(base, clean, source_doc=source_doc), clean)



def _populate_diagnosis_and_stage(profile: PatientProfile, text: str) -> PatientProfile:
    import re

    normalized = re.sub(r"\s+", " ", text or "")
    if not profile.diagnosis:
        diag_match = re.search(
            r"\b("
            r"triple[-\s]negative breast cancer|"
            r"her2[-\s]positive(?:,\s*er[-\s](?:positive|negative))?(?:,\s*pr[-\s](?:positive|negative))?\s+breast cancer|"
            r"breast cancer|"
            r"non[-\s]small cell lung cancer|small cell lung cancer|nsclc|sclc|lung cancer|"
            r"colorectal cancer|colon cancer|rectal cancer|"
            r"ovarian cancer|prostate cancer|pancreatic cancer|"
            r"melanoma|glioblastoma|hepatocellular carcinoma|renal cell carcinoma|"
            r"bladder cancer|gastric cancer|endometrial cancer|cervical cancer|"
            r"leukemia|lymphoma|multiple myeloma|sarcoma"
            r")\b",
            normalized,
            flags=re.IGNORECASE,
        )
        if diag_match:
            profile.diagnosis = diag_match.group(1).strip()

    if not profile.stage:
        stage_match = re.search(
            r"\b(stage\s+(?:I{1,3}V?|[1-4])[A-C]?)\b",
            normalized,
            flags=re.IGNORECASE,
        )
        if stage_match:
            profile.stage = stage_match.group(1).strip()
        elif profile.setting and profile.setting != "unknown":
            profile.stage = profile.setting.capitalize()

    return profile


def parse_patient_local(
    query: str,
    adapter_dir: Path = DEFAULT_ADAPTER_DIR,
    source_doc: str = "inline_note",
) -> PatientProfile:
    """Use fine-tuned local LoRA adapter if available, else deterministic parser."""
    clean = sanitize_untrusted_text(query)
    if adapter_dir.exists() and (adapter_dir / "adapter_config.json").exists():
        try:
            import torch
            from peft import PeftModel
            from transformers import AutoModelForCausalLM, AutoTokenizer

            cfg = json.loads((adapter_dir / "adapter_config.json").read_text())
            base_id = cfg.get("base_model_name_or_path", "Qwen/Qwen2.5-1.5B-Instruct")
            tokenizer = AutoTokenizer.from_pretrained(str(adapter_dir))
            base = AutoModelForCausalLM.from_pretrained(base_id, torch_dtype=torch.float32)
            model = PeftModel.from_pretrained(base, str(adapter_dir))
            model.eval()

            prompt = (
                "Extract a valid PatientProfile JSON object from the clinical note.\n"
                f"Note: {clean}\nJSON:"
            )
            inputs = tokenizer(prompt, return_tensors="pt")
            with torch.no_grad():
                out = model.generate(**inputs, max_new_tokens=180, do_sample=False)
            decoded = tokenizer.decode(
                out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True
            )
            generated = decoded if isinstance(decoded, str) else " ".join(decoded)
            start = generated.find("{")
            end = generated.rfind("}")
            if start != -1 and end > start:
                parsed = PatientProfile.model_validate_json(generated[start : end + 1])
                return _populate_diagnosis_and_stage(enrich_profile_diagnostics(parsed, clean, source_doc=source_doc), clean)
        except (OSError, RuntimeError, ValueError):
            logger.warning(
                "Local LoRA adapter failed; falling back to deterministic parser",
                exc_info=True,
            )
    return parse_patient_deterministic(clean, source_doc=source_doc)
