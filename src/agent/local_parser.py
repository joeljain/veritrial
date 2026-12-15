"""Zero-API-key structured patient parser with optional fine-tuned LoRA adapter."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

from src.agent.safety import sanitize_untrusted_text
from src.agent.schemas import PatientProfile
from src.ranking.features import PRIOR_LINE_RE, extract_markers, extract_settings

logger = logging.getLogger(__name__)

DEFAULT_ADAPTER_DIR = Path("models/qwen-patient-parser-lora")
AGE_RE = re.compile(r"\b(\d{2})[- ]year[- ]old\b", re.IGNORECASE)
ECOG_RE = re.compile(
    r"\bECOG\s*(?:PS|performance\s*status)?\s*[:=]?\s*([0-4])\b", re.IGNORECASE
)
LINES_NUM_RE = re.compile(r"\b(\d+)\s+prior\s+lines?\b", re.IGNORECASE)


def parse_patient_deterministic(query: str) -> PatientProfile:
    """Extract structured PatientProfile fields deterministically without external APIs."""
    clean = sanitize_untrusted_text(query)
    lower = clean.lower()

    age_match = AGE_RE.search(clean)
    age = int(age_match.group(1)) if age_match else None

    sex = None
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
        prior_lines: int | None = int(lines_match.group(1))
    elif PRIOR_LINE_RE.search(lower):
        prior_lines = 1
    else:
        prior_lines = None

    ecog_match = ECOG_RE.search(clean)
    ecog = int(ecog_match.group(1)) if ecog_match else None

    comorbidities: list[str] = []
    for term in ("heart failure", "brain metastases", "diabetes", "hypertension"):
        if term in lower:
            comorbidities.append(term)

    return PatientProfile(
        age=age,
        sex=sex,
        setting=setting,  # type: ignore[arg-type]
        biomarkers=biomarkers,
        prior_lines=prior_lines,
        ecog=ecog,
        comorbidities=comorbidities,
    )


def parse_patient_local(
    query: str, adapter_dir: Path = DEFAULT_ADAPTER_DIR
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
            generated = tokenizer.decode(
                out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True
            )
            start = generated.find("{")
            end = generated.rfind("}")
            if start != -1 and end > start:
                return PatientProfile.model_validate_json(generated[start : end + 1])
        except (OSError, RuntimeError, ValueError):
            logger.warning(
                "Local LoRA adapter failed; falling back to deterministic parser",
                exc_info=True,
            )
    return parse_patient_deterministic(clean)
