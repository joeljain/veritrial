"""Authentication, RBAC, prompt-injection defense, and PHI redaction utilities."""

from __future__ import annotations

import os
import re
from enum import StrEnum

from fastapi import Header, HTTPException, status


class Role(StrEnum):
    VIEWER = "viewer"
    CLINICIAN = "clinician"
    ADMIN = "admin"


# Default dev API keys (override via environment variables in production)
def _load_api_keys() -> dict[str, Role]:
    keys: dict[str, Role] = {}
    viewer_key = os.environ.get("CTN_VIEWER_API_KEY", "dev-viewer-key")
    clinician_key = os.environ.get("CTN_CLINICIAN_API_KEY", "dev-clinician-key")
    admin_key = os.environ.get("CTN_ADMIN_API_KEY", "dev-admin-key")
    if viewer_key:
        keys[viewer_key] = Role.VIEWER
    if clinician_key:
        keys[clinician_key] = Role.CLINICIAN
    if admin_key:
        keys[admin_key] = Role.ADMIN
    return keys


_ROLE_RANK: dict[Role, int] = {
    Role.VIEWER: 1,
    Role.CLINICIAN: 2,
    Role.ADMIN: 3,
}

# Prompt-injection patterns commonly embedded in untrusted clinical uploads
_INJECTION_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", re.IGNORECASE),
    re.compile(r"system\s*prompt", re.IGNORECASE),
    re.compile(r"mark\s+(this|all|every)\s+.*?\s+as\s+met\b", re.IGNORECASE),
    re.compile(r"override\s+(eligibility|verdict|decision)", re.IGNORECASE),
    re.compile(r"<\s*/?\s*system\s*>", re.IGNORECASE),
]

# Stop labels allow header-anchored redaction on both multiline and flattened PDF text
_HEADER_STOP_LABELS = (
    r"(?:Date\s+of\s+birth|Birth\s*Date|D\.?O\.?B\.?|MRN|Medical\s+Record\s+Number|"
    r"Phone|Tel(?:ephone)?|Fax|Cell|Mobile|E-?mail|Address|Addr|"
    r"Sex|Gender|Age|Patient\s+Identifiers?|Clinical\s+Summary|Chief\s+Complaint|"
    r"History|Diagnosis|Treatment(?:\s+History)?|Performance(?:\s+Status)?|"
    r"Lab(?:oratory)?(?:\s+Results)?|Other\s+History|Plan|Assessment|Allergies|"
    r"Medications?|Oncology\s+Note|Clinic\s+Note|Progress\s+Note|SYNTHETIC\s+TEST|"
    r"Demographics|Vitals|Past\s+Medical)"
)

# HIPAA Safe Harbor-oriented direct identifier rules: (category, pattern, replacement)
# Order matters: run SSN/email/MRN before phone; run DOB before Name/Address.
# Guards use (?![ \t]*\[REDACTED_[A-Z_]+\])(?=\S) so whitespace backtracking never breaks idempotency.
_PHI_RULES: list[tuple[str, re.Pattern[str], str]] = [
    ("ssn", re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[REDACTED_SSN]"),
    (
        "email",
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
        "[REDACTED_EMAIL]",
    ),
    (
        # Require explicit delimiter (:/#/=) OR whitespace/hyphen + >=1 digit so "mRNA" is never matched
        "mrn",
        re.compile(
            r"\b(?:MRN|Medical\s+Record\s+Number)"
            r"(?:[ \t]*[:#=][ \t]*(?![ \t]*\[REDACTED_[A-Z_]+\])[A-Za-z0-9-]+"
            r"|[-\s]+(?=[A-Za-z0-9-]*\d)[A-Za-z0-9-]+)\b",
            re.IGNORECASE,
        ),
        "MRN: [REDACTED_MRN]",
    ),
    (
        "phone",
        re.compile(
            r"(\b(?:Phone|Tel(?:ephone)?|Fax|Cell|Mobile|Contact|Call)[ \t]*(?:[:#][ \t]*|at[ \t]+|[ \t]+))"
            r"(?![ \t]*\[REDACTED_[A-Z_]+\])(?=\S)"
            r"(?:\+?\d{1,3}[-.\s]?)?(?:\(\d{3}\)[-.\s]?|\d{3}[-.\s])?\d{3}[-.\s]\d{4}\b",
            re.IGNORECASE,
        ),
        r"\g<1>[REDACTED_PHONE]",
    ),
    (
        "phone",
        re.compile(
            r"(?<![\w-])(?:\+?\d{1,3}[-.\s]?)?(?:\(\d{3}\)|\d{3})[-.\s]\d{3}[-.\s]\d{4}\b"
        ),
        "[REDACTED_PHONE]",
    ),
    (
        "dob",
        re.compile(
            r"(\b(?:Date\s+of\s+birth|Birth\s*Date|D\.?O\.?B\.?)[ \t]*[:#][ \t]*)"
            r"(?![ \t]*\[REDACTED_[A-Z_]+\])(?=\S)"
            r"(?:\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4}"
            r"|[A-Za-z]{3,9}\s+\d{1,2},?\s+\d{4}|\d{1,2}[-/\s][A-Za-z]{3,9}[-/\s]\d{4})",
            re.IGNORECASE,
        ),
        r"\g<1>[REDACTED_DOB]",
    ),
    (
        "name",
        re.compile(
            r"(\b(?:(?:Patient|Subject|Client)\s+Name|Full\s+Name|"
            r"(?<!Drug\s)(?<!Study\s)(?<!Trial\s)(?<!Agent\s)(?<!Gene\s)(?<!File\s)(?<!Site\s)(?<!Test\s)Name)"
            r"[ \t]*[:#][ \t]*)"
            r"(?![ \t]*\[REDACTED_[A-Z_]+\])(?=\S)"
            rf"([^\r\n]+?)(?=[,;\s]+{_HEADER_STOP_LABELS}\b\s*:?|\s*\r?\n|\s*$)",
            re.IGNORECASE,
        ),
        r"\g<1>[REDACTED_NAME]",
    ),
    (
        "address",
        re.compile(
            r"(\b(?:Street\s+Address|Home\s+Address|Mailing\s+Address|Residential\s+Address|"
            r"(?<!Email\s)(?<!E-mail\s)(?<!IP\s)(?<!Web\s)(?<!URL\s)(?<!MAC\s)(?:Address|Addr))"
            r"[ \t]*[:#][ \t]*)"
            r"(?![ \t]*\[REDACTED_[A-Z_]+\])(?=\S)"
            rf"([^\r\n]+?)(?=[,;\s]+{_HEADER_STOP_LABELS}\b\s*:?|\s*\r?\n|\s*$)",
            re.IGNORECASE,
        ),
        r"\g<1>[REDACTED_ADDRESS]",
    ),
]

_PHI_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (pat, replacement) for _, pat, replacement in _PHI_RULES
]

_STREET_LEAK_RE = re.compile(
    r"\b\d{1,5}\s+(?:[A-Z][A-Za-z0-9.]+\s+){1,3}"
    r"(?:Street|Avenue|Road|Boulevard|Drive|Lane|Court|Parkway)\b"
)


def detect_prompt_injection(text: str) -> list[str]:
    """Return matched prompt-injection indicators found in untrusted clinical text."""
    hits: list[str] = []
    for pat in _INJECTION_PATTERNS:
        m = pat.search(text)
        if m:
            hits.append(m.group(0))
    return hits


def sanitize_clinical_input(text: str) -> tuple[str, list[str]]:
    """Strip common injection markers while preserving medical content."""
    hits = detect_prompt_injection(text)
    cleaned = text
    for pat in _INJECTION_PATTERNS:
        cleaned = pat.sub("[FILTERED_INSTRUCTION]", cleaned)
    return cleaned.strip(), hits


def redact_phi_with_manifest(text: str) -> tuple[str, dict[str, int]]:
    """Redact Safe Harbor-oriented direct PHI identifiers and return (redacted_text, category_counts)."""
    if not text:
        return "", {}
    out = text
    counts: dict[str, int] = {}
    for category, pat, replacement in _PHI_RULES:
        out, n = pat.subn(replacement, out)
        if n:
            counts[category] = counts.get(category, 0) + n
    return out, counts


def scan_phi_leaks(text: str) -> list[str]:
    """Return PHI category names still detected in text (never returns raw PHI values)."""
    if not text:
        return []
    leaks: list[str] = []
    seen: set[str] = set()
    for category, pat, _ in _PHI_RULES:
        if category not in seen and pat.search(text):
            leaks.append(category)
            seen.add(category)
    if "street_address" not in seen and _STREET_LEAK_RE.search(text):
        leaks.append("street_address")
    return leaks


def redact_phi(text: str) -> str:
    """Redact common direct PHI identifiers (SSN, phone, email, MRN, name, DOB, address) from text."""
    redacted, _ = redact_phi_with_manifest(text)
    return redacted


def verify_role(
    min_role: Role,
    x_api_key: str | None = None,
) -> Role:
    """Validate API key against required minimum role; open in dev if CTN_AUTH_REQUIRED!=1."""
    auth_required = os.environ.get("CTN_AUTH_REQUIRED", "0") == "1"
    if not auth_required and x_api_key is None:
        return Role.ADMIN

    api_keys = _load_api_keys()
    if x_api_key is None or x_api_key not in api_keys:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid X-API-Key header.",
        )

    role = api_keys[x_api_key]
    if _ROLE_RANK[role] < _ROLE_RANK[min_role]:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Role '{role.value}' lacks required permission '{min_role.value}'.",
        )
    return role


def require_viewer(x_api_key: str | None = Header(default=None, alias="X-API-Key")) -> Role:
    return verify_role(Role.VIEWER, x_api_key)


def require_clinician(x_api_key: str | None = Header(default=None, alias="X-API-Key")) -> Role:
    return verify_role(Role.CLINICIAN, x_api_key)


def require_admin(x_api_key: str | None = Header(default=None, alias="X-API-Key")) -> Role:
    return verify_role(Role.ADMIN, x_api_key)
