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

# Basic PHI redaction patterns for safe logs and de-identified exports
_PHI_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[REDACTED_SSN]"),
    (re.compile(r"\b(?:\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}\b"), "[REDACTED_PHONE]"),
    (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[REDACTED_EMAIL]"),
    (re.compile(r"\b(?:MRN|Medical\s+Record\s+Number)\s*[:#]?\s*[A-Za-z0-9-]+\b", re.IGNORECASE), "MRN: [REDACTED_MRN]"),
]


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


def redact_phi(text: str) -> str:
    """Redact common direct PHI identifiers (SSN, phone, email, MRN) from text."""
    out = text
    for pat, replacement in _PHI_PATTERNS:
        out = pat.sub(replacement, out)
    return out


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
