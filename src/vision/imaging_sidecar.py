"""Isolated optional imaging metadata/quality sidecar (never alters eligibility verdicts)."""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ImagingSidecarReport:
    """Informational imaging summary; does not issue eligibility verdicts."""

    file_path: str
    available_backends: list[str]
    modality: str
    advisory_note: str


def detect_imaging_backends() -> list[str]:
    """Check optional medical/CV imaging packages without failing if absent."""
    backends: list[str] = []
    for pkg in ("pydicom", "monai", "cv2"):
        if importlib.util.find_spec(pkg) is not None:
            backends.append(pkg)
    return backends


def inspect_imaging_artifact(file_path: Path, modality: str = "UNKNOWN") -> ImagingSidecarReport:
    """Produce a non-authoritative imaging sidecar summary for clinician review."""
    backends = detect_imaging_backends()
    suffix = file_path.suffix.lower()
    inferred_modality = modality
    if modality == "UNKNOWN":
        if suffix in {".dcm", ".dicom"}:
            inferred_modality = "DICOM"
        elif suffix in {".nii", ".nii.gz", ".mha"}:
            inferred_modality = "VOLUMETRIC_SCAN"
        elif suffix in {".png", ".jpg", ".jpeg", ".tif", ".tiff"}:
            inferred_modality = "2D_IMAGE"

    if not backends:
        note = (
            "Optional imaging packages (pydicom/monai/cv2) not installed; "
            "sidecar skipped without affecting eligibility audit."
        )
    else:
        note = (
            f"Informational sidecar only ({', '.join(backends)} detected). "
            "Imaging findings do not override eligibility criteria or promote UNKNOWN to MET."
        )

    return ImagingSidecarReport(
        file_path=str(file_path),
        available_backends=backends,
        modality=inferred_modality,
        advisory_note=note,
    )
