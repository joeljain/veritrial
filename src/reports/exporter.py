"""JSON, CSV, and PDF clinical trial eligibility audit report exporters."""

from __future__ import annotations

import csv
import io
import json
import re
from collections import OrderedDict
from datetime import UTC, datetime

from src.service.security import redact_phi_with_manifest, scan_phi_leaks

_FREE_TEXT_KEYS = frozenset(
    {
        "query_text",
        "merged_text",
        "clinical_note",
        "patient_note",
        "extracted_text",
        "evidence_quote",
        "override_note",
        "text",
        "raw_text",
        "text_preview",
        "content",
        "excerpt",
        "snippet",
        "summary",
        "note",
    }
)


def _merge_counts(total: dict[str, int], delta: dict[str, int]) -> None:
    for key, val in delta.items():
        total[key] = total.get(key, 0) + val


def _normalize_text(text: str) -> str:
    """Clean trial text escapes, ligatures, and comparison symbols for readable exports."""
    cleaned = (
        text.replace("\\>/=", ">=")
        .replace("\\<=", "<=")
        .replace("\\>", ">")
        .replace("\\<", "<")
        .replace("\\_", "_")
        .replace("\\)", ")")
    )
    cleaned = re.sub(r"\\([()\[\]])", r"\1", cleaned)
    replacements = {
        "\ufb01": "fi",
        "\ufb02": "fl",
        "\ufb00": "ff",
        "\ufb03": "ffi",
        "\ufb04": "ffl",
        "\u00a0": " ",
        "\u200b": "",
        "≥": ">=",
        "≤": "<=",
        "×": "x",
        "—": "-",
        "–": "-",
        "’": "'",
        "‘": "'",
        "“": '"',
        "”": '"',
        "…": "...",
    }
    for src, dst in replacements.items():
        cleaned = cleaned.replace(src, dst)
    return cleaned


def _format_confidence(value: object) -> str:
    """Format confidence score as a compact percentage string for PDF readability."""
    if isinstance(value, bool) or value is None or value == "":
        return "n/a"
    try:
        num = float(value)
    except (TypeError, ValueError):
        return str(value)
    if 0.0 <= num <= 1.0:
        return f"{num * 100:.1f}%"
    return f"{num:.1f}"


def _build_override_map(case_record: dict[str, object]) -> dict[tuple[str, str], dict[str, object]]:
    """Map (nct_id, criterion_id) -> latest override record by created_at."""
    overrides = case_record.get("overrides")
    if not isinstance(overrides, list):
        return {}

    ordered = sorted(
        (ov for ov in overrides if isinstance(ov, dict)),
        key=lambda ov: str(ov.get("created_at", "")),
    )
    merged: dict[tuple[str, str], dict[str, object]] = {}
    for ov in ordered:
        nct_id = str(ov.get("nct_id", ""))
        criterion_id = str(ov.get("criterion_id", ""))
        if nct_id and criterion_id != "":
            merged[(nct_id, criterion_id)] = ov
    return merged


def _redact_text_tracked(
    text: str, counts: dict[str, int], leaks: set[str]
) -> str:
    redacted, delta = redact_phi_with_manifest(text)
    _merge_counts(counts, delta)
    leaks.update(scan_phi_leaks(redacted))
    return _normalize_text(redacted)


def _redact_nested_payload(
    obj: object, counts: dict[str, int], leaks: set[str], parent_key: str | None = None
) -> object:
    """Recursively redact known free-text PHI fields without mutating source objects."""
    if isinstance(obj, dict):
        return {
            k: _redact_nested_payload(v, counts, leaks, parent_key=str(k))
            for k, v in obj.items()
        }
    if isinstance(obj, list):
        return [_redact_nested_payload(item, counts, leaks, parent_key=parent_key) for item in obj]
    if isinstance(obj, str) and parent_key in _FREE_TEXT_KEYS:
        redacted, delta = redact_phi_with_manifest(obj)
        _merge_counts(counts, delta)
        leaks.update(scan_phi_leaks(redacted))
        return redacted
    return obj


def _flatten_verdicts(
    case_record: dict[str, object],
    counts: dict[str, int] | None = None,
    leaks: set[str] | None = None,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    manifest = counts if counts is not None else {}
    leak_set = leaks if leaks is not None else set()
    case_id = str(case_record.get("case_id", ""))
    override_map = _build_override_map(case_record)

    latest = case_record.get("latest_audit")
    assessments: list[object] = []
    if isinstance(latest, dict):
        if isinstance(latest.get("assessments"), list):
            assessments = latest["assessments"]
        elif isinstance(latest.get("results"), list):
            for res in latest["results"]:
                if isinstance(res, dict) and isinstance(res.get("assessment"), dict):
                    item = dict(res["assessment"])
                    item.setdefault("nct_id", res.get("nct_id", ""))
                    assessments.append(item)

    for item in assessments:
        if not isinstance(item, dict):
            continue
        nct_id = str(item.get("nct_id", ""))
        for v in item.get("verdicts", []):
            if not isinstance(v, dict):
                continue
            criterion_id = str(v.get("criterion_id", ""))
            ov = override_map.get((nct_id, criterion_id))

            verdict = ov.get("verdict", v.get("verdict", "")) if ov else v.get("verdict", "")
            overridden_by = (
                ov.get("overridden_by", v.get("overridden_by", ""))
                if ov
                else v.get("overridden_by", "")
            )
            override_note = (
                ov.get("override_note", v.get("override_note", ""))
                if ov
                else v.get("override_note", "")
            )
            decision_source = (
                "CLINICIAN_OVERRIDE"
                if overridden_by
                else str(v.get("decision_source", "") or "")
            )
            kind = str(v.get("kind", "") or "unknown").upper()

            rows.append(
                {
                    "case_id": case_id,
                    "nct_id": nct_id,
                    "criterion_id": v.get("criterion_id", ""),
                    "kind": kind,
                    "verdict": verdict,
                    "confidence": v.get("confidence", ""),
                    "decision_source": decision_source,
                    "evidence_quote": _redact_text_tracked(
                        str(v.get("evidence_quote", "")), manifest, leak_set
                    ),
                    "overridden_by": _redact_text_tracked(
                        str(overridden_by or ""), manifest, leak_set
                    ),
                    "override_note": _redact_text_tracked(
                        str(override_note or ""), manifest, leak_set
                    ),
                }
            )
    return rows


def export_json_report(case_record: dict[str, object], deidentify: bool = True) -> str:
    """Serialize case record to formatted JSON with export metadata and de-identification manifest."""
    payload = dict(case_record)
    case_id = payload.get("case_id")

    latest_audit = payload.get("latest_audit")
    if isinstance(latest_audit, dict):
        audit_copy = dict(latest_audit)
        if audit_copy.get("case_id") is None and case_id is not None:
            audit_copy["case_id"] = case_id
        if not audit_copy.get("audit_id"):
            audit_copy["audit_id"] = (
                payload.get("audit_id")
                or payload.get("latest_audit_id")
                or audit_copy.get("audit_run_id")
                or audit_copy.get("id")
                or audit_copy.get("run_id")
            )
        payload["latest_audit"] = audit_copy

    counts: dict[str, int] = {}
    leaks: set[str] = set()
    if deidentify:
        payload = _redact_nested_payload(payload, counts, leaks)  # type: ignore[assignment]

    payload["exported_at"] = datetime.now(UTC).isoformat()
    payload["report_notice"] = (
        "Research and decision-support summary only. All eligibility verdicts require human clinician review."
    )
    payload["deidentification"] = {
        "applied": deidentify,
        "redacted_counts": counts,
        "leak_categories": sorted(leaks),
    }
    return json.dumps(payload, indent=2, default=str, ensure_ascii=True)


def export_csv_report(case_record: dict[str, object]) -> str:
    """Export flattened criterion-level eligibility verdicts as CSV."""
    buf = io.StringIO()
    fieldnames = [
        "case_id",
        "nct_id",
        "criterion_id",
        "kind",
        "verdict",
        "confidence",
        "decision_source",
        "evidence_quote",
        "overridden_by",
        "override_note",
    ]
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    for row in _flatten_verdicts(case_record):
        writer.writerow(row)
    return buf.getvalue()


def _wrap_pdf_lines(lines: list[str], width: int = 96) -> list[str]:
    wrapped: list[str] = []
    for raw in lines:
        cleaned = _normalize_text(raw)
        if not cleaned:
            wrapped.append("")
            continue
        while len(cleaned) > width:
            split_at = cleaned.rfind(" ", 0, width)
            if split_at <= 20:
                split_at = width
            wrapped.append(cleaned[:split_at])
            cleaned = "  " + cleaned[split_at:].lstrip()
        wrapped.append(cleaned)
    return wrapped


def _pdf_bytes_multipage(lines: list[str], lines_per_page: int = 48) -> bytes:
    """Build a valid multi-page PDF 1.4 document with WinAnsiEncoding and zero external dependencies."""
    wrapped = _wrap_pdf_lines(lines)
    pages = [
        wrapped[i : i + lines_per_page]
        for i in range(0, max(len(wrapped), 1), lines_per_page)
    ]

    font_obj_id = 3
    page_ids: list[int] = []
    objects: dict[int, bytes] = {
        font_obj_id: (
            b"3 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica "
            b"/Encoding /WinAnsiEncoding >> endobj\n"
        ),
    }

    next_id = 4
    for page_lines in pages:
        page_id = next_id
        content_id = next_id + 1
        next_id += 2
        page_ids.append(page_id)

        escaped = [
            line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            for line in page_lines
        ]
        cmds = ["BT", "/F1 9 Tf", "45 755 Td", "14 TL"]
        for idx, line in enumerate(escaped):
            cmds.append(f"({line}) Tj" if idx == 0 else f"T* ({line}) Tj")
        cmds.append("ET")
        stream = "\n".join(cmds).encode("cp1252", errors="replace")

        objects[page_id] = (
            f"{page_id} 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Contents {content_id} 0 R /Resources << /Font << /F1 {font_obj_id} 0 R >> >> >> endobj\n"
        ).encode("ascii")
        objects[content_id] = (
            f"{content_id} 0 obj << /Length {len(stream)} >> stream\n".encode("ascii")
            + stream
            + b"\nendstream endobj\n"
        )

    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects[1] = b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n"
    objects[2] = (
        f"2 0 obj << /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >> endobj\n"
    ).encode("ascii")

    max_id = max(objects)
    buf = io.BytesIO()
    buf.write(b"%PDF-1.4\n")
    offsets: dict[int, int] = {}
    for obj_id in range(1, max_id + 1):
        offsets[obj_id] = buf.tell()
        buf.write(objects[obj_id])

    xref_start = buf.tell()
    buf.write(f"xref\n0 {max_id + 1}\n".encode("ascii"))
    buf.write(b"0000000000 65535 f \n")
    for obj_id in range(1, max_id + 1):
        buf.write(f"{offsets[obj_id]:010d} 00000 n \n".encode("ascii"))
    buf.write(
        f"trailer << /Size {max_id + 1} /Root 1 0 R >>\nstartxref\n{xref_start}\n%%EOF\n".encode(
            "ascii"
        )
    )
    return buf.getvalue()


def export_pdf_report(case_record: dict[str, object]) -> bytes:
    """Export a clean multi-page VeriTrial PDF eligibility audit packet with PHI redaction."""
    case_id = str(case_record.get("case_id", "unknown"))
    exported_at = datetime.now(UTC).isoformat()
    counts: dict[str, int] = {}
    leaks: set[str] = set()

    query_text = _redact_text_tracked(str(case_record.get("query_text", "")), counts, leaks)
    rows = _flatten_verdicts(case_record, counts=counts, leaks=leaks)

    total_redacted = sum(counts.values())
    counts_summary = (
        ", ".join(f"{k}={v}" for k, v in counts.items()) if counts else "none"
    )
    leak_status = "PASS" if not leaks else f"WARN ({', '.join(sorted(leaks))})"

    lines = [
        f"VeriTrial - Eligibility Audit Report ({case_id})",
        f"Generated: {exported_at}",
        "Notice: Human clinician review required. UNKNOWN is never promoted to MET.",
        f"De-identification: {total_redacted} identifiers redacted ({counts_summary}) | Leak check: {leak_status}",
        "",
        f"Clinical Summary: {query_text}",
        "",
        "Criterion Verdicts (grouped by trial and inclusion/exclusion polarity):",
    ]
    if not rows:
        lines.append("  No criterion assessments recorded.")
    else:
        grouped: OrderedDict[str, dict[str, list[dict[str, object]]]] = OrderedDict()
        for r in rows:
            nct_id = str(r.get("nct_id", "UNKNOWN"))
            bucket = grouped.setdefault(
                nct_id, {"INCLUSION": [], "EXCLUSION": [], "OTHER": []}
            )
            kind = str(r.get("kind", "")).upper()
            if kind == "INCLUSION":
                bucket["INCLUSION"].append(r)
            elif kind == "EXCLUSION":
                bucket["EXCLUSION"].append(r)
            else:
                bucket["OTHER"].append(r)

        section_titles = [
            ("INCLUSION", "Inclusion Criteria"),
            ("EXCLUSION", "Exclusion Criteria (MET indicates criterion is present/disqualifying)"),
            ("OTHER", "Other / Unclassified Criteria"),
        ]
        for nct_id, sections in grouped.items():
            inc_n = len(sections["INCLUSION"])
            exc_n = len(sections["EXCLUSION"])
            oth_n = len(sections["OTHER"])
            ov_n = sum(
                1
                for items in sections.values()
                for item in items
                if item.get("overridden_by")
            )
            lines.append("")
            lines.append(
                f"=== {nct_id} (Inclusion: {inc_n} | Exclusion: {exc_n} | Other: {oth_n} | Overrides: {ov_n}) ==="
            )
            for key, title in section_titles:
                items = sections[key]
                if not items:
                    continue
                lines.append(f"  -- {title} --")
                for r in items:
                    kind_tag = str(r.get("kind", "UNKNOWN")).upper()
                    conf_str = _format_confidence(r.get("confidence"))
                    src_tag = f" | src: {r['decision_source']}" if r.get("decision_source") else ""
                    override_suffix = ""
                    if r.get("overridden_by"):
                        note = f" - {r['override_note']}" if r.get("override_note") else ""
                        override_suffix = f" [OVERRIDE by {r['overridden_by']}{note}]"
                    lines.append(
                        f"    [{nct_id} #{r['criterion_id']}] [{kind_tag}] {r['verdict']} ({conf_str}{src_tag}){override_suffix} - {r['evidence_quote']}"
                    )
    return _pdf_bytes_multipage(lines)
