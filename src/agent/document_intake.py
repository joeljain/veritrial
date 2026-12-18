"""Multi-format patient document intake with validation, hashing, and text extraction."""

from __future__ import annotations

import csv
import hashlib
import io
import json
from pathlib import Path

from pydantic import BaseModel

ALLOWED_EXTENSIONS = {
    ".txt",
    ".md",
    ".json",
    ".csv",
    ".tsv",
    ".pdf",
    ".docx",
    ".xlsx",
    ".png",
    ".jpg",
    ".jpeg",
}
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB


class IngestedDocument(BaseModel):
    """Normalized clinical document ready for profile extraction."""

    filename: str
    extension: str
    sha256: str
    char_count: int
    text: str
    version: int = 1


def _extract_docx(raw_bytes: bytes, filename: str) -> str:
    try:
        import docx  # python-docx

        doc = docx.Document(io.BytesIO(raw_bytes))
        lines = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                cells = [c.text.strip() for c in row.cells if c.text.strip()]
                if cells:
                    lines.append(" | ".join(cells))
        return "\n".join(lines).strip()
    except ImportError as exc:
        raise ValueError(
            f"DOCX extraction for '{filename}' requires python-docx (`pip install python-docx`)."
        ) from exc


def _extract_xlsx(raw_bytes: bytes, filename: str) -> str:
    try:
        import openpyxl

        wb = openpyxl.load_workbook(io.BytesIO(raw_bytes), data_only=True)
        lines: list[str] = []
        for sheet in wb.worksheets:
            for row in sheet.iter_rows(values_only=True):
                vals = [str(v).strip() for v in row if v is not None and str(v).strip()]
                if vals:
                    lines.append(" | ".join(vals))
        return "\n".join(lines).strip()
    except ImportError as exc:
        raise ValueError(
            f"XLSX extraction for '{filename}' requires openpyxl (`pip install openpyxl`)."
        ) from exc


def _extract_image_ocr(raw_bytes: bytes, filename: str) -> str:
    try:
        import pytesseract
        from PIL import Image

        image = Image.open(io.BytesIO(raw_bytes))
        return str(pytesseract.image_to_string(image)).strip()
    except ImportError as exc:
        raise ValueError(
            f"Image/OCR extraction for '{filename}' requires Pillow and pytesseract."
        ) from exc


def _extract_pdf(raw_bytes: bytes, filename: str) -> str:
    try:
        import fitz  # PyMuPDF

        doc = fitz.open(stream=raw_bytes, filetype="pdf")
        pages = [page.get_text("text").strip() for page in doc]
        joined = "\n".join(p for p in pages if p).strip()
        if joined:
            return joined
        # Fallback OCR for scanned image PDFs if pytesseract + Pillow are installed
        try:
            import pytesseract
            from PIL import Image

            ocr_pages: list[str] = []
            for page in doc:
                pix = page.get_pixmap(dpi=200)
                img = Image.open(io.BytesIO(pix.tobytes("png")))
                ocr_txt = str(pytesseract.image_to_string(img)).strip()
                if ocr_txt:
                    ocr_pages.append(ocr_txt)
            return "\n".join(ocr_pages).strip()
        except ImportError:
            return ""
    except ImportError as exc:
        raise ValueError(
            "PDF extraction requires PyMuPDF (`pip install pymupdf`)."
        ) from exc


def extract_document_text(filename: str, raw_bytes: bytes) -> IngestedDocument:
    """Validate file size/type and extract plain clinical text with SHA-256 fingerprint."""
    if len(raw_bytes) == 0:
        raise ValueError(f"Uploaded file '{filename}' is empty.")
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise ValueError(f"Uploaded file '{filename}' exceeds {MAX_UPLOAD_BYTES} bytes.")

    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{ext}'. Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}"
        )

    digest = hashlib.sha256(raw_bytes).hexdigest()

    if ext in {".txt", ".md"}:
        text = raw_bytes.decode("utf-8", errors="replace").strip()
    elif ext == ".json":
        payload = json.loads(raw_bytes.decode("utf-8"))
        if isinstance(payload, dict):
            parts = [f"{k}: {v}" for k, v in payload.items() if v is not None]
            text = "\n".join(parts)
        else:
            text = json.dumps(payload, indent=2)
    elif ext in {".csv", ".tsv"}:
        delimiter = "\t" if ext == ".tsv" else ","
        reader = csv.DictReader(
            io.StringIO(raw_bytes.decode("utf-8", errors="replace")),
            delimiter=delimiter,
        )
        rows = [
            ", ".join(f"{k}={v}" for k, v in row.items() if v)
            for row in reader
        ]
        text = "\n".join(rows)
    elif ext == ".docx":
        text = _extract_docx(raw_bytes, filename)
    elif ext == ".xlsx":
        text = _extract_xlsx(raw_bytes, filename)
    elif ext in {".png", ".jpg", ".jpeg"}:
        text = _extract_image_ocr(raw_bytes, filename)
    else:  # .pdf
        text = _extract_pdf(raw_bytes, filename)

    if not text.strip():
        raise ValueError(f"No readable text extracted from '{filename}'.")

    return IngestedDocument(
        filename=filename,
        extension=ext,
        sha256=digest,
        char_count=len(text.strip()),
        text=text.strip(),
    )


def merge_clinical_documents(docs: list[IngestedDocument]) -> tuple[str, list[str]]:
    """Deduplicate documents by SHA-256 and merge into one annotated clinical bundle."""
    seen: set[str] = set()
    warnings: list[str] = []
    sections: list[str] = []
    for doc in docs:
        if doc.sha256 in seen:
            warnings.append(f"Duplicate document skipped: {doc.filename}")
            continue
        seen.add(doc.sha256)
        sections.append(f"[DOC: {doc.filename}]\n{doc.text}")
    return "\n\n".join(sections), warnings
