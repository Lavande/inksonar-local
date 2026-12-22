"""Local document extraction (.pdf, .docx, .txt, .md) and invisible Unicode scanner."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md", ".markdown"}

INVISIBLE_CODEPOINTS: dict[str, tuple[str, str]] = {
    "\u200b": ("U+200B", "Zero-Width Space"),
    "\u200c": ("U+200C", "Zero-Width Non-Joiner"),
    "\u200d": ("U+200D", "Zero-Width Joiner"),
    "\u202f": ("U+202F", "Narrow No-Break Space"),
    "\u2060": ("U+2060", "Word Joiner"),
    "\ufeff": ("U+FEFF", "Byte Order Mark"),
    "\u00ad": ("U+00AD", "Soft Hyphen"),
}

_STRIP_RE = re.compile(r"[\u200b\u2060\ufeff\u00ad]")
_NORM_SPACE_RE = re.compile(r"[\u202f\u00a0]")


@dataclass
class WatermarkReport:
    total_count: int
    counts_by_codepoint: dict[str, int]


def scan_watermarks(text: str) -> WatermarkReport:
    """Count invisible Unicode characters commonly left by clipboards, PDFs, or LLMs."""
    counts: dict[str, int] = {}
    for ch, (code, _) in INVISIBLE_CODEPOINTS.items():
        n = text.count(ch)
        if n > 0:
            counts[code] = n
    return WatermarkReport(total_count=sum(counts.values()), counts_by_codepoint=counts)


def clean_watermarks(text: str) -> str:
    """Delete zero-width controls (U+200B, U+2060, U+FEFF, U+00AD) and normalize U+202F/U+00A0 to U+0020."""
    return _NORM_SPACE_RE.sub(" ", _STRIP_RE.sub("", text))


def compute_doc_sha256(text: str) -> str:
    """Return SHA-256 digest of normalized UTF-8 text for tamper-evident audit logs."""
    normalized = re.sub(r"\s+", " ", text.strip()).encode("utf-8")
    return hashlib.sha256(normalized).hexdigest()


def extract_text(path: Path) -> str:
    """Extract plain text locally from .pdf, .docx, .txt, or .md files (0 bytes uploaded)."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        pages = [(page.extract_text() or "").strip() for page in reader.pages]
        return "\n\n".join(p for p in pages if p)

    if suffix == ".docx":
        from docx import Document

        doc = Document(str(path))
        parts: list[str] = [p.text.strip() for p in doc.paragraphs if p.text and p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                cells = [c.text.strip() for c in row.cells if c.text and c.text.strip()]
                if cells:
                    parts.append(" | ".join(cells))
        return "\n\n".join(parts)

    if suffix in {".txt", ".md", ".markdown"}:
        return path.read_text(encoding="utf-8", errors="replace")

    raise ValueError(f"Unsupported file extension '{suffix}'. Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}")
