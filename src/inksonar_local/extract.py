"""Local document extraction (.pdf, .docx, .txt, .md) and invisible Unicode scanner."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md", ".markdown"}

INVISIBLE_CODEPOINTS: dict[str, tuple[str, str]] = {
    "\u200b": ("U+200B", "Zero-Width Space"),
    "\u200c": ("U+200C", "Zero-Width Non-Joiner"),
    "\u200d": ("U+200D", "Zero-Width Joiner"),
    "\u200e": ("U+200E", "Left-to-Right Mark"),
    "\u200f": ("U+200F", "Right-to-Left Mark"),
    "\u202f": ("U+202F", "Narrow No-Break Space"),
    "\u2060": ("U+2060", "Word Joiner"),
    "\u2061": ("U+2061", "Function Application"),
    "\u2062": ("U+2062", "Invisible Times"),
    "\u2063": ("U+2063", "Invisible Separator"),
    "\u2064": ("U+2064", "Invisible Plus"),
    "\ufeff": ("U+FEFF", "Byte Order Mark"),
    "\u00ad": ("U+00AD", "Soft Hyphen"),
}

_STRIP_RE = re.compile(
    r"[\u00ad\u034f\u180e\u200b-\u200f\u202a-\u202e\u2060-\u2064\u2066-\u2069\ufeff]"
)
_NORM_SPACE_RE = re.compile(r"[\u00a0\u2000-\u200a\u202f\u205f]")

# Cyrillic & Greek single-character visual homoglyphs commonly abused to evade AI detectors
HOMOGLYPH_TO_LATIN: dict[str, str] = {
    # Cyrillic lowercase
    "\u0430": "a",  # а
    "\u0435": "e",  # е
    "\u043e": "o",  # о
    "\u0440": "p",  # р
    "\u0441": "c",  # с
    "\u0443": "y",  # у
    "\u0445": "x",  # х
    "\u0455": "s",  # ѕ
    "\u0456": "i",  # і
    "\u0458": "j",  # ј
    "\u04bb": "h",  # һ
    "\u0501": "d",  # ԁ
    "\u051b": "q",  # ԛ
    "\u051d": "w",  # ԝ
    # Cyrillic uppercase
    "\u0410": "A",  # А
    "\u0412": "B",  # В
    "\u0415": "E",  # Е
    "\u041a": "K",  # К
    "\u041c": "M",  # М
    "\u041d": "H",  # Н
    "\u041e": "O",  # О
    "\u0420": "P",  # Р
    "\u0421": "C",  # С
    "\u0422": "T",  # Т
    "\u0425": "X",  # Х
    "\u0405": "S",  # Ѕ
    "\u0406": "I",  # І
    "\u0408": "J",  # Ј
    # Greek uppercase
    "\u0391": "A",  # Α
    "\u0392": "B",  # Β
    "\u0395": "E",  # Ε
    "\u0396": "Z",  # Ζ
    "\u0397": "H",  # Η
    "\u0399": "I",  # Ι
    "\u039a": "K",  # Κ
    "\u039c": "M",  # Μ
    "\u039d": "N",  # Ν
    "\u039f": "O",  # Ο
    "\u03a1": "P",  # Ρ
    "\u03a4": "T",  # Τ
    "\u03a5": "Y",  # Υ
    "\u03a7": "X",  # Χ
    # Greek lowercase confusables
    "\u03bf": "o",  # ο
    "\u03b9": "i",  # ι
    "\u03ba": "k",  # κ
    "\u03bd": "v",  # ν
    "\u03c1": "p",  # ρ
}
_HOMOGLYPH_TRANS = str.maketrans(HOMOGLYPH_TO_LATIN)
_ASCII_LATIN_RE = re.compile(r"[A-Za-z]")
_CYR_GREEK_RE = re.compile(r"[\u0370-\u03ff\u0400-\u052f]")
_MIXED_TOKEN_RE = re.compile(r"\S+")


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
    """Delete invisible zero-width/bidi controls and normalize non-breaking/exotic spaces to ASCII space."""
    return _NORM_SPACE_RE.sub(" ", _STRIP_RE.sub("", text))


def restore_latin_homoglyphs(text: str) -> tuple[str, int]:
    """
    Restore Cyrillic/Greek visual homoglyphs back to ASCII Latin letters when
    the text (or an individual token) is Latin-dominant, while leaving genuine
    Cyrillic or Greek prose untouched.

    Returns `(normalized_text, num_replaced_chars)`.
    """
    cyr_greek_chars = _CYR_GREEK_RE.findall(text)
    if not cyr_greek_chars:
        return text, 0

    n_latin = len(_ASCII_LATIN_RE.findall(text))
    if n_latin == 0:
        return text, 0

    n_confusable = sum(1 for ch in cyr_greek_chars if ch in HOMOGLYPH_TO_LATIN)
    if n_confusable == 0:
        return text, 0

    n_native_cyr_greek = len(cyr_greek_chars) - n_confusable
    # Latin-dominant document (e.g. English/ES/PT text with Cyrillic/Greek spoofing):
    # genuine Russian/Greek prose has abundant non-confusable native letters.
    if n_latin >= n_native_cyr_greek * 2:
        return text.translate(_HOMOGLYPH_TRANS), n_confusable

    # Otherwise only fix individual mixed-script tokens that mix ASCII Latin + confusables
    # without native Cyrillic/Greek characters.
    replaced = 0

    def _fix_token(match: re.Match[str]) -> str:
        nonlocal replaced
        tok = match.group(0)
        if not _ASCII_LATIN_RE.search(tok):
            return tok
        cg = _CYR_GREEK_RE.findall(tok)
        if not cg:
            return tok
        conf = sum(1 for ch in cg if ch in HOMOGLYPH_TO_LATIN)
        if conf > 0 and conf == len(cg):
            replaced += conf
            return tok.translate(_HOMOGLYPH_TRANS)
        return tok

    return _MIXED_TOKEN_RE.sub(_fix_token, text), replaced


def normalize_for_detection(text: str) -> str:
    """
    Deterministic surface-attack normalization before neural tokenization:
    1. Strip invisible zero-width/format-control chars and normalize exotic spaces.
    2. Apply Unicode NFKC normalization (folds fullwidth/math lookalikes and ligatures).
    3. Restore Cyrillic/Greek homoglyphs in Latin-dominant prose or mixed-script tokens.
    """
    cleaned = clean_watermarks(text)
    cleaned = unicodedata.normalize("NFKC", cleaned)
    cleaned, _ = restore_latin_homoglyphs(cleaned)
    return cleaned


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
