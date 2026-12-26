"""InkSonar Local — Offline, zero-upload AI writing detector for PDF, DOCX, and text."""

from .detector import DetectionResult, LocalAIDetector, SentenceScore
from .extract import (
    WatermarkReport,
    clean_watermarks,
    extract_text,
    normalize_for_detection,
    restore_latin_homoglyphs,
    scan_watermarks,
)

__all__ = [
    "DetectionResult",
    "LocalAIDetector",
    "SentenceScore",
    "WatermarkReport",
    "clean_watermarks",
    "extract_text",
    "normalize_for_detection",
    "restore_latin_homoglyphs",
    "scan_watermarks",
]
__version__ = "0.2.0"
