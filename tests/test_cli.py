"""Unit tests for extraction, Unicode watermark scanning, language detection, and calibration."""

from pathlib import Path
from docx import Document

from inksonar_local.detector import calibrate_score, classify_band, detect_language
from inksonar_local.extract import (
    clean_watermarks,
    extract_text,
    normalize_for_detection,
    restore_latin_homoglyphs,
    scan_watermarks,
)


def test_watermark_scan_and_clean():
    raw = "Hello\u200b world at 10:30\u202fAM.\ufeff"
    report = scan_watermarks(raw)
    assert report.total_count == 3
    assert report.counts_by_codepoint == {"U+200B": 1, "U+202F": 1, "U+FEFF": 1}
    assert clean_watermarks(raw) == "Hello world at 10:30 AM."


def test_surface_attack_normalization_and_multilingual_safety():
    # Zero-width injection + Cyrillic/Greek homoglyphs + fullwidth characters (RAID-style attack)
    attacked = "Тhе\u200b quісk\u200d brоwn fох jumps оvеr thе lаzy dоg at 10:30\u202fＡＭ.\u00ad"
    assert normalize_for_detection(attacked) == "The quick brown fox jumps over the lazy dog at 10:30 AM."

    # Genuine Russian prose with an English brand name must stay untouched
    russian = "Я использую ChatGPT для проверки научных статей на русском языке."
    restored_ru, count_ru = restore_latin_homoglyphs(russian)
    assert restored_ru == russian
    assert count_ru == 0

    # Genuine Greek prose must stay untouched
    greek = "Η τεχνητή νοημοσύνη αλλάζει τον τρόπο γραφής."
    restored_el, count_el = restore_latin_homoglyphs(greek)
    assert restored_el == greek
    assert count_el == 0

    # Spanish, Portuguese, and Chinese text must stay untouched
    es = "Según el análisis, las organizaciones deben proteger sus datos."
    pt = "Você não precisa enviar documentos confidenciais para servidores."
    zh = "这是一段用于测试中文文本不被误改写的自然段落。"
    assert normalize_for_detection(es) == es
    assert normalize_for_detection(pt) == pt
    assert normalize_for_detection(zh) == zh


def test_language_detection():
    assert detect_language("The rapid adoption of local models improves privacy for confidential documents.") == "en"
    assert detect_language("Según el informe, las organizaciones deben verificar los documentos de forma privada.") == "es"
    assert detect_language("Você pode verificar documentos confidenciais em português sem enviar arquivos para servidores.") == "pt"
    assert detect_language("这是一段用于测试本地离线检测器中文识别能力的完整段落内容。") == "zh"


def test_docx_extraction(tmp_path: Path):
    p = tmp_path / "sample.docx"
    doc = Document()
    doc.add_paragraph("Confidential draft paragraph one.")
    doc.add_paragraph("Second paragraph for offline verification.")
    doc.save(p)
    extracted = extract_text(p)
    assert "Confidential draft paragraph one." in extracted
    assert "Second paragraph for offline verification." in extracted


def test_calibration_monotonic():
    anchors = {"en": (0.90, 0.985), "global": (0.90, 0.985)}
    low = calibrate_score(0.05, 0.05, anchors, lang="en")
    mid = calibrate_score(0.90, 0.50, anchors, lang="en")
    high = calibrate_score(0.99, 0.95, anchors, lang="en")
    assert 0.0 <= low < mid < high <= 1.0
    assert classify_band(int(round(low * 100))) == "likely_human"
    assert classify_band(int(round(high * 100))) == "likely_ai"
