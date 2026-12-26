"""Offline ONNX inference engine for InkSonar/inksonar-mmbert-small (INT8, MIT)."""

from __future__ import annotations

import json
import math
import os
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import onnxruntime as ort
from huggingface_hub import snapshot_download
from tokenizers import Tokenizer

from .extract import WatermarkReport, compute_doc_sha256, normalize_for_detection, scan_watermarks

DEFAULT_REPO_ID = "InkSonar/inksonar-mmbert-small"
MAX_CHUNK_TOKENS = 2048
CHUNK_STRIDE = 1536

CAL_TARGET_FPR5 = 0.60
CAL_TARGET_FPR1 = 0.89
EDIT_RATE_BLEND = 0.30

SENSITIVITY_LOGIT_SHIFT = {
    "lenient": -0.35,
    "standard": 0.0,
    "strict": 0.35,
}
GENRE_LOGIT_SHIFT = {
    "academic": -0.15,
    "general": 0.0,
    "business": 0.0,
    "creative": 0.0,
}

SENTENCE_BOUNDARY_RE = re.compile(r"""[^.!?。！？\r\n]+(?:[.!?。！？]+["'”’)\]]*)?|[.!?。！？]+""")
CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff]")
LATIN_WORD_RE = re.compile(r"[a-záéíóúüñãõâêîôûç]+")

ES_STOPWORDS = frozenset({
    "el", "la", "los", "las", "que", "del", "una", "para", "con", "por",
    "como", "pero", "sus", "entre", "también", "más", "está", "son", "fue",
    "sobre", "este", "esta", "desde", "según", "hacia",
})
PT_STOPWORDS = frozenset({
    "não", "são", "também", "você", "pela", "pelo", "uma", "dos", "das",
    "como", "para", "com", "mais", "está", "foram", "sobre", "esse", "essa",
    "isso", "muito", "entre", "após", "até",
})
EN_STOPWORDS = frozenset({
    "the", "and", "that", "with", "for", "from", "this", "are", "was", "were",
    "have", "has", "not", "but", "which", "their", "about", "would", "could", "should",
})
PT_DISTINCT_WORDS = frozenset({"não", "são", "você", "pela", "pelo", "dos", "das", "muito", "após", "até"})
ES_DISTINCT_WORDS = frozenset({"el", "los", "las", "del", "también", "pero", "según", "desde", "hacia"})


@dataclass
class SentenceScore:
    index: int
    ai_pct: int
    band: Literal["likely_human", "mixed", "likely_ai"]
    text: str


@dataclass
class DetectionResult:
    verdict: Literal["likely_human", "mixed", "likely_ai"]
    ai_pct: int
    mixed_pct: int
    human_pct: int
    edit_rate_pct: int
    peak_window_pct: int
    detected_lang: str
    word_count: int
    doc_sha256: str
    watermarks_count: int
    watermarks_by_codepoint: dict[str, int]
    model: str
    elapsed_ms: int
    source: str | None = None
    sentences: list[SentenceScore] = field(default_factory=list)

    def to_dict(self, include_sentences: bool = False) -> dict:
        data = asdict(self)
        if not include_sentences:
            data.pop("sentences", None)
        return data


def _logit(p: float) -> float:
    clamped = min(0.9995, max(0.0005, float(p)))
    return math.log(clamped / (1.0 - clamped))


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, float(x)))))


def detect_language(text: str) -> str:
    """Fast heuristic language detector returning one of: 'zh', 'es', 'pt', 'en'."""
    if not text:
        return "en"
    sample = text[:6000]
    cjk_count = len(CJK_CHAR_RE.findall(sample))
    if cjk_count / max(1, len(sample)) >= 0.12:
        return "zh"

    words = LATIN_WORD_RE.findall(sample.lower())
    if not words:
        return "en"

    en_hits = sum(1 for w in words if w in EN_STOPWORDS)
    es_hits = sum(1 for w in words if w in ES_STOPWORDS)
    pt_hits = sum(1 for w in words if w in PT_STOPWORDS)
    pt_distinct = sum(1 for w in words if ("ão" in w or "ões" in w or "ç" in w or w in PT_DISTINCT_WORDS))
    es_distinct = sum(1 for w in words if ("ñ" in w or w in ES_DISTINCT_WORDS))

    es_score = es_hits + 2 * es_distinct
    pt_score = pt_hits + 2 * pt_distinct
    if en_hits >= max(es_score, pt_score):
        return "en"
    return "pt" if pt_score > es_score else "es"


def classify_band(ai_pct: int) -> Literal["likely_human", "mixed", "likely_ai"]:
    if ai_pct >= 65:
        return "likely_ai"
    if ai_pct >= 35:
        return "mixed"
    return "likely_human"


def split_sentences_with_spans(text: str) -> list[tuple[int, int, str]]:
    spans: list[tuple[int, int, str]] = []
    for m in SENTENCE_BOUNDARY_RE.finditer(text):
        frag = m.group(0).strip()
        if len(frag) >= 3:
            start = text.find(frag, m.start(), m.end())
            if start >= 0:
                spans.append((start, start + len(frag), frag))
    return spans or [(0, len(text), text)]


def _chunk_token_weights(
    n_tokens: int,
    has_left_overlap: bool,
    has_right_overlap: bool,
    overlap_margin: int = 256,
) -> list[float]:
    if n_tokens <= 0:
        return []
    if not has_left_overlap and not has_right_overlap:
        return [1.0] * n_tokens
    margin = max(1, min(overlap_margin, n_tokens // 2))
    weights: list[float] = []
    for i in range(n_tokens):
        w = 1.0
        if has_left_overlap and i < margin:
            w = min(w, 0.25 + 0.75 * (i / margin))
        if has_right_overlap and i >= n_tokens - margin:
            dist = (n_tokens - 1) - i
            w = min(w, 0.25 + 0.75 * (dist / margin))
        weights.append(w)
    return weights


def calibrate_score(
    raw_ai: float,
    edit_rate: float | None,
    anchors: dict[str, tuple[float, float]],
    lang: str = "en",
    sensitivity: str = "standard",
    genre: str = "general",
) -> float:
    """Monotonic logit-space calibration anchored on validation FPR thresholds."""
    thr5, thr1 = anchors.get(lang) or anchors.get("global") or (0.90, 0.985)
    x5 = _logit(thr5)
    x1 = _logit(thr1)
    t5 = _logit(CAL_TARGET_FPR5)
    t1 = _logit(CAL_TARGET_FPR1)
    slope = max(0.55, min(1.30, (t1 - t5) / max(0.25, x1 - x5)))
    intercept = t5 - slope * x5

    total_shift = SENSITIVITY_LOGIT_SHIFT.get(sensitivity, 0.0) + GENRE_LOGIT_SHIFT.get(genre, 0.0)
    cal_raw = _sigmoid(slope * _logit(raw_ai) + intercept + total_shift)
    if edit_rate is None:
        return float(np.clip(cal_raw, 0.0, 1.0))

    edit_clamped = float(np.clip(edit_rate, 0.0, 1.0))
    edit_adj = _sigmoid(_logit(edit_clamped) + 0.5 * total_shift) if total_shift != 0.0 else edit_clamped
    blended = (1.0 - EDIT_RATE_BLEND) * cal_raw + EDIT_RATE_BLEND * edit_adj
    return float(np.clip(blended, 0.0, 1.0))


def _load_calibration_anchors(cal_root: dict) -> dict[str, tuple[float, float]]:
    overall = cal_root.get("overall", {})
    global_thr5 = float(overall.get("thr_fpr_5pct", 0.90))
    global_thr1 = float(overall.get("thr_fpr_1pct", 0.985))
    anchors: dict[str, tuple[float, float]] = {"global": (global_thr5, global_thr1)}

    cal_thresholds = cal_root.get("calibration", {}).get("thresholds", {})
    for lang_key in ("en", "zh", "es", "pt"):
        sec = cal_thresholds.get(lang_key) or cal_root.get(lang_key)
        if isinstance(sec, dict):
            t5 = sec.get("fpr_5pct", sec.get("thr_fpr_5pct"))
            t1 = sec.get("fpr_1pct", sec.get("thr_fpr_1pct"))
            if t5 is not None and t1 is not None:
                anchors[lang_key] = (float(t5), float(t1))
                continue
        anchors[lang_key] = (global_thr5, global_thr1)
    return anchors


class LocalAIDetector:
    """Zero-upload CPU ONNX detector backed by InkSonar/inksonar-mmbert-small (MIT)."""

    def __init__(
        self,
        model_dir: str | Path | None = None,
        repo_id: str = DEFAULT_REPO_ID,
        local_files_only: bool = False,
        threads: int | None = None,
    ) -> None:
        if model_dir is not None:
            root = Path(model_dir)
        else:
            root = Path(
                snapshot_download(
                    repo_id=repo_id,
                    allow_patterns=["onnx/model_int8.onnx", "tokenizer.json", "calibration.json"],
                    local_files_only=local_files_only,
                )
            )

        model_path = root / "onnx" / "model_int8.onnx"
        tok_path = root / "tokenizer.json"
        cal_path = root / "calibration.json"

        for p in (model_path, tok_path, cal_path):
            if not p.exists():
                raise FileNotFoundError(f"Required model artifact missing: {p}")

        raw_tokenizer = Tokenizer.from_file(str(tok_path))
        if hasattr(raw_tokenizer, "no_truncation"):
            raw_tokenizer.no_truncation()
        else:
            raw_tokenizer.truncation = None
        if hasattr(raw_tokenizer, "no_padding"):
            raw_tokenizer.no_padding()
        else:
            raw_tokenizer.padding = None
        self.tokenizer = raw_tokenizer.compile() if hasattr(raw_tokenizer, "compile") else raw_tokenizer
        self._special_tokens = {"<bos>", "<eos>", "<pad>", "<unk>", "[CLS]", "[SEP]", "[PAD]", "<s>", "</s>"}

        cal_root = json.loads(cal_path.read_text(encoding="utf-8"))
        cal_data = cal_root.get("calibration", {})
        self.temperature = float(cal_data.get("temperature", 0.96))
        self.window_blend = float(cal_data.get("window_blend", 0.06))
        self.anchors = _load_calibration_anchors(cal_root)

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = threads or max(1, min(4, (os.cpu_count() or 2)))
        opts.inter_op_num_threads = 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

        self.session = ort.InferenceSession(
            str(model_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )

    def _encode_with_offsets(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        enc = self.tokenizer.encode(text, add_special_tokens=True)
        ids = list(enc.ids)
        if hasattr(enc, "offsets"):
            return ids, list(enc.offsets)

        pieces = self.tokenizer.decode_tokens(ids)
        offsets: list[tuple[int, int]] = []
        cursor = 0
        text_len = len(text)
        for piece in pieces:
            if piece in self._special_tokens:
                offsets.append((0, 0))
                continue
            clean_piece = piece.replace("▁", " ")
            stripped = clean_piece.lstrip(" ")
            if not stripped:
                offsets.append((cursor, cursor))
                continue
            idx = text.find(stripped, cursor, min(text_len, cursor + len(stripped) + 16))
            if idx == -1:
                idx = text.lower().find(stripped.lower(), cursor, min(text_len, cursor + len(stripped) + 16))
            if idx != -1:
                end = idx + len(stripped)
                offsets.append((idx, end))
                cursor = end
            else:
                end = min(text_len, cursor + len(stripped))
                offsets.append((cursor, end))
                cursor = end
        return ids, offsets

    def _run_chunk(self, ids: list[int]) -> tuple[np.ndarray, float, np.ndarray, float]:
        input_ids = np.asarray([ids], dtype=np.int64)
        attention_mask = np.ones_like(input_ids, dtype=np.int64)
        outputs = self.session.run(None, {"input_ids": input_ids, "attention_mask": attention_mask})

        logits = np.asarray(outputs[0], dtype=np.float32).reshape(-1)
        edit_rate = float(np.clip(np.asarray(outputs[1], dtype=np.float32).reshape(-1)[0], 0.0, 1.0))
        tok_probs = np.asarray(outputs[2], dtype=np.float32).reshape(-1)
        win_max = float(np.asarray(outputs[3], dtype=np.float32).reshape(-1)[0])

        scaled = logits / self.temperature
        scaled = scaled - float(np.max(scaled))
        exp_s = np.exp(scaled)
        probs = exp_s / float(np.sum(exp_s))
        return probs, edit_rate, tok_probs, win_max

    def detect(
        self,
        text: str,
        *,
        sensitivity: Literal["standard", "lenient", "strict"] = "standard",
        genre: Literal["general", "academic", "business", "creative"] = "general",
        source: str | None = None,
        normalize_surface_attacks: bool = True,
    ) -> DetectionResult:
        t0 = time.perf_counter()
        wm: WatermarkReport = scan_watermarks(text)
        raw_stripped = text.strip()
        cleaned = normalize_for_detection(raw_stripped).strip() if normalize_surface_attacks else raw_stripped
        if not cleaned:
            raise ValueError("Input text is empty.")

        detected_lang = detect_language(cleaned)
        word_count = len(cleaned.split())
        sentences_raw = split_sentences_with_spans(cleaned)

        all_ids, all_offsets = self._encode_with_offsets(cleaned)

        has_bos = len(all_ids) >= 1 and all_offsets[0] == (0, 0)
        has_eos = len(all_ids) >= 2 and all_offsets[-1] == (0, 0)
        bos_id = all_ids[0] if has_bos else None
        eos_id = all_ids[-1] if has_eos else None

        chunks: list[tuple[list[int], list[tuple[int, int]]]] = []
        if len(all_ids) <= MAX_CHUNK_TOKENS:
            chunks.append((all_ids, all_offsets))
        else:
            body_start = 1 if has_bos else 0
            body_end = len(all_ids) - (1 if has_eos else 0)
            body_ids = all_ids[body_start:body_end]
            body_offsets = all_offsets[body_start:body_end]
            max_body = MAX_CHUNK_TOKENS - (1 if has_bos else 0) - (1 if has_eos else 0)
            step = min(CHUNK_STRIDE, max_body)
            pos = 0
            while pos < len(body_ids):
                end = min(pos + max_body, len(body_ids))
                c_ids = body_ids[pos:end]
                c_offs = body_offsets[pos:end]
                if has_bos and bos_id is not None:
                    c_ids = [bos_id] + c_ids
                    c_offs = [(0, 0)] + c_offs
                if has_eos and eos_id is not None:
                    c_ids = c_ids + [eos_id]
                    c_offs = c_offs + [(0, 0)]
                chunks.append((c_ids, c_offs))
                if end >= len(body_ids):
                    break
                pos += step

        weighted_probs = np.zeros(3, dtype=np.float64)
        weighted_edit = 0.0
        total_weight = 0.0
        max_win = 0.0
        token_weighted_sums: dict[tuple[int, int], float] = {}
        token_weight_totals: dict[tuple[int, int], float] = {}
        overlap_margin = max(64, (MAX_CHUNK_TOKENS - CHUNK_STRIDE) // 2)

        for c_idx, (c_ids, c_offs) in enumerate(chunks):
            probs, edit_rate, tok_probs, win_max = self._run_chunk(c_ids)
            tok_weights = _chunk_token_weights(
                len(c_offs),
                has_left_overlap=(c_idx > 0),
                has_right_overlap=(c_idx < len(chunks) - 1),
                overlap_margin=overlap_margin,
            )
            w = float(max(1.0, sum(tw for (st, en), tw in zip(c_offs, tok_weights) if en > st)))
            weighted_probs += np.asarray(probs, dtype=np.float64) * w
            weighted_edit += edit_rate * w
            total_weight += w
            if win_max > max_win:
                max_win = win_max
            for (st, en), p_tok, tw in zip(c_offs, tok_probs, tok_weights):
                if en > st:
                    key = (st, en)
                    token_weighted_sums[key] = token_weighted_sums.get(key, 0.0) + float(p_tok) * tw
                    token_weight_totals[key] = token_weight_totals.get(key, 0.0) + tw

        avg_probs = weighted_probs / max(1.0, total_weight)
        p_human = float(np.clip(avg_probs[0], 0.0, 1.0))
        p_assisted = float(np.clip(avg_probs[1], 0.0, 1.0))
        avg_edit = float(np.clip(weighted_edit / max(1.0, total_weight), 0.0, 1.0))

        raw_ai = float(
            np.clip(
                (1.0 - self.window_blend) * (1.0 - p_human) + self.window_blend * max(1.0 - p_human, max_win),
                0.0,
                1.0,
            )
        )
        cal_ai = calibrate_score(
            raw_ai=raw_ai,
            edit_rate=avg_edit,
            anchors=self.anchors,
            lang=detected_lang,
            sensitivity=sensitivity,
            genre=genre,
        )

        ai_pct = int(round(cal_ai * 100))
        mixed_pct = int(round(min(1.0 - cal_ai, p_assisted * 0.5) * 100)) if ai_pct < 100 else 0
        human_pct = max(0, 100 - ai_pct - mixed_pct)

        # Sentence-level breakdown
        n_sent = len(sentences_raw)
        sent_sums = np.zeros(n_sent, dtype=np.float64)
        sent_cnts = np.zeros(n_sent, dtype=np.int64)
        sent_starts = [s[0] for s in sentences_raw]
        sent_ends = [s[1] for s in sentences_raw]
        s_idx = 0
        for (t_start, t_end) in sorted(token_weighted_sums.keys()):
            while s_idx < n_sent and sent_ends[s_idx] <= t_start:
                s_idx += 1
            j = s_idx
            p_tok = token_weighted_sums[(t_start, t_end)] / max(1e-9, token_weight_totals[(t_start, t_end)])
            while j < n_sent and sent_starts[j] < t_end:
                sent_sums[j] += p_tok
                sent_cnts[j] += 1
                j += 1

        sentence_scores: list[SentenceScore] = []
        for idx, (_, _, s_text) in enumerate(sentences_raw):
            raw_s = float(sent_sums[idx] / sent_cnts[idx]) if sent_cnts[idx] > 0 else cal_ai
            s_cal = calibrate_score(
                raw_ai=raw_s,
                edit_rate=None,
                anchors=self.anchors,
                lang=detected_lang,
                sensitivity=sensitivity,
                genre=genre,
            )
            s_pct = int(round(s_cal * 100))
            sentence_scores.append(SentenceScore(index=idx, ai_pct=s_pct, band=classify_band(s_pct), text=s_text))

        elapsed_ms = int(round((time.perf_counter() - t0) * 1000))
        return DetectionResult(
            verdict=classify_band(ai_pct),
            ai_pct=ai_pct,
            mixed_pct=mixed_pct,
            human_pct=human_pct,
            edit_rate_pct=int(round(avg_edit * 100)),
            peak_window_pct=int(round(max_win * 100)),
            detected_lang=detected_lang,
            word_count=word_count,
            doc_sha256=compute_doc_sha256(cleaned),
            watermarks_count=wm.total_count,
            watermarks_by_codepoint=wm.counts_by_codepoint,
            model="InkSonar/inksonar-mmbert-small (INT8 ONNX)",
            elapsed_ms=elapsed_ms,
            source=source,
            sentences=sentence_scores,
        )
