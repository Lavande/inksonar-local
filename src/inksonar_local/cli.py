"""Command-line interface for InkSonar Local offline AI writing detector."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from .detector import DEFAULT_REPO_ID, DetectionResult, LocalAIDetector
from .extract import SUPPORTED_EXTENSIONS, clean_watermarks, extract_text


def _collect_targets(inputs: list[str], recursive: bool) -> list[Path]:
    files: list[Path] = []
    for raw in inputs:
        p = Path(raw)
        if p.is_dir():
            iterator = p.rglob("*") if recursive else p.glob("*")
            for child in sorted(iterator):
                if child.is_file() and child.suffix.lower() in SUPPORTED_EXTENSIONS:
                    files.append(child)
        elif p.is_file():
            files.append(p)
        else:
            raise FileNotFoundError(f"Path not found: {raw}")
    return files


def _format_verdict_label(verdict: str) -> str:
    return {"likely_human": "Likely Human", "mixed": "Mixed / Edited", "likely_ai": "Likely AI"}.get(verdict, verdict)


def _print_human_report(results: list[DetectionResult], show_sentences: bool) -> None:
    for r in results:
        src = r.source or "<stdin>"
        print(
            f"[{_format_verdict_label(r.verdict):14s}] "
            f"AI={r.ai_pct:3d}% | Mixed={r.mixed_pct:2d}% | Human={r.human_pct:3d}% | "
            f"Lang={r.detected_lang} | Words={r.word_count} | HiddenChars={r.watermarks_count} | "
            f"{r.elapsed_ms}ms | {src}"
        )
        if r.watermarks_count > 0:
            detail = ", ".join(f"{k}={v}" for k, v in sorted(r.watermarks_by_codepoint.items()))
            print(f"  Invisible Unicode detected: {detail}")
        if show_sentences:
            for s in r.sentences:
                snippet = s.text if len(s.text) <= 110 else s.text[:107] + "..."
                print(f"  S{s.index + 1:02d} ({s.ai_pct:3d}% {s.band:12s}): {snippet}")


def _write_csv(results: list[DetectionResult], csv_path: Path) -> None:
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow([
            "source",
            "verdict",
            "ai_pct",
            "mixed_pct",
            "human_pct",
            "edit_rate_pct",
            "peak_window_pct",
            "detected_lang",
            "word_count",
            "watermarks_count",
            "doc_sha256",
            "elapsed_ms",
        ])
        for r in results:
            writer.writerow([
                r.source or "<stdin>",
                r.verdict,
                r.ai_pct,
                r.mixed_pct,
                r.human_pct,
                r.edit_rate_pct,
                r.peak_window_pct,
                r.detected_lang,
                r.word_count,
                r.watermarks_count,
                r.doc_sha256,
                r.elapsed_ms,
            ])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="inksonar-local",
        description=(
            "Offline, zero-upload AI writing detector for PDF, Word (.docx), Markdown, and text files "
            "powered by InkSonar/inksonar-mmbert-small (135.5 MB INT8 ONNX, MIT License)."
        ),
    )
    parser.add_argument(
        "inputs",
        nargs="*",
        help="File(s) or folder(s) to scan (.pdf, .docx, .txt, .md). Omit or pass '-' to read from stdin.",
    )
    parser.add_argument("--recursive", "-r", action="store_true", help="Recursively scan directories.")
    parser.add_argument(
        "--sensitivity",
        choices=["lenient", "standard", "strict"],
        default="standard",
        help="Calibration sensitivity (use 'lenient' for Grammarly-edited or ESL prose).",
    )
    parser.add_argument(
        "--genre",
        choices=["general", "academic", "business", "creative"],
        default="general",
        help="Document genre prior.",
    )
    parser.add_argument("--sentences", action="store_true", help="Print sentence-level AI probabilities.")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Output structured JSON.")
    parser.add_argument("--csv", type=Path, help="Export batch audit results to a CSV file.")
    parser.add_argument(
        "--clean-output",
        type=Path,
        help="When scanning a single file/stdin, write invisible-Unicode-cleaned plain text to this path.",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        help="Use a pre-downloaded local model folder (air-gapped mode; skips HuggingFace Hub).",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Force local HuggingFace cache only (no network requests).",
    )
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID, help=f"HuggingFace repo ID (default: {DEFAULT_REPO_ID}).")
    parser.add_argument("--threads", type=int, help="CPU thread count for ONNX Runtime.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    use_stdin = not args.inputs or args.inputs == ["-"]
    detector = LocalAIDetector(
        model_dir=args.model_dir,
        repo_id=args.repo_id,
        local_files_only=args.offline,
        threads=args.threads,
    )

    results: list[DetectionResult] = []
    if use_stdin:
        raw_text = sys.stdin.read()
        if not raw_text.strip():
            parser.error("No input text provided on stdin.")
        if args.clean_output:
            args.clean_output.write_text(clean_watermarks(raw_text), encoding="utf-8")
        results.append(
            detector.detect(raw_text, sensitivity=args.sensitivity, genre=args.genre, source="<stdin>")
        )
    else:
        targets = _collect_targets(args.inputs, recursive=args.recursive)
        if not targets:
            print("No supported files (.pdf, .docx, .txt, .md) found.", file=sys.stderr)
            return 1
        for path in targets:
            text = extract_text(path)
            if not text.strip():
                print(f"Skipping empty/image-only file: {path}", file=sys.stderr)
                continue
            if args.clean_output and len(targets) == 1:
                args.clean_output.write_text(clean_watermarks(text), encoding="utf-8")
            results.append(
                detector.detect(text, sensitivity=args.sensitivity, genre=args.genre, source=str(path))
            )

    if args.csv:
        _write_csv(results, args.csv)

    if args.as_json:
        payload = [r.to_dict(include_sentences=args.sentences) for r in results]
        print(json.dumps(payload if len(payload) > 1 else payload[0], indent=2, ensure_ascii=False))
    else:
        _print_human_report(results, show_sentences=args.sentences)
        if args.csv:
            print(f"\nSaved batch CSV report to {args.csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
