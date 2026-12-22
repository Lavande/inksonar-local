<div align="center">

# `inksonar-local`

**Offline, zero-upload AI writing detector CLI for PDF, Word (`.docx`), Markdown, and plain text.**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25519163.svg)](https://doi.org/10.5281/zenodo.25519163)
[![License: MIT](https://img.shields.io/badge/License-MIT-059669?style=for-the-badge)](./LICENSE)
[![HuggingFace Model](https://img.shields.io/badge/Model-InkSonar%2Finksonar--mmbert--small-F59E0B?style=for-the-badge)](https://huggingface.co/InkSonar/inksonar-mmbert-small)
[![Browser Zero-Upload App](https://img.shields.io/badge/Browser_App-inksonar.com-0F766E?style=for-the-badge)](https://inksonar.com/private-ai-detector/)
[![Technical Report](https://img.shields.io/badge/Paper-SI--TR--2027--04-1E3A8A?style=for-the-badge)](https://si.edu.rs/research/multilingual-anti-humanizer-ai-detection-2027/)

*100% local CPU inference (135.5 MB INT8 ONNX) · No PyTorch required · GDPR-ready & air-gap friendly · English, Spanish, Portuguese, Chinese*

</div>

---

## Why `inksonar-local`?

Most commercial AI detectors require uploading unpublished manuscripts, legal drafts, HR files, or student submissions to third-party servers. **`inksonar-local`** runs InkSonar's open-weight MIT model ([`InkSonar/inksonar-mmbert-small`](https://huggingface.co/InkSonar/inksonar-mmbert-small)) directly on your local CPU using lightweight `onnxruntime` and `tokenizers` — **zero bytes of your documents ever leave your machine**.

- **Direct PDF & Word (`.docx`) scanning:** Parses `.pdf`, `.docx`, `.txt`, and `.md` natively with zero cloud uploads.
- **Batch folder audits:** Recursively scan directories of submissions and export structured CSV or JSON reports with SHA-256 document hashes.
- **Sentence-level attribution & hybrid scoring:** Splits long documents into overlapping 2,048-token windows and reports calibrated `AI %`, `Mixed %`, `Human %`, and sentence-level spans.
- **Built for ChatGPT, Claude, Gemini & commercial humanizers:** Distilled from `SI-TR-2027-04` specifically to catch humanized AI text while keeping false positives low on pre-2022 ESL learner essays.
- **Invisible Unicode watermark scanner & cleaner:** Detects and optionally strips zero-width spaces (`U+200B`), narrow no-break spaces (`U+202F`), soft hyphens (`U+00AD`), and other hidden AI formatting characters.
- **Air-gapped & GDPR-ready:** Once the 135.5 MB INT8 ONNX model is cached (or placed in `--model-dir`), run completely offline with `--offline`.

---

## Privacy Architecture: Zero Uploads vs. Zero Retention

| Mode | Where Your Text Runs | Network Traffic During Scan | Best For |
| :--- | :--- | :---: | :--- |
| **`inksonar-local` CLI (This Repo)** | Your local CPU (`onnxruntime`, 135.5 MB INT8 ONNX) | **0 bytes** (`--offline` / `--model-dir`) | Confidential PDFs/DOCX, GDPR/FERPA compliance, bulk folder audits, CI pipelines |
| **Browser Local App ([inksonar.com](https://inksonar.com/private-ai-detector/))** | Your browser tab (WebGPU / WASM SIMD, 51.7 MB Web Q4) | **0 bytes** | Instant zero-upload checks without installing Python |
| **Hosted Deep Audit ([inksonar.com](https://inksonar.com))** | Ephemeral server memory (`mmBERT-base` v2, 296 MB) | HTTPS (Zero Retention; no storage/training) | Maximum recall on heavily humanized or Blind-3 text (`83.3%` TPR@1%FPR) |

---

## Installation

Requires Python 3.10+. No PyTorch or GPU required.

```bash
pip install git+https://github.com/Lavande/inksonar-local.git
```

Or install from a local clone:

```bash
git clone https://github.com/Lavande/inksonar-local.git
cd inksonar-local
pip install -e .
```

On the first run, `inksonar-local` downloads `onnx/model_int8.onnx` (135.5 MB), `tokenizer.json`, and `calibration.json` from [`InkSonar/inksonar-mmbert-small`](https://huggingface.co/InkSonar/inksonar-mmbert-small) into your local HuggingFace cache. Subsequent runs work completely offline.

---

## CLI Usage

### 1. Scan a confidential PDF or Word (`.docx`) file locally

```bash
inksonar-local confidential_manuscript.pdf
inksonar-local contract_draft.docx --sentences
```

### 2. Air-gapped / strictly offline mode (zero network requests)

```bash
# Use already-cached HuggingFace weights without contacting the internet
inksonar-local board_memo.docx --offline

# Or point directly to a pre-staged local model directory
inksonar-local board_memo.pdf --model-dir /opt/models/inksonar-mmbert-small
```

### 3. Batch-scan a folder of submissions and export CSV

```bash
inksonar-local ./student_essays --recursive --csv audit_report.csv
```

The CSV includes `source`, `verdict`, `ai_pct`, `mixed_pct`, `human_pct`, `edit_rate_pct`, `peak_window_pct`, `detected_lang`, `word_count`, `watermarks_count`, `doc_sha256`, and `elapsed_ms`.

### 4. Reduce false positives on Grammarly-edited or ESL prose

```bash
inksonar-local esl_paper.docx --sensitivity lenient --genre academic --sentences
```

### 5. Scan from `stdin`, emit JSON, or strip invisible AI watermarks

```bash
cat draft.md | inksonar-local - --json --sentences

# Strip zero-width spaces / U+202F narrow NBSP and save a clean copy
inksonar-local pasted_draft.txt --clean-output clean_draft.txt
```

---

## Python API

```python
from inksonar_local import LocalAIDetector, extract_text

detector = LocalAIDetector(local_files_only=False)  # set True after first download
text = extract_text("report.pdf")  # supports .pdf, .docx, .txt, .md

result = detector.detect(text, sensitivity="standard", genre="academic")
print(result.verdict, f"AI={result.ai_pct}%", f"HiddenChars={result.watermarks_count}")
for sent in result.sentences[:5]:
    print(f"  [{sent.ai_pct:3d}% {sent.band}] {sent.text}")
```

---

## Benchmarks (`golden_v1.1`, N = 440, Zero-Leakage Split)

Measured on the 440-document zero-leakage evaluation suite in Technical Report [`SI-TR-2027-04`](https://si.edu.rs/research/multilingual-anti-humanizer-ai-detection-2027/) under production `standard` sensitivity (`>= 65%` Likely AI, `35%–64%` Mixed, `< 35%` Likely Human):

| Evaluation Slice | Metric | `inksonar-local` (`small` INT8, 135.5 MB) | Browser Web Q4 (51.7 MB) | Hosted `base` v2 (Ref) |
| :--- | :--- | :---: | :---: | :---: |
| **EN All Human vs. 2026 Frontier AI (16 LLMs)** | ROC-AUC / TPR@1%FPR | **0.9931** / **86.7%** | 0.9673 / 73.3% | 0.9981 / 93.3% |
| **EN Strict-Unseen vs. Frontier AI** | ROC-AUC | **0.9967** | 0.9759 | 1.0000 |
| **EN Human vs. 17 Commercial Humanizers** | ROC-AUC / TPR@1%FPR | **0.9503** / **53.3%** | 0.8386 / 28.3% | 0.9863 / 83.3% |
| **Blind-3 Zero-Shot Humanizers** (`n=10`) | ROC-AUC | **0.8783** | 0.7388 | 0.9421 |
| **Spanish (ES) 1:1 Parallel Human vs. AI** | ROC-AUC / Human FPR | **1.0000** / **0.0%** | 0.9883 / 0.0% | 0.9800 / 0.0% |
| **Portuguese (PT) 1:1 Parallel Human vs. AI** | ROC-AUC / Human FPR | **0.9822** / **0.0%** | 0.9583 / 0.0% | 0.9794 / 3.3% |
| **Chinese (ZH) Regression Guard** | ROC-AUC / Rec@65% | **0.9775** / **90.0%** | 0.9625 / 70.0% | 1.0000 / 100.0% |
| **EN ESL Human (Pre-2022 ELLIPSE + PMC, `n=60`)** | Human FPR @ >=65% | **3.3%** (CI 0.9–11.4%) | **0.0%** (CI 0.0–6.0%) | 1.7% (CI 0.3–8.9%) |
| **Hybrid Authorship (`1,134` sentences)** | Sentence Span AUC | **0.8888** | **0.8913** | 0.8949 |

Full per-generator breakdowns (including GPT, Claude, Gemini, DeepSeek, Llama, Qwen, and 17 commercial humanizers) and Wilson 95% confidence intervals are published at [inksonar.com/benchmarks/](https://inksonar.com/benchmarks/) and inside [`InkSonar/inksonar-mmbert-small`](https://huggingface.co/InkSonar/inksonar-mmbert-small).

---

## Honest Limitations

- **Probabilistic evidence, never sole proof:** Treat AI scores as a triage signal alongside draft history, citations, and editorial review — never as standalone disciplinary or legal proof.
- **Short neutral prose & certain frontier models:** Very short passages (`< 80` words) and short neutral summaries from models such as `claude-opus-5` have lower recall on the 135.5 MB `small` INT8 tier than long-form drafts.
- **Image-only / scanned PDFs:** `pypdf` extracts embedded text layers; scanned PDFs require running OCR first (e.g., `ocrmypdf`).
- **Heavily humanized text:** If a document looks suspiciously edited and scores in the `Mixed` band (`35%–64%`), review sentence-level spans (`--sentences`) or verify with the hosted `mmBERT-base` v2 Deep Audit tier.

---

## Prefer Zero Install? Use InkSonar in Your Browser

All core local workflows are also available directly in your browser with WebAssembly / WebGPU (zero uploads for local mode):

- **Private Zero-Upload AI Detector:** [inksonar.com/private-ai-detector/](https://inksonar.com/private-ai-detector/)
- **PDF & Word (`.docx`) AI Detector:** [inksonar.com/pdf-ai-detector/](https://inksonar.com/pdf-ai-detector/)
- **Invisible Character & AI Watermark Remover:** [inksonar.com/invisible-character-remover/](https://inksonar.com/invisible-character-remover/)
- **Bulk AI Detector & CSV Reports:** [inksonar.com/bulk-ai-detector/](https://inksonar.com/bulk-ai-detector/)
- **Open Benchmarks & Methodology:** [inksonar.com/benchmarks/](https://inksonar.com/benchmarks/)

---

## Citation & Upstream Attribution

`inksonar-local` runs [`InkSonar/inksonar-mmbert-small`](https://huggingface.co/InkSonar/inksonar-mmbert-small), which builds on [`ElderRyan/proseguard`](https://huggingface.co/ElderRyan/proseguard) (MIT) and [`jhu-clsp/mmBERT-small`](https://huggingface.co/jhu-clsp/mmBERT-small) (MIT).

```bibtex
@techreport{si_tr_2027_04,
  author      = {InkSonar Engineering and SI Applied Research Group},
  title       = {{Multilingual \& Anti-Humanizer AI Text Detection via Decoupled L2-SP, Per-Language Calibration, and 51.7 MB Browser Q4 Distillation}},
  institution = {Superintelligence Institute — Center for Applied Intelligence \& Cognitive Systems},
  number      = {SI-TR-2027-04},
  year        = {2026},
  month       = {dec},
  url         = {https://si.edu.rs/research/multilingual-anti-humanizer-ai-detection-2027/}
}
```

Released under the [MIT License](./LICENSE).
