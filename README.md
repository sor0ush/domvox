# domvox

100% browser-runnable layout-aware Read-Aloud workbench that converts messy HTML tables and KaTeX/MathML formulas inside longer articles into fluent eyes-free spoken prose via a fine-tuned 4-bit **`Qwen/Qwen3.5-0.8B`** ONNX model (`q4f16`, WebGPU with WASM fallback) and speaks it locally via **NeuTTS Mini 1** (default, 24 kHz WASM) or **Supertone/supertonic-3** (44.1 kHz ONNX) — backed by local SQLite **MLflow 3** evals, human-audio labeling, and credential-isolated HF Jobs / Modal training.

See [AGENTS.md](AGENTS.md) for shared agent rules, [docs/model_card.md](docs/model_card.md) for the full Hugging Face Model Card, and [HANDOFF.md](HANDOFF.md) for live project status.

## Architecture

1. **Deterministic DOM Walker (`apps/workbench/src/dom/walker.ts`):** Parses same-origin sandboxed `srcdoc` HTML, tags blocks (`heading`, `prose`, `table`, `math`, `code`, `list`, `caption`), skips `.katex-html` duplicates & footnote superscripts, resolves `colspan`/`rowspan`, and captures `surrounding_context`.
2. **In-Browser Student ONNX Worker (`apps/workbench/src/llm/`):** Runs `Sor0ush/domvox-qwen3.5-0.8b-onnx` (`q4f16`, `512.43 MB`, `enable_thinking: false`) via `@huggingface/transformers@^4.3.2` + `onnxruntime-web@1.33.0-dev.20261112-74f861c52` with Browser Cache API, structured-block look-ahead prefetch while prose plays, and a deterministic JS numeric-parity & TTS-hygiene guardrail that falls back to the JS baseline on any mismatch. Requires a WebGPU GPU with `shader-f16` for `q4f16` `GatherBlockQuantized` (software SwiftShader and WASM builds lack that fp16 kernel).
3. **Dual Local Neural TTS Workers (`apps/workbench/src/tts/`):** Default `brevitech/neutts-mini-1-web` (`~85 MB` WASM, 20 voices, 24 kHz) plus selectable `Supertone/supertonic-3` (`~398 MB` ONNX, 31 languages + `na`, 44.1 kHz), 2-segment look-ahead queue, kind-aware structural pauses, and 16-bit PCM `.wav` merging.
4. **Eval, Lineage & Training Pipeline (`packages/eval_pipeline/`, `packages/training/`):** Local SQLite MLflow 3 (`sqlite:///mlruns.db`), FastAPI review bridge (`localhost:8000`), deterministic Python verifiers, multi-teacher generator, calibrated cross-family `spoken_clarity` Judge (`prompts:/judge-rubric/1@aligned-v1`), HF Jobs / Modal LoRA SFT + 4-bit ONNX export, and `@mlflow.test` regression gate.

## Published Hugging Face Hub Artifacts

- **Dataset:** `datasets/Sor0ush/domvox-traces` (`train=1,220`, `val=152`, `test=185` frozen holdout incl. `19/20` starter HTML docs, `rejected_traces=384`, zero doc leakage)
- **Model:** `Sor0ush/domvox-qwen3.5-0.8b-onnx` (`main`: `512.43 MB` `q4f16` Transformers.js v4 ONNX bundle + concrete KV `head_dim=256` + embedded `chat_template` + `eos_token_id: [248044, 248046]` + `t19_benchmark_report.json`; `lora-adapter`: archived PEFT weights)

## Held-Out 4-Way Benchmark (`T-19`, `n = 185` Frozen Test Rows)

Evaluated identically with deterministic verifiers (`numeric_parity`, `tts_hygiene`, `length_budget`) and the calibrated cross-family MLflow 3 `spoken_clarity` Judge (`openai:/deepseek-ai/DeepSeek-V4.1-Flash`, `prompts:/judge-rubric/1@aligned-v1`). `finetuned_onnx` ran the **actual exported 4-bit `q4f16` ONNX graph** on NVIDIA L4 (`CUDAExecutionProvider`, `ort_fallback_reason=null`). Full JSON: [artifacts/t19_benchmark_report.json](artifacts/t19_benchmark_report.json).

| Backend | Artifact | `spoken_clarity` Judge | `numeric_parity` | `tts_hygiene` | Both Passed | p50 / p95 Latency | Gen Cost |
|---|---|---:|---:|---:|---:|---:|---:|
| **`naive_js`** | `naive-js-baseline-v1` | 0.00% (`0/185`) | 95.14% | 100.00% | 0.00% | `0.40 / 1.71 ms` | `$0.00` |
| **`base_qwen3.5_0.8b`** | `Qwen/Qwen3.5-0.8B` (BF16 on L4) | 18.38% (`34/185`) | 47.03% | 96.22% | 16.22% | `4,553 / 21,222 ms` | `$0.00` |
| **`finetuned_onnx`** | `Sor0ush/domvox-qwen3.5-0.8b-onnx@q4f16` | **68.65%** (`127/185`) | **89.73%** | **100.00%** | **65.95%** | **`1,627 / 4,767 ms`** | **`$0.00`** |
| **`teacher_frontier`** | `zai-org/GLM-5.4` | 92.43% (`171/185`) | 99.46% | 100.00% | 91.89% | `3,102 / 9,752 ms` | `$1.098` |

- **Exact paired McNemar (`finetuned_onnx` vs. `base_qwen3.5_0.8b`):** Judge **`+50.27 pts`** (`99` vs `6`, `p < 1e-6`), numeric parity **`+42.70 pts`** (`p < 1e-6`), TTS hygiene **`+3.78 pts`** (`p = 0.0156`).
- **Exact paired McNemar (`finetuned_onnx` vs. `naive_js`):** Judge **`+68.65 pts`** (`127` vs `0`, `p < 1e-6`), numeric parity `-5.41 pts` (`p = 0.0872`, not significant).
- **By slice (`finetuned_onnx` Judge / NP):** `table_detailed` `79.6% / 86.0%`, `math_detailed` `64.3% / 97.6%`, `table_summary` `52.0% / 90.0%`.
- **By holdout cohort (`finetuned_onnx` Judge / NP):** `generated_holdout` (`153`) `75.2% / 94.1%`, unseen hand-crafted `starter_holdout` (`32`) `37.5% / 68.8%` (vs. base `12.5%`).

## Public product repo (`ReadLayoutAloud/`)

The public website, privacy policy, and independently buildable extension source live in the [ReadLayoutAloud](https://github.com/sor0ush/ReadLayoutAloud) submodule. Clone with `git submodule update --init`.

## Desktop Chrome Extension (`ReadLayoutAloud/apps/extension/`, Manifest V3)

Apply DomVox directly on real web articles, Markdown pages, PDFs, and highlighted selections without forking legacy Read Aloud:

- **Article extraction (`src/content/articleExtractor.ts`):** Non-destructive live-DOM scorer that isolates the main article and filters `<nav>`, `<aside>`, footers, cookie banners, ads, newsletters, sidebars, comments, high link-density widgets, hidden nodes, and layout tables while keeping structured `<table>`s, KaTeX, MathML, and MathJax v2/v3 equations intact.
- **Selection & single-element reading (`src/content/selectionExtractor.ts`):** Highlighting text reads strictly the selected substring (or keeps spanned tables/equations intact with `surrounding_context`). Right-click offers **Read article**, **Read selection**, **Read from here**, and **Read this element only**.
- **Markdown & PDF support (`src/content/markdownExtractor.ts`, `src/content/pdfDetector.ts`, `reader.html`):** Unrendered `.md` pages are parsed directly (GFM tables + `$$...$$` math); if a Markdown viewer extension is installed and renders HTML, DomVox seamlessly reads the rendered DOM with live highlighting. Web PDF.js `.textLayer` pages work inline; Chrome native PDFs open in **DomVox Document Reader** (`reader.html`), which also accepts drag-and-dropped local `.pdf`, `.md`, `.html`, and `.txt` files.
- **MV3 Offscreen Engine (`offscreen.html`):** Runs `student.worker.ts` (Qwen3.5-0.8B `q4` ONNX, WebGPU with WASM fallback, auto-evicting stale `q4f16` caches) and `neutts.worker.ts` / `supertonic.worker.ts` on the `chrome-extension://` origin with local bundled ORT/NeuTTS/PDF.js assets (`'wasm-unsafe-eval'`, zero CDN JS), shared Cache API weights, background warmup when structured blocks exist, automatic idle VRAM unload (10 min), and JS baseline guardrail fallback with override/retry controls.

```bash
git submodule update --init
cd ReadLayoutAloud/apps/extension
bun install
bun run typecheck && bun test && bun run build
# Build a Chrome Web Store / Edge Add-ons upload archive (ReadLayoutAloud/apps/extension/domvox-extension-v0.1.0.zip):
bun run zip
```

See [ReadLayoutAloud/apps/extension/PRIVACY.md](ReadLayoutAloud/apps/extension/PRIVACY.md) for the local-only Privacy Policy & permission justifications. All executable `.js` and `.wasm` runtimes (`neutts-web.wasm`, `ort-wasm-simd-threaded.asyncify.wasm`, `pdf.worker.min.mjs`) are bundled locally for MV3 Chrome Web Store compliance.

Load in Chrome:
1. Open `chrome://extensions` and enable **Developer mode**.
2. Click **Load unpacked** and select `ReadLayoutAloud/apps/extension/dist`.
3. Visit any article, `.md`, or `.pdf` page and click the **DomVox** toolbar icon (or press `Alt+Shift+R`, or right-click → **DomVox: ...**).
4. Optional for local `file://` `.md`/`.pdf` pages: enable **Allow access to file URLs** on the DomVox card in `chrome://extensions`.

## Quickstart (Zero Docker)

```bash
# 1. Start the local workbench (all 20 sample HTML pages are bundled)
cd apps/workbench
bun install
bun run dev
# Open http://127.0.0.1:5173 in Chrome (requires WebGPU with shader-f16 for q4f16 Student ONNX)

# 2. Optional: start the local FastAPI review bridge & MLflow 3 UI (separate terminals)
uv run python -m packages.eval_pipeline.bridge_api
uv run mlflow server --host 127.0.0.1 --port 5000 --backend-store-uri sqlite:///mlruns.db
```

The workbench defaults to `Sor0ush/domvox-qwen3.5-0.8b-onnx`. Override with `VITE_STUDENT_MODEL_ID=<repo-id>`, the **Student** input in the top bar, or `?model=<repo-id>`.

## 45-Second Chrome Demo Walkthrough

1. **0–10s (Load HTML):** Open `http://127.0.0.1:5173` and select `01_saas_pricing_grid.html` (or click **Paste HTML** to paste any pricing table or KaTeX equation).
2. **10–25s (Enable Student ONNX):** Enter your Hub repo ID in **Student** (or open with `?model=...`), click **Load Student**, and switch the script toggle to **Student ONNX**. Click **Rewrite** on a table/math card to see fluent spoken prose replace the cell-by-cell baseline, guarded by the deterministic JS numeric-parity check (`ONNX · Xs` or `Fallback · JS`).
3. **25–38s (Play & Prefetch):** Click **Play**. Earlier paragraphs play via **NeuTTS Mini 1** (or switch to **Supertonic-3** in the top bar) while upcoming tables/formulas rewrite and synthesize in the background via the 2-segment look-ahead queues.
4. **38–45s (Export & Review):** Click **Export Full Audio (.wav)** for a single merged 16-bit PCM WAV with structural pauses, or rate `script_listenability` vs. `voice_delivery` and click **Export Traces (.jsonl)**.

## Verification, Eval & Training Commands

```bash
# Workbench unit tests & production build
cd apps/workbench && bun test && bun run build

# Python unit tests & live MLflow 3 @mlflow.test regression gate
uv run pytest -v
MLFLOW_TRACKING_URI=sqlite:///mlruns.db MLFLOW_EXPERIMENT_NAME=domvox-benchmark-gate \
  uv run pytest -p mlflow.pytest.plugin tests/test_mlflow_benchmark_gate.py -v

# Regenerate & publish model card (HF_HUB_TOKEN only)
uv run python -m packages.training.update_model_card --push-to-hub

# Re-run training on HF Jobs or Modal
uv run python -m packages.training.hf_jobs --dry-run
uv run modal run packages/training/modal_train.py --dry-run
```

## Credential Isolation

All Teacher, Judge, and Hub operations route through [packages/eval_pipeline/clients.py](packages/eval_pipeline/clients.py):
- `HF_HUB_TOKEN`: strictly for HF Hub datasets, models, and Jobs (never inference).
- `TEACHER_API_KEY` + `TEACHER_BASE_URL` + `TEACHER_MODEL` (or `TEACHER_MODELS`): Teacher Agent calls only.
- `JUDGE_MODEL` + `OPENAI_API_KEY` / `JUDGE_API_KEY`: cross-family MLflow 3 Judge only.
- `HF_TOKEN`: never read.
