# domvox — System Architecture & Global Decisions

## Product Goal
100% browser-runnable, layout-aware Read-Aloud workbench that converts visual HTML elements inside longer articles (tables, pricing grids, KaTeX/MathML formulas) into natural hands-free spoken prose via a fine-tuned tiny ONNX LLM and streams local neural audio via Supertonic TTS.

## Pipeline Overview
1. **Local DOM Extractor (JS, ~0 ms):** Walks same-origin `srcdoc` HTML in reading order, tags blocks (`data-seg-id`), sends prose/headings straight to TTS (with kind-aware structural pauses derived from `SegmentBlock.kind`, keeping `contracts/schema.*` clean with one hook `computeInterSegmentPauseMs` for future pause decision models), and extracts structured blocks (`table`, `math`, `code`) with `surrounding_context`.
2. **Semantic Rewriter (TTS-Agnostic Plain Prose):**
   - *Offline Teacher (Data Gen):* Multi-step traced agent (`inspect -> draft -> verify -> single repair`) producing TTS-agnostic, eyes-free audio scripts (no `<lang>` tags or SSML) bound to headers, units, and article context.
   - *Online Browser Student (Runtime):* Single-pass `Qwen3.5-0.8B` 4-bit ONNX model running in WebGPU (`enable_thinking=False`) with look-ahead prefetch + deterministic JS numeric-parity fallback.
3. **Local Neural TTS:** Supertonic ONNX running in a dedicated Web Worker with a 2-segment look-ahead queue and client-side PCM WAV merging.

## Model & Runtime Stack
| Role | Model / Package | Runtime / Endpoint |
|---|---|---|
| **Teacher Agent** | `Qwen/Qwen4-35B-A3B` | `TEACHER_BASE_URL` (OpenAI-compatible / HF Router) |
| **Cross-Family Judge** | `openai:/deepseek-ai/DeepSeek-V4.1-Flash` (fallback: `openai/gpt-oss-120b`) | `OPENAI_BASE_URL` / `JUDGE_BASE_URL` via MLflow 3 `Guidelines` / `MemAlign` |
| **Browser Student** | `Qwen/Qwen3.5-0.8B` (`enable_thinking=False`, text-only `qwen3_5_text`) | Modal LoRA -> 4-bit ONNX (`<hf-user>/domvox-qwen3.5-0.8b-onnx`, ~512 MB `q4f16`) -> Transformers.js v4 WebGPU |
| **Local TTS** | `brevitech/neutts-mini-1-web` (default, 8 langs, 20 voices) + `Supertone/supertonic-3` (31 langs + `na`) | Browser workers: NeuTTS WASM (24 kHz, ~85 MB) & `onnxruntime-web/webgpu` (44.1 kHz), Cache API |

## Compute Budget Split
- **HF Credits ($16, expiring — Day 1 priority):** Teacher Agent trace generation, Judge alignment, and final held-out 4-way eval. Push permanent dataset to `datasets/<hf-user>/domvox-traces`.
- **Modal Credits ($30/mo, recurring):** `L4` dry-run + ONNX export verification, `L40S`/`A100` LoRA SFT/GRPO training, and weight merge/export.
- **Local / Free:** Bun + Vite Chrome Workbench, Supertonic TTS, SQLite MLflow 3, GitHub, HF Hub hosting.

## Strict Credential & Privacy Boundaries
- Never read global `HF_TOKEN`. Route all calls via `packages/eval_pipeline/clients.py` with three isolated roles:
  1. `HF_HUB_TOKEN`: Hub repo read/write only, passed explicitly via `token=`.
  2. `TEACHER_API_KEY` + `TEACHER_BASE_URL` + `TEACHER_MODEL`: Teacher Agent only.
  3. `OPENAI_API_KEY` + `OPENAI_BASE_URL` (or `JUDGE_*`) + `JUDGE_MODEL`: MLflow 3 Judge only.
- **Zero PII / Zero Secrets:** Synthetic placeholder data only (`example.com`, `<hf-user>`). Never log or commit emails, real names, local paths, or tokens.
- **Tracker Policy:** `domvox_sprint_tracker.xlsx` is read-only for coding agents unless explicitly instructed otherwise in that exact prompt.

## Contracts & Lineage (Single Source of Truth)
- Data shapes live strictly in `contracts/schema.py` (Pydantic v2, `extra="forbid"`) and `contracts/schema.ts` (TypeScript). Never duplicate field lists in `specs/`.
- Every trace, label, dataset split, and model export must preserve all 6 lineage IDs: `corpus_version`, `parser_version`, `prompt_uri`, `trace_id`, `label_source`, `model_artifact_id`.
