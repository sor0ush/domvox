# Lane 1A — Local Browser Workbench (`apps/workbench/`)

## Scope & Tooling
- Runtime: **Bun + Vite + Vanilla TypeScript** (use `bun`, never `npm`).
- Type contracts: Import directly from `contracts/schema.ts`.
- Verification gate: `cd apps/workbench && bun test && bun run build` passes with zero TypeScript errors and live playback works in Chrome.

## Two-Pane Layout & DOM Extraction
- **Left Pane (Original HTML):** Sample selector (fetches `http://127.0.0.1:8000/samples` with timeout fallback to all 20 bundled `corpus/samples/*.html` pages) + sanitized paste-HTML box rendered in a same-origin `sandbox="allow-same-origin"` `srcdoc` iframe.
- **Deterministic DOM Splitter (`src/dom/walker.ts`):** Preorder DOM walk tagging blocks (`heading`, `prose`, `table`, `math`, `code`, `list`, `caption`) with stable `data-seg-id`, skipping `<nav>` and `.katex-html` dual-layer duplicates, resolving `colspan`/`rowspan`/`<th scope>`, stripping footnote `<sup>`/citation noise + bare URLs, adding heading terminal punctuation / `<ol>` numbering / `<blockquote>` framing, and extracting `surrounding_context` (`document_title`, `heading_path`, `preceding_text`, `following_text`, `caption`).
- **Synchronized Highlighting:** Highlights and calls `scrollIntoView()` on the active `data-seg-id` block inside the iframe and the matching segment card in the right pane; click-to-select syncs both panes.
- **Right Pane (Segments & Human Review):** Overlays generated Teacher scripts from `GET /traces` (`src/data/traces.ts`, with `Teacher / JS Baseline` A/B toggle preserving real MLflow `trace_id`/`segment_id` for `T-13`); displays block kind, reading mode (`detailed` vs. `summary`), `SurroundingContext` preview, inline editable spoken script, TTS cache badge, and review controls:
  - `Approve / Reject / Edit` + multiline vertically resizable note box with on-demand expand toggle (`⤢`/`⤡`)
  - Separate ratings for **`script_listenability`** (LLM quality) vs. **`voice_delivery`** (TTS audio quality)
  - Exact 6 failure tags from `contracts/schema.ts` (`FailureTag`).

## Web Worker 1 — Dual In-Browser TTS Engines (NeuTTS Mini 1 + Supertonic-3)
- Runtime: `neutts.worker.ts` Emscripten WASM engine (default) plus `onnxruntime-web/webgpu` (`1.31.0-dev` matching `@huggingface/transformers@^4.3.2`, ES module worker, `ort.env.wasm.proxy = false`, `optimizeDeps.exclude`).
- Default engine: `brevitech/neutts-mini-1-web` (`neutts-mini-1-wasm`, ~85 MB Q8_0 GGUF + WASM cached via Cache API, 24,000 Hz mono, 20 built-in voices, 9 language tags including `zh` G2P, NeuTTS Open License 1.1) behind `TtsEngineAdapter`.
- Optional engine: official `Supertone/supertonic-3` (`duration_predictor`, `text_encoder`, `vector_estimator`, `vocoder` ONNX graphs, ~398 MB cached via Cache API; WebGPU with automatic WASM fallback reusing fetched bytes, 44,100 Hz mono `Float32Array`, transferable buffers).
- Settings: TTS engine switcher, voice (NeuTTS presets or `F1`–`F5`/`M1`–`M5`), language tag wrapper, denoising steps (`2`–`10`, Supertonic 3 only), playback speed (`0.7`–`1.5`, Supertonic 3 only), reading mode (`detailed` / `summary`), and inter-segment pause (ms).
- **Look-Ahead Queue (`src/tts/ttsManager.ts`):** Foreground priority ahead of prefetch; pre-synthesizes segments `i+1` and `i+2` while segment `i` plays.

## Audio Transport, WAV Merger & Persistence
- Web Audio API transport (`src/audio/player.ts`): `Play`, `Pause`, `Resume`, `Stop`, `Prev`, `Next`, listened-duration tracking, and `playRunId` cancellation guard.
- **Export Full Audio (`.wav`):** Live playback (`src/audio/player.ts`) and WAV export (`src/audio/wavEncoder.ts`) share kind-aware structural pauses (`computeInterSegmentPauseMs`, scaling with user `Pause ms`, zero schema change), concatenating cached 44.1 kHz mono `Float32Array` buffers with exact per-boundary zero-filled silence padding and a 44-byte RIFF/WAVE 16-bit PCM header.
- **Export Traces (`.jsonl`) & Review Sync (`src/data/reviews.ts`):** Emits contract-valid `AgentTrace`/`HumanReview` JSONL, posts reviews to `http://127.0.0.1:8000/reviews`, and queues offline reviews in `localStorage` with Retry Sync.

## Web Worker 2 — Local Student Rewriter (Activated in T-20)
- Stubbed during Phase 1A; wired after `T-18` publishes `<hf-user>/domvox-qwen3.5-0.8b-onnx`.
- Loads text-only `qwen3_5_text` 4-bit ONNX (`q4f16`, ~512 MB) via `@huggingface/transformers@^4.3.2` (`AutoTokenizer` + `AutoModelForCausalLM` / `Qwen3_5ForCausalLM`, WebGPU, `enable_thinking: false`) running look-ahead rewrites on structured blocks (`table`, `math`) while earlier paragraphs play.
- **Deterministic JS Guardrail:** Verifies source numbers/currencies/percentages appear in rewritten prose; falls back to deterministic template on mismatch.
