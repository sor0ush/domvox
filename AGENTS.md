# domvox — Shared Agent Instructions (Antigravity + Cursor)

## Project Goal
100% browser-runnable layout-aware Read-Aloud workbench (HTML tables & KaTeX math -> natural spoken prose -> Supertonic ONNX TTS), backed by local SQLite MLflow 3 evals, human-audio labeling, and Modal LoRA -> 4-bit ONNX training.

## Repo Map
- `contracts/`: Source of truth (`schema.py` via Pydantic + matching `schema.ts`). Never change one without updating the other.
- `corpus/samples/`: Sanitized standalone `.html` pages rendered via same-origin `iframe` (`srcdoc`).
- `apps/workbench/`: Vite + TypeScript UI, Supertonic ONNX Web Worker, PCM WAV merger, Approve/Reject/Edit review controls.
- `ReadLayoutAloud/`: Git submodule for the public site and Chrome MV3 extension (`https://github.com/sor0ush/ReadLayoutAloud`). Clone with `git submodule update --init`.
- `packages/eval_pipeline/`: Credential-isolated client factory (`clients.py`), local SQLite MLflow 3 (`mlruns.db`), FastAPI review bridge (`localhost:8000`), deterministic Python verifiers, OpenAI-compatible Teacher Agent (`TEACHER_BASE_URL` / `TEACHER_API_KEY` / `TEACHER_MODEL`), and MLflow 3 `mlflow.genai.evaluate()` + `mlflow.genai.scorers` cross-family judge suite (separate OpenAI-compatible endpoint via `JUDGE_MODEL` + `OPENAI_API_KEY` / `OPENAI_BASE_URL` or `JUDGE_API_KEY` / `JUDGE_BASE_URL`).
- `packages/training/`: Modal app (`modal_train.py`) with Persistent Volume, TRL LoRA SFT/GRPO, Trackio logging, and 4-bit ONNX export (`Qwen/Qwen3.5-0.8B` default).

## Hard Rules
- **Credential isolation (NON-NEGOTIABLE):** Never read `HF_TOKEN` for inference or Hub operations. Route all Teacher LLM calls, Judge model checks, and Hub operations through `packages/eval_pipeline/clients.py` (`get_teacher_client()`, `get_judge_model()`, `get_hub_api()`). `HF_HUB_TOKEN` (passed explicitly via `token=`) is **strictly for managing Hugging Face Hub jobs and datasets** — Teacher and Judge inference calls MUST NEVER use `HF_HUB_TOKEN`. Teacher Agent and MLflow 3 Judge calls use their own separate OpenAI-compatible endpoints: always pass `api_key=os.environ["TEACHER_API_KEY"]` and `base_url=os.environ["TEACHER_BASE_URL"]` explicitly (with `TEACHER_MODEL`) for Teacher Agent calls so `OPENAI_BASE_URL` / `OPENAI_API_KEY` never bleed across clients, and use `JUDGE_MODEL` (+ `OPENAI_API_KEY` / `OPENAI_BASE_URL` or `JUDGE_API_KEY` / `JUDGE_BASE_URL`) for MLflow 3 judges. Log `provider_base_url` (never API keys or tokens) in trace metadata.
- **Zero PII & Zero Secrets:** Never print, log, commit, or embed `.env` contents, personal emails, real names, local filesystem usernames/paths, `ls -la` / shell user listings, API keys, or tokens in code, tests, HTML samples, commit messages, traces, datasets, or docs. Use synthetic placeholder data only (e.g., `example.com`, `<hf-user>`), load secrets strictly from `.env` via environment variables (never dump `.env`), and keep git commits on a `users.noreply.github.com` email.
- **Sprint Tracker Is Strictly Read-Only:** Never modify, overwrite, or regenerate `domvox_sprint_tracker.xlsx` (or any sprint tracker spreadsheet) unless the user explicitly instructs you in that exact prompt to update the sprint tracker. You may read it for context, and track session progress in `HANDOFF.md` only.
- **MLflow 3 API only:** Always use `mlflow.genai.evaluate()`, `mlflow.genai.scorers`, `@mlflow.trace`, and `mlflow.log_feedback()`. Never use legacy `mlflow.evaluate()`.
- **Lineage required:** Every trace and dataset row must preserve `corpus_version`, `parser_version`, `prompt_uri`, `trace_id`, `label_source`, and `model_artifact_id` (plus `provider_base_url` in trace metadata, never secrets).
- **Budget discipline:** Never batch-call Teacher or Judge OpenAI-compatible endpoints over >5 items until a 3-item smoke test passes deterministic checks. Account for default reasoning tokens in `max_tokens`, latency, and token budgets. Always set explicit `timeout` on Modal functions.
- **Zero Docker locally:** Everything local runs via `uv`, `npm`, and `sqlite:///mlruns.db`.

## Specs Index (Read Before Editing the Matching Folder)
- Always read `specs/00-architecture.md` and `HANDOFF.md` first.
- Editing `apps/workbench/` -> read `specs/01-workbench.md` and `contracts/schema.ts`.
- Editing `packages/eval_pipeline/` -> read `specs/02-eval-lineage.md` and `contracts/schema.py`.
- Editing `packages/training/` -> read `specs/03-training-onnx.md` and `contracts/schema.py`.
- Treat `contracts/schema.py` and `contracts/schema.ts` as the single source of truth for data shapes; do not duplicate schemas inside `specs/`.

## Session Start & Handoff Protocol (CRITICAL)
1. At the start of every new session (in `agy` or Cursor), read `AGENTS.md`, `HANDOFF.md`, `git status`, and `git log -n 5 --oneline` first.
2. Work on ONE task ID from `HANDOFF.md` at a time (`T-01`..`T-20`).
3. Before ending a session (or when credits are low), run verification commands, commit working progress with `git commit -m "[T-XX] short summary"` (confirming `.env` is never committed), and update `HANDOFF.md` with exact status, failing commands, and next step.
