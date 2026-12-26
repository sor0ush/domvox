# domvox — Live Handoff State

- **Last tool used:** `agy` (Antigravity)
- **Current Phase:** 0. Setup & Contract
- **Active Task:** T-02 — Freeze `contracts/schema.py` & `contracts/schema.ts`
- **Completed Tasks:** T-01 (repo scaffold, `uv` environment, Vite workbench scaffold, credential-isolated `.env` with verified Teacher & MLflow 3 Judge smoke tests, `packages/eval_pipeline/clients.py`, `pre-commit` + `gitleaks` + `scripts/pii_guard.py` guard, `AGENTS.md`, `HANDOFF.md`)
- **Blocked / Open Issues:**
  - No git commits yet (`T-01` files are untracked; confirm `.env` stays gitignored before committing `[T-01]`).
  - `pytest` is not yet installed in `.venv` (`uv add --dev pytest` needed in `T-02` before `uv run pytest` can run).
  - `apps/workbench/node_modules` is not installed yet (`cd apps/workbench && npm install` needed before `npm run build`).
  - Smoke-test note: Both configured Teacher and MLflow 3 Judge OpenAI-compatible endpoints passed smoke tests (`valid=True`); both emit reasoning tokens by default (the Judge smoke test took ~18s and 4,334 output tokens for one call), so keep batches `<=5` and account for reasoning-token budgets before scaling.

## Credential Isolation (Verified)
- `packages/eval_pipeline/clients.py` is the single factory for Teacher, Judge check, and Hub calls.
- `HF_HUB_TOKEN`: strictly for **HF Hub jobs & datasets only**, passed explicitly via `get_hub_api()` (`HfApi(token=...)`). Never used for inference.
- `TEACHER_API_KEY` + `TEACHER_BASE_URL` + `TEACHER_MODEL`: separate OpenAI-compatible Teacher endpoint passed explicitly via `get_teacher_client()`. Runtime guard rejects matching `HF_HUB_TOKEN`.
- `JUDGE_MODEL` + `OPENAI_API_KEY` (+ optional `OPENAI_BASE_URL`) or `JUDGE_API_KEY` / `JUDGE_BASE_URL`: separate OpenAI-compatible MLflow 3 Judge endpoint. Runtime guard in `get_judge_model()` rejects matching `HF_HUB_TOKEN`.
- `HF_TOKEN`: unset and never read.

## Verification Commands
- PII/secret guard (all files): `pre-commit run --all-files`
- PII/secret guard (staged): `python3 scripts/pii_guard.py --staged`
- Credential isolation check: `.venv/bin/python -c "from dotenv import load_dotenv; load_dotenv('.env'); from packages.eval_pipeline.clients import get_teacher_client, get_judge_model, get_hub_api; get_teacher_client(); get_judge_model(); get_hub_api(); print('Credential isolation OK')"`
- Python tests *(after `uv add --dev pytest`)*: `uv run pytest`
- Workbench typecheck *(after `cd apps/workbench && npm install`)*: `cd apps/workbench && npm run build`
- MLflow server: `uv run mlflow server --host 127.0.0.1 --port 5000 --backend-store-uri sqlite:///mlruns.db`

## Exact Next Step
1. Make initial `[T-01]` git commit of the setup files (verifying `.env` is ignored and never staged).
2. Create `contracts/schema.py` (Pydantic) and matching `contracts/schema.ts` with all 6 lineage fields (`corpus_version`, `parser_version`, `prompt_uri`, `trace_id`, `label_source`, `model_artifact_id`) plus `provider_base_url` in trace metadata; install `pytest` (`uv add --dev pytest`) and `apps/workbench` deps (`npm install`) so both verification commands pass.
3. Create 20 starter messy HTML files (50+ blocks: tables with `colspan`/`rowspan`, pricing grids, unit-in-header tables, KaTeX formulas — zero PII) in `corpus/samples/`.
4. Update this file and commit `[T-02]` and `[T-03]` before starting parallel workstreams (`T-04`, `T-07`, `T-10`).
