# domvox — Live Handoff State

- **Last tool used:** `agy` (Antigravity)
- **Current Phase:** 0. Setup & Contract
- **Active Task:** T-03 — Collect 20 messy starter HTML samples
- **Completed Tasks:**
  - `T-01` — Repo scaffold, `uv` environment, Vite workbench scaffold, credential-isolated `.env` with verified Teacher & MLflow 3 Judge smoke tests, `packages/eval_pipeline/clients.py`, `pre-commit` + `gitleaks` + `scripts/pii_guard.py` guard, `AGENTS.md`, `HANDOFF.md`, `README.md`, repo-local noreply git identity (`fb71ed1`).
  - `T-02` — Frozen `contracts/schema.py` (Pydantic `StrictModel` with `ConfigDict(extra="forbid")`, 6 lineage fields, validated `provider_base_url`, strict `DatasetExportRow` allowlist) + matching `contracts/schema.ts` (typechecked by `apps/workbench`), `packages/eval_pipeline/privacy.py` (`configure_safe_mlflow_env()`, `assert_file_is_pii_safe()`, `export_dataset_rows_jsonl()`), hardened `ls-listing` rule in `scripts/pii_guard.py`, `pytest` & `apps/workbench` deps installed, and 15/15 unit/parity/isolation/privacy tests passing.
- **Blocked / Open Issues:**
  - Smoke-test note: Both configured Teacher and MLflow 3 Judge OpenAI-compatible endpoints passed smoke tests (`valid=True`); both emit reasoning tokens by default (the Judge smoke test took ~18s and 4,334 output tokens for one call), so keep batches `<=5` and account for reasoning-token budgets before scaling.
  - Note: MLflow automatically stamps `mlflow.user` inside local `mlruns.db`; use `configure_safe_mlflow_env()` at trace time and always export public datasets via `export_dataset_rows_jsonl()` (strict `extra="forbid"` allowlist + automatic `pii_guard.py` check before atomic write).
  - No GitHub remote configured yet (`origin`).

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
- Python tests: `uv run pytest -v`
- Workbench typecheck + build: `cd apps/workbench && npm run build`
- MLflow server: `uv run mlflow server --host 127.0.0.1 --port 5000 --backend-store-uri sqlite:///mlruns.db`

## Exact Next Step
1. Complete `T-03`: create 20 starter messy HTML files in `corpus/samples/` (50+ blocks: tables with `colspan`/`rowspan`, pricing grids, unit-in-header tables, KaTeX formulas — zero PII, standalone `srcdoc` snapshots).
2. Verify all 20 samples parse cleanly and pass `pre-commit run --all-files`.
3. Update this file and commit `[T-03]` before launching parallel workstreams (`T-04`, `T-07`, `T-10`).
