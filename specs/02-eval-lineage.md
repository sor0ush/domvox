# Lane 1B — Eval Pipeline, MLflow 3 & Teacher Agent (`packages/eval_pipeline/`)

## Scope & Tooling
- Runtime: Python via `uv`, **zero Docker locally**.
- Tracking backend: Local SQLite MLflow 3 server:
  `uv run mlflow server --host 127.0.0.1 --port 5000 --backend-store-uri sqlite:///mlruns.db`
- **MLflow 3 GenAI APIs only:** Use `mlflow.genai.evaluate()`, `mlflow.genai.scorers`, `mlflow.genai.register_prompt()`, `@mlflow.trace`, `mlflow.openai.autolog()`, `mlflow.log_feedback()`, and `MemAlignOptimizer`. Never use legacy `mlflow.evaluate()`.
- Contracts: Import Pydantic v2 models from `contracts/schema.py`; call `configure_safe_mlflow_env()` (`mlflow.user=domvox`) and gate public exports via `privacy.py`.

## Modules
1. **`clients.py` (Strict Credential Isolation):**
   - `get_teacher_client()` -> `OpenAI(api_key=TEACHER_API_KEY, base_url=TEACHER_BASE_URL)` + `TEACHER_MODEL`.
   - `get_judge_model()` -> validates `JUDGE_MODEL` + Judge API key (`OPENAI_API_KEY` / `JUDGE_API_KEY`) never match `HF_HUB_TOKEN`.
   - `get_hub_api()` -> `HfApi(token=HF_HUB_TOKEN)` (explicit `token=`, never reads `HF_TOKEN`).
   - Log sanitized `provider_base_url` in trace metadata, never keys or tokens.
2. **`bridge_api.py` (FastAPI on `127.0.0.1:8000`, CORS enabled for Vite):**
   - `GET /health`, `GET /samples`, `GET /samples/{doc_id}`, `GET /traces`, `GET /reviews`.
   - `POST /reviews`: validates `HumanReview`, logs feedback on `trace_id` via `mlflow.log_feedback()` (`HUMAN` source), and appends PII-checked JSONL to `artifacts/labels.jsonl`.
   - **Critical Name Binding:** Log LLM script verdicts (`script_listenability`) under `name="spoken_clarity"` (exact match for Judge `.align()`), and log TTS verdicts separately under `name="voice_delivery"`.
3. **`verifiers.py` (Deterministic `@scorer` Checks — Reused as GRPO Rewards):**
   - `numeric_parity`: Every number, currency, percentage, and unit family from visible HTML (excluding `.katex-html` and footnote `<sup>`) appears accurately in `spoken_text`; summary mode verifies unit coverage + grounded anchors (including `(K)/(M)/(B)` table-header magnitude scaling such as `0.5 billion` vs. cell `0.5`) without hallucinations.
   - `tts_hygiene`: Zero markdown, zero LaTeX backslashes/delimiters, zero raw HTML/entities/glyphs, and zero chatbot meta-chatter (`"Sure, here is the spoken version..."`, `"Hope this helps!"`) while **allowing** natural eyes-free narrator signposts (`"Here we have a table..."`, `"Here is the formula..."`).
   - `length_budget`: Word count within block-kind and reading-mode bounds; `compute_grpo_reward()` combines weights `(0.55, 0.30, 0.15)`.
   - Optional audio scorer: `faster-whisper` ASR round-trip check; store `.wav` in `artifacts/audio/<run_id>/<trace_id>.wav`, never base64 in SQLite.
4. **`teacher_agent.py` (Multi-Step Traced Generator):**
   - Registers and loads `prompts:/table-to-speech/2` (`@production`, since MLflow 3.19 reserves `v1`) inside `@mlflow.trace` so prompt version links automatically to traces; `SPOKEN_CLARITY_GUIDELINES` explicitly exempts silent HTML superscript footnote markers (`<sup>1</sup>`).
   - Style: narrate for a hands-free listener mid-article (natural context-aware transitions, entity-grouped table narration without robotic `"For X:"` repetition, single clean math reading without `"open/close parenthesis"`).
   - Flow: inspect structure -> draft -> verify -> single targeted self-repair on failure.
   - **Spend Guardrail:** Smoke-test `<=5` items (default 3) before any batch run; account for reasoning tokens in `max_tokens`.
5. **`eval_suite.py` (Calibration, Scale & Regression Gates):**
   - **4-Layer Loop:** Deterministic checks -> 30–50 human audio labels (`spoken_clarity`) -> cross-family Judge calibration via `MemAlignOptimizer` (`>=75%–90%` agreement) -> scale to 400–600 traces (SFT positives + DPO rejects) pushed to `datasets/<hf-user>/domvox-traces`.
   - `@mlflow.test` held-out 4-way benchmark: *Naive JS* vs. *Base `Qwen3.5-0.8B`* vs. *Fine-Tuned ONNX* vs. *Frontier Teacher*.
