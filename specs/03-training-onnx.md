# Lane 1C — Modal Fine-Tuning & 4-Bit ONNX Export (`packages/training/`)

## Scope & Infrastructure
- Platform: **Modal** ($30/mo recurring credits) with Persistent Volume `domvox-vol` (v2, mounted at `/vol` for HF cache, checkpoints, exports, and Trackio SQLite logs).
- Auth: Inject `HF_HUB_TOKEN` exclusively via Modal Secret `domvox-hf-hub` (overridable via `DOMVOX_MODAL_HF_SECRET`, `required_keys=["HF_HUB_TOKEN"]`). Never read global `HF_TOKEN` and never use `Secret.from_dotenv()`.
- Safety: Every `@app.function` (`train_lora`, `merge_and_export_onnx`, `run_dry_run_pipeline`) must set explicit `timeout=1800` and `memory=32768`.
- Tracking: Log SFT loss, GRPO rewards, and export metrics via `trackio`.

## Target Student Model
- Base model: **`Qwen/Qwen3.5-0.8B`** (Apache 2.0, hybrid Gated DeltaNet linear attention + full attention).
- Backbone extraction: Load via `AutoModelForCausalLM` unwrapping `hf_config.text_config` (`transformers>=5.2.0`), producing text-only `Qwen3_5ForCausalLM` (`model_type: "qwen3_5_text"`) with no unused vision tower.
- Target Hub repo: `<hf-user>/domvox-qwen3.5-0.8b-onnx`.
- **Non-Thinking Mode (Mandatory):** Explicitly pass `enable_thinking=False` in `apply_chat_template` during SFT, GRPO, and browser inference so the student outputs clean spoken prose in one pass with zero `<think>` tokens.

## Training Strategy (`modal_train.py`)
1. **Parameter Freezing:** Vision tower is excluded; `embed_tokens` and `lm_head` stay frozen; PEFT LoRA attaches strictly to the 10 text-decoder linear projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `in_proj_qkv`, `in_proj_z`, `out_proj`, `gate_proj`, `up_proj`, `down_proj`).
2. **Stage 1 — LoRA SFT:** Train on validated `DatasetExportRow` JSONL (`train` split) on Modal `L4` / `L40S` / `A100` using TRL `SFTTrainer`.
3. **Stage 2 — Optional GRPO:** Reuse deterministic verifiers from `packages/eval_pipeline/verifiers.py` (`numeric_parity` 0.55, `tts_hygiene` 0.30, `length_budget` 0.15) via TRL `GRPOTrainer` (`--mode grpo` or `--mode sft+grpo`).

## Weight Merge & Transformers.js v4 4-Bit ONNX Export
- Merge LoRA weights on CPU (`float32`), then export via **`onnxruntime-genai>=0.20.0`** (`python -m onnxruntime_genai.models.builder -p int4 -e webgpu|cpu --extra_options filename=model_<quant>.onnx exclude_mtp=true op_types_to_quantize=MatMul/Gather block_size=32 hf_token=false`), replacing `optimum-onnx` (which conflicts with `transformers>=5.2.0`).
- Repackage for `@huggingface/transformers@^4.3.2`: rename `.onnx.data` -> `.onnx_data`, rewrite `past/present.<i>.conv|recurrent` -> `past_/present_conv|recurrent.<i>` preserving protobuf offsets, write `transformers.js_config` in `config.json`, copy tokenizer + `generation_config.json`.
- Quantizing both `MatMul` and `Gather` (248K vocab) keeps `q4f16` at **~512 MB** (well under the 850 MB browser cap).
- Push verified export folder to `<hf-user>/domvox-qwen3.5-0.8b-onnx` only via `--push-to-hub` using `HfApi(token=HF_HUB_TOKEN)`.

## Cheap Dry-Run Gate (`T-11` — Verified)
- Command: `uv run modal run packages/training/modal_train.py --dry-run` (NVIDIA `L4`, `timeout=1800`, refuses `--push-to-hub`).
- Trains 2 SFT steps on 10 deterministic-verifier-passing synthetic rows, merges LoRA, exports `q4f16` ONNX, verifies files + `< 850 MB` cap + ORT session load (verified live: **512.43 MB**, ORT CPU load OK).
