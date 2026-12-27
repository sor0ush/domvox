---
license: apache-2.0
base_model: Qwen/Qwen3.5-0.8B
library_name: transformers.js
tags:
  - domvox
  - onnx
  - q4
  - webgpu
  - wasm
  - table-to-speech
  - math-to-speech
---

# domvox Qwen3.5-0.8B ONNX (`Sor0ush/domvox-qwen3.5-0.8b-onnx`)

4-bit (`q4`, ONNX-OPT split graph) `Qwen/Qwen3.5-0.8B` fine-tuned with LoRA SFT (completion-only loss, `enable_thinking=False`) on `Sor0ush/domvox-traces` for 100% browser-runnable layout-aware Read-Aloud narration of HTML tables and KaTeX/MathML formulas.

## Training & Export Summary

- **Base model:** `Qwen/Qwen3.5-0.8B` (text-only `qwen3_5` causal LM loading, no vision tower)
- **Dataset:** `Sor0ush/domvox-traces` (multi-teacher verified SFT positives: `Qwen/Qwen4-35B-A3B`, `google/gemma-4-31B-it`, `openai/gpt-oss-120b`, `zai-org/GLM-5.3-Flash`)
- **Training / validation rows:** `1220` / `152` (doc-level split, zero doc leakage)
- **Optimization:** `3.0` epochs (`228` steps), `lr=0.0002`, LoRA `r=16` / `alpha=32` across all 10 hybrid Qwen3.5 projections
- **Loss:** `train_loss=0.41315`, `eval_loss=0.4661`
- **Browser ONNX bundle (`main`):** `667.14 MB` (`< 850.0 MB` browser cap; `onnx/embed_tokens_q4.onnx{,_data}` + `onnx/decoder_model_merged_q4.onnx{,_data}`, built by transplanting all 150 merged LoRA `MatMulNBits` matrices into `onnx-community/Qwen3.5-0.8B-ONNX-OPT` `q4`)
- **Archived branches:** `lora-adapter` (PEFT adapter) and `ort-genai-q4f16` (previous `q4f16` single-graph checkpoint used in the `T-19` CUDA evaluation)

## Held-Out 4-Way Benchmark (`T-19`, `n = 185` Frozen Test Rows)

Evaluated identically with deterministic verifiers (`numeric_parity`, `tts_hygiene`, `length_budget`) and the calibrated cross-family MLflow 3 `spoken_clarity` Judge (`openai:/deepseek-ai/DeepSeek-V4.1-Flash`, `prompts:/judge-rubric/1@aligned-v1`). The `finetuned_onnx` arm ran the **actual exported 4-bit `q4f16` ONNX graph** on NVIDIA L4 (`CUDAExecutionProvider`, `ort_fallback_reason=null`).

| Backend | `spoken_clarity` Judge | `numeric_parity` | `tts_hygiene` | Both Passed | p50 / p95 Latency | Gen Cost |
|---|---:|---:|---:|---:|---:|---:|
| `naive_js` | 0.00% | 95.14% | 100.00% | 0.00% | 0.4 / 1.7 ms | $0.000 |
| `base_qwen3.5_0.8b` | 18.38% | 47.03% | 96.22% | 16.22% | 4553.1 / 21221.9 ms | $0.000 |
| **`finetuned_onnx` (`q4f16` CUDA eval)** | 68.65% | 89.73% | 100.00% | 65.95% | 1627.2 / 4767.4 ms | $0.000 |
| `teacher_frontier` (`zai-org/GLM-5.4`) | 92.43% | 99.46% | 100.00% | 91.89% | 3102.1 / 9752.4 ms | $1.098 |

*Total evaluation API cost:* `$2.549` (`$1.098` frontier generation + `$1.451` across 740 Judge verdicts).

### Exact Paired McNemar Tests (`finetuned_onnx` vs. Baselines)

- **vs. `base_qwen3.5_0.8b`:** Judge **`+50.27 pts`** (`99` vs `6`, `p < 1e-6`), numeric parity **`+42.70 pts`** (`p < 1e-6`), TTS hygiene **`+3.78 pts`** (`p 0.015625`).
- **vs. `naive_js`:** Judge **`+68.65 pts`** (`127` vs `0`, `p < 1e-6`), numeric parity `-5.41 pts` (`p 0.087159`, not significant).
- **vs. `teacher_frontier` (`zai-org/GLM-5.4`):** Judge `-23.78 pts` (`p < 1e-6`), numeric parity `-9.73 pts` (`p 0.000008`).

### Category Breakdown (Judge / Numeric Parity)

| Slice | `n` | `base_qwen3.5_0.8b` | `finetuned_onnx` | `teacher_frontier` |
|---|---:|---:|---:|---:|
| `table_detailed` | 93 | 22.58% / 33.33% | **79.57% / 86.02%** | 98.92% / 98.92% |
| `math_detailed` | 42 | 0.00% / 78.57% | **64.29% / 97.62%** | 73.81% / 100.00% |
| `table_summary` | 50 | 26.00% / 46.00% | **52.00% / 90.00%** | 96.00% / 100.00% |

### Holdout Cohort Breakdown (Judge / Numeric Parity)

| Cohort | `n` | `base_qwen3.5_0.8b` | `finetuned_onnx` | `teacher_frontier` |
|---|---:|---:|---:|---:|
| `generated_holdout` | 153 | 19.61% / 47.06% | **75.16% / 94.12%** | 94.77% / 99.35% |
| `starter_holdout` | 32 | 12.50% / 46.88% | **37.50% / 68.75%** | 81.25% / 100.00% |

## Browser Usage (Transformers.js v4 WebGPU & WASM)

> **Runtime notes:** `main` ships the `q4` (FP32 activations, 4-bit asymmetric `MatMulNBits` weights) `onnx-community/Qwen3.5-0.8B-ONNX-OPT` split graph (`embed_tokens_q4` + `decoder_model_merged_q4`), which runs on **WebGPU (no `shader-f16` required) AND WASM CPU** and matches the live Hugging Face `webml-community/Qwen3.5-WebGPU` Space. The `T-19` 4-way CUDA benchmark above evaluated the same merged LoRA weights exported via `onnxruntime-genai` (archived on branch `ort-genai-q4f16`). On `@huggingface/transformers@4.3.2`, override `model._get_text_only_rope_index()` to fix the `mrope_position_deltas` sign bug (`+ seqLen` instead of `- seqLen`; see `apps/workbench/src/llm/runtimePatch.ts`).

```js
import { AutoModelForCausalLM, AutoTokenizer, env } from "@huggingface/transformers";

env.allowLocalModels = false;
env.useBrowserCache = true;
if (env.backends?.onnx?.wasm) env.backends.onnx.wasm.proxy = false;

const modelId = "Sor0ush/domvox-qwen3.5-0.8b-onnx";
const tokenizer = await AutoTokenizer.from_pretrained(modelId);
const model = await AutoModelForCausalLM.from_pretrained(modelId, {
  dtype: "q4",
  device: "webgpu", // or "wasm"
});
const prompt = tokenizer.apply_chat_template(messages, {
  tokenize: false,
  add_generation_prompt: true,
  enable_thinking: false,
});
const inputs = tokenizer(prompt, { add_special_tokens: false });
const outputs = await model.generate({
  ...inputs,
  max_new_tokens: 512,
  do_sample: false,
  eos_token_id: [248044, 248046],
});
const generated = outputs.slice(null, [inputs.input_ids.dims.at(-1), null]);
const spoken = tokenizer.decode(generated[0], { skip_special_tokens: true }).trim();
```

## Limitations & Next Iteration Notes

- The frozen `starter_holdout` cohort (32 rows from 19 unseen hand-crafted HTML layouts) scores `37.50%` Judge / `68.75%` numeric parity (`3x` the zero-shot base model's `12.50%`), while the in-distribution unseen `generated_holdout` cohort (153 rows) scores `75.16%` / `94.12%`.
- `table_summary` (`52.00%` Judge, `86.0%` length budget) and out-of-distribution table layouts are the highest-leverage targets for a future v2 SFT/DPO iteration.
- Runtime callers should apply a deterministic JS numeric-parity and TTS-hygiene guardrail with automatic fallback to a structured template when any number or symbol check fails.
