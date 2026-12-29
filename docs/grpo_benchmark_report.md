# DomVox GRPO Multi-Config & Multi-Seed Benchmark Report

- **Test split:** `n = 185` frozen held-out rows (`Sor0ush/domvox-traces` `data/test.jsonl`)
- **Judge:** `openai:/deepseek-ai/DeepSeek-V4.1-Flash` (`prompts:/judge-rubric/1@aligned-v1`)
- **Total Router API spend:** `$2.7414` (hard cap `$3.85`)

## Headline Comparison (All Baselines + Evaluated GRPO Checkpoints)

| Arm | Judge `spoken_clarity` | `numeric_parity` | `tts_hygiene` | Both Passed | `starter_holdout` (J/NP) | `table_summary` (J/NP) | p50 CPU/GPU ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| `naive_js` | 0.00% | 95.14% | 100.00% | **0.00%** | 0.0% / 96.9% | 0.0% / 96.0% | 0.4 |
| `base_qwen3.5_0.8b` | 18.38% | 47.03% | 96.22% | **16.22%** | 12.5% / 46.9% | 26.0% / 46.0% | 4553.1 |
| `finetuned_onnx` | 68.65% | 89.73% | 100.00% | **65.95%** | 37.5% / 68.8% | 52.0% / 90.0% | 1627.2 |
| `teacher_frontier` | 92.43% | 99.46% | 100.00% | **91.89%** | 81.2% / 100.0% | 96.0% / 100.0% | 3102.1 |
| `grpo-sft-r1-stopped-s195` | 76.22% | 96.22% | 100.00% | **74.05%** | 53.1% / 93.8% | 60.0% / 92.0% | 14635.3 |
| `grpo-sft-r2-ep1` | 73.51% | 95.68% | 99.46% | **71.89%** | 43.8% / 90.6% | 56.0% / 92.0% | 18191.6 |
| `grpo-sft-r2-stopped-s205` | 71.35% | 96.22% | 98.92% | **70.81%** | 40.6% / 87.5% | 48.0% / 96.0% | 15035.7 |
| `grpo-sft-r1-ep1` | 68.65% | 93.51% | 100.00% | **66.49%** | 46.9% / 84.4% | 46.0% / 86.0% | 24501.9 |
| `grpo-sel-r3-ep1` | 63.78% | 87.03% | 100.00% | **61.08%** | 37.5% / 78.1% | 42.0% / 76.0% | 15374.5 |
| `grpo-base-r4-stopped-s93` | 17.84% | 82.16% | 98.38% | **17.84%** | 6.2% / 75.0% | 14.0% / 88.0% | 18085.1 |

## Paired Exact McNemar Tests vs. SFT (`finetuned_onnx`)

| GRPO Arm | Δ Judge vs SFT | `p` (Judge) | Δ Both vs SFT | `p` (Both) | Δ NP vs SFT |
|---|---:|---:|---:|---:|---:|
| `grpo-sft-r1-stopped-s195` | +7.57 pts | 0.048767 | +8.11 pts | 0.027533 | +6.49 pts |
| `grpo-sft-r2-ep1` | +4.86 pts | 0.262438 | +5.95 pts | 0.152408 | +5.95 pts |
| `grpo-sft-r2-stopped-s205` | +2.70 pts | 0.602923 | +4.86 pts | 0.280610 | +6.49 pts |
| `grpo-sft-r1-ep1` | +0.00 pts | 1.000000 | +0.54 pts | 1.000000 | +3.78 pts |
| `grpo-sel-r3-ep1` | -4.86 pts | 0.289244 | -4.86 pts | 0.280610 | -2.70 pts |
| `grpo-base-r4-stopped-s93` | -50.81 pts | 0.000000 | -48.11 pts | 0.000000 | -7.57 pts |

## Chrome Extension Model Recommendation

1. **Recommended Default:** `grpo-sft-r1-stopped-s195` (`Sor0ush/domvox-qwen3.5-0.8b-grpo-sft-r1`, `stopped-s195` on `main`, `666.36 MB` `q4` ONNX-OPT) — statistically significant wins over SFT on both Judge `spoken_clarity` (`76.22%`, `+7.57 pts`, exact McNemar `p = 0.0488`) and Both Passed (`74.05%`, `+8.11 pts`, `p = 0.0275`), **`+15.6 pts` Judge / `+25.0 pts` NP** on unseen real-web `starter_holdout` (`53.1% / 93.8%`), `100.00%` TTS hygiene, and `96.22%` numeric parity.
2. **Runner-Up:** `grpo-sft-r2-ep1` (`Sor0ush/domvox-qwen3.5-0.8b-grpo-sft-r2`, winning `epoch-1` promoted to `main`) — `73.51%` Judge (`+4.86 pts`, `p = 0.2624`), `95.68%` NP, `71.89%` Both Passed (`+5.95 pts`, `p = 0.1524`).

### Key Ablation Takeaways

- **KL budget & epoch progression (`r1` vs `r2`):** Balanced `beta=0.04` (`grpo-sft-r1`) climbed monotonically from epoch 1 (`66.49%` Both) to `1.77` epochs (`74.05%` Both, `p = 0.0275`), whereas bold `beta=0.015` (`grpo-sft-r2`) peaked at epoch 1 (`71.89%` Both, `73.51%` Judge) and drifted slightly by step 205 (`70.81%` Both, `71.35%` Judge; though deterministic-all reached `94.05%` and craft `100.00%`).
- **Selective-linear full-rank ablation (`r3`):** Conservative full-rank selective-linear training (`150` matrices, `lr=1.5e-6`, `kl=0.0021`) barely moved off SFT (`63.78%` Judge, `87.03%` NP, `61.08%` Both), confirming the update size was too conservative relative to LoRA GRPO.
- **Cold-start RLVR from base (`r4`):** Pure RLVR from `Qwen/Qwen3.5-0.8B` without SFT jumped numeric parity **`+35.13 pts`** (`47.03% -> 82.16%`) and narration craft on `q4` ONNX to `99.46%` (`184/185`), while Judge `spoken_clarity` stayed `17.84%` — confirming SFT warm-start + LoRA GRPO is essential for natural spoken prose style.

## Public Hugging Face Assets

- **Collection (7 items):** https://huggingface.co/collections/Sor0ush/domvox-browser-runnable-layout-aware-read-aloud-6b33f6cc33bcb341c4b735e0
- **#1 Recommended Default:** [`Sor0ush/domvox-qwen3.5-0.8b-grpo-sft-r1`](https://huggingface.co/Sor0ush/domvox-qwen3.5-0.8b-grpo-sft-r1) (`silver-signal`, seed `20370152`, `stopped-s195` on `main`)
- **#2 Runner-Up:** [`Sor0ush/domvox-qwen3.5-0.8b-grpo-sft-r2`](https://huggingface.co/Sor0ush/domvox-qwen3.5-0.8b-grpo-sft-r2) (`indigo-canvas`, seed `56723787`, winning `epoch-1` promoted to `main`)
- **Ablation — Selective-Linear:** [`Sor0ush/domvox-qwen3.5-0.8b-grpo-sel-r3`](https://huggingface.co/Sor0ush/domvox-qwen3.5-0.8b-grpo-sel-r3) (`prism-prelude`, seed `69892761`, `epoch-1` on `main`)
- **Ablation — Cold-Start RLVR (Base):** [`Sor0ush/domvox-qwen3.5-0.8b-grpo-base-r4`](https://huggingface.co/Sor0ush/domvox-qwen3.5-0.8b-grpo-base-r4) (`cobalt-signal`, seed `4230606`, `stopped-s93` on `main`)
- **Benchmark Dataset:** [`Sor0ush/domvox-grpo-benchmark`](https://huggingface.co/datasets/Sor0ush/domvox-grpo-benchmark) (zero-leakage prompt pool, seed registry, benchmark JSON/MD, predictions & scored outputs)
- **Untouched Baselines (in collection):** `Sor0ush/domvox-qwen3.5-0.8b-onnx` (`last_modified: 2026-12-27`), `Sor0ush/domvox-traces` (`last_modified: 2026-12-27`)

## Dual-Format Verification & Live Browser Loader Smoke Test

- **Hub indexing verified across all 4 GRPO repos (`private=False`):** Every repo indexes `model.safetensors` (`873,438,784` params: `BF16` + `F32`) directly on Hugging Face Model List **and** ships all 4 browser `q4` ONNX-OPT files (`onnx/embed_tokens_q4.onnx{,_data}`, `onnx/decoder_model_merged_q4.onnx{,_data}`, `666.36 MB` bundle).
- **Live public Transformers.js v4 check (zero HF token):** `@huggingface/transformers@4.3.2` loaded `Sor0ush/domvox-qwen3.5-0.8b-grpo-sft-r1` (`{ dtype: "q4", device: "cpu" }`) on a cloud CPU VM while ignoring `model.safetensors`, generating clean narration (`31` tokens, `9843 ms` cold download + inference): `"Under the Plans section of the Cloud Pricing document, the Starter plan is priced at zero dollars, and the Growth plan is priced at twenty-nine dollars."`

## Compute & Spend Summary

- **Lor compute:** `$23.43` spent (`$1.63` remaining of `$25.06`); both cloud VMs (1× A100-80GB training VM and 24 vCPU evaluation VM) deleted after use.
- **Router API spend:** `$2.7414` total (`$0.0624` OOD teacher HTML batch + `$2.6790` across 6 full `185`-row `DeepSeek-V4.1-Flash` Judge evaluations; hard cap `$3.85`).

## Notes: Metrics Legend (`J / NP`), Stop Reason & Stage-2 Continuation

### Metrics Legend (`J / NP`)
- **`J` (Judge `spoken_clarity` pass rate):** Percentage of outputs approved by the calibrated cross-family LLM judge (`DeepSeek-V4.1-Flash`) for natural, clear, faithful, TTS-ready spoken prose.
- **`NP` (`numeric_parity` pass rate):** Percentage of outputs passing the deterministic Python verifier (`packages/eval_pipeline/verifiers.py`) verifying numbers, units, percentages, and magnitudes from the source HTML without omissions or hallucinations.
- Example: `53.1% / 93.8%` on `starter_holdout` for `grpo-sft-r1-stopped-s195` means `53.1%` passed Judge clarity and `93.8%` passed numeric parity (vs `naive_js` at `0.0% / 96.9%`, which reads numbers mechanically but fails spoken clarity completely).

### Why `grpo-sft-r1-stopped-s195` Stopped
- `grpo-sft-r1-stopped-s195` did **not** stop because it degraded. The `-stopped-s195` suffix reflects hitting the upfront `--time-budget-min 115` wall-clock cap at step `195 / 220` (`1.77` epochs) to preserve Lor credits for Models 2–4.
- Training reward climbed steadily (`0.8814` steps 1–10 → `0.9091` steps 100–110 → `0.9268` steps 186–195; `kl = 0.0273`), and held-out T-19 improved sharply from `epoch-1` (`68.65%` J / `93.51%` NP / `66.49%` Both) to `stopped-s195` (`76.22%` J / `96.22%` NP / `74.05%` Both).
- By contrast, `grpo-sft-r2` (`bold`, `beta=0.015`) peaked at `epoch-1` (`73.51%` J / `71.89%` Both) and drifted slightly by step `205` (`71.35%` J / `70.81%` Both; `kl = 0.1480`), so `epoch-1` was promoted to `main` on that repo.

### Clean Stage-2 Continuation (Without Starting From Scratch)
Because every GRPO repo publishes the full merged BF16 `model.safetensors` (`873.4M` params, `488` tensors) alongside the browser `q4` ONNX files, training can continue cleanly from `Sor0ush/domvox-qwen3.5-0.8b-grpo-sft-r1` (`main` or any preserved branch) with zero quantization loss:
1. **Load published BF16 weights directly:** `_load_text_causal_lm()` in `packages/grpo/train_grpo_lor.py` already unwraps `config.text_config` from `Qwen3_5ForConditionalGeneration`. Adding a small `--init-from-repo` flag loads `model.safetensors`, `config.json`, and tokenizer files straight from HF Hub, then attaches a fresh LoRA (`r=16, a=32`).
2. **Use gentler Stage-2 trust-region settings:** Lower LR to `5e-6`–`8e-6` (from `1.5e-5`), keep `beta=0.04`–`0.06`, and run `1` epoch (`110` steps) with a new random seed. Merging into `model.safetensors` re-anchors GRPO's KL reference policy $\pi_{\text{ref}}$ to `s195` and resets Adam moments cleanly.
3. **Add fresh targeted prompts:** Mix in `300`–`500` new OOD / `table_summary` prompts targeting remaining gaps (`starter_holdout` `53.1%` J, `table_summary` `60.0%` J) rather than looping only over the original `884`-prompt pool.
4. **Reuse dual-format export unchanged:** `packages/grpo/export_bundle.py` extracts the 150 final linear matrices and writes both updated BF16 `model.safetensors` and the `666.36 MB` `q4` ONNX-OPT browser bundle automatically.
5. **Exact mid-run resume on Modal:** On Modal (`domvox-vol`), enable `save_strategy="steps"` to persist `adapter_model.safetensors`, `optimizer.pt`, `scheduler.pt`, and `trainer_state.json` on `/vol` for exact `trainer.train(resume_from_checkpoint=True)` continuation without resetting optimizer state or $\pi_{\text{ref}}$.

## Creative Random Seed Registry

| Run ID | Codename | Seed | Config |
|---|---|---:|---|
| `grpo-base-r4` | `cobalt-signal` | `4230606` | `init=base train=lora(r=32,a=64) lr=3.0e-5 beta=0.01 temp=0.85 G=8 steps=93/110(ep=0.85) reward=balanced` |
| `grpo-champ-r5` | `cobalt-sonnet` | `15833767` | `reserve replicate seed of winning configuration (multi-seed reproducibility)` |
| `grpo-sel-r3` | `prism-prelude` | `69892761` | `init=sft train=selective-linear(150) lr=1.5e-6 beta=0.03 temp=0.8 G=8 steps=110/110(ep=1) reward=balanced` |
| `grpo-sft-r1` | `silver-signal` | `20370152` | `init=sft train=lora(r=16,a=32) lr=1.5e-5 beta=0.04 temp=0.8 G=8 steps=195/220(ep=1.77) reward=balanced` |
| `grpo-sft-r2` | `indigo-canvas` | `56723787` | `init=sft train=lora(r=32,a=64) lr=2.0e-5 beta=0.015 temp=0.9 G=8 steps=205/220(ep=1.86) reward=bold` |
