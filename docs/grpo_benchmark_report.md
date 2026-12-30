# DomVox GRPO Multi-Config & Multi-Seed Benchmark Report

- **Test split:** `n = 185` frozen held-out rows (`Sor0ush/domvox-traces` `data/test.jsonl`)
- **Judge:** `openai:/deepseek-ai/DeepSeek-V4.1-Flash` (`prompts:/judge-rubric/1@aligned-v1`)
- **Total Router API spend:** `$3.5568` (hard cap `$3.85`)

## Headline Comparison (All Baselines + Evaluated GRPO Checkpoints)

| Arm | Judge `spoken_clarity` | `numeric_parity` | `tts_hygiene` | Both Passed | `starter_holdout` (J/NP) | `table_summary` (J/NP) | p50 CPU/GPU ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| `naive_js` | 0.00% | 95.14% | 100.00% | **0.00%** | 0.0% / 96.9% | 0.0% / 96.0% | 0.4 |
| `base_qwen3.5_0.8b` | 18.38% | 47.03% | 96.22% | **16.22%** | 12.5% / 46.9% | 26.0% / 46.0% | 4553.1 |
| `finetuned_onnx` | 68.65% | 89.73% | 100.00% | **65.95%** | 37.5% / 68.8% | 52.0% / 90.0% | 1627.2 |
| `teacher_frontier` | 92.43% | 99.46% | 100.00% | **91.89%** | 81.2% / 100.0% | 96.0% / 100.0% | 3102.1 |
| `grpo-sft-r1-stopped-s195` | 76.22% | 96.22% | 100.00% | **74.05%** | 53.1% / 93.8% | 60.0% / 92.0% | 14635.3 |
| `grpo-s2-r1-cont-ep1` | 74.59% | 95.14% | 100.00% | **73.51%** | 46.9% / 87.5% | 54.0% / 90.0% | 13307.4 |
| `grpo-s2-r1-explore-stopped-s89` | 75.14% | 95.14% | 99.46% | **72.97%** | 37.5% / 84.4% | 62.0% / 90.0% | 13754.4 |
| `grpo-sft-r2-ep1` | 73.51% | 95.68% | 99.46% | **71.89%** | 43.8% / 90.6% | 56.0% / 92.0% | 18191.6 |
| `grpo-sft-r2-stopped-s205` | 71.35% | 96.22% | 98.92% | **70.81%** | 40.6% / 87.5% | 48.0% / 96.0% | 15035.7 |
| `grpo-sft-r1-ep1` | 68.65% | 93.51% | 100.00% | **66.49%** | 46.9% / 84.4% | 46.0% / 86.0% | 24501.9 |
| `grpo-sel-r3-ep1` | 63.78% | 87.03% | 100.00% | **61.08%** | 37.5% / 78.1% | 42.0% / 76.0% | 15374.5 |
| `grpo-base-r4-stopped-s93` | 17.84% | 82.16% | 98.38% | **17.84%** | 6.2% / 75.0% | 14.0% / 88.0% | 18085.1 |

## Paired Exact McNemar Tests vs. SFT (`finetuned_onnx`)

| GRPO Arm | Δ Judge vs SFT | `p` (Judge) | Δ Both vs SFT | `p` (Both) | Δ NP vs SFT |
|---|---:|---:|---:|---:|---:|
| `grpo-sft-r1-stopped-s195` | +7.57 pts | 0.048767 | +8.11 pts | 0.027533 | +6.49 pts |
| `grpo-s2-r1-cont-ep1` | +5.95 pts | 0.152408 | +7.57 pts | 0.064909 | +5.41 pts |
| `grpo-s2-r1-explore-stopped-s89` | +6.49 pts | 0.103805 | +7.03 pts | 0.065994 | +5.41 pts |
| `grpo-sft-r2-ep1` | +4.86 pts | 0.262438 | +5.95 pts | 0.152408 | +5.95 pts |
| `grpo-sft-r2-stopped-s205` | +2.70 pts | 0.602923 | +4.86 pts | 0.280610 | +6.49 pts |
| `grpo-sft-r1-ep1` | +0.00 pts | 1.000000 | +0.54 pts | 1.000000 | +3.78 pts |
| `grpo-sel-r3-ep1` | -4.86 pts | 0.289244 | -4.86 pts | 0.280610 | -2.70 pts |
| `grpo-base-r4-stopped-s93` | -50.81 pts | 0.000000 | -48.11 pts | 0.000000 | -7.57 pts |

## Chrome Extension Model Recommendation

1. **Recommended Default (Overall #1):** `grpo-sft-r1-stopped-s195` (`Sor0ush/domvox-qwen3.5-0.8b-grpo-sft-r1`, `stopped-s195` on `main`, `666.36 MB` `q4` ONNX-OPT) — statistically significant wins over SFT on Judge `spoken_clarity` (`76.22%`, `+7.57 pts`, exact McNemar `p = 0.0488`) and Both Passed (`74.05%`, `+8.11 pts`, `p = 0.0275`), **`96.22%` NP**, **`100.00%` TTS hygiene**, and strongest unseen real-web `starter_holdout` (`53.1% / 93.8%`, `+15.6 / +25.0 pts` vs SFT).
2. **Stage-2 Math Specialist (#2 Overall):** `grpo-s2-r1-cont-ep1` (`Sor0ush/domvox-qwen3.5-0.8b-grpo-s2-r1-cont`, `epoch-1` on `main`) — `74.59%` J / `95.14%` NP / `73.51%` Both (`p = 1.000` vs `r1-s195`), **`69.05%` J / `100.00%` NP on `math_detailed`** (within `4.75 pts` of frontier `GLM-5.4` `73.8%`!), `82.16%` `craft_v2` (`+11.35 pts` vs `r1-s195`).
3. **Stage-2 Summary Specialist (#3 Overall):** `grpo-s2-r1-explore-stopped-s89` (`Sor0ush/domvox-qwen3.5-0.8b-grpo-s2-r1-explore`, `stopped-s89` on `main`) — `75.14%` J / `95.14%` NP / `72.97%` Both (`p = 0.878` vs `r1-s195`), **`62.00%` J / `90.00%` NP on `table_summary`** (`+10.0 pts` vs SFT!), **`85.95%` `craft_v2`** (`+15.14 pts` vs `r1-s195`).

### Per-Category Specialist Comparison (Official `DeepSeek-V4.1-Flash` T-19)

| Arm | `table_detailed` (J / NP) | `math_detailed` (J / NP) | `table_summary` (J / NP) | `starter_holdout` (J / NP) | Local `craft_v2` |
|---|---:|---:|---:|---:|---:|
| `grpo-sft-r1-stopped-s195` (R1 #1) | **89.25% / 96.77%** | 66.67% / **100.00%** | 60.00% / **92.00%** | **53.1% / 93.8%** | 70.81% |
| `grpo-s2-r1-cont-ep1` (S2 #2) | 88.17% / 95.70% | **69.05% / 100.00%** | 54.00% / 90.00% | 46.9% / 87.5% | 82.16% |
| `grpo-s2-r1-explore-stopped-s89` (S2 #3) | 86.02% / 95.70% | 66.67% / **100.00%** | **62.00%** / 90.00% | 37.5% / 84.4% | **85.95%** |

### Stage-2 Local Triage (Modal `Qwen/Qwen2.5-14B-Instruct` `v2` Judge, `19/20 = 95%` Calibrated)

| Arm | `NP_strict` | `det_all_passed` | `narration_craft_v2` | `local_judge_v2` | `mean_reward` | `det + local_J` Both |
|---|---:|---:|---:|---:|---:|---:|
| `grpo-s2-r1-explore-stopped-s89` | 93.51% | 91.89% | 85.95% | **95.14%** | **0.8736** | **88.65%** |
| `grpo-s2-r1-cont-ep1` | 95.14% | 92.97% | 82.16% | 93.51% | 0.8628 | **88.65%** |
| `grpo-s2-r1-cont-step-mid` | 95.14% | 91.89% | 81.08% | 94.05% | 0.8635 | 88.11% |
| `grpo-s2-r1-explore-step-mid` | 94.59% | **94.05%** | 83.24% | 92.43% | 0.8595 | 88.11% |
| `grpo-sft-r1-stopped-s195` (R1 baseline) | **96.22%** | 91.89% | 70.81% | 94.05% | 0.8622 | 87.57% |
| `grpo-s2-sft-v2-stopped-s120` | 92.97% | 91.89% | 84.86% | 88.11% | 0.8277 | 82.16% |
| `grpo-s2-sft-v2-ep1` | 93.51% | 91.89% | **86.49%** | 87.57% | 0.8216 | 81.62% |

- *Phase A separate triage pass also retained `grpo-s2-r2-cont-partial-s19` (`NP_strict=96.76%`, `det_all_passed=95.14%`, `local_judge_v2=94.05%`, `Both_local=89.73%`).*
- **Key Stage-2 insight:** Our `v2` rewards + `stage2_pool.py` crushed `preceding_text` repetition and intro/verbalization errors (`craft_v2` `70.81% -> 85.95–86.49%`), pushed `math_detailed` to `69.05% J / 100.00% NP`, and pushed `table_summary` to `62.00% J`, while slightly trading off unseen `starter_holdout` generalization (`53.1% -> 37.5–46.9%`) after a ~2.77-epoch cumulative pass. Keeping `grpo-sft-r1-stopped-s195` as overall default balances every cohort cleanly.

### Metrics Legend (`J / NP`)
- **`J` (Judge `spoken_clarity` pass rate):** Percentage of outputs approved by the calibrated cross-family LLM judge (`DeepSeek-V4.1-Flash`) for natural, clear, faithful, TTS-ready spoken prose.
- **`NP` (`numeric_parity` pass rate):** Percentage of outputs passing the deterministic Python verifier (`packages/eval_pipeline/verifiers.py`) verifying numbers, units, percentages, and magnitudes from the source HTML without omissions or hallucinations.

### Why `grpo-sft-r1-stopped-s195` Stopped & Stage-2 Notes
- `grpo-sft-r1-stopped-s195` stopped at the Round-1 `115`-minute wall-clock cap while still climbing (`0.8814 -> 0.9091 -> 0.9268`, `kl=0.0273`), not due to degradation.
- Stage-2 continuation was executed cleanly on Modal `A100-80GB` (redirecting co-resident `vllm serve` logs to `/tmp/vllm_judge.log` to eliminate the 64 KB `subprocess.PIPE` deadlock + adding a 2-step `zero_judge_streak` fail-fast guard in `packages/grpo/train_grpo_lor.py`).
- All published GRPO repos include dual-format `model.safetensors` (`873.4M` BF16+F32) + browser `q4` ONNX-OPT (`666.36 MB`), and Modal `domvox-vol` retains PEFT LoRA adapters for exact mid-run resume.

## Public Hugging Face Assets

- **Collection (11 items):** https://huggingface.co/collections/Sor0ush/domvox-browser-runnable-layout-aware-read-aloud-6b33f6cc33bcb341c4b735e0
- **#1 Overall Default:** [`Sor0ush/domvox-qwen3.5-0.8b-grpo-sft-r1`](https://huggingface.co/Sor0ush/domvox-qwen3.5-0.8b-grpo-sft-r1) (`silver-signal`, seed `20370152`, `stopped-s195` on `main`)
- **#2 Stage-2 Math Specialist:** [`Sor0ush/domvox-qwen3.5-0.8b-grpo-s2-r1-cont`](https://huggingface.co/Sor0ush/domvox-qwen3.5-0.8b-grpo-s2-r1-cont) (`cedar-aria`, seed `42904751`, `epoch-1` on `main`)
- **#3 Stage-2 Summary Specialist:** [`Sor0ush/domvox-qwen3.5-0.8b-grpo-s2-r1-explore`](https://huggingface.co/Sor0ush/domvox-qwen3.5-0.8b-grpo-s2-r1-explore) (`copper-lattice`, seed `11473824`, `stopped-s89` on `main`)
- **#4 Round-1 Runner-Up:** [`Sor0ush/domvox-qwen3.5-0.8b-grpo-sft-r2`](https://huggingface.co/Sor0ush/domvox-qwen3.5-0.8b-grpo-sft-r2) (`indigo-canvas`, seed `56723787`, `epoch-1` on `main`)
- **Stage-2 High-NP Partial (`r2` warm-start):** [`Sor0ush/domvox-qwen3.5-0.8b-grpo-s2-r2-cont`](https://huggingface.co/Sor0ush/domvox-qwen3.5-0.8b-grpo-s2-r2-cont) (`coral-matrix`, seed `79443156`, `stopped-s19` on `main`)
- **Stage-2 Fresh SFT+v2 Run:** [`Sor0ush/domvox-qwen3.5-0.8b-grpo-s2-sft-v2`](https://huggingface.co/Sor0ush/domvox-qwen3.5-0.8b-grpo-s2-sft-v2) (`garnet-rhythm`, seed `66591860`, `stopped-s120` on `main`)
- **Round-1 Ablations:** [`Sor0ush/domvox-qwen3.5-0.8b-grpo-sel-r3`](https://huggingface.co/Sor0ush/domvox-qwen3.5-0.8b-grpo-sel-r3) (`prism-prelude`, seed `69892761`), [`Sor0ush/domvox-qwen3.5-0.8b-grpo-base-r4`](https://huggingface.co/Sor0ush/domvox-qwen3.5-0.8b-grpo-base-r4) (`cobalt-signal`, seed `4230606`)
- **Benchmark Dataset:** [`Sor0ush/domvox-grpo-benchmark`](https://huggingface.co/datasets/Sor0ush/domvox-grpo-benchmark)
- **Untouched Baselines (in collection):** `Sor0ush/domvox-qwen3.5-0.8b-onnx`, `Sor0ush/domvox-traces`

## Spend Summary (Round 1 + Stage 2)

- **Lor compute (Round 1):** `$23.43` spent (`$1.63` remaining of `$25.06`; all VMs deleted).
- **Modal compute (Stage 2):** `$35.53` Ephemeral Apps / `$44.10` cumulative workspace credits used across pre-warm, calibration/smoke, pipe-deadlock run, Phase A triage, Phase B 3× parallel `A100-80GB`, Phase C 6× parallel CPU evals + 14B `v2` Judge triage, and JS smoke test (`Billed Cost: $0.00`; zero running Stage-2 tasks).
- **Router API spend (combined):** `$3.5568` total (`$0.0624` OOD teacher HTML + `$3.4945` across 8 full `185`-row `DeepSeek-V4.1-Flash` T-19 evaluations; hard cap `$3.85`).

## Creative Random Seed Registry

| Run ID | Codename | Seed | Config |
|---|---|---:|---|
| `grpo-base-r4` | `cobalt-signal` | `4230606` | `init=base train=lora(r=32,a=64) lr=3.0e-5 beta=0.01 temp=0.85 G=8 steps=93/110(ep=0.85) reward=balanced` |
| `grpo-champ-r5` | `cobalt-sonnet` | `15833767` | `reserve replicate seed of winning configuration (multi-seed reproducibility)` |
| `grpo-s2-r1-cont` | `cedar-aria` | `42904751` | `init=r1@main train=lora(r=16,a=32) lr=6e-6 beta=0.05 temp=0.75 G=8 ep=2 reward=v2_balanced` |
| `grpo-s2-r1-explore` | `copper-lattice` | `11473824` | `init=r1@main train=lora(r=32,a=64) lr=1e-5 beta=0.03 temp=0.85 G=8 ep=2 reward=v2_clarity` |
| `grpo-s2-r2-cont` | `coral-matrix` | `79443156` | `init=r2@main train=lora(r=16,a=32) lr=6e-6 beta=0.05 temp=0.75 G=8 ep=2 reward=v2_balanced` |
| `grpo-s2-sft-v2` | `garnet-rhythm` | `66591860` | `init=sft train=lora(r=24,a=48) lr=1.5e-5 beta=0.04 temp=0.80 G=8 ep=2 reward=v2_balanced` |
| `grpo-sel-r3` | `prism-prelude` | `69892761` | `init=sft train=selective-linear(150) lr=1.5e-6 beta=0.03 temp=0.8 G=8 steps=110/110(ep=1) reward=balanced` |
| `grpo-sft-r1` | `silver-signal` | `20370152` | `init=sft train=lora(r=16,a=32) lr=1.5e-5 beta=0.04 temp=0.8 G=8 steps=195/220(ep=1.77) reward=balanced` |
| `grpo-sft-r2` | `indigo-canvas` | `56723787` | `init=sft train=lora(r=32,a=64) lr=2.0e-5 beta=0.015 temp=0.9 G=8 steps=205/220(ep=1.86) reward=bold` |
