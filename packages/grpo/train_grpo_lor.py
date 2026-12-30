# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "trl[vllm]==1.20.0",
#   "vllm==0.35.0",
#   "transformers==5.25.1",
#   "datasets==5.2.0",
#   "trackio==0.47.0",
#   "flash-linear-attention==0.6.2",
#   "peft>=0.15.0",
#   "accelerate>=1.4.0",
#   "huggingface-hub>=0.34.0",
#   "safetensors>=0.5.0",
#   "onnx>=1.17.0",
#   "onnx_ir>=0.1.0",
#   "onnxruntime>=1.32.0",
#   "openai>=1.60.0",
#   "pydantic>=2.10.0",
#   "numpy>=2.0.0",
#   "sentencepiece>=0.2.0",
#   "protobuf>=4.25.0",
# ]
# ///
"""Single-GPU A100-80GB GRPO trainer with local vLLM judge and incremental dual-format Hub pushes.

Credential isolation:
- Uses HF_HUB_TOKEN exclusively for HF Hub downloads and private repo pushes.
- Never reads HF_TOKEN (explicitly removed from env if ever present).
- Never receives TEACHER_API_KEY or OPENAI_API_KEY; local vLLM judge uses api_key="local".
"""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import os
import shutil
import sys
import tempfile
import time
import types
from pathlib import Path
from typing import Any

# Never read legacy HF_TOKEN anywhere in this worker.
os.environ.pop("HF_TOKEN", None)
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TRL_EXPERIMENTAL_SILENCE", "1")
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
os.environ.setdefault("VLLM_USE_DEEP_GEMM", "0")


def _import_grpo_rewards_and_verifiers(pkg_root: str) -> None:
    """Import packages.grpo.rewards safely without polluting sys.modules['mlflow'] for accelerate."""
    if pkg_root not in sys.path:
        sys.path.insert(0, pkg_root)
    if "packages.eval_pipeline.verifiers" in sys.modules:
        return
    try:
        import mlflow  # noqa: F401
        import packages.eval_pipeline.verifiers  # noqa: F401
        return
    except ImportError:
        pass
    stub_names = ("mlflow", "mlflow.entities", "mlflow.genai", "mlflow.genai.scorers")
    mlflow_mod = types.ModuleType("mlflow")
    entities_mod = types.ModuleType("mlflow.entities")
    genai_mod = types.ModuleType("mlflow.genai")
    scorers_mod = types.ModuleType("mlflow.genai.scorers")

    class _Feedback:
        def __init__(self, **kwargs: Any) -> None:
            self.__dict__.update(kwargs)

    entities_mod.Feedback = _Feedback  # type: ignore[attr-defined]
    scorers_mod.scorer = lambda fn: fn  # type: ignore[attr-defined]
    sys.modules["mlflow"] = mlflow_mod
    sys.modules["mlflow.entities"] = entities_mod
    sys.modules["mlflow.genai"] = genai_mod
    sys.modules["mlflow.genai.scorers"] = scorers_mod
    try:
        import packages.eval_pipeline.verifiers  # noqa: F401
    finally:
        for name in stub_names:
            sys.modules.pop(name, None)


QWEN35_LORA_TARGET_MODULES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "in_proj_qkv",
    "in_proj_z",
    "out_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)
EXPECTED_LINEAR_COUNT = 150
STOP_TOKEN_IDS = [248044, 248046]


def _get_hf_hub_token(*, required: bool = False) -> str | None:
    token = os.environ.get("HF_HUB_TOKEN", "").strip()
    if required and not token:
        raise ValueError("Required secret HF_HUB_TOKEN is missing or empty.")
    return token or None


def _filter_kwargs(target: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    sig = inspect.signature(target)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return dict(kwargs)
    allowed = set(sig.parameters)
    return {k: v for k, v in kwargs.items() if k in allowed}


def _load_text_causal_lm(model_path: str, *, dtype: Any, device_map: str, token: str | None = None) -> Any:
    from transformers import AutoConfig, AutoModelForCausalLM

    cfg_kw: dict[str, Any] = {"token": token} if token else {}
    hf_cfg = AutoConfig.from_pretrained(model_path, **cfg_kw)
    if hasattr(hf_cfg, "text_config") and hf_cfg.text_config is not None:
        hf_cfg = hf_cfg.text_config
    load_kw: dict[str, Any] = {"config": hf_cfg, "device_map": device_map}
    if token:
        load_kw["token"] = token
    try:
        return AutoModelForCausalLM.from_pretrained(model_path, dtype=dtype, **load_kw)
    except TypeError:
        return AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=dtype, **load_kw)


def prepare_sft_merged_text_dir(
    *,
    base_model_dir: Path,
    sft_repo_id: str,
    sft_revision: str,
    out_dir: Path,
    token: str,
) -> Path:
    """Download read-only SFT LoRA adapter and merge into text-only BF16 base checkpoint once."""
    marker = out_dir / ".merged_ok"
    if marker.is_file():
        return out_dir

    import torch
    from huggingface_hub import hf_hub_download
    from peft import PeftModel
    from transformers import AutoTokenizer

    adapter_dir = out_dir.parent / "sft_adapter_ro"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("adapter_config.json", "adapter_model.safetensors"):
        src = hf_hub_download(
            repo_id=sft_repo_id,
            filename=fname,
            revision=sft_revision,
            repo_type="model",
            token=token,
        )
        shutil.copy2(src, adapter_dir / fname)

    print(f"[sft-merge] Merging read-only {sft_repo_id}@{sft_revision} on CPU float32...", flush=True)
    base_cpu = _load_text_causal_lm(str(base_model_dir), dtype=torch.float32, device_map="cpu", token=None)
    peft_model = PeftModel.from_pretrained(base_cpu, str(adapter_dir))
    merged = peft_model.merge_and_unload()
    out_dir.mkdir(parents=True, exist_ok=True)
    merged.to(torch.bfloat16).save_pretrained(str(out_dir), safe_serialization=True)
    tok = AutoTokenizer.from_pretrained(str(base_model_dir))
    tok.save_pretrained(str(out_dir))
    marker.write_text("ok\n", encoding="utf-8")
    del merged, peft_model, base_cpu
    gc.collect()
    return out_dir


def extract_150_linear_weights_f32(model: Any, *, train_mode: str) -> dict[str, Any]:
    """Extract the 150 trained Qwen3.5 linear matrices as CPU float32 numpy arrays without mutating model."""
    import numpy as np
    import torch

    from packages.grpo.export_bundle import map_linear_key_to_base_and_onnx

    weights: dict[str, np.ndarray] = {}
    wanted = set(QWEN35_LORA_TARGET_MODULES)

    with torch.no_grad():
        if train_mode == "lora":
            for name, module in model.named_modules():
                leaf = name.rsplit(".", 1)[-1]
                if leaf not in wanted:
                    continue
                if not (hasattr(module, "base_layer") and hasattr(module, "lora_A") and hasattr(module, "lora_B")):
                    continue
                adapter_name = "default"
                if adapter_name not in module.lora_A:
                    continue
                w_base = module.base_layer.weight.detach().float()
                a = module.lora_A[adapter_name].weight.detach().float()
                b = module.lora_B[adapter_name].weight.detach().float()
                scaling = float(module.scaling[adapter_name])
                w_merged = w_base + scaling * (b @ a)
                # Normalize key like PEFT/text/VLM so map_linear_key_to_base_and_onnx parses cleanly.
                norm_name = name if name.endswith(".weight") else f"{name}.weight"
                base_key, _ = map_linear_key_to_base_and_onnx(norm_name)
                weights[base_key] = w_merged.cpu().numpy()
        else:
            for name, param in model.named_parameters():
                if not param.requires_grad:
                    continue
                base_key, _ = map_linear_key_to_base_and_onnx(name)
                weights[base_key] = param.detach().float().cpu().numpy()

    if len(weights) != EXPECTED_LINEAR_COUNT:
        raise RuntimeError(
            f"Expected {EXPECTED_LINEAR_COUNT} extracted linear matrices for train_mode={train_mode}, "
            f"got {len(weights)}."
        )
    return weights


def run_calibration(
    *,
    calib_path: Path,
    judge_url: str,
    judge_model: str,
    gate: float = 0.80,
    reward_version: str = "v1",
) -> dict[str, Any]:
    """Run 20-item T-14 calibration against the local vLLM judge server."""
    from packages.grpo.rewards import score_local_semantic_judge_batch

    items = [json.loads(line) for line in calib_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    results = score_local_semantic_judge_batch(
        items,
        judge_url=judge_url,
        judge_model=judge_model,
        max_workers=8,
        reward_version=reward_version,
    )
    tp = tn = fp = fn = 0
    details: list[dict[str, Any]] = []
    for item, res in zip(items, results):
        exp = bool(item["expected_pass"])
        pred = bool(res["passed"])
        if exp and pred:
            tp += 1
        elif not exp and not pred:
            tn += 1
        elif not exp and pred:
            fp += 1
        else:
            fn += 1
        if exp != pred:
            details.append({"item_id": item["item_id"], "expected": exp, "pred": pred, "raw": res["raw"]})

    total = len(items)
    agreement = round((tp + tn) / total, 4) if total else 0.0
    tpr = round(tp / (tp + fn), 4) if (tp + fn) else 0.0
    tnr = round(tn / (tn + fp), 4) if (tn + fp) else 0.0
    report = {
        "judge_model": judge_model,
        "total": total,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "agreement": agreement,
        "tpr": tpr,
        "tnr": tnr,
        "gate": gate,
        "meets_gate": agreement >= gate,
        "disagreements": details,
    }
    print("CALIBRATION_JSON=" + json.dumps(report, ensure_ascii=False), flush=True)
    return report


def _extract_completion_text(completion: Any) -> str:
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion:
        last = completion[-1]
        if isinstance(last, dict):
            return str(last.get("content", ""))
        return str(last)
    return str(completion or "")


def _build_user_prompt(row: dict[str, Any]) -> str:
    ctx = row.get("surrounding_context") or {}
    ctx_json = json.dumps(
        {
            "document_title": ctx.get("document_title"),
            "heading_path": ctx.get("heading_path", []),
            "caption": ctx.get("caption"),
            "preceding_text": ctx.get("preceding_text"),
            "following_text": ctx.get("following_text"),
        },
        ensure_ascii=False,
    )
    return (
        f"Reading mode: {row.get('reading_mode', 'detailed')}\n"
        f"Block kind: {row.get('block_kind', 'table')}\n"
        f"Surrounding context: {ctx_json}\n\n"
        f"Source HTML:\n{row.get('raw_html', '')}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Single-GPU A100-80GB GRPO trainer with incremental dual-format push.")
    parser.add_argument("--pkg-root", type=str, default="/work/domvox_pkg")
    parser.add_argument("--calibrate-only", action="store_true")
    parser.add_argument("--calib-path", type=Path, default=Path("/work/data/t14_calibration_items.jsonl"))
    parser.add_argument("--calib-gate", type=float, default=0.80)
    parser.add_argument("--judge-url", type=str, default="http://127.0.0.1:8100/v1")
    parser.add_argument("--judge-model", type=str, default="Qwen/Qwen2.5-14B-Instruct")

    parser.add_argument("--run-id", type=str, default="grpo-sft-r1")
    parser.add_argument("--codename", type=str, default="amber-cadence")
    parser.add_argument("--repo-name", type=str, default="domvox-qwen3.5-0.8b-grpo-sft-r1")
    parser.add_argument("--seed", type=int, required=False, default=1234567)
    parser.add_argument("--init-mode", choices=("sft", "base", "hf-repo"), default="sft")
    parser.add_argument("--init-model-dir", type=Path, default=None)
    parser.add_argument("--train-mode", choices=("lora", "selective-linear"), default="lora")
    parser.add_argument("--reward-preset", choices=("balanced", "bold", "v2_balanced", "v2_clarity"), default="balanced")
    parser.add_argument("--reward-version", choices=("v1", "v2"), default="v1")
    parser.add_argument("--save-adapter-dir", type=Path, default=None)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--learning-rate", type=float, default=1.5e-5)
    parser.add_argument("--beta", type=float, default=0.04)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--num-generations", type=int, default=8)
    parser.add_argument("--per-device-train-batch-size", type=int, default=16)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument("--max-completion-length", type=int, default=512)
    parser.add_argument("--num-train-epochs", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--time-budget-min", type=float, default=75.0)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--no-push", action="store_true")
    parser.add_argument("--push-mid-epoch", action="store_true")

    parser.add_argument("--pool-path", type=Path, default=Path("/work/data/grpo_train_pool.jsonl"))
    parser.add_argument("--base-model-dir", type=Path, default=Path("/work/models/qwen35-0.8b-base"))
    parser.add_argument("--opt-template-dir", type=Path, default=Path("/work/models/qwen35-0.8b-opt"))
    parser.add_argument("--sft-merged-dir", type=Path, default=Path("/work/models/sft_merged_text"))
    parser.add_argument("--sft-repo-id", type=str, default="Sor0ush/domvox-qwen3.5-0.8b-onnx")
    parser.add_argument("--sft-revision", type=str, default="lora-adapter")
    parser.add_argument("--export-root", type=Path, default=Path("/work/exports"))
    parser.add_argument("--log-dir", type=Path, default=Path("/work/logs"))
    args = parser.parse_args(argv)

    _import_grpo_rewards_and_verifiers(args.pkg_root)

    if args.calibrate_only:
        report = run_calibration(
            calib_path=args.calib_path,
            judge_url=args.judge_url,
            judge_model=args.judge_model,
            gate=args.calib_gate,
            reward_version=args.reward_version,
        )
        return 0 if report["meets_gate"] else 2

    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer, TrainerCallback
    from trl import GRPOConfig, GRPOTrainer

    from packages.grpo.export_bundle import (
        STUDENT_SYSTEM_PROMPT,
        assert_repo_not_protected,
        export_dual_format_bundle,
        push_checkpoint_to_hub,
    )
    from packages.grpo.rewards import (
        compute_composite_reward,
        score_deterministic_bundle,
        score_local_semantic_judge_batch,
    )

    assert_repo_not_protected(args.repo_name)
    token = _get_hf_hub_token(required=not args.no_push)

    args.log_dir.mkdir(parents=True, exist_ok=True)
    args.export_root.mkdir(parents=True, exist_ok=True)
    metrics_jsonl = args.log_dir / f"{args.run_id}_metrics.jsonl"
    manifest_out = args.log_dir / f"{args.run_id}_run_summary.json"

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    # 1. Resolve starting model directory (SFT warm-start, Base cold-start, or merged HF checkpoint).
    if args.init_mode == "sft":
        assert token is not None or (args.sft_merged_dir / ".merged_ok").is_file()
        model_path = prepare_sft_merged_text_dir(
            base_model_dir=args.base_model_dir,
            sft_repo_id=args.sft_repo_id,
            sft_revision=args.sft_revision,
            out_dir=args.sft_merged_dir,
            token=token or "",
        )
    elif args.init_mode == "hf-repo":
        if args.init_model_dir is None or not args.init_model_dir.is_dir():
            raise ValueError("--init-model-dir must point to an existing local directory when --init-mode hf-repo.")
        model_path = args.init_model_dir
    else:
        model_path = args.base_model_dir

    tokenizer = AutoTokenizer.from_pretrained(str(model_path))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = _load_text_causal_lm(str(model_path), dtype=torch.bfloat16, device_map="cuda:0")
    model.config.use_cache = False

    if args.train_mode == "lora":
        found_targets = set()
        for name, mod in model.named_modules():
            if isinstance(mod, torch.nn.Linear):
                leaf = name.rsplit(".", 1)[-1]
                if leaf in QWEN35_LORA_TARGET_MODULES:
                    found_targets.add(leaf)
        peft_cfg = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=[m for m in QWEN35_LORA_TARGET_MODULES if m in found_targets],
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, peft_cfg)
        model.print_trainable_parameters()
    else:
        for param in model.parameters():
            param.requires_grad = False
        trainable_names: list[str] = []
        for name, param in model.named_parameters():
            parts = name.split(".")
            if (
                len(parts) >= 3
                and parts[-1] == "weight"
                and parts[-2] in QWEN35_LORA_TARGET_MODULES
                and "layers" in parts
            ):
                param.requires_grad = True
                trainable_names.append(name)
        assert len(trainable_names) == EXPECTED_LINEAR_COUNT, (
            f"Expected {EXPECTED_LINEAR_COUNT} trainable selective-linear weights, got {len(trainable_names)}"
        )
        n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
        n_tot = sum(p.numel() for p in model.parameters())
        print(f"[selective-linear] trainable={len(trainable_names)} tensors ({n_train:,}/{n_tot:,} params)", flush=True)

    # 2. Load GRPO prompt pool and format prompts with enable_thinking=False.
    raw_rows = [json.loads(line) for line in args.pool_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.smoke:
        raw_rows = raw_rows[:80]

    def _to_grpo_row(r: dict[str, Any]) -> dict[str, Any]:
        msgs = [
            {"role": "system", "content": STUDENT_SYSTEM_PROMPT},
            {"role": "user", "content": _build_user_prompt(r)},
        ]
        prompt_text = tokenizer.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        return {
            "prompt": prompt_text,
            "raw_html": str(r["raw_html"]),
            "reading_mode": str(r["reading_mode"]),
            "block_kind": str(r["block_kind"]),
            "row_count": -1 if r.get("row_count") is None else int(r["row_count"]),
            "surrounding_context_json": json.dumps(r.get("surrounding_context") or {}, ensure_ascii=False),
        }

    train_ds = Dataset.from_list([_to_grpo_row(r) for r in raw_rows])
    prompts_per_step = (args.per_device_train_batch_size * args.gradient_accumulation_steps) // args.num_generations
    if prompts_per_step < 1:
        raise ValueError("Invalid batch/accum/num_generations combination: prompts_per_step < 1")
    steps_per_epoch = max(1, len(train_ds) // prompts_per_step)
    total_steps = args.max_steps if args.max_steps > 0 else steps_per_epoch * args.num_train_epochs
    print(
        f"[grpo] run={args.run_id} codename={args.codename} seed={args.seed} "
        f"init={args.init_mode} mode={args.train_mode} reward={args.reward_preset} "
        f"rows={len(train_ds)} prompts/step={prompts_per_step} steps/ep={steps_per_epoch} total={total_steps}",
        flush=True,
    )

    # 3. 5-signal anti-reward-hacking reward function logging every component.
    step_reward_buf: dict[str, list[float]] = {
        "numeric_parity_strict": [],
        "tts_hygiene_strict": [],
        "length_budget_tight": [],
        "narration_craft": [],
        "local_semantic_judge": [],
        "composite": [],
    }

    def domvox_composite_reward(completions: list[Any], **kwargs: Any) -> list[float]:
        raw_htmls = kwargs["raw_html"]
        modes = kwargs["reading_mode"]
        kinds = kwargs["block_kind"]
        row_counts = kwargs["row_count"]
        ctx_jsons = kwargs["surrounding_context_json"]

        texts = [_extract_completion_text(c) for c in completions]
        judge_items: list[dict[str, Any]] = []
        det_results: list[dict[str, Any]] = []

        for idx, text in enumerate(texts):
            ctx = json.loads(ctx_jsons[idx]) if ctx_jsons[idx] else {}
            rc_raw = int(row_counts[idx])
            rc = None if rc_raw < 0 else rc_raw
            det = score_deterministic_bundle(
                raw_htmls[idx],
                text,
                reading_mode="summary" if modes[idx] == "summary" else "detailed",
                kind=kinds[idx],
                row_count=rc,
                surrounding_context=ctx,
                reward_version=args.reward_version,
            )
            det_results.append(det)
            judge_items.append(
                {
                    "raw_html": raw_htmls[idx],
                    "reading_mode": modes[idx],
                    "kind": kinds[idx],
                    "surrounding_context": ctx,
                    "spoken_text": text,
                }
            )

        sem_results = score_local_semantic_judge_batch(
            judge_items,
            judge_url=args.judge_url,
            judge_model=args.judge_model,
            max_workers=16,
            reward_version=args.reward_version,
        )
        rewards: list[float] = []
        for det, sem in zip(det_results, sem_results):
            np_s = det["numeric_parity_strict"].score
            hyg_s = det["tts_hygiene_strict"].score
            len_s = det["length_budget_tight"].score
            craft_s = det["narration_craft"].score
            sem_s = sem["reward"]
            comp = compute_composite_reward(
                numeric_parity=np_s,
                tts_hygiene=hyg_s,
                length_budget=len_s,
                narration_craft=craft_s,
                semantic_judge=sem_s,
                preset=args.reward_preset,
            )
            step_reward_buf["numeric_parity_strict"].append(np_s)
            step_reward_buf["tts_hygiene_strict"].append(hyg_s)
            step_reward_buf["length_budget_tight"].append(len_s)
            step_reward_buf["narration_craft"].append(craft_s)
            step_reward_buf["local_semantic_judge"].append(sem_s)
            step_reward_buf["composite"].append(comp)
            rewards.append(comp)
        return rewards

    config_summary = (
        f"init={args.init_mode} train={args.train_mode}"
        f"(r={args.lora_r},a={args.lora_alpha})" if args.train_mode == "lora" else f"init={args.init_mode} train=selective-linear(150)"
    ) + f" lr={args.learning_rate} beta={args.beta} temp={args.temperature} G={args.num_generations} ep={args.num_train_epochs} reward={args.reward_preset}"

    pushed_milestones: list[dict[str, Any]] = []
    exported_branches: set[str] = set()
    state_flags: dict[str, Any] = {
        "stopped_by_time_budget": False,
        "last_step_t": time.time(),
        "start_t": time.time(),
        "zero_judge_streak": 0,
    }

    def _export_and_push_milestone(active_model: Any, milestone: str, branch: str, *, also_main: bool) -> dict[str, Any]:
        if branch in exported_branches:
            return {}
        t0 = time.time()
        print(f"[export] Starting milestone={milestone} branch={branch}...", flush=True)
        weights_f32 = extract_150_linear_weights_f32(active_model, train_mode=args.train_mode)
        out_dir = args.export_root / f"{args.run_id}_{branch}"
        metadata = {
            "run_id": args.run_id,
            "repo_name": args.repo_name,
            "codename": args.codename,
            "seed": args.seed,
            "init_mode": args.init_mode,
            "train_mode": args.train_mode,
            "reward_preset": args.reward_preset,
            "milestone": milestone,
            "branch": branch,
            "config_summary": config_summary,
            "learning_rate": args.learning_rate,
            "beta": args.beta,
            "temperature": args.temperature,
            "num_generations": args.num_generations,
            "lora_r": args.lora_r if args.train_mode == "lora" else None,
            "lora_alpha": args.lora_alpha if args.train_mode == "lora" else None,
        }
        manifest = export_dual_format_bundle(
            trained_weights_f32=weights_f32,
            export_dir=out_dir,
            base_model_dir=args.base_model_dir,
            opt_template_dir=args.opt_template_dir,
            metadata=metadata,
            run_smoke=True,
        )
        del weights_f32
        gc.collect()
        if args.save_adapter_dir is not None and args.train_mode == "lora":
            adapter_dest = args.save_adapter_dir / branch
            adapter_dest.mkdir(parents=True, exist_ok=True)
            active_model.save_pretrained(str(adapter_dest))
            print(f"[adapter] Saved PEFT adapter to {adapter_dest}", flush=True)
        push_info: dict[str, Any] | None = None
        if not args.no_push:
            push_info = push_checkpoint_to_hub(
                export_dir=out_dir,
                repo_name=args.repo_name,
                branch=branch,
                commit_message=f"[GRPO] {args.run_id} ({args.codename}, seed={args.seed}) {milestone}",
                also_update_main=also_main,
            )
            print(f"[push] {milestone} -> {push_info}", flush=True)
        record = {
            "milestone": milestone,
            "branch": branch,
            "export_dir": str(out_dir),
            "elapsed_s": round(time.time() - t0, 1),
            "browser_onnx_bundle_mb": manifest["browser_onnx_bundle_mb"],
            "safetensors_mb": manifest["safetensors"]["size_mb"],
            "min_merged_cos_sim": manifest["min_merged_cos_sim"],
            "push": push_info,
        }
        pushed_milestones.append(record)
        exported_branches.add(branch)
        return record

    class IncrementalExportPushCallback(TrainerCallback):
        def on_train_begin(self, t_args: Any, t_state: Any, control: Any, **kw: Any) -> None:
            del t_args, t_state, control, kw
            state_flags["start_t"] = time.time()
            state_flags["last_step_t"] = time.time()

        def on_log(self, t_args: Any, t_state: Any, control: Any, logs: dict[str, Any] | None = None, **kw: Any) -> None:
            del t_args, control, kw
            if not logs:
                return
            comp_means: dict[str, float] = {}
            for k, vals in step_reward_buf.items():
                if vals:
                    comp_means[f"rew/{k}"] = round(sum(vals) / len(vals), 4)
                    vals.clear()
            now = time.time()
            row = {
                "step": int(t_state.global_step),
                "elapsed_s": round(now - state_flags["start_t"], 1),
                **{k: round(float(v), 5) for k, v in logs.items() if isinstance(v, (int, float)) and not isinstance(v, bool)},
                **comp_means,
            }
            with metrics_jsonl.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")
            print("[step] " + json.dumps(row), flush=True)
            if "rew/local_semantic_judge" in comp_means:
                if comp_means["rew/local_semantic_judge"] == 0.0:
                    state_flags["zero_judge_streak"] = int(state_flags["zero_judge_streak"]) + 1
                    if state_flags["zero_judge_streak"] >= 2:
                        raise RuntimeError(
                            "Local vLLM judge returned 0.0 for 2 consecutive steps — aborting cleanly to protect GPU budget."
                        )
                else:
                    state_flags["zero_judge_streak"] = 0

        def on_step_end(self, t_args: Any, t_state: Any, control: Any, model: Any = None, **kw: Any) -> None:
            del t_args, kw
            step = int(t_state.global_step)
            elapsed_min = (time.time() - state_flags["start_t"]) / 60.0
            if args.smoke:
                return
            if args.push_mid_epoch and step == steps_per_epoch // 2 and step >= 20:
                _export_and_push_milestone(model, f"step-{step}", "step-mid", also_main=False)
            elif step == steps_per_epoch and args.num_train_epochs >= 2:
                _export_and_push_milestone(model, f"epoch-1 (step {step})", "epoch-1", also_main=True)
            if elapsed_min >= args.time_budget_min:
                print(f"[time-budget] Hit {elapsed_min:.1f}m >= {args.time_budget_min:.1f}m at step {step}; stopping cleanly.", flush=True)
                state_flags["stopped_by_time_budget"] = True
                control.should_training_stop = True

    grpo_kwargs: dict[str, Any] = {
        "output_dir": f"/work/tmp_trainer/{args.run_id}",
        "use_vllm": False,
        "num_generations": args.num_generations,
        "per_device_train_batch_size": args.per_device_train_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "learning_rate": args.learning_rate,
        "lr_scheduler_type": "cosine",
        "warmup_ratio": 0.05,
        "beta": args.beta,
        "temperature": args.temperature,
        "max_completion_length": args.max_completion_length,
        "num_train_epochs": args.num_train_epochs,
        "max_steps": args.max_steps,
        "logging_steps": 1,
        "save_strategy": "no",
        "report_to": "none",
        "bf16": True,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "seed": args.seed,
        "data_seed": args.seed,
        "shuffle_dataset": True,
        "max_grad_norm": 1.0,
        "chat_template_kwargs": {"enable_thinking": False},
        "eos_token_id": STOP_TOKEN_IDS,
    }
    grpo_cfg = GRPOConfig(**_filter_kwargs(GRPOConfig, grpo_kwargs))
    trainer_kwargs = _filter_kwargs(
        GRPOTrainer,
        {
            "model": model,
            "reward_funcs": [domvox_composite_reward],
            "train_dataset": train_ds,
            "processing_class": tokenizer,
            "args": grpo_cfg,
            "callbacks": [IncrementalExportPushCallback()],
        },
    )
    trainer = GRPOTrainer(**trainer_kwargs)
    trainer.train()

    final_step = int(trainer.state.global_step)
    if args.smoke:
        _export_and_push_milestone(trainer.model, f"smoke (step {final_step})", "smoke-check", also_main=False)
    else:
        final_branch = f"epoch-{args.num_train_epochs}" if not state_flags["stopped_by_time_budget"] else f"stopped-s{final_step}"
        _export_and_push_milestone(
            trainer.model,
            f"{final_branch} (step {final_step})",
            final_branch,
            also_main=True,
        )

    summary = {
        "run_id": args.run_id,
        "repo_name": args.repo_name,
        "codename": args.codename,
        "seed": args.seed,
        "config_summary": config_summary,
        "steps_completed": final_step,
        "steps_per_epoch": steps_per_epoch,
        "stopped_by_time_budget": state_flags["stopped_by_time_budget"],
        "total_minutes": round((time.time() - state_flags["start_t"]) / 60.0, 2),
        "milestones": pushed_milestones,
    }
    manifest_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("DOMVOX_GRPO_SUMMARY_JSON=" + json.dumps(summary, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
