"""Parallel Stage-2 GRPO trainer, CPU q4 evaluator, v2 judge triage & JS smoke on Modal.

Credential isolation:
- Uses ONLY Modal Secret `domvox-hf-hub` (`HF_HUB_TOKEN`). Never reads `HF_TOKEN`, never uploads `.env`.
- Co-resident local vLLM judge runs with `env -u HF_TOKEN -u HF_HUB_TOKEN` (zero tokens in server env).
- Explicit `timeout` on every `@app.function`.
- Never modifies Round-1 repos, `Sor0ush/domvox-qwen3.5-0.8b-onnx`, or `Sor0ush/domvox-traces`.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

import modal

if modal.is_local():
    _REPO_ROOT = str(Path(__file__).resolve().parents[2])
    if _REPO_ROOT not in sys.path:
        sys.path.insert(0, _REPO_ROOT)

APP_NAME = "domvox-grpo-modal"
VOLUME_NAME = "domvox-vol"
VOLUME_MOUNT = "/vol"
GRPO_DATA_DIR = f"{VOLUME_MOUNT}/grpo_data"
GRPO_MODELS_DIR = f"{VOLUME_MOUNT}/grpo_models"
GRPO_LOGS_DIR = f"{VOLUME_MOUNT}/grpo_logs"
GRPO_CKPTS_DIR = f"{VOLUME_MOUNT}/grpo_checkpoints"
HF_HUB_SECRET_NAME = os.environ.get("DOMVOX_MODAL_HF_SECRET", "domvox-hf-hub")

DEFAULT_BASE_REPO = "Qwen/Qwen3.5-0.8B"
DEFAULT_OPT_REPO = "onnx-community/Qwen3.5-0.8B-ONNX-OPT"
DEFAULT_JUDGE_REPO = "Qwen/Qwen2.5-14B-Instruct"
DEFAULT_SFT_REPO = "Sor0ush/domvox-qwen3.5-0.8b-onnx"
DEFAULT_R1_REPO = "Sor0ush/domvox-qwen3.5-0.8b-grpo-sft-r1"
DEFAULT_R2_REPO = "Sor0ush/domvox-qwen3.5-0.8b-grpo-sft-r2"

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)
hf_hub_secret = modal.Secret.from_name(HF_HUB_SECRET_NAME, required_keys=["HF_HUB_TOKEN"])

grpo_gpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "trl[vllm]==1.20.0",
        "vllm==0.35.0",
        "transformers==5.25.1",
        "datasets==5.2.0",
        "trackio==0.47.0",
        "flash-linear-attention==0.6.2",
        "peft>=0.15.0",
        "accelerate>=1.4.0",
        "huggingface-hub>=0.34.0",
        "safetensors>=0.5.0",
        "onnx>=1.17.0",
        "onnx_ir>=0.1.0",
        "onnxruntime>=1.32.0",
        "openai>=1.60.0",
        "pydantic>=2.10.0",
        "numpy>=2.0.0",
        "sentencepiece>=0.2.0",
        "protobuf>=4.25.0",
        "jinja2>=3.1.0",
    )
    .env(
        {
            "TOKENIZERS_PARALLELISM": "false",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "TRL_EXPERIMENTAL_SILENCE": "1",
            "VLLM_USE_FLASHINFER_SAMPLER": "0",
            "VLLM_USE_DEEP_GEMM": "0",
            "LOGNAME": "domvox",
        }
    )
    .add_local_python_source("contracts", "packages")
)

cpu_eval_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "onnxruntime>=1.32.0",
        "transformers==5.25.1",
        "huggingface-hub>=0.34.0",
        "numpy>=2.0.0",
        "pydantic>=2.10.0",
        "sentencepiece>=0.2.0",
        "protobuf>=4.25.0",
        "jinja2>=3.1.0",
    )
    .env(
        {
            "TOKENIZERS_PARALLELISM": "false",
            "LOGNAME": "domvox",
        }
    )
    .add_local_python_source("contracts", "packages")
)

js_smoke_image = modal.Image.from_registry("node:22-slim", add_python="3.12").run_commands(
    "mkdir -p /js_smoke && cd /js_smoke && npm init -y >/dev/null 2>&1 "
    "&& npm install --no-audit --no-fund @huggingface/transformers@4.3.2 >/dev/null 2>&1"
)


def _sanitized_env(*, keep_hub_token: bool) -> dict[str, str]:
    env = dict(os.environ)
    for bad in ("HF_TOKEN", "TEACHER_API_KEY", "OPENAI_API_KEY", "JUDGE_API_KEY"):
        env.pop(bad, None)
    if not keep_hub_token:
        env.pop("HF_HUB_TOKEN", None)
    return env


def _start_local_vllm_judge(gpu_mem_util: float, port: int = 8100) -> subprocess.Popen[bytes]:
    judge_dir = f"{GRPO_MODELS_DIR}/qwen25-14b-judge"
    env = _sanitized_env(keep_hub_token=False)
    env["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    env["VLLM_USE_DEEP_GEMM"] = "0"
    log_path = Path("/tmp/vllm_judge.log")
    cmd = [
        "vllm",
        "serve",
        judge_dir,
        "--served-model-name",
        DEFAULT_JUDGE_REPO,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--dtype",
        "bfloat16",
        "--gpu-memory-utilization",
        str(gpu_mem_util),
        "--max-model-len",
        "3072",
        "--max-num-seqs",
        "64",
    ]
    # Redirect to a real file (never an undrained PIPE) to avoid the 64 KB buffer deadlock.
    with log_path.open("wb") as log_fh:
        proc = subprocess.Popen(cmd, env=env, stdout=log_fh, stderr=subprocess.STDOUT)
    health_url = f"http://127.0.0.1:{port}/health"
    for attempt in range(1, 121):
        if proc.poll() is not None:
            out = log_path.read_text(encoding="utf-8", errors="replace")[-4000:] if log_path.is_file() else ""
            raise RuntimeError(f"vLLM judge exited early (rc={proc.returncode}):\n{out}")
        try:
            with urllib.request.urlopen(health_url, timeout=2) as resp:
                if resp.status == 200:
                    print(f"[vllm] Judge ready on port {port} (attempt {attempt})", flush=True)
                    return proc
        except Exception:
            pass
        time.sleep(3)
    proc.terminate()
    out = log_path.read_text(encoding="utf-8", errors="replace")[-4000:] if log_path.is_file() else ""
    raise RuntimeError(f"vLLM judge did not become healthy on port {port} within 360s:\n{out}")


def _stop_proc(proc: subprocess.Popen[bytes] | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        proc.kill()


@app.function(
    image=cpu_eval_image,
    cpu=8,
    memory=16384,
    timeout=1800,
    secrets=[hf_hub_secret],
    volumes={VOLUME_MOUNT: volume},
)
def prewarm_assets(pool_jsonl: str, calib_jsonl: str, test_jsonl: str) -> dict[str, Any]:
    """Upload Stage-2 data and cache all shared models on `domvox-vol` once."""
    os.environ.pop("HF_TOKEN", None)
    token = os.environ.get("HF_HUB_TOKEN", "").strip()
    if not token:
        raise ValueError("HF_HUB_TOKEN is missing from Modal secret.")

    from huggingface_hub import snapshot_download

    data_dir = Path(GRPO_DATA_DIR)
    models_dir = Path(GRPO_MODELS_DIR)
    data_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    (data_dir / "grpo_stage2_pool.jsonl").write_text(pool_jsonl, encoding="utf-8")
    (data_dir / "t14_calibration_items.jsonl").write_text(calib_jsonl, encoding="utf-8")
    (data_dir / "test.jsonl").write_text(test_jsonl, encoding="utf-8")
    print("[prewarm] Uploaded data JSONL files.", flush=True)

    dl_specs: list[tuple[str, str, str, list[str]]] = [
        ("qwen35-0.8b-base", DEFAULT_BASE_REPO, "main", ["*.json", "*.jinja", "*.txt", "*.safetensors"]),
        (
            "qwen35-0.8b-opt",
            DEFAULT_OPT_REPO,
            "main",
            [
                "config.json",
                "generation_config.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "chat_template.jinja",
                "preprocessor_config.json",
                "video_preprocessor_config.json",
                "onnx/embed_tokens_q4.onnx",
                "onnx/embed_tokens_q4.onnx_data",
                "onnx/decoder_model_merged_q4.onnx",
                "onnx/decoder_model_merged_q4.onnx_data",
            ],
        ),
        ("qwen25-14b-judge", DEFAULT_JUDGE_REPO, "main", ["*.json", "*.txt", "*.safetensors", "*.jinja"]),
        ("r1_main", DEFAULT_R1_REPO, "main", ["*.json", "*.jinja", "*.txt", "model.safetensors"]),
        ("r2_main", DEFAULT_R2_REPO, "main", ["*.json", "*.jinja", "*.txt", "model.safetensors"]),
    ]
    for folder, repo_id, rev, patterns in dl_specs:
        dest = models_dir / folder
        if (dest / ".ok").is_file():
            print(f"[prewarm] Cached {folder} already present.", flush=True)
            continue
        dest.mkdir(parents=True, exist_ok=True)
        print(f"[prewarm] Downloading {repo_id}@{rev} -> {dest}", flush=True)
        snapshot_download(
            repo_id=repo_id,
            revision=rev,
            local_dir=str(dest),
            token=token,
            allow_patterns=patterns,
        )
        (dest / ".ok").write_text("ok\n", encoding="utf-8")

    # Note: SFT BF16 text merge is prepared on the GPU container if absent (requires torch+peft),
    # or pre-cached here only if already present.
    volume.commit()
    return {
        "data_files": sorted(p.name for p in data_dir.iterdir()),
        "models": sorted(p.name for p in models_dir.iterdir()),
    }


@app.function(
    image=grpo_gpu_image,
    gpu="A100-80GB",
    cpu=4,
    memory=32768,
    timeout=7200,
    secrets=[hf_hub_secret],
    volumes={VOLUME_MOUNT: volume},
)
def run_grpo_gpu_job(job_cfg: dict[str, Any]) -> dict[str, Any]:
    """Run T-14 v2 calibration (optional) + GRPO training + dual-format Hub push on Modal A100-80GB."""
    os.environ.pop("HF_TOKEN", None)
    volume.reload()

    run_id = str(job_cfg["run_id"])
    log_dir = Path(GRPO_LOGS_DIR) / run_id
    ckpt_dir = Path(GRPO_CKPTS_DIR) / run_id
    export_root = Path("/tmp/exports") / run_id
    log_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    export_root.mkdir(parents=True, exist_ok=True)

    judge_proc: subprocess.Popen[bytes] | None = None
    try:
        judge_proc = _start_local_vllm_judge(gpu_mem_util=0.42, port=8100)
        py_env = _sanitized_env(keep_hub_token=True)
        py_env["PYTHONPATH"] = "/root"

        calib_report: dict[str, Any] | None = None
        if job_cfg.get("calibrate_first"):
            cal_cmd = [
                sys.executable,
                "-m",
                "packages.grpo.train_grpo_lor",
                "--pkg-root",
                "/root",
                "--calibrate-only",
                "--calib-path",
                f"{GRPO_DATA_DIR}/t14_calibration_items.jsonl",
                "--calib-gate",
                str(job_cfg.get("calib_gate", 0.85)),
                "--judge-url",
                "http://127.0.0.1:8100/v1",
                "--judge-model",
                DEFAULT_JUDGE_REPO,
                "--reward-version",
                str(job_cfg.get("reward_version", "v2")),
            ]
            cal_res = subprocess.run(cal_cmd, env=py_env, capture_output=True, text=True)
            print(cal_res.stdout, flush=True)
            if cal_res.stderr:
                print(cal_res.stderr[-2000:], flush=True)
            for line in cal_res.stdout.splitlines():
                if line.startswith("CALIBRATION_JSON="):
                    calib_report = json.loads(line.split("=", 1)[1])
            if cal_res.returncode != 0:
                raise RuntimeError(f"T-14 v2 Judge calibration failed (rc={cal_res.returncode}): {calib_report}")

        cmd = [
            sys.executable,
            "-m",
            "packages.grpo.train_grpo_lor",
            "--pkg-root",
            "/root",
            "--run-id",
            run_id,
            "--codename",
            str(job_cfg["codename"]),
            "--repo-name",
            str(job_cfg["repo_name"]),
            "--seed",
            str(job_cfg["seed"]),
            "--init-mode",
            str(job_cfg["init_mode"]),
            "--train-mode",
            str(job_cfg.get("train_mode", "lora")),
            "--reward-preset",
            str(job_cfg.get("reward_preset", "v2_balanced")),
            "--reward-version",
            str(job_cfg.get("reward_version", "v2")),
            "--lora-r",
            str(job_cfg.get("lora_r", 16)),
            "--lora-alpha",
            str(job_cfg.get("lora_alpha", 32)),
            "--learning-rate",
            str(job_cfg.get("learning_rate", 6e-6)),
            "--beta",
            str(job_cfg.get("beta", 0.05)),
            "--temperature",
            str(job_cfg.get("temperature", 0.75)),
            "--num-generations",
            str(job_cfg.get("num_generations", 8)),
            "--per-device-train-batch-size",
            str(job_cfg.get("per_device_train_batch_size", 16)),
            "--gradient-accumulation-steps",
            str(job_cfg.get("gradient_accumulation_steps", 4)),
            "--max-completion-length",
            str(job_cfg.get("max_completion_length", 512)),
            "--num-train-epochs",
            str(job_cfg.get("num_train_epochs", 2)),
            "--max-steps",
            str(job_cfg.get("max_steps", -1)),
            "--time-budget-min",
            str(job_cfg.get("time_budget_min", 78)),
            "--pool-path",
            f"{GRPO_DATA_DIR}/grpo_stage2_pool.jsonl",
            "--base-model-dir",
            f"{GRPO_MODELS_DIR}/qwen35-0.8b-base",
            "--opt-template-dir",
            f"{GRPO_MODELS_DIR}/qwen35-0.8b-opt",
            "--sft-merged-dir",
            f"{GRPO_MODELS_DIR}/sft_merged_text",
            "--judge-url",
            "http://127.0.0.1:8100/v1",
            "--judge-model",
            DEFAULT_JUDGE_REPO,
            "--export-root",
            str(export_root),
            "--log-dir",
            str(log_dir),
            "--save-adapter-dir",
            str(ckpt_dir),
        ]
        if job_cfg.get("init_model_dir"):
            cmd.extend(["--init-model-dir", str(job_cfg["init_model_dir"])])
        if job_cfg.get("push_mid_epoch"):
            cmd.append("--push-mid-epoch")
        if job_cfg.get("smoke"):
            cmd.append("--smoke")
        if job_cfg.get("no_push"):
            cmd.append("--no-push")

        print(f"[modal-grpo] Launching {run_id}: {' '.join(cmd)}", flush=True)
        proc = subprocess.Popen(cmd, env=py_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        summary_obj: dict[str, Any] = {}
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            if line.startswith("DOMVOX_GRPO_SUMMARY_JSON="):
                summary_obj = json.loads(line.split("=", 1)[1])
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"train_grpo_lor.py failed for {run_id} (rc={rc})")

        if calib_report is not None:
            summary_obj["calibration"] = calib_report
        shutil.rmtree(export_root, ignore_errors=True)
        volume.commit()
        return summary_obj
    finally:
        _stop_proc(judge_proc)
        shutil.rmtree(export_root, ignore_errors=True)


@app.function(
    image=cpu_eval_image,
    cpu=16,
    memory=32768,
    timeout=1800,
    secrets=[hf_hub_secret],
    volumes={VOLUME_MOUNT: volume},
)
def eval_q4_onnx_cpu(arm_id: str, hf_repo: str, hf_revision: str) -> dict[str, Any]:
    """Evaluate one pushed q4 ONNX checkpoint on 185 test rows using Modal CPU."""
    os.environ.pop("HF_TOKEN", None)
    volume.reload()
    py_env = _sanitized_env(keep_hub_token=True)
    py_env["PYTHONPATH"] = "/root"
    out_dir = Path("/tmp/eval_out")
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "packages.grpo.eval_q4_onnx",
        "--pkg-root",
        "/root",
        "--hf-repo",
        hf_repo,
        "--hf-revision",
        hf_revision,
        "--arm-id",
        arm_id,
        "--test-path",
        f"{GRPO_DATA_DIR}/test.jsonl",
        "--out-dir",
        str(out_dir),
        "--cache-dir",
        "/tmp/eval_cache",
        "--cleanup-cache",
        "--workers",
        "4",
        "--intra-threads",
        "4",
    ]
    res = subprocess.run(cmd, env=py_env, capture_output=True, text=True)
    print(res.stdout, flush=True)
    if res.stderr:
        print(res.stderr[-2000:], flush=True)
    if res.returncode != 0:
        raise RuntimeError(f"eval_q4_onnx failed for {arm_id} (rc={res.returncode})")
    summary = json.loads((out_dir / f"{arm_id}_local_summary.json").read_text(encoding="utf-8"))
    preds_jsonl = (out_dir / f"{arm_id}_preds.jsonl").read_text(encoding="utf-8")
    return {"arm_id": arm_id, "summary": summary, "preds_jsonl": preds_jsonl}


@app.function(
    image=grpo_gpu_image,
    gpu="A100-80GB",
    cpu=4,
    memory=32768,
    timeout=1800,
    secrets=[hf_hub_secret],
    volumes={VOLUME_MOUNT: volume},
)
def score_local_judge_gpu(
    preds_by_arm: dict[str, str],
    reward_version: str = "v2",
) -> dict[str, Any]:
    """Score all Stage-2 arms (+ r1-stopped-s195 baseline) via local vLLM 14B v2 Judge."""
    os.environ.pop("HF_TOKEN", None)
    volume.reload()
    if "/root" not in sys.path:
        sys.path.insert(0, "/root")

    from packages.grpo.train_grpo_lor import _import_grpo_rewards_and_verifiers

    _import_grpo_rewards_and_verifiers("/root")
    from packages.eval_pipeline.html_parser import inspect_html_structure
    from packages.eval_pipeline.verifiers import run_deterministic_verifiers
    from packages.grpo.rewards import (
        score_local_semantic_judge_batch,
        score_narration_craft,
        score_numeric_parity_strict,
    )

    test_rows = [
        json.loads(line)
        for line in Path(f"{GRPO_DATA_DIR}/test.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    test_by_id = {r["row_id"]: r for r in test_rows}

    judge_proc: subprocess.Popen[bytes] | None = None
    try:
        judge_proc = _start_local_vllm_judge(gpu_mem_util=0.85, port=8100)
        results: dict[str, Any] = {}
        for arm_id, preds_text in preds_by_arm.items():
            preds = [json.loads(line) for line in preds_text.splitlines() if line.strip()]
            judge_items: list[dict[str, Any]] = []
            det_flags: list[bool] = []
            np_flags: list[bool] = []
            craft_flags: list[bool] = []
            for pred in preds:
                row = test_by_id[pred["row_id"]]
                rc = None
                if row["block_kind"] == "table":
                    rc = inspect_html_structure(row["raw_html"], kind="table", reading_mode=row["reading_mode"]).get("row_count")
                checks = run_deterministic_verifiers(
                    row["raw_html"],
                    pred["spoken_text"],
                    reading_mode=row["reading_mode"],
                    kind=row["block_kind"],
                    row_count=rc,
                )
                det_flags.append(bool(checks.all_passed))
                np_flags.append(
                    score_numeric_parity_strict(
                        row["raw_html"],
                        pred["spoken_text"],
                        reading_mode=row["reading_mode"],
                        row_count=rc,
                        surrounding_context=row.get("surrounding_context"),
                    ).passed
                )
                craft_flags.append(
                    score_narration_craft(
                        row["raw_html"],
                        pred["spoken_text"],
                        reading_mode=row["reading_mode"],
                        kind=row["block_kind"],
                        surrounding_context=row.get("surrounding_context"),
                        reward_version=reward_version,
                    ).passed
                )
                judge_items.append(
                    {
                        "raw_html": row["raw_html"],
                        "reading_mode": row["reading_mode"],
                        "kind": row["block_kind"],
                        "surrounding_context": row.get("surrounding_context") or {},
                        "spoken_text": pred["spoken_text"],
                    }
                )
            jres = score_local_semantic_judge_batch(
                judge_items,
                judge_url="http://127.0.0.1:8100/v1",
                judge_model=DEFAULT_JUDGE_REPO,
                max_workers=32,
                reward_version=reward_version,
            )
            n = len(preds)
            j_pass = [bool(x["passed"]) for x in jres]
            both = [d and j for d, j in zip(det_flags, j_pass)]
            results[arm_id] = {
                "arm_id": arm_id,
                "item_count": n,
                "numeric_parity_strict_rate": round(sum(np_flags) / n, 4),
                "det_all_passed_rate": round(sum(det_flags) / n, 4),
                "narration_craft_v2_rate": round(sum(craft_flags) / n, 4),
                "local_judge_v2_pass_rate": round(sum(j_pass) / n, 4),
                "local_judge_v2_mean_reward": round(sum(x["reward"] for x in jres) / n, 4),
                "det_plus_local_judge_v2_both_rate": round(sum(both) / n, 4),
            }
            print(f"[triage] {arm_id}: {results[arm_id]}", flush=True)
        return results
    finally:
        _stop_proc(judge_proc)


@app.function(
    image=js_smoke_image,
    cpu=4,
    memory=8192,
    timeout=600,
)
def js_smoke_public_cpu(model_id: str) -> dict[str, Any]:
    """Run public @huggingface/transformers@4.3.2 q4 smoke test on Modal CPU (no HF token)."""
    script = f"""
import {{ AutoTokenizer, AutoModelForCausalLM, env }} from "@huggingface/transformers";
env.allowLocalModels = false;
const modelId = {json.dumps(model_id)};
const t0 = Date.now();
const tokenizer = await AutoTokenizer.from_pretrained(modelId);
const model = await AutoModelForCausalLM.from_pretrained(modelId, {{ dtype: "q4", device: "cpu" }});
const messages = [
  {{ role: "system", content: "You convert HTML tables and math into natural, concise, TTS-friendly spoken prose without markdown or LaTeX." }},
  {{ role: "user", content: 'Reading mode: detailed\\nBlock kind: table\\nSurrounding context: {{"document_title":"Cloud Pricing","heading_path":["Plans"]}}\\n\\nSource HTML:\\n<table><tr><th>Plan</th><th>Price</th></tr><tr><td>Starter</td><td>$0</td></tr><tr><td>Growth</td><td>$29</td></tr></table>' }},
];
const prompt = tokenizer.apply_chat_template(messages, {{ tokenize: false, add_generation_prompt: true, enable_thinking: false }});
const inputs = await tokenizer(prompt, {{ add_special_tokens: false }});
const out = await model.generate({{ ...inputs, max_new_tokens: 96, do_sample: false }});
const genTokens = out.slice(null, [inputs.input_ids.dims[1], null]);
const text = tokenizer.batch_decode(genTokens, {{ skip_special_tokens: true }})[0];
console.log("JS_SMOKE_OK=" + JSON.stringify({{ modelId, elapsed_ms: Date.now() - t0, tokens: genTokens.dims[1], text: text.trim() }}));
"""
    with tempfile.NamedTemporaryFile("w", suffix=".mjs", dir="/js_smoke", delete=False) as fh:
        fh.write(script)
        mjs_path = fh.name
    try:
        res = subprocess.run(["node", mjs_path], cwd="/js_smoke", capture_output=True, text=True, env=_sanitized_env(keep_hub_token=False))
        print(res.stdout, flush=True)
        if res.stderr:
            print(res.stderr[-2000:], flush=True)
        if res.returncode != 0:
            raise RuntimeError(f"js_smoke failed (rc={res.returncode})")
        for line in res.stdout.splitlines():
            if line.startswith("JS_SMOKE_OK="):
                return json.loads(line.split("=", 1)[1])
        raise RuntimeError("Missing JS_SMOKE_OK output line.")
    finally:
        Path(mjs_path).unlink(missing_ok=True)


def _stage2_job_specs(seeds_path: Path) -> list[dict[str, Any]]:
    runs = json.loads(seeds_path.read_text(encoding="utf-8"))["runs"]
    return [
        {
            "run_id": "grpo-s2-r1-cont",
            "codename": runs["grpo-s2-r1-cont"]["codename"],
            "repo_name": runs["grpo-s2-r1-cont"]["repo_name"],
            "seed": runs["grpo-s2-r1-cont"]["seed"],
            "init_mode": "hf-repo",
            "init_model_dir": f"{GRPO_MODELS_DIR}/r1_main",
            "train_mode": "lora",
            "lora_r": 16,
            "lora_alpha": 32,
            "learning_rate": 6e-6,
            "beta": 0.05,
            "temperature": 0.75,
            "reward_preset": "v2_balanced",
            "reward_version": "v2",
            "num_train_epochs": 1,
            "time_budget_min": 70,
            "push_mid_epoch": True,
        },
        {
            "run_id": "grpo-s2-r1-explore",
            "codename": runs["grpo-s2-r1-explore"]["codename"],
            "repo_name": runs["grpo-s2-r1-explore"]["repo_name"],
            "seed": runs["grpo-s2-r1-explore"]["seed"],
            "init_mode": "hf-repo",
            "init_model_dir": f"{GRPO_MODELS_DIR}/r1_main",
            "train_mode": "lora",
            "lora_r": 32,
            "lora_alpha": 64,
            "learning_rate": 1e-5,
            "beta": 0.03,
            "temperature": 0.85,
            "reward_preset": "v2_clarity",
            "reward_version": "v2",
            "num_train_epochs": 1,
            "time_budget_min": 70,
            "push_mid_epoch": True,
        },
        {
            "run_id": "grpo-s2-sft-v2",
            "codename": runs["grpo-s2-sft-v2"]["codename"],
            "repo_name": runs["grpo-s2-sft-v2"]["repo_name"],
            "seed": runs["grpo-s2-sft-v2"]["seed"],
            "init_mode": "sft",
            "train_mode": "lora",
            "lora_r": 24,
            "lora_alpha": 48,
            "learning_rate": 1.5e-5,
            "beta": 0.04,
            "temperature": 0.80,
            "reward_preset": "v2_balanced",
            "reward_version": "v2",
            "num_train_epochs": 2,
            "time_budget_min": 95,
            "push_mid_epoch": False,
        },
    ]


@app.local_entrypoint()
def main(
    mode: str = "prewarm",
    model_id: str = DEFAULT_R1_REPO,
    summaries_path: str = "artifacts/grpo/logs/stage2_summaries.json",
) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    seeds_path = repo_root / "artifacts" / "grpo" / "seeds_registry.json"
    eval_dir = repo_root / "artifacts" / "grpo" / "eval_out"
    logs_dir = repo_root / "artifacts" / "grpo" / "logs"
    eval_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    if mode == "prewarm":
        res = prewarm_assets.remote(
            (repo_root / "artifacts" / "grpo" / "grpo_stage2_pool.jsonl").read_text(encoding="utf-8"),
            (repo_root / "artifacts" / "grpo" / "t14_calibration_items.jsonl").read_text(encoding="utf-8"),
            (repo_root / "artifacts" / "dataset_export" / "data" / "test.jsonl").read_text(encoding="utf-8"),
        )
        print(json.dumps(res, indent=2))
        return

    if mode == "smoke":
        spec = dict(_stage2_job_specs(seeds_path)[0])
        spec.update(
            {
                "calibrate_first": True,
                "calib_gate": 0.85,
                "smoke": True,
                "max_steps": 5,
                "num_train_epochs": 1,
                "time_budget_min": 15,
            }
        )
        res = run_grpo_gpu_job.remote(spec)
        (logs_dir / "stage2_smoke_summary.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(res, indent=2))
        return

    if mode == "train-parallel":
        specs = _stage2_job_specs(seeds_path)
        handles = [run_grpo_gpu_job.spawn(spec) for spec in specs]
        summaries = [h.get() for h in handles]
        out_p = repo_root / summaries_path
        out_p.write_text(json.dumps(summaries, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps({"saved": str(out_p), "runs": [s["run_id"] for s in summaries]}, indent=2))
        return

    if mode == "triage-partial":
        partial_specs = [
            ("grpo-s2-r1-cont-partial-s20", "Sor0ush/domvox-qwen3.5-0.8b-grpo-s2-r1-cont", "stopped-s20"),
            ("grpo-s2-r2-cont-partial-s19", "Sor0ush/domvox-qwen3.5-0.8b-grpo-s2-r2-cont", "stopped-s19"),
            ("grpo-s2-sft-v2-partial-s20", "Sor0ush/domvox-qwen3.5-0.8b-grpo-s2-sft-v2", "stopped-s20"),
        ]
        print(f"[triage-partial] Checking {len(partial_specs)} partial Stage-2 checkpoints...", flush=True)
        missing_specs = [
            (arm, repo, br)
            for arm, repo, br in partial_specs
            if not (eval_dir / f"{arm}_preds.jsonl").is_file()
        ]
        preds_for_triage: dict[str, str] = {}
        for arm, _, _ in partial_specs:
            p_path = eval_dir / f"{arm}_preds.jsonl"
            if p_path.is_file():
                preds_for_triage[arm] = p_path.read_text(encoding="utf-8")
        if missing_specs:
            handles = [eval_q4_onnx_cpu.spawn(arm, repo, br) for arm, repo, br in missing_specs]
            for h in handles:
                out = h.get()
                arm_id = out["arm_id"]
                (eval_dir / f"{arm_id}_local_summary.json").write_text(
                    json.dumps(out["summary"], indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )
                (eval_dir / f"{arm_id}_preds.jsonl").write_text(out["preds_jsonl"], encoding="utf-8")
                preds_for_triage[arm_id] = out["preds_jsonl"]
        r1_preds = eval_dir / "grpo-sft-r1-stopped-s195_preds.jsonl"
        if r1_preds.is_file():
            preds_for_triage["grpo-sft-r1-stopped-s195"] = r1_preds.read_text(encoding="utf-8")
        triage = score_local_judge_gpu.remote(preds_for_triage, reward_version="v2")
        ranked = sorted(
            triage.values(),
            key=lambda x: (
                x["det_plus_local_judge_v2_both_rate"],
                x["local_judge_v2_pass_rate"],
                x["det_all_passed_rate"],
                x["narration_craft_v2_rate"],
            ),
            reverse=True,
        )
        triage_out = repo_root / "artifacts" / "grpo" / "stage2_partial_triage.json"
        triage_out.write_text(
            json.dumps({"reward_version": "v2", "ranked": ranked, "by_arm": triage}, indent=2) + "\n",
            encoding="utf-8",
        )
        print(json.dumps({"triage_saved": str(triage_out), "ranked": ranked}, indent=2))
        return

    if mode == "eval-parallel":
        summaries = json.loads((repo_root / summaries_path).read_text(encoding="utf-8"))
        eval_tasks: list[tuple[str, str, str]] = []
        for s in summaries:
            rid = s["run_id"]
            repo = f"Sor0ush/{s['repo_name']}"
            milestones = s.get("milestones", [])
            for m in milestones:
                br = m["branch"]
                if br == "step-mid" and len(milestones) > 2:
                    continue
                suffix = "ep1" if br == "epoch-1" else ("ep2" if br == "epoch-2" else br)
                eval_tasks.append((f"{rid}-{suffix}", repo, br))
        print(f"[eval-parallel] Launching {len(eval_tasks)} parallel Modal CPU evals...", flush=True)
        handles = [eval_q4_onnx_cpu.spawn(arm, repo, br) for arm, repo, br in eval_tasks]
        preds_for_triage: dict[str, str] = {}
        for h in handles:
            out = h.get()
            arm_id = out["arm_id"]
            (eval_dir / f"{arm_id}_local_summary.json").write_text(
                json.dumps(out["summary"], indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            (eval_dir / f"{arm_id}_preds.jsonl").write_text(out["preds_jsonl"], encoding="utf-8")
            preds_for_triage[arm_id] = out["preds_jsonl"]

        # Include Round-1 champion baseline head-to-head on v2 Judge!
        r1_preds = eval_dir / "grpo-sft-r1-stopped-s195_preds.jsonl"
        if r1_preds.is_file():
            preds_for_triage["grpo-sft-r1-stopped-s195"] = r1_preds.read_text(encoding="utf-8")

        triage = score_local_judge_gpu.remote(preds_for_triage, reward_version="v2")
        ranked = sorted(
            triage.values(),
            key=lambda x: (
                x["det_plus_local_judge_v2_both_rate"],
                x["local_judge_v2_pass_rate"],
                x["det_all_passed_rate"],
                x["narration_craft_v2_rate"],
            ),
            reverse=True,
        )
        triage_out = repo_root / "artifacts" / "grpo" / "stage2_local_triage.json"
        triage_out.write_text(
            json.dumps({"reward_version": "v2", "ranked": ranked, "by_arm": triage}, indent=2) + "\n",
            encoding="utf-8",
        )
        print(json.dumps({"triage_saved": str(triage_out), "top3": ranked[:3]}, indent=2))
        return

    if mode == "js-smoke":
        res = js_smoke_public_cpu.remote(model_id)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return

    raise ValueError(f"Unknown mode: {mode!r}")
