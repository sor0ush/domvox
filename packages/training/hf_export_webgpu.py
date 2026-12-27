"""Credential-isolated Hugging Face Jobs launcher for T-20 WebGPU/WASM q4 export.

Routes all Hub/Jobs API calls through packages/eval_pipeline/clients.py::get_hub_api()
(HF_HUB_TOKEN only). Never reads HF_TOKEN and never logs secrets or private metadata.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from packages.eval_pipeline.clients import REPO_ROOT, get_hub_api, load_project_env
from packages.eval_pipeline.privacy import assert_file_is_pii_safe
from packages.training.hf_jobs import RESULT_PREFIX, parse_job_result_from_logs

HF_EXPORT_WEBGPU_WORKER_PATH = Path(__file__).resolve().parent / "hf_export_webgpu_worker.py"
VALID_EXPORT_FLAVORS = ("cpu-upgrade", "cpu-performance", "cpu-xl", "l4x1")
EXPECTED_REMOTE_Q4_FILES = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "onnx/embed_tokens_q4.onnx",
    "onnx/embed_tokens_q4.onnx_data",
    "onnx/decoder_model_merged_q4.onnx",
    "onnx/decoder_model_merged_q4.onnx_data",
)


def _save_json_atomic(payload: dict[str, Any], output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".hfexp_", suffix=".json", dir=str(output_path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
        assert_file_is_pii_safe(tmp_path)
        os.replace(tmp_path, output_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return output_path


def launch_webgpu_export_job(
    *,
    flavor: str = "cpu-xl",
    timeout_minutes: int = 30,
    base_model: str = "Qwen/Qwen3.5-0.8B",
    opt_template_repo: str = "onnx-community/Qwen3.5-0.8B-ONNX-OPT",
    model_repo_name: str = "domvox-qwen3.5-0.8b-onnx",
    adapter_revision: str = "lora-adapter",
    backup_branch: str = "ort-genai-q4f16",
    push_to_hub: bool = False,
    result_out: Path | None = None,
    hub_api_override: Any | None = None,
) -> dict[str, Any]:
    """Submit, wait for, parse logs from, and verify a remote HF Jobs q4 export run."""
    if flavor not in VALID_EXPORT_FLAVORS:
        raise ValueError(
            f"Unsupported flavor {flavor!r}; expected one of {VALID_EXPORT_FLAVORS}."
        )
    if timeout_minutes < 5:
        raise ValueError(f"timeout_minutes must be >= 5 (got {timeout_minutes}).")
    if not HF_EXPORT_WEBGPU_WORKER_PATH.is_file():
        raise FileNotFoundError(f"Worker script not found: {HF_EXPORT_WEBGPU_WORKER_PATH}")

    if hub_api_override is None:
        load_project_env()
        api = get_hub_api()
    else:
        api = hub_api_override

    hf_hub_token = os.environ.get("HF_HUB_TOKEN", "").strip()
    if not hf_hub_token:
        raise ValueError("Required environment variable 'HF_HUB_TOKEN' is missing or empty.")

    namespace = str(api.whoami().get("name", "")).strip()
    if not namespace:
        raise RuntimeError("Could not determine HF Hub namespace from get_hub_api().whoami().")

    script_args: list[str] = [
        "--base-model",
        base_model,
        "--opt-template-repo",
        opt_template_repo,
        "--model-repo-name",
        model_repo_name,
        "--adapter-revision",
        adapter_revision,
        "--backup-branch",
        backup_branch,
    ]
    if push_to_hub:
        script_args.append("--push-to-hub")

    job = api.run_uv_job(
        script=str(HF_EXPORT_WEBGPU_WORKER_PATH),
        script_args=script_args,
        python="3.12",
        flavor=flavor,
        timeout=f"{timeout_minutes}m",
        scheduling_timeout="20m",
        secrets={"HF_HUB_TOKEN": hf_hub_token},
        env={"TOKENIZERS_PARALLELISM": "false", "LOGNAME": "domvox"},
        name="domvox-t20-export-webgpu-q4",
        labels={
            "project": "domvox",
            "task": "t20-webgpu-q4-export",
            "mode": "push" if push_to_hub else "dry-run",
        },
    )
    print(
        f"Submitted HF Export Job id={job.id} flavor={flavor} timeout={timeout_minutes}m "
        f"target=<hf-user>/{model_repo_name} template={opt_template_repo}",
        flush=True,
    )

    final_job = api.wait_for_job(
        job_id=job.id,
        poll_interval=15.0,
        timeout=(timeout_minutes + 25) * 60,
    )
    stage = str(getattr(getattr(final_job, "status", None), "stage", "UNKNOWN"))
    status_message = getattr(getattr(final_job, "status", None), "message", None)
    parsed_result, log_lines = parse_job_result_from_logs(api.fetch_job_logs(job_id=job.id))

    if stage != "COMPLETED" or parsed_result is None:
        tail = "\n".join(log_lines[-80:])
        raise RuntimeError(
            f"HF Export Job {job.id} ended with stage={stage} message={status_message!r}.\n"
            f"Log tail:\n{tail}"
        )

    verified_remote_files: list[str] = []
    if push_to_hub:
        model_repo_id = f"{namespace}/{model_repo_name}"
        remote_files = set(api.list_repo_files(repo_id=model_repo_id, repo_type="model"))
        missing = [rel for rel in EXPECTED_REMOTE_Q4_FILES if rel not in remote_files]
        if missing:
            raise RuntimeError(
                f"Remote model repo {model_repo_id} missing expected q4 files: {missing}"
            )
        verified_remote_files = list(EXPECTED_REMOTE_Q4_FILES)

    summary: dict[str, Any] = {
        "recorded_at_iso": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "job_id": str(job.id),
        "stage": stage,
        "flavor": flavor,
        "timeout_minutes": timeout_minutes,
        "model_repo_id": f"{namespace}/{model_repo_name}",
        "verified_remote_files": verified_remote_files,
        **parsed_result,
    }
    dest = result_out or (REPO_ROOT / "artifacts" / "t20_webgpu_q4_export_result.json")
    _save_json_atomic(summary, dest)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Launch domvox T-20 WebGPU/WASM q4 ONNX-OPT export on HF Jobs."
    )
    parser.add_argument("--flavor", choices=VALID_EXPORT_FLAVORS, default="cpu-xl")
    parser.add_argument("--timeout-minutes", type=int, default=30)
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen3.5-0.8B")
    parser.add_argument("--opt-template-repo", type=str, default="onnx-community/Qwen3.5-0.8B-ONNX-OPT")
    parser.add_argument("--model-repo-name", type=str, default="domvox-qwen3.5-0.8b-onnx")
    parser.add_argument("--adapter-revision", type=str, default="lora-adapter")
    parser.add_argument("--backup-branch", type=str, default="ort-genai-q4f16")
    parser.add_argument("--push-to-hub", action="store_true")
    parser.add_argument("--result-out", type=Path, default=None)
    args = parser.parse_args(argv)

    summary = launch_webgpu_export_job(
        flavor=args.flavor,
        timeout_minutes=args.timeout_minutes,
        base_model=args.base_model,
        opt_template_repo=args.opt_template_repo,
        model_repo_name=args.model_repo_name,
        adapter_revision=args.adapter_revision,
        backup_branch=args.backup_branch,
        push_to_hub=args.push_to_hub,
        result_out=args.result_out,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
