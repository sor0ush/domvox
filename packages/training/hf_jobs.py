"""Credential-isolated Hugging Face Jobs launcher for T-17 training and ONNX export.

Routes all Hub/Jobs API calls through packages/eval_pipeline/clients.py::get_hub_api()
(HF_HUB_TOKEN only). Never reads HF_TOKEN and never logs the real HF namespace, job URL,
or owner metadata.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from packages.eval_pipeline.clients import REPO_ROOT, get_hub_api, load_project_env
from packages.eval_pipeline.privacy import assert_file_is_pii_safe

HF_TRAIN_WORKER_PATH = Path(__file__).resolve().parent / "hf_train_worker.py"
VALID_FLAVORS = (
    "l4x1",
    "a10g-small",
    "a10g-large",
    "l40sx1",
    "a100-large",
    "h200",
    "rtx-pro-6000",
)
VALID_QUANTIZATIONS = ("q4f16", "q4")
RESULT_PREFIX = "DOMVOX_JOB_RESULT_JSON="


def _save_json_atomic(payload: dict[str, Any], output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".hfjob_", suffix=".json", dir=str(output_path.parent))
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


def validate_job_options(
    *,
    dry_run: bool,
    flavor: str,
    quantization: str,
    timeout_minutes: int,
    max_length: int,
    push_to_hub: bool,
) -> None:
    """Validate HF Jobs launcher flags before spending GPU credits."""
    if flavor not in VALID_FLAVORS:
        raise ValueError(f"Unsupported flavor {flavor!r}; expected one of {VALID_FLAVORS}.")
    if quantization not in VALID_QUANTIZATIONS:
        raise ValueError(
            f"Unsupported quantization {quantization!r}; expected one of {VALID_QUANTIZATIONS}."
        )
    if timeout_minutes < 5:
        raise ValueError(f"timeout_minutes must be >= 5 (got {timeout_minutes}).")
    if max_length < 256:
        raise ValueError(f"max_length must be >= 256 (got {max_length}).")
    if dry_run and push_to_hub:
        raise ValueError("--push-to-hub cannot be combined with --dry-run.")


def parse_job_result_from_logs(log_chunks: Iterable[str]) -> tuple[dict[str, Any] | None, list[str]]:
    """Buffer streaming HF Job logs into lines and parse DOMVOX_JOB_RESULT_JSON=..."""
    buffer = ""
    lines: list[str] = []
    for chunk in log_chunks:
        buffer += str(chunk)
        while "\n" in buffer:
            line, buffer = buffer.split("\n", 1)
            lines.append(line.rstrip("\r"))
    if buffer.strip():
        lines.append(buffer.rstrip("\r"))

    parsed_result: dict[str, Any] | None = None
    for line in lines:
        idx = line.find(RESULT_PREFIX)
        if idx != -1:
            raw_json = line[idx + len(RESULT_PREFIX) :].strip()
            parsed_result = json.loads(raw_json)
    return parsed_result, lines


def launch_hf_training_job(
    *,
    dry_run: bool = False,
    flavor: str = "a100-large",
    timeout_minutes: int = 120,
    num_train_epochs: float = 3.0,
    max_steps: int = -1,
    max_length: int = 2048,
    batch_size: int = 4,
    grad_accum: int = 4,
    learning_rate: float = 2e-4,
    quantization: str = "q4f16",
    dataset_repo_name: str = "domvox-traces",
    model_repo_name: str = "domvox-qwen3.5-0.8b-onnx",
    teacher_filter: str | None = None,
    push_to_hub: bool = False,
    result_out: Path | None = None,
    hub_api_override: Any | None = None,
) -> dict[str, Any]:
    """Submit, wait for, parse logs from, and verify a remote HF Jobs training run."""
    validate_job_options(
        dry_run=dry_run,
        flavor=flavor,
        quantization=quantization,
        timeout_minutes=timeout_minutes,
        max_length=max_length,
        push_to_hub=push_to_hub,
    )
    if not HF_TRAIN_WORKER_PATH.is_file():
        raise FileNotFoundError(f"Worker script not found: {HF_TRAIN_WORKER_PATH}")

    if hub_api_override is None:
        load_project_env()
        api = get_hub_api()
    else:
        api = hub_api_override

    hf_hub_token = os.environ.get("HF_HUB_TOKEN", "").strip()
    if not hf_hub_token:
        raise ValueError("Required environment variable 'HF_HUB_TOKEN' is missing or empty.")

    # Resolve namespace strictly in memory for post-upload verification only.
    whoami = api.whoami()
    namespace = str(whoami.get("name", "")).strip()
    if not namespace:
        raise RuntimeError("Could not determine HF Hub namespace from get_hub_api().whoami().")

    script_args: list[str] = [
        "--dataset-repo-name",
        dataset_repo_name,
        "--model-repo-name",
        model_repo_name,
        "--quantization",
        quantization,
        "--num-train-epochs",
        str(num_train_epochs),
        "--max-steps",
        str(max_steps),
        "--max-length",
        str(max_length),
        "--batch-size",
        str(batch_size),
        "--grad-accum",
        str(grad_accum),
        "--learning-rate",
        str(learning_rate),
    ]
    if teacher_filter:
        script_args.extend(["--teacher-filter", teacher_filter])
    if dry_run:
        script_args.append("--dry-run")
    if push_to_hub:
        script_args.append("--push-to-hub")

    job_name = f"domvox-t17-{'dry-run' if dry_run else 'train'}-{quantization}"
    job = api.run_uv_job(
        script=str(HF_TRAIN_WORKER_PATH),
        script_args=script_args,
        python="3.12",
        flavor=flavor,
        timeout=f"{timeout_minutes}m",
        scheduling_timeout="30m",
        secrets={"HF_HUB_TOKEN": hf_hub_token},
        env={"TOKENIZERS_PARALLELISM": "false", "LOGNAME": "domvox"},
        name=job_name,
        labels={
            "project": "domvox",
            "task": "t17-training",
            "mode": "dry-run" if dry_run else "train",
        },
    )
    print(
        f"Submitted HF Job id={job.id} flavor={flavor} timeout={timeout_minutes}m "
        f"dataset=<hf-user>/{dataset_repo_name} target=<hf-user>/{model_repo_name}",
        flush=True,
    )

    final_job = api.wait_for_job(
        job_id=job.id,
        poll_interval=15.0,
        timeout=(timeout_minutes + 35) * 60,
    )
    stage = str(getattr(getattr(final_job, "status", None), "stage", "UNKNOWN"))
    status_message = getattr(getattr(final_job, "status", None), "message", None)
    parsed_result, log_lines = parse_job_result_from_logs(api.fetch_job_logs(job_id=job.id))

    if stage != "COMPLETED" or parsed_result is None:
        tail = "\n".join(log_lines[-60:])
        # Redact namespace defensively if HF logs echoed it.
        if namespace:
            tail = tail.replace(namespace, "<hf-user>")
        raise RuntimeError(
            f"HF Job {job.id} ended with stage={stage} message={status_message!r}.\n"
            f"Log tail:\n{tail}"
        )

    verified_remote_files: list[str] = []
    if push_to_hub:
        model_repo_id = f"{namespace}/{model_repo_name}"
        expected = (
            "README.md",
            "config.json",
            "tokenizer.json",
            "training_manifest.json",
            f"onnx/model_{quantization}.onnx",
            f"onnx/model_{quantization}.onnx_data",
        )
        remote_files = set(api.list_repo_files(repo_id=model_repo_id, repo_type="model"))
        missing = [rel for rel in expected if rel not in remote_files]
        if missing:
            raise RuntimeError(
                f"Remote model repo <hf-user>/{model_repo_name} missing expected files: {missing}"
            )
        verified_remote_files = list(expected)

    summary: dict[str, Any] = {
        "recorded_at_iso": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "job_id": str(job.id),
        "stage": stage,
        "flavor": flavor,
        "timeout_minutes": timeout_minutes,
        "dataset_repo_placeholder": f"<hf-user>/{dataset_repo_name}",
        "model_repo_placeholder": f"<hf-user>/{model_repo_name}",
        "verified_remote_files": verified_remote_files,
        **parsed_result,
    }

    default_name = "t17_hf_dry_run_result.json" if dry_run else "t17_hf_job_result.json"
    dest = result_out or (REPO_ROOT / "artifacts" / default_name)
    _save_json_atomic(summary, dest)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Launch domvox T-17 training on HF Jobs.")
    parser.add_argument("--dry-run", action="store_true", help="Run 2-step synthetic smoke test.")
    parser.add_argument("--flavor", type=str, default=None, help="HF Jobs GPU flavor.")
    parser.add_argument("--timeout-minutes", type=int, default=None, help="Job timeout in minutes.")
    parser.add_argument("--num-train-epochs", type=float, default=3.0)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--quantization", choices=VALID_QUANTIZATIONS, default="q4f16")
    parser.add_argument("--dataset-repo-name", type=str, default="domvox-traces")
    parser.add_argument("--model-repo-name", type=str, default="domvox-qwen3.5-0.8b-onnx")
    parser.add_argument("--teacher-filter", type=str, default=None)
    parser.add_argument("--push-to-hub", action="store_true")
    parser.add_argument("--result-out", type=Path, default=None)
    args = parser.parse_args(argv)

    flavor = args.flavor or ("l4x1" if args.dry_run else "a100-large")
    timeout_minutes = args.timeout_minutes if args.timeout_minutes is not None else (30 if args.dry_run else 120)

    summary = launch_hf_training_job(
        dry_run=args.dry_run,
        flavor=flavor,
        timeout_minutes=timeout_minutes,
        num_train_epochs=args.num_train_epochs,
        max_steps=args.max_steps,
        max_length=args.max_length,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        learning_rate=args.learning_rate,
        quantization=args.quantization,
        dataset_repo_name=args.dataset_repo_name,
        model_repo_name=args.model_repo_name,
        teacher_filter=args.teacher_filter,
        push_to_hub=args.push_to_hub,
        result_out=args.result_out,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
