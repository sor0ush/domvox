"""Credential-isolated Hugging Face Jobs launcher for T-19 dual-model evaluation.

Runs base_qwen3.5_0.8b and finetuned_onnx (actual q4f16 ONNX graph) on the frozen
held-out test split via HfApi.run_uv_job() using HF_HUB_TOKEN exclusively.
Never reads HF_TOKEN and never writes the real HF namespace, job URL, or owner metadata.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download

from packages.eval_pipeline.clients import REPO_ROOT, get_hub_api, load_project_env
from packages.eval_pipeline.privacy import assert_file_is_pii_safe

HF_EVAL_WORKER_PATH = Path(__file__).resolve().parent / "hf_eval_worker.py"
VALID_FLAVORS = (
    "t4-small",
    "t4-medium",
    "l4x1",
    "a10g-small",
    "a10g-large",
    "l40sx1",
    "a100-large",
    "h200",
    "rtx-pro-6000",
)
VALID_QUANTIZATIONS = ("q4f16", "q4")
DEFAULT_EVAL_BRANCH = "eval-t19"
RESULT_PREFIX = "DOMVOX_EVAL_RESULT_JSON="


def _save_json_atomic(payload: dict[str, Any], output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".hfeval_", suffix=".json", dir=str(output_path.parent))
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


def validate_eval_job_options(
    *,
    smoke: bool,
    flavor: str,
    quantization: str,
    timeout_minutes: int,
    max_items: int | None,
    max_new_tokens: int,
    push_results: bool,
) -> None:
    if flavor not in VALID_FLAVORS:
        raise ValueError(f"Unsupported flavor {flavor!r}; expected one of {VALID_FLAVORS}.")
    if quantization not in VALID_QUANTIZATIONS:
        raise ValueError(
            f"Unsupported quantization {quantization!r}; expected one of {VALID_QUANTIZATIONS}."
        )
    if timeout_minutes < 5:
        raise ValueError(f"timeout_minutes must be >= 5 (got {timeout_minutes}).")
    if max_items is not None and max_items < 1:
        raise ValueError(f"max_items must be >= 1 (got {max_items}).")
    if max_new_tokens < 16:
        raise ValueError(f"max_new_tokens must be >= 16 (got {max_new_tokens}).")
    if smoke and push_results:
        raise ValueError("--push-results cannot be combined with --smoke.")


def parse_eval_result_from_logs(
    log_chunks: Iterable[str],
) -> tuple[dict[str, Any] | None, list[str]]:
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


def launch_hf_eval_job(
    *,
    smoke: bool = False,
    max_items: int | None = None,
    max_new_tokens: int = 640,
    flavor: str = "l4x1",
    timeout_minutes: int = 60,
    quantization: str = "q4f16",
    dataset_repo_name: str = "domvox-traces",
    model_repo_name: str = "domvox-qwen3.5-0.8b-onnx",
    eval_branch: str = DEFAULT_EVAL_BRANCH,
    push_results: bool = False,
    out_dir: Path | None = None,
    hub_api_override: Any | None = None,
) -> dict[str, Any]:
    resolved_max_items = max_items if max_items is not None else (3 if smoke else None)
    validate_eval_job_options(
        smoke=smoke,
        flavor=flavor,
        quantization=quantization,
        timeout_minutes=timeout_minutes,
        max_items=resolved_max_items,
        max_new_tokens=max_new_tokens,
        push_results=push_results,
    )
    if not HF_EVAL_WORKER_PATH.is_file():
        raise FileNotFoundError(f"Worker script not found: {HF_EVAL_WORKER_PATH}")

    if hub_api_override is None:
        load_project_env()
        api = get_hub_api()
    else:
        api = hub_api_override

    hf_hub_token = os.environ.get("HF_HUB_TOKEN", "").strip()
    if not hf_hub_token:
        raise ValueError("Required environment variable 'HF_HUB_TOKEN' is missing or empty.")

    # Resolve namespace strictly in memory for Hub repo access and log redaction.
    namespace = str(api.whoami().get("name", "")).strip()
    if not namespace:
        raise RuntimeError("Could not determine HF Hub namespace from get_hub_api().whoami().")

    script_args: list[str] = [
        "--dataset-repo-name",
        dataset_repo_name,
        "--model-repo-name",
        model_repo_name,
        "--quantization",
        quantization,
        "--max-new-tokens",
        str(max_new_tokens),
        "--eval-branch",
        eval_branch,
    ]
    if resolved_max_items is not None:
        script_args.extend(["--max-items", str(resolved_max_items)])
    if smoke:
        script_args.append("--smoke")
    if push_results:
        script_args.append("--push-results")

    job_name = f"domvox-t19-{'smoke' if smoke else 'eval'}-{quantization}"
    job = api.run_uv_job(
        script=str(HF_EVAL_WORKER_PATH),
        script_args=script_args,
        python="3.12",
        flavor=flavor,
        timeout=f"{timeout_minutes}m",
        scheduling_timeout="20m",
        secrets={"HF_HUB_TOKEN": hf_hub_token},
        env={"TOKENIZERS_PARALLELISM": "false", "LOGNAME": "domvox"},
        name=job_name,
        labels={
            "project": "domvox",
            "task": "t19-eval",
            "mode": "smoke" if smoke else "full",
        },
    )
    print(
        f"Submitted HF Eval Job id={job.id} flavor={flavor} timeout={timeout_minutes}m "
        f"max_items={resolved_max_items} dataset=<hf-user>/{dataset_repo_name} "
        f"model=<hf-user>/{model_repo_name}",
        flush=True,
    )

    final_job = api.wait_for_job(
        job_id=job.id,
        poll_interval=15.0,
        timeout=(timeout_minutes + 25) * 60,
    )
    stage = str(getattr(getattr(final_job, "status", None), "stage", "UNKNOWN"))
    status_message = getattr(getattr(final_job, "status", None), "message", None)
    parsed_result, log_lines = parse_eval_result_from_logs(api.fetch_job_logs(job_id=job.id))

    if stage != "COMPLETED" or parsed_result is None:
        tail = "\n".join(log_lines[-80:])
        if namespace:
            tail = tail.replace(namespace, "<hf-user>")
        raise RuntimeError(
            f"HF Eval Job {job.id} ended with stage={stage} message={status_message!r}.\n"
            f"Log tail:\n{tail}"
        )

    dest_dir = out_dir or (REPO_ROOT / "artifacts" / "t19")
    downloaded_files: list[str] = []
    if push_results and hub_api_override is None:
        dataset_repo_id = f"{namespace}/{dataset_repo_name}"
        dest_dir.mkdir(parents=True, exist_ok=True)
        mapping = {
            "t19_base_qwen3.5_0.8b.jsonl": "base_qwen3.5_0.8b_preds.jsonl",
            "t19_finetuned_onnx.jsonl": "finetuned_onnx_preds.jsonl",
        }
        for remote_name, local_name in mapping.items():
            cached = Path(
                hf_hub_download(
                    repo_id=dataset_repo_id,
                    filename=remote_name,
                    repo_type="dataset",
                    revision=eval_branch,
                    token=hf_hub_token,
                    force_download=True,
                )
            )
            target = dest_dir / local_name
            shutil.copy2(cached, target)
            assert_file_is_pii_safe(target)
            downloaded_files.append(local_name)

    summary: dict[str, Any] = {
        "recorded_at_iso": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "job_id": str(job.id),
        "stage": stage,
        "flavor": flavor,
        "timeout_minutes": timeout_minutes,
        "downloaded_files": downloaded_files,
        **parsed_result,
    }
    meta_name = "hf_eval_smoke_result.json" if smoke else "hf_eval_result.json"
    _save_json_atomic(summary, dest_dir / meta_name)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Launch T-19 dual-model eval job on HF Jobs.")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--max-items", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=640)
    parser.add_argument("--flavor", type=str, default="l4x1")
    parser.add_argument("--timeout-minutes", type=int, default=None)
    parser.add_argument("--quantization", choices=VALID_QUANTIZATIONS, default="q4f16")
    parser.add_argument("--dataset-repo-name", type=str, default="domvox-traces")
    parser.add_argument("--model-repo-name", type=str, default="domvox-qwen3.5-0.8b-onnx")
    parser.add_argument("--eval-branch", type=str, default=DEFAULT_EVAL_BRANCH)
    parser.add_argument("--push-results", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    timeout_minutes = args.timeout_minutes if args.timeout_minutes is not None else (20 if args.smoke else 60)
    summary = launch_hf_eval_job(
        smoke=args.smoke,
        max_items=args.max_items,
        max_new_tokens=args.max_new_tokens,
        flavor=args.flavor,
        timeout_minutes=timeout_minutes,
        quantization=args.quantization,
        dataset_repo_name=args.dataset_repo_name,
        model_repo_name=args.model_repo_name,
        eval_branch=args.eval_branch,
        push_results=args.push_results,
        out_dir=args.out_dir,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
