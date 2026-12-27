"""MLflow 3 @mlflow.test regression gate for T-19 held-out 4-way benchmark.

Run live with:
  MLFLOW_TRACKING_URI=sqlite:///mlruns.db MLFLOW_EXPERIMENT_NAME=domvox-benchmark-gate \
    uv run pytest -p mlflow.pytest.plugin tests/test_mlflow_benchmark_gate.py -v
"""

from __future__ import annotations

import json
from pathlib import Path

import mlflow
import mlflow.genai
import pytest

from contracts.schema import EvalBenchmarkSummary
from packages.eval_pipeline.clients import REPO_ROOT
from packages.eval_pipeline.mlflow_tracking import configure_mlflow, configure_safe_mlflow_env
from packages.eval_pipeline.verifiers import length_budget, numeric_parity, tts_hygiene


def _is_mlflow_plugin_active() -> bool:
    try:
        from mlflow.pytest import session

        return bool(session.is_plugin_active())
    except Exception:
        return False


@pytest.mark.skipif(
    not _is_mlflow_plugin_active(),
    reason="Run with: uv run pytest -p mlflow.pytest.plugin tests/test_mlflow_benchmark_gate.py",
)
@mlflow.test
def test_t19_benchmark_regression_gate() -> None:
    configure_safe_mlflow_env()
    if mlflow.active_run() is None:
        configure_mlflow(experiment_name="domvox-benchmark-gate")

    report_path: Path = REPO_ROOT / "artifacts" / "t19_benchmark_report.json"
    assert report_path.is_file(), f"Missing benchmark report: {report_path}"
    report = json.loads(report_path.read_text(encoding="utf-8"))

    summaries = {
        name: EvalBenchmarkSummary.model_validate(payload)
        for name, payload in report["summaries"].items()
    }
    assert set(summaries) == {
        "naive_js",
        "base_qwen3.5_0.8b",
        "finetuned_onnx",
        "teacher_frontier",
    }
    for summary in summaries.values():
        assert summary.sample_count == 185

    finetuned = summaries["finetuned_onnx"]
    base = summaries["base_qwen3.5_0.8b"]
    naive = summaries["naive_js"]

    # Deterministic MLflow 3 sanity eval over a small sample of ONNX predictions if present.
    test_path = REPO_ROOT / "artifacts" / "dataset_export" / "data" / "test.jsonl"
    onnx_preds_path = REPO_ROOT / "artifacts" / "t19" / "finetuned_onnx_preds.jsonl"
    if test_path.is_file() and onnx_preds_path.is_file():
        test_by_id = {
            json.loads(line)["row_id"]: json.loads(line)
            for line in test_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
        eval_data = []
        for line in onnx_preds_path.read_text(encoding="utf-8").splitlines()[:10]:
            if not line.strip():
                continue
            pred = json.loads(line)
            src = test_by_id[pred["row_id"]]
            eval_data.append(
                {
                    "inputs": {
                        "raw_html": src["raw_html"],
                        "reading_mode": src["reading_mode"],
                        "kind": src["block_kind"],
                    },
                    "outputs": pred["spoken_text"],
                }
            )
        if eval_data:
            mlflow.genai.evaluate(
                data=eval_data,
                scorers=[numeric_parity, tts_hygiene, length_budget],
            )

    assert finetuned.judge_pass_rate > naive.judge_pass_rate, (
        f"finetuned_onnx ({finetuned.judge_pass_rate}) must beat naive_js ({naive.judge_pass_rate})"
    )
    assert finetuned.judge_pass_rate > base.judge_pass_rate, (
        f"finetuned_onnx ({finetuned.judge_pass_rate}) must beat base ({base.judge_pass_rate})"
    )
    assert finetuned.tts_hygiene_rate >= 0.90, (
        f"finetuned_onnx tts_hygiene_rate ({finetuned.tts_hygiene_rate}) < 0.90"
    )
