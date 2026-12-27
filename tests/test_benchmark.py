"""Offline unit tests for T-19 4-way benchmark pipeline and HF Jobs eval worker/launcher."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from mlflow.entities import Feedback
from mlflow.genai.scorers import scorer

from contracts.schema import DatasetExportRow, DeterministicChecks, EvalBenchmarkSummary
from packages.eval_pipeline.benchmark import (
    BACKENDS_ORDER,
    BenchmarkPrediction,
    compute_percentile,
    evaluate_four_way_benchmark,
    mcnemar_exact_pvalue,
)
from packages.training.hf_eval_jobs import (
    RESULT_PREFIX,
    launch_hf_eval_job,
    parse_eval_result_from_logs,
    validate_eval_job_options,
)
from packages.training.hf_eval_worker import (
    generate_onnx_greedy,
    resolve_stop_token_ids,
)


class _FakeIOInfo:
    def __init__(self, name: str, shape: list[Any], type_str: str) -> None:
        self.name = name
        self.shape = shape
        self.type = type_str


class _FakeOnnxHybridSession:
    """Mimics the exact 51-input / 49-output schema of onnx/model_q4f16.onnx."""

    def __init__(self, emit_sequence: list[int]) -> None:
        self.emit_sequence = list(emit_sequence)
        self.calls: list[dict[str, np.ndarray]] = []
        self._full_layers = [3, 7, 11, 15, 19, 23]
        self._lin_layers = [i for i in range(24) if i not in self._full_layers]

        self._inputs = [
            _FakeIOInfo("input_ids", ["batch_size", "sequence_length"], "tensor(int64)"),
            _FakeIOInfo("attention_mask", ["batch_size", "total_sequence_length"], "tensor(int64)"),
            _FakeIOInfo("position_ids", [3, "batch_size", "sequence_length"], "tensor(int64)"),
        ]
        for idx in self._full_layers:
            self._inputs.append(
                _FakeIOInfo(
                    f"past_key_values.{idx}.key",
                    ["batch_size", 2, "past_sequence_length", "kv_cache_dim"],
                    "tensor(float16)",
                )
            )
            self._inputs.append(
                _FakeIOInfo(
                    f"past_key_values.{idx}.value",
                    ["batch_size", 2, "past_sequence_length", "kv_cache_dim"],
                    "tensor(float16)",
                )
            )
        for idx in self._lin_layers:
            self._inputs.append(_FakeIOInfo(f"past_conv.{idx}", ["batch_size", 6144, 3], "tensor(float16)"))
            self._inputs.append(
                _FakeIOInfo(f"past_recurrent.{idx}", ["batch_size", 16, 128, 128], "tensor(float)")
            )

        self._outputs = [_FakeIOInfo("logits", ["batch_size", "sequence_length", 248320], "tensor(float16)")]
        for idx in self._full_layers:
            self._outputs.append(
                _FakeIOInfo(
                    f"present.{idx}.key",
                    ["batch_size", 2, "total_sequence_length", "kv_cache_dim"],
                    "tensor(float16)",
                )
            )
            self._outputs.append(
                _FakeIOInfo(
                    f"present.{idx}.value",
                    ["batch_size", 2, "total_sequence_length", "kv_cache_dim"],
                    "tensor(float16)",
                )
            )
        for idx in self._lin_layers:
            self._outputs.append(_FakeIOInfo(f"present_conv.{idx}", ["batch_size", 6144, 3], "tensor(float16)"))
            self._outputs.append(
                _FakeIOInfo(f"present_recurrent.{idx}", ["batch_size", 16, 128, 128], "tensor(float)")
            )

    def get_inputs(self) -> list[_FakeIOInfo]:
        return self._inputs

    def get_outputs(self) -> list[_FakeIOInfo]:
        return self._outputs

    def run(self, output_names: list[str], feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
        step = len(self.calls)
        self.calls.append({k: np.array(v, copy=True) for k, v in feeds.items()})
        assert len(feeds) == 51
        assert len(output_names) == 49
        seq_len = feeds["input_ids"].shape[1]
        total_len = feeds["attention_mask"].shape[1]

        next_tok = self.emit_sequence[min(step, len(self.emit_sequence) - 1)]
        logits = np.zeros((1, seq_len, 248320), dtype=np.float16)
        logits[0, -1, next_tok] = np.float16(10.0)

        out: list[np.ndarray] = []
        for name in output_names:
            if name == "logits":
                out.append(logits)
            elif name.startswith("present."):
                out.append(np.full((1, 2, total_len, 256), np.float16(step + 1)))
            elif name.startswith("present_conv."):
                out.append(np.full((1, 6144, 3), np.float16(step + 1)))
            elif name.startswith("present_recurrent."):
                out.append(np.full((1, 16, 128, 128), np.float32(step + 1)))
        return out


def test_onnx_greedy_decode_schema_states_and_stop_token() -> None:
    session = _FakeOnnxHybridSession(emit_sequence=[101, 202, 248046, 303])
    generated = generate_onnx_greedy(
        session,
        [10, 20, 30],
        num_kv_heads=2,
        head_dim=256,
        stop_token_ids=[248044, 248046],
        max_new_tokens=16,
    )
    assert generated == [101, 202]
    assert len(session.calls) == 3

    # Step 0: prefill shapes & dtypes.
    c0 = session.calls[0]
    assert c0["input_ids"].shape == (1, 3)
    assert c0["attention_mask"].shape == (1, 3)
    assert c0["position_ids"].shape == (3, 1, 3)
    assert np.array_equal(c0["position_ids"][0, 0], np.array([0, 1, 2]))
    assert c0["past_key_values.3.key"].shape == (1, 2, 0, 256)
    assert c0["past_key_values.3.key"].dtype == np.float16
    assert c0["past_conv.0"].shape == (1, 6144, 3)
    assert c0["past_conv.0"].dtype == np.float16
    assert c0["past_recurrent.0"].shape == (1, 16, 128, 128)
    assert c0["past_recurrent.0"].dtype == np.float32

    # Step 1: decode updates KV length and carries conv/recurrent states forward.
    c1 = session.calls[1]
    assert c1["input_ids"].tolist() == [[101]]
    assert c1["attention_mask"].shape == (1, 4)
    assert np.array_equal(c1["position_ids"], np.full((3, 1, 1), 3))
    assert c1["past_key_values.3.key"].shape == (1, 2, 3, 256)
    assert float(c1["past_conv.0"][0, 0, 0]) == 1.0
    assert float(c1["past_recurrent.0"][0, 0, 0, 0]) == 1.0


def test_resolve_stop_token_ids_collects_both_eos_tokens() -> None:
    cfg = SimpleNamespace(eos_token_id=248044)
    tok = SimpleNamespace(
        eos_token_id=248046,
        convert_tokens_to_ids=lambda s: {"<|im_end|>": 248046, "<|endoftext|>": 248044}.get(s, -1),
    )
    assert resolve_stop_token_ids(cfg, tok) == [248044, 248046]


def test_hf_eval_jobs_validation_and_namespace_redaction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("LOGNAME", raising=False)
    monkeypatch.setenv("HF_HUB_TOKEN", "hf_test_dummy_token")

    with pytest.raises(ValueError, match="cannot be combined"):
        validate_eval_job_options(
            smoke=True,
            flavor="l4x1",
            quantization="q4f16",
            timeout_minutes=20,
            max_items=3,
            max_new_tokens=640,
            push_results=True,
        )

    parsed, lines = parse_eval_result_from_logs(
        ["booting...\n", f"{RESULT_PREFIX}" + '{"item_count": 3, ', '"smoke": true}\n']
    )
    assert parsed == {"item_count": 3, "smoke": True}
    assert len(lines) == 2

    class _FakeFailedApi:
        def whoami(self) -> dict[str, str]:
            return {"name": "secret-real-ns"}

        def run_uv_job(self, **kwargs: Any) -> Any:
            assert kwargs["secrets"] == {"HF_HUB_TOKEN": "hf_test_dummy_token"}
            assert kwargs["timeout"] == "20m"
            return SimpleNamespace(id="job-fail-1")

        def wait_for_job(self, **kwargs: Any) -> Any:
            return SimpleNamespace(status=SimpleNamespace(stage="ERROR", message="boom"))

        def fetch_job_logs(self, **kwargs: Any) -> list[str]:
            return ["downloading secret-real-ns/domvox-qwen3.5-0.8b-onnx\n", "oom\n"]

    with pytest.raises(RuntimeError) as exc_info:
        launch_hf_eval_job(
            smoke=True,
            timeout_minutes=20,
            out_dir=tmp_path,
            hub_api_override=_FakeFailedApi(),
        )
    assert "secret-real-ns" not in str(exc_info.value)
    assert "<hf-user>" in str(exc_info.value)


def test_benchmark_percentiles_and_mcnemar_exact() -> None:
    assert compute_percentile([10.0, 20.0, 30.0, 40.0], 50.0) == 25.0
    assert compute_percentile([10.0, 20.0, 30.0, 40.0], 95.0) == 38.5
    assert mcnemar_exact_pvalue(0, 0) == 1.0
    assert mcnemar_exact_pvalue(10, 0) < 0.01
    assert mcnemar_exact_pvalue(5, 5) == 1.0


def _make_export_row(idx: int, doc_id: str, html: str, mode: str = "detailed") -> DatasetExportRow:
    det = DeterministicChecks(all_passed=True, numeric_parity=1.0, tts_hygiene=1.0, length_budget=1.0)
    return DatasetExportRow(
        row_id=f"row-{idx}",
        split="test",
        doc_id=doc_id,
        segment_id=f"{doc_id}-seg-001",
        block_kind="table",
        reading_mode=mode,
        raw_html=html,
        plain_text="Plan Starter Price $0 Seats 2",
        chosen_spoken_text="Here is the table. Starter is zero dollars with 2 seats.",
        deterministic_checks=det,
        corpus_version="test-v1",
        parser_version="py-html-v1.0",
        prompt_uri="prompts:/table-to-speech/3",
        trace_id=f"tr-{idx}",
        label_source="calibrated_judge_v1",
        model_artifact_id="teacher:demo",
    )


def test_evaluate_four_way_benchmark_end_to_end_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("LOGNAME", raising=False)
    html = (
        "<table><caption>Monthly pricing (USD)</caption>"
        "<thead><tr><th>Plan</th><th>Price</th><th>Seats</th></tr></thead>"
        "<tbody><tr><td>Starter</td><td>$0</td><td>2</td></tr>"
        "<tr><td>Pro</td><td>$20</td><td>10</td></tr></tbody></table>"
    )
    test_rows = [
        _make_export_row(1, "01_starter_doc", html),
        _make_export_row(2, "gen_doc_001", html),
    ]
    test_path = tmp_path / "test.jsonl"
    test_path.write_text("\n".join(r.model_dump_json() for r in test_rows) + "\n", encoding="utf-8")

    preds_dir = tmp_path / "preds"
    preds_dir.mkdir()
    texts = {
        "naive_js": "Table. Starter $0, 2. Pro $20, 10.",
        "base_qwen3.5_0.8b": "",  # exercise empty-output short-circuit
        "finetuned_onnx": "Here is the monthly pricing table in US dollars. Starter is zero dollars with 2 seats, and Pro is 20 dollars with 10 seats.",
        "teacher_frontier": "Here is the monthly pricing table in US dollars. Starter costs zero dollars and includes 2 seats, while Pro costs 20 dollars with 10 seats.",
    }
    for backend in BACKENDS_ORDER:
        rows = [
            BenchmarkPrediction(
                row_id=r.row_id,
                doc_id=r.doc_id,
                segment_id=r.segment_id,
                block_kind=r.block_kind,
                reading_mode=r.reading_mode,
                backend=backend,
                spoken_text=texts[backend],
                latency_ms=10.0 if backend == "naive_js" else 500.0,
                input_tokens=0 if backend == "naive_js" else 200,
                output_tokens=0 if backend == "naive_js" else 30,
                estimated_cost_usd=0.001 if backend == "teacher_frontier" else 0.0,
                corpus_version="test-v1",
                parser_version="py-html-v1.0",
                prompt_uri="prompts:/test/1",
                model_artifact_id=f"art:{backend}",
            )
            for r in test_rows
        ]
        (preds_dir / f"{backend}_preds.jsonl").write_text(
            "\n".join(p.model_dump_json() for p in rows) + "\n", encoding="utf-8"
        )

    @scorer(name="spoken_clarity")
    def fake_judge(inputs: dict[str, Any], outputs: str) -> Feedback:
        passed = "monthly pricing table" in outputs.lower()
        return Feedback(
            name="spoken_clarity",
            value="yes" if passed else "no",
            rationale="Fluent narration." if passed else "Robotic or missing.",
        )

    report_out = tmp_path / "t19_report.json"
    tracking_uri = f"sqlite:///{tmp_path / 'mlruns.db'}"
    report = evaluate_four_way_benchmark(
        test_path=test_path,
        preds_dir=preds_dir,
        report_out=report_out,
        chunk_size=10,
        max_workers=1,
        resume=False,
        tracking_uri=tracking_uri,
        experiment_name="domvox-benchmark-unit-test",
        scorer_override=fake_judge,
        judge_model_override="openai:/fake-judge",
    )

    assert report_out.is_file()
    for backend in BACKENDS_ORDER:
        summary = EvalBenchmarkSummary.model_validate(report["summaries"][backend])
        assert summary.sample_count == 2
        assert backend in report["mlflow_run_ids"]

    assert report["summaries"]["finetuned_onnx"]["judge_pass_rate"] == 1.0
    assert report["summaries"]["base_qwen3.5_0.8b"]["judge_pass_rate"] == 0.0
    assert report["backends"]["base_qwen3.5_0.8b"]["empty_output_count"] == 2
    assert report["backends"]["finetuned_onnx"]["by_cohort"]["starter_holdout"]["count"] == 1
    assert report["backends"]["finetuned_onnx"]["by_cohort"]["generated_holdout"]["count"] == 1

    comp = report["paired_comparisons"]["finetuned_onnx_vs_naive_js"]["judge_pass_rate"]
    assert comp["delta"] == 1.0
    assert comp["candidate_only_pass"] == 2
    assert json.loads(report_out.read_text(encoding="utf-8"))["test_row_count"] == 2
