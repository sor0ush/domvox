from __future__ import annotations

import json
import os
import typing
from pathlib import Path

import pytest
from huggingface_hub import HfApi
from openai import OpenAI
from pydantic import ValidationError

from contracts import (
    AgentTrace,
    DatasetExportRow,
    DeterministicChecks,
    EvalBenchmarkSummary,
    HumanReview,
    JudgeReview,
    LineageFields,
    ModelBackend,
    SegmentBlock,
    SurroundingContext,
    VerifierCheckResult,
)
from packages.eval_pipeline.clients import (
    get_hub_api,
    get_judge_model,
    get_teacher_client,
)
from packages.eval_pipeline.privacy import (
    configure_safe_mlflow_env,
    export_dataset_rows_jsonl,
)


def _sample_lineage(**overrides: object) -> dict[str, object]:
    data: dict[str, object] = {
        "corpus_version": "0000000",
        "parser_version": "dom-v1.0",
        "prompt_uri": "prompts:/table-to-speech@v1",
        "trace_id": "tr-demo-0001",
        "label_source": "teacher_agent",
        "model_artifact_id": "teacher-model-v1",
        "provider_base_url": "https://api.example-provider.com/v1",
    }
    data.update(overrides)
    return data


def _sample_context(**overrides: object) -> dict[str, object]:
    data: dict[str, object] = {
        "document_title": "Synthetic Pricing Sheet",
        "heading_path": ["Pricing", "Compute Tiers"],
        "preceding_text": "Compare hourly accelerator prices below.",
        "following_text": "Prices exclude applicable taxes.",
        "caption": "Table 1: Hourly accelerator rates (USD/hr)",
    }
    data.update(overrides)
    return data


def _sample_segment(**overrides: object) -> dict[str, object]:
    data: dict[str, object] = {
        "segment_id": "seg-001",
        "doc_id": "doc-001",
        "order_index": 0,
        "kind": "table",
        "raw_html": "<table><tr><th>GPU</th><th>Price</th></tr><tr><td>L4</td><td>$0.80/hr</td></tr></table>",
        "plain_text": "GPU Price L4 $0.80/hr",
        "surrounding_context": _sample_context(),
        "reading_mode": "detailed",
        "char_count": 22,
        "row_count": 1,
    }
    data.update(overrides)
    return data


def _sample_checks() -> dict[str, object]:
    return {
        "all_passed": True,
        "numeric_parity": 1.0,
        "tts_hygiene": 1.0,
        "length_budget": 1.0,
        "checks": [
            {
                "name": "numeric_parity",
                "passed": True,
                "score": 1.0,
                "details": "All numeric values preserved.",
            }
        ],
    }


def _sample_human_review(**overrides: object) -> dict[str, object]:
    data: dict[str, object] = {
        "review_id": "rev-001",
        "trace_id": "tr-demo-0001",
        "doc_id": "doc-001",
        "segment_id": "seg-001",
        "verdict": "edit",
        "script_listenability": "pass",
        "voice_delivery": "fail",
        "edited_spoken_text": "The L4 GPU costs eighty cents an hour.",
        "failure_tags": ["bad_prosody", "tts_mispronunciation"],
        "notes": "Script reads well; voice rushed the unit.",
        "tts_engine": "neutts-mini-1-wasm",
        "listened_duration_ms": 2500.0,
        "recorded_at_iso": "2026-12-26T12:05:00Z",
        "mlflow_logged": True,
        "lineage": _sample_lineage(),
    }
    data.update(overrides)
    return data


def _sample_judge_review(**overrides: object) -> dict[str, object]:
    data: dict[str, object] = {
        "trace_id": "tr-demo-0001",
        "scorer_name": "spoken_clarity",
        "passed": True,
        "score": 1.0,
        "rationale": "Clear spoken table mapping with zero markdown.",
        "failure_tags": [],
        "judge_model": "openai:/example-judge-model",
        "judge_input_tokens": 400,
        "judge_output_tokens": 80,
        "aligned_version": "aligned-v1",
        "lineage": _sample_lineage(),
    }
    data.update(overrides)
    return data


def _sample_export_row(**overrides: object) -> dict[str, object]:
    data: dict[str, object] = {
        "row_id": "row-001",
        "split": "train",
        "doc_id": "doc-001",
        "segment_id": "seg-001",
        "block_kind": "table",
        "reading_mode": "detailed",
        "surrounding_context": _sample_context(),
        "raw_html": "<table><tr><th>GPU</th><th>Price</th></tr><tr><td>L4</td><td>$0.80/hr</td></tr></table>",
        "plain_text": "GPU Price L4 $0.80/hr",
        "chosen_spoken_text": "The L4 GPU costs eighty cents per hour.",
        "rejected_spoken_text": None,
        "script_listenability": "pass",
        "voice_delivery": "pass",
        "failure_tags": [],
        "deterministic_checks": _sample_checks(),
        "judge_passed": True,
        "judge_rationale": "Natural spoken prose with exact numeric parity.",
        "corpus_version": "0000000",
        "parser_version": "dom-v1.0",
        "prompt_uri": "prompts:/table-to-speech@v1",
        "trace_id": "tr-demo-0001",
        "label_source": "verifiers_and_judge",
        "model_artifact_id": "teacher-model-v1",
        "provider_base_url": "https://api.example-provider.com/v1",
    }
    data.update(overrides)
    return data


def test_round_trip_all_contract_models() -> None:
    lineage = LineageFields.model_validate(_sample_lineage())
    assert LineageFields.model_validate_json(lineage.model_dump_json()) == lineage

    context = SurroundingContext.model_validate(_sample_context())
    assert SurroundingContext.model_validate_json(context.model_dump_json()) == context

    segment = SegmentBlock.model_validate(_sample_segment())
    assert SegmentBlock.model_validate_json(segment.model_dump_json()) == segment

    check = VerifierCheckResult(name="numeric_parity", passed=True, score=1.0, details="ok")
    checks = DeterministicChecks(
        all_passed=True,
        numeric_parity=1.0,
        tts_hygiene=1.0,
        length_budget=1.0,
        checks=[check],
    )
    assert DeterministicChecks.model_validate_json(checks.model_dump_json()) == checks

    human_review = HumanReview.model_validate(_sample_human_review())
    assert HumanReview.model_validate_json(human_review.model_dump_json()) == human_review

    judge_review = JudgeReview.model_validate(_sample_judge_review())
    assert JudgeReview.model_validate_json(judge_review.model_dump_json()) == judge_review

    trace = AgentTrace(
        segment=segment,
        spoken_text="The L4 GPU costs eighty cents per hour.",
        reading_mode="detailed",
        lineage=lineage,
        deterministic_checks=checks,
        judge_review=judge_review,
        human_review=human_review,
        latency_ms=420.5,
        input_tokens=50,
        output_tokens=12,
        estimated_cost_usd=0.0001,
        created_at_iso="2026-12-26T12:00:00Z",
    )
    assert AgentTrace.model_validate_json(trace.model_dump_json()) == trace

    export_row = DatasetExportRow.model_validate(_sample_export_row())
    assert DatasetExportRow.model_validate_json(export_row.model_dump_json()) == export_row

    summary = EvalBenchmarkSummary(
        backend="finetuned_onnx",
        corpus_version="0000000",
        parser_version="dom-v1.0",
        prompt_uri="prompts:/student-1pass@v1",
        model_artifact_id="student-onnx-v1",
        sample_count=50,
        numeric_parity_rate=0.98,
        tts_hygiene_rate=1.0,
        judge_pass_rate=0.92,
        p50_latency_ms=180.0,
        p95_latency_ms=320.0,
        total_estimated_cost_usd=0.0,
    )
    assert EvalBenchmarkSummary.model_validate_json(summary.model_dump_json()) == summary


def test_human_review_quality_flags_and_failure_tags() -> None:
    expected_tags = [
        "dropped_number",
        "robotic_repetition",
        "hallucinated_fact",
        "bad_prosody",
        "raw_syntax",
        "tts_mispronunciation",
    ]
    review = HumanReview.model_validate(
        _sample_human_review(
            verdict="reject",
            script_listenability="fail",
            voice_delivery="pass",
            edited_spoken_text=None,
            failure_tags=expected_tags,
        )
    )
    assert review.script_listenability == "fail"
    assert review.voice_delivery == "pass"
    assert review.failure_tags == expected_tags

    with pytest.raises(ValidationError):
        HumanReview.model_validate(_sample_human_review(failure_tags=["unknown_tag"]))

    with pytest.raises(ValidationError):
        HumanReview.model_validate(_sample_human_review(script_listenability="maybe"))


def test_trace_id_consistency_and_edit_validation() -> None:
    with pytest.raises(ValidationError):
        HumanReview.model_validate(
            _sample_human_review(verdict="edit", edited_spoken_text="   ")
        )

    with pytest.raises(ValidationError):
        HumanReview.model_validate(_sample_human_review(trace_id="tr-mismatch"))

    with pytest.raises(ValidationError):
        JudgeReview.model_validate(_sample_judge_review(trace_id="tr-mismatch"))

    with pytest.raises(ValidationError):
        AgentTrace(
            segment=SegmentBlock.model_validate(_sample_segment()),
            spoken_text="The L4 GPU costs eighty cents per hour.",
            lineage=LineageFields.model_validate(_sample_lineage(trace_id="tr-root")),
            judge_review=JudgeReview.model_validate(_sample_judge_review()),
            created_at_iso="2026-12-26T12:00:00Z",
        )


@pytest.mark.parametrize("bad_key", ["mlflow.user", "mlflow.source.name", "unexpected_extra"])
def test_extra_forbid_rejects_metadata_leakage(bad_key: str) -> None:
    with pytest.raises(ValidationError):
        LineageFields.model_validate(_sample_lineage(**{bad_key: "should-fail"}))

    with pytest.raises(ValidationError):
        SurroundingContext.model_validate(_sample_context(**{bad_key: "should-fail"}))

    with pytest.raises(ValidationError):
        DatasetExportRow.model_validate(_sample_export_row(**{bad_key: "should-fail"}))

    with pytest.raises(ValidationError):
        HumanReview.model_validate(_sample_human_review(**{bad_key: "should-fail"}))

    with pytest.raises(ValidationError):
        JudgeReview.model_validate(_sample_judge_review(**{bad_key: "should-fail"}))

    with pytest.raises(ValidationError):
        AgentTrace.model_validate(
            {
                "segment": _sample_segment(),
                "spoken_text": "Spoken output.",
                "lineage": _sample_lineage(),
                "created_at_iso": "2026-12-26T12:00:00Z",
                bad_key: "should-fail",
            }
        )


def test_provider_base_url_validation() -> None:
    assert (
        LineageFields.model_validate(
            _sample_lineage(provider_base_url="https://api.example-provider.com/v1")
        ).provider_base_url
        == "https://api.example-provider.com/v1"
    )
    assert (
        LineageFields.model_validate(
            _sample_lineage(provider_base_url="local://webgpu")
        ).provider_base_url
        == "local://webgpu"
    )

    with pytest.raises(ValidationError):
        LineageFields.model_validate(
            _sample_lineage(provider_base_url="https://user:pass@example.com/v1")
        )

    with pytest.raises(ValidationError):
        LineageFields.model_validate(
            _sample_lineage(provider_base_url="https://example.com/v1?key=123")
        )


def test_python_typescript_schema_parity() -> None:
    ts_path = Path(__file__).resolve().parents[1] / "contracts" / "schema.ts"
    ts_text = ts_path.read_text(encoding="utf-8")

    expected_models = [
        LineageFields,
        SurroundingContext,
        SegmentBlock,
        VerifierCheckResult,
        DeterministicChecks,
        HumanReview,
        JudgeReview,
        AgentTrace,
        DatasetExportRow,
        EvalBenchmarkSummary,
    ]
    for model in expected_models:
        assert f"export interface {model.__name__}" in ts_text
        for field_name in model.model_fields:
            assert f"  {field_name}:" in ts_text

    py_backends = typing.get_args(ModelBackend)
    assert "base_qwen3.5_0.8b" in py_backends
    assert '"base_qwen3.5_0.8b"' in ts_text
    assert "base_qwen3_0.6b" not in py_backends
    assert "base_qwen3_0.6b" not in ts_text


def test_clients_credential_isolation(monkeypatch: pytest.MonkeyPatch) -> None:
    hub_tok = "hub_synthetic_value_1"
    teacher_tok = "teacher_synthetic_value_2"
    judge_tok = "judge_synthetic_value_3"

    monkeypatch.setenv("HF_HUB_TOKEN", hub_tok)
    monkeypatch.setenv("HF_TOKEN", "hf_never_use")
    monkeypatch.setenv("TEACHER_API_KEY", teacher_tok)
    monkeypatch.setenv("TEACHER_BASE_URL", "https://teacher.example.com/v1")
    monkeypatch.setenv("TEACHER_MODEL", "teacher-model")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://judge.example.com/v1")
    monkeypatch.setenv("OPENAI_API_KEY", judge_tok)
    monkeypatch.setenv("JUDGE_MODEL", "openai:/judge-model")
    monkeypatch.delenv("JUDGE_API_KEY", raising=False)

    client, model = get_teacher_client()
    assert isinstance(client, OpenAI)
    assert str(client.base_url).rstrip("/") == "https://teacher.example.com/v1"
    assert client.api_key == teacher_tok
    assert model == "teacher-model"
    assert get_judge_model() == "openai:/judge-model"

    api = get_hub_api()
    assert isinstance(api, HfApi)
    assert api.token == hub_tok

    monkeypatch.setenv("TEACHER_API_KEY", hub_tok)
    with pytest.raises(RuntimeError, match="Credential isolation violation"):
        get_teacher_client()

    monkeypatch.setenv("TEACHER_API_KEY", teacher_tok)
    monkeypatch.setenv("OPENAI_API_KEY", hub_tok)
    with pytest.raises(RuntimeError, match="Credential isolation violation"):
        get_judge_model()

    monkeypatch.delenv("HF_HUB_TOKEN", raising=False)
    with pytest.raises(ValueError, match="HF_HUB_TOKEN"):
        get_hub_api()


def test_clients_multiteacher_and_cross_family_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    from packages.eval_pipeline.clients import get_teacher_models

    monkeypatch.setenv("HF_HUB_TOKEN", "hub_tok_iso")
    monkeypatch.setenv("TEACHER_API_KEY", "teacher_tok_iso")
    monkeypatch.setenv("TEACHER_BASE_URL", "https://teacher.example.com/v1")
    monkeypatch.setenv("TEACHER_MODEL", "Qwen/Qwen4-35B-A3B")
    monkeypatch.setenv("JUDGE_MODEL", "openai:/deepseek-ai/DeepSeek-V4.1-Flash")
    monkeypatch.delenv("TEACHER_MODELS", raising=False)

    # Fallback to [TEACHER_MODEL] when TEACHER_MODELS is unset.
    assert get_teacher_models() == ["Qwen/Qwen4-35B-A3B"]

    # Model override on get_teacher_client().
    _, override_model = get_teacher_client(model="google/gemma-4-31B-it")
    assert override_model == "google/gemma-4-31B-it"

    # Parsing and deduplication of TEACHER_MODELS.
    monkeypatch.setenv(
        "TEACHER_MODELS",
        "Qwen/Qwen4-35B-A3B, google/gemma-4-31B-it , Qwen/Qwen4-35B-A3B, openai/gpt-oss-120b, ",
    )
    assert get_teacher_models() == [
        "Qwen/Qwen4-35B-A3B",
        "google/gemma-4-31B-it",
        "openai/gpt-oss-120b",
    ]

    # Cross-family guard blocks same family as JUDGE_MODEL.
    with pytest.raises(RuntimeError, match="Cross-family isolation violation"):
        get_teacher_client(model="deepseek-ai/DeepSeek-V4-Pro")

    monkeypatch.setenv("TEACHER_MODELS", "google/gemma-4-31B-it,deepseek-ai/DeepSeek-V4-Pro")
    with pytest.raises(RuntimeError, match="Cross-family isolation violation"):
        get_teacher_models()


def test_configure_safe_mlflow_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LOGNAME", raising=False)
    monkeypatch.delenv("MLFLOW_DISABLE_AGENT_HINT", raising=False)
    configure_safe_mlflow_env()
    assert os.environ["LOGNAME"] == "domvox"
    assert os.environ["MLFLOW_DISABLE_AGENT_HINT"] == "1"


def test_export_dataset_rows_jsonl_happy_path(tmp_path: Path) -> None:
    out_file = tmp_path / "exports" / "clean.jsonl"
    row = DatasetExportRow.model_validate(_sample_export_row())
    result = export_dataset_rows_jsonl([row], out_file)
    assert result == out_file
    assert out_file.is_file()
    lines = out_file.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    parsed = json.loads(lines[0])
    assert parsed["trace_id"] == "tr-demo-0001"
    assert parsed["script_listenability"] == "pass"
    assert parsed["voice_delivery"] == "pass"
    assert "mlflow.user" not in parsed


@pytest.mark.parametrize("bad_key", ["mlflow.user", "mlflow.source.name"])
def test_export_dataset_rows_jsonl_rejects_mlflow_metadata(tmp_path: Path, bad_key: str) -> None:
    out_file = tmp_path / "blocked.jsonl"
    raw = _sample_export_row(**{bad_key: "leaked-value"})
    with pytest.raises(ValidationError):
        export_dataset_rows_jsonl([raw], out_file)
    assert not out_file.exists()


@pytest.mark.parametrize(
    "bad_text",
    [
        "See path /" + "home/alice/project/data.html",
        "Email alice" + "@gmail.com for details.",
        "-rw-r--" + "r-- 1 alice staff 42 Dec 26 12:00 notes.txt",
    ],
)
def test_export_dataset_rows_jsonl_blocks_pii_and_cleans_up(
    tmp_path: Path, bad_text: str
) -> None:
    out_file = tmp_path / "pii_blocked.jsonl"
    row = DatasetExportRow.model_validate(_sample_export_row(chosen_spoken_text=bad_text))
    with pytest.raises(RuntimeError, match="Export blocked by PII guard"):
        export_dataset_rows_jsonl([row], out_file)
    assert not out_file.exists()
    assert list(tmp_path.glob(".export_*.jsonl")) == []
