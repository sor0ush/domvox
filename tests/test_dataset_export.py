from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from contracts.schema import (
    AgentTrace,
    DeterministicChecks,
    HumanReview,
    JudgeReview,
    LineageFields,
    SegmentBlock,
    SurroundingContext,
)
from packages.eval_pipeline.dataset_export import (
    assign_doc_splits,
    compute_eval_summary,
    export_dataset_bundle,
    push_dataset_to_hub,
)
from packages.eval_pipeline.privacy import assert_file_is_pii_safe


def _make_trace(
    trace_id: str,
    doc_id: str,
    *,
    kind: str = "table",
    mode: str = "detailed",
    model: str = "teacher:Qwen/Qwen4-35B-A3B",
    det_ok: bool = True,
    judge_ok: bool | None = True,
    latency_ms: float = 1200.0,
) -> AgentTrace:
    lineage = LineageFields(
        corpus_version="31fc175",
        parser_version="py-html-v1.0",
        prompt_uri="prompts:/table-to-speech/3",
        trace_id=trace_id,
        label_source="teacher_agent",
        model_artifact_id=model,
        provider_base_url="https://api.example-provider.com/v1",
    )
    seg = SegmentBlock(
        segment_id=f"{doc_id}-seg-001",
        doc_id=doc_id,
        order_index=0,
        kind=kind,  # type: ignore[arg-type]
        raw_html="<table><tr><td>10</td></tr></table>" if kind == "table" else "<math><mn>10</mn></math>",
        plain_text="10",
        surrounding_context=SurroundingContext(document_title="Synthetic Doc"),
        reading_mode=mode,  # type: ignore[arg-type]
        char_count=32,
        row_count=1 if kind == "table" else None,
    )
    checks = DeterministicChecks(
        all_passed=det_ok,
        numeric_parity=1.0 if det_ok else 0.5,
        tts_hygiene=1.0,
        length_budget=1.0,
        checks=[],
    )
    judge = None
    if judge_ok is not None:
        judge = JudgeReview(
            trace_id=trace_id,
            scorer_name="spoken_clarity",
            passed=judge_ok,
            score=1.0 if judge_ok else 0.0,
            rationale="Synthetic verdict.",
            failure_tags=[],
            judge_model="openai:/deepseek-ai/DeepSeek-V4.1-Flash",
            judge_input_tokens=100,
            judge_output_tokens=200,
            lineage=lineage.model_copy(update={"label_source": "calibrated_judge_v1"}),
        )
    return AgentTrace(
        segment=seg,
        spoken_text="Here is a clean synthetic spoken readout of ten.",
        reading_mode=mode,  # type: ignore[arg-type]
        lineage=lineage,
        deterministic_checks=checks,
        judge_review=judge,
        latency_ms=latency_ms,
        input_tokens=300,
        output_tokens=150,
        created_at_iso="2026-12-27T00:00:00Z",
    )


def _make_review(trace: AgentTrace, verdict: str, edited_text: str | None = None) -> HumanReview:
    return HumanReview(
        review_id=f"rev-{trace.lineage.trace_id}",
        trace_id=trace.lineage.trace_id,
        doc_id=trace.segment.doc_id,
        segment_id=trace.segment.segment_id,
        verdict=verdict,  # type: ignore[arg-type]
        script_listenability="fail" if verdict == "reject" else "pass",
        voice_delivery="pass",
        edited_spoken_text=edited_text,
        failure_tags=["hallucinated_fact"] if verdict == "reject" else [],
        tts_engine="neutts-mini-1-wasm",
        recorded_at_iso="2026-12-27T00:10:00Z",
        mlflow_logged=True,
        lineage=trace.lineage.model_copy(update={"label_source": "human_audio_verified"}),
    )


def test_assign_doc_splits_zero_leakage_and_starter_held_out() -> None:
    doc_ids = {
        "01_saas_pricing_grid",
        "04_katex_calculus_and_algebra",
        *[f"gen_{i:03d}_saas_pricing_{i:02d}" for i in range(1, 11)],
        *[f"gen2_{i:04d}_katex_math_{i:03d}" for i in range(1, 11)],
    }
    splits1 = assign_doc_splits(doc_ids, seed=42)
    splits2 = assign_doc_splits(doc_ids, seed=42)
    assert splits1 == splits2
    assert splits1["01_saas_pricing_grid"] == "test"
    assert splits1["04_katex_calculus_and_algebra"] == "test"

    gen1_vals = [splits1[f"gen_{i:03d}_saas_pricing_{i:02d}"] for i in range(1, 11)]
    assert gen1_vals.count("train") == 8
    assert gen1_vals.count("val") == 1
    assert gen1_vals.count("test") == 1

    gen2_vals = [splits1[f"gen2_{i:04d}_katex_math_{i:03d}"] for i in range(1, 11)]
    assert gen2_vals.count("train") == 8
    assert gen2_vals.count("val") == 1
    assert gen2_vals.count("test") == 1


def test_export_dataset_bundle_summary_enrichment_and_mock_hub_push(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Earlier tests invoke configure_safe_mlflow_env(), which sets LOGNAME="domvox"
    # process-wide and would make getpass.getuser() treat "domvox" as the OS user.
    monkeypatch.delenv("LOGNAME", raising=False)
    traces: list[AgentTrace] = [
        _make_trace("tr-start-1", "01_saas_pricing_grid", model="teacher:Qwen/Qwen4-35B-A3B"),
        _make_trace("tr-start-2", "04_katex_calculus_and_algebra", kind="math", model="teacher:Qwen/Qwen4-35B-A3B"),
        _make_trace("tr-start-rej", "02_financial", model="teacher:Qwen/Qwen4-35B-A3B", judge_ok=False),
        _make_trace("tr-start-hrej", "03_schedule", model="teacher:Qwen/Qwen4-35B-A3B"),
    ]
    for i in range(1, 11):
        traces.append(
            _make_trace(
                f"tr-g1-{i:02d}",
                f"gen_{i:03d}_saas_pricing_{i:02d}",
                model="teacher:Qwen/Qwen4-35B-A3B",
                latency_ms=1000.0 + i * 50,
            )
        )
        traces.append(
            _make_trace(
                f"tr-g2-{i:02d}",
                f"gen2_{i:04d}_katex_math_{i:03d}",
                kind="math",
                model="teacher:google/gemma-4-31B-it" if i % 2 == 0 else "teacher:openai/gpt-oss-120b",
                latency_ms=800.0 + i * 20,
            )
        )
    # One deterministic failure should stay out of both SFT and rejected Judge archive.
    traces.append(_make_trace("tr-det-fail", "gen2_0099_katex_math_099", kind="math", det_ok=False, judge_ok=None))

    traces_path = tmp_path / "judged.jsonl"
    traces_path.write_text("\n".join(t.model_dump_json() for t in traces) + "\n", encoding="utf-8")

    reviews = [
        _make_review(traces[0], "edit", edited_text="Human edited spoken readout of ten."),
        _make_review(traces[1], "approve"),
        _make_review(traces[3], "reject"),
    ]
    labels_path = tmp_path / "labels.jsonl"
    labels_path.write_text("\n".join(r.model_dump_json() for r in reviews) + "\n", encoding="utf-8")

    out_dir = tmp_path / "export"
    manifest_out = tmp_path / "manifest.json"
    summary_out = tmp_path / "eval_summary.json"
    manifest, summary = export_dataset_bundle(
        traces_path,
        labels_path=labels_path,
        out_dir=out_dir,
        manifest_out=manifest_out,
        eval_summary_out=summary_out,
        seed=42,
    )

    assert summary["total_traces"] == len(traces)
    assert summary["det_passed"] == len(traces) - 1
    assert summary["judge_rejected"] == 1
    assert set(summary["by_teacher"].keys()) == {
        "teacher:Qwen/Qwen4-35B-A3B",
        "teacher:google/gemma-4-31B-it",
        "teacher:openai/gpt-oss-120b",
    }

    assert manifest["zero_doc_leakage"] is True
    assert manifest["starter_docs_held_out_in_test"] == 2
    assert manifest["split_row_counts"] == {"train": 16, "val": 2, "test": 4}
    assert manifest["rejected_traces_count"] == 2
    assert manifest["human_verified_row_count"] == 2

    test_rows = [
        json.loads(line)
        for line in (out_dir / "data" / "test.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    edited_row = next(r for r in test_rows if r["trace_id"] == "tr-start-1")
    assert edited_row["chosen_spoken_text"] == "Human edited spoken readout of ten."
    assert edited_row["label_source"] == "human_audio_verified"

    readme_text = (out_dir / "README.md").read_text(encoding="utf-8")
    assert "<hf-user>/domvox-traces" in readme_text
    assert_file_is_pii_safe(out_dir / "README.md")
    assert_file_is_pii_safe(manifest_out)
    assert_file_is_pii_safe(summary_out)

    # Mock Hub push verifying no real handle leaks into manifest or README.
    class _FakeHubApi:
        def __init__(self) -> None:
            self.uploaded: list[str] = []
            self.created_repo: str | None = None

        def whoami(self) -> dict[str, Any]:
            return {"name": "synthhandle99"}

        def create_repo(self, **kwargs: Any) -> None:
            self.created_repo = kwargs["repo_id"]

        def upload_file(self, **kwargs: Any) -> None:
            self.uploaded.append(kwargs["path_in_repo"])

        def list_repo_files(self, **kwargs: Any) -> list[str]:
            return list(self.uploaded)

    fake_api = _FakeHubApi()
    uploaded = push_dataset_to_hub(out_dir, repo_name="domvox-traces", hub_api_override=fake_api)
    assert fake_api.created_repo == "synthhandle99/domvox-traces"
    assert len(uploaded) == 5
    assert "synthhandle99" not in readme_text
    assert "synthhandle99" not in manifest_out.read_text(encoding="utf-8")
