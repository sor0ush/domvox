from __future__ import annotations

import json
from pathlib import Path

import pytest
from mlflow.entities import Feedback
from mlflow.genai.scorers import scorer

from contracts.schema import AgentTrace, DeterministicChecks, HumanReview, LineageFields
from packages.eval_pipeline.clients import get_judge_model
from packages.eval_pipeline.eval_suite import (
    JUDGE_RUBRIC_ALIAS,
    JUDGE_RUBRIC_PROMPT_NAME,
    build_calibration_dataset,
    compute_calibration_metrics,
    evaluate_judge_calibration,
)
from packages.eval_pipeline.html_parser import parse_html_segments
from packages.eval_pipeline.privacy import assert_file_is_pii_safe

SAMPLES_DIR = Path(__file__).resolve().parents[1] / "corpus" / "samples"


def _write_synthetic_traces_and_labels(tmp_path: Path) -> tuple[Path, Path]:
    traces_path = tmp_path / "traces.jsonl"
    labels_path = tmp_path / "labels.jsonl"
    traces: list[str] = []
    labels: list[str] = []

    idx = 0
    for html_path in sorted(SAMPLES_DIR.glob("*.html"))[:10]:
        segs = parse_html_segments(html_path.read_text(encoding="utf-8"), html_path.stem)
        for seg in segs:
            if seg.kind not in {"table", "math"}:
                continue
            idx += 1
            mode = "summary" if idx % 3 == 0 else "detailed"
            tid = f"tr-synth-{idx:03d}"
            lineage = LineageFields(
                corpus_version="abc1234",
                parser_version="py-html-v1.0",
                prompt_uri="prompts:/table-to-speech/2",
                trace_id=tid,
                label_source="teacher_agent",
                model_artifact_id="teacher:demo",
                provider_base_url="https://api.example-provider.com/v1",
            )
            trace = AgentTrace(
                segment=seg.model_copy(update={"reading_mode": mode}),
                spoken_text="Here we have a clean spoken narration for this section.",
                reading_mode=mode,
                lineage=lineage,
                deterministic_checks=DeterministicChecks(
                    all_passed=True, numeric_parity=1.0, tts_hygiene=1.0, length_budget=1.0, checks=[]
                ),
                created_at_iso="2026-12-26T20:00:00Z",
            )
            review = HumanReview(
                review_id=f"rev-{idx:03d}",
                trace_id=tid,
                doc_id=seg.doc_id,
                segment_id=seg.segment_id,
                verdict="approve",
                script_listenability="pass",
                voice_delivery="pass",
                failure_tags=[],
                tts_engine="neutts-mini-1-wasm",
                recorded_at_iso="2026-12-26T20:05:00Z",
                mlflow_logged=True,
                lineage=lineage.model_copy(update={"label_source": "human_audio_verified"}),
            )
            traces.append(trace.model_dump_json())
            labels.append(review.model_dump_json())

    traces_path.write_text("\n".join(traces) + "\n", encoding="utf-8")
    labels_path.write_text("\n".join(labels) + "\n", encoding="utf-8")
    return traces_path, labels_path


def test_build_calibration_dataset_balanced_and_diverse(tmp_path: Path) -> None:
    traces_path, labels_path = _write_synthetic_traces_and_labels(tmp_path)
    items = build_calibration_dataset(
        traces_path, labels_path, SAMPLES_DIR, n_positive=10, n_negative=8
    )
    pos = [i for i in items if i.expected_pass]
    neg = [i for i in items if not i.expected_pass]
    assert len(pos) == 10
    assert len(neg) == 8
    assert {i.kind for i in pos} == {"table", "math"}
    assert "summary" in {i.reading_mode for i in pos}
    assert any(i.item_id == "neg-01-naive-saas" for i in neg)


def test_compute_calibration_metrics_cases() -> None:
    perfect = [
        {"expected_pass": True, "judge_pass": True, "category": "pos"},
        {"expected_pass": False, "judge_pass": False, "category": "neg"},
    ]
    m1 = compute_calibration_metrics(perfect)
    assert m1["agreement"] == 1.0
    assert m1["tpr"] == 1.0
    assert m1["tnr"] == 1.0
    assert m1["cohen_kappa"] == 1.0
    assert m1["meets_gate"] is True

    rubber_stamp = [
        {"expected_pass": True, "judge_pass": True, "category": "pos"},
        {"expected_pass": False, "judge_pass": True, "category": "neg"},
    ]
    m2 = compute_calibration_metrics(rubber_stamp)
    assert m2["tpr"] == 1.0
    assert m2["tnr"] == 0.0
    assert m2["meets_gate"] is False

    mixed = [
        {"expected_pass": True, "judge_pass": True, "category": "pos"},
        {"expected_pass": True, "judge_pass": False, "category": "pos"},
        {"expected_pass": False, "judge_pass": False, "category": "neg"},
        {"expected_pass": False, "judge_pass": True, "category": "neg"},
    ]
    m3 = compute_calibration_metrics(mixed, gate=0.75)
    assert (m3["tp"], m3["tn"], m3["fp"], m3["fn"]) == (1, 1, 1, 1)
    assert m3["agreement"] == 0.5
    assert m3["meets_gate"] is False


def test_evaluate_judge_calibration_end_to_end_and_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    traces_path, labels_path = _write_synthetic_traces_and_labels(tmp_path)
    out_path = tmp_path / "artifacts" / "judge_calibration.json"
    tracking_uri = f"sqlite:///{(tmp_path / 'mlruns.db').as_posix()}"

    @scorer(name="spoken_clarity")
    def mock_judge(inputs: dict, outputs: str) -> Feedback:
        item_id = str(inputs["item_id"])
        is_pos = item_id.startswith("pos-")
        return Feedback(
            name="spoken_clarity",
            value="yes" if is_pos else "no",
            rationale=f"mock verdict for {item_id}",
        )

    report = evaluate_judge_calibration(
        traces_path=traces_path,
        labels_path=labels_path,
        samples_dir=SAMPLES_DIR,
        output_path=out_path,
        tracking_uri=tracking_uri,
        experiment_name="test-calib",
        n_positive=6,
        n_negative=4,
        max_workers=1,
        scorer_override=mock_judge,
        judge_model_override="openai:/mock-judge",
    )
    assert report["metrics"]["agreement"] == 1.0
    assert report["metrics"]["meets_gate"] is True
    assert report["prompt_uri"] is not None
    assert JUDGE_RUBRIC_PROMPT_NAME in report["prompt_uri"]
    assert out_path.is_file()
    assert_file_is_pii_safe(out_path)

    loaded = json.loads(out_path.read_text(encoding="utf-8"))
    assert len(loaded["per_item"]) == 10
    assert loaded["disagreements"] == []

    import mlflow
    pv = mlflow.genai.load_prompt(f"prompts:/{JUDGE_RUBRIC_PROMPT_NAME}@{JUDGE_RUBRIC_ALIAS}")
    assert pv.uri == report["prompt_uri"]

    # Credential isolation check.
    monkeypatch.setenv("HF_HUB_TOKEN", "hub_tok_same")
    monkeypatch.setenv("OPENAI_API_KEY", "hub_tok_same")
    monkeypatch.setenv("JUDGE_MODEL", "openai:/fake-judge")
    with pytest.raises(RuntimeError, match="Credential isolation violation"):
        get_judge_model()


def test_score_traces_with_judge_chunked_and_resumable(tmp_path: Path) -> None:
    from packages.eval_pipeline.eval_suite import _extract_item_id, score_traces_with_judge

    # Verify JSON-stringified request extraction helper.
    assert _extract_item_id(json.dumps({"inputs": {"item_id": "tr-json-1"}})) == "tr-json-1"

    traces_path, _ = _write_synthetic_traces_and_labels(tmp_path)
    out_path = tmp_path / "artifacts" / "judged.jsonl"
    tracking_uri = f"sqlite:///{(tmp_path / 'mlruns_score.db').as_posix()}"

    # Use clean spoken prose that passes deterministic checks? The synthetic helper uses
    # a short generic string, so pass only_det_passing=False and verify pass/reject split.
    calls: list[str] = []

    @scorer(name="spoken_clarity")
    def mock_batch_judge(inputs: dict, outputs: str) -> Feedback:
        item_id = str(inputs["item_id"])
        calls.append(item_id)
        reject = item_id.endswith("002")
        return Feedback(
            name="spoken_clarity",
            value="no" if reject else "yes",
            rationale="rejected in mock" if reject else "clean mock pass",
        )

    s1 = score_traces_with_judge(
        input_paths=[traces_path],
        output_path=out_path,
        chunk_size=3,
        max_workers=1,
        resume=False,
        only_det_passing=False,
        tracking_uri=tracking_uri,
        experiment_name="test-score-traces",
        scorer_override=mock_batch_judge,
        judge_model_override="openai:/mock-judge",
    )
    assert s1["total_traces"] >= 6
    assert s1["judged_count"] == s1["total_traces"]
    assert s1["judge_rejected"] == 1
    assert out_path.is_file()
    assert_file_is_pii_safe(out_path)
    first_call_count = len(calls)

    # Re-running with resume=True must skip all already-judged traces.
    s2 = score_traces_with_judge(
        input_paths=[traces_path],
        output_path=out_path,
        chunk_size=3,
        max_workers=1,
        resume=True,
        only_det_passing=False,
        tracking_uri=tracking_uri,
        experiment_name="test-score-traces",
        scorer_override=mock_batch_judge,
        judge_model_override="openai:/mock-judge",
    )
    assert s2["judged_this_run"] == 0
    assert len(calls) == first_call_count
    assert "teacher:demo" in s2["by_teacher"]
    assert s2["by_teacher"]["teacher:demo"]["judged"] == s2["total_traces"]
    assert s2["by_teacher"]["teacher:demo"]["judge_rejected"] == 1


def test_score_traces_by_teacher_breakdown(tmp_path: Path) -> None:
    from packages.eval_pipeline.eval_suite import score_traces_with_judge

    src_path, _ = _write_synthetic_traces_and_labels(tmp_path)
    mt_path = tmp_path / "mt_traces.jsonl"
    raw_lines = [line for line in src_path.read_text(encoding="utf-8").splitlines() if line.strip()][:4]
    updated_lines: list[str] = []
    for idx, line in enumerate(raw_lines):
        row = json.loads(line)
        row["lineage"]["model_artifact_id"] = "teacher:alpha" if idx < 2 else "teacher:beta"
        updated_lines.append(json.dumps(row))
    mt_path.write_text("\n".join(updated_lines) + "\n", encoding="utf-8")

    @scorer(name="spoken_clarity")
    def mock_teacher_judge(inputs: dict, outputs: str) -> Feedback:
        item_id = str(inputs["item_id"])
        return Feedback(
            name="spoken_clarity",
            value="no" if item_id.endswith("003") else "yes",
            rationale="mock verdict",
        )

    out_path = tmp_path / "artifacts" / "mt_judged.jsonl"
    tracking_uri = f"sqlite:///{(tmp_path / 'mlruns_mt_judge.db').as_posix()}"
    summary = score_traces_with_judge(
        input_paths=[mt_path],
        output_path=out_path,
        chunk_size=4,
        max_workers=1,
        resume=False,
        only_det_passing=False,
        tracking_uri=tracking_uri,
        experiment_name="test-score-by-teacher",
        scorer_override=mock_teacher_judge,
        judge_model_override="openai:/mock-judge",
    )
    assert set(summary["by_teacher"].keys()) == {"teacher:alpha", "teacher:beta"}
    assert summary["by_teacher"]["teacher:alpha"]["total"] == 2
    assert summary["by_teacher"]["teacher:alpha"]["judge_rejected"] == 0
    assert summary["by_teacher"]["teacher:beta"]["total"] == 2
    assert summary["by_teacher"]["teacher:beta"]["judge_rejected"] == 1
    assert summary["by_teacher"]["teacher:beta"]["judge_pass_rate"] == 0.0
