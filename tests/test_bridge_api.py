from __future__ import annotations

import json
from pathlib import Path

import mlflow
from fastapi.testclient import TestClient

from contracts.schema import AgentTrace, LineageFields
from packages.eval_pipeline.bridge_api import create_app
from packages.eval_pipeline.html_parser import parse_html_segments
from packages.eval_pipeline.mlflow_tracking import configure_mlflow
from packages.eval_pipeline.privacy import assert_file_is_pii_safe

SAMPLES_DIR = Path(__file__).resolve().parents[1] / "corpus" / "samples"


def _create_trace_in_sqlite(tracking_uri: str, experiment_name: str = "test-bridge") -> str:
    configure_mlflow(tracking_uri=tracking_uri, experiment_name=experiment_name)

    @mlflow.trace(name="teacher_agent")
    def _dummy(doc_id: str) -> str:
        mlflow.update_current_trace(
            metadata={
                "corpus_version": "abc1234",
                "parser_version": "py-html-v1.0",
                "prompt_uri": "prompts:/table-to-speech/1",
                "label_source": "teacher_agent",
                "model_artifact_id": "teacher:demo-model",
                "provider_base_url": "https://api.example-provider.com/v1",
            },
            tags={"doc_id": doc_id, "reading_mode": "detailed"},
        )
        return "The L4 GPU costs eighty cents per hour."

    _dummy("01_saas_pricing_grid")
    trace_id = mlflow.get_last_active_trace_id()
    assert trace_id is not None
    return trace_id


def _review_payload(trace_id: str, **overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "review_id": "rev-001",
        "trace_id": trace_id,
        "doc_id": "01_saas_pricing_grid",
        "segment_id": "01_saas_pricing_grid-seg-002",
        "verdict": "approve",
        "script_listenability": "pass",
        "voice_delivery": "fail",
        "edited_spoken_text": None,
        "failure_tags": ["bad_prosody"],
        "notes": "Script is clear; voice rushed unit.",
        "tts_engine": "neutts-mini-1-wasm",
        "listened_duration_ms": 2100.0,
        "recorded_at_iso": "2026-12-26T15:00:00Z",
        "mlflow_logged": False,
        "lineage": {
            "corpus_version": "abc1234",
            "parser_version": "py-html-v1.0",
            "prompt_uri": "prompts:/table-to-speech/1",
            "trace_id": trace_id,
            "label_source": "teacher_agent",
            "model_artifact_id": "teacher:demo-model",
            "provider_base_url": "https://api.example-provider.com/v1",
        },
    }
    payload.update(overrides)
    return payload


def test_bridge_samples_cors_and_traversal_guard(tmp_path: Path) -> None:
    tracking_uri = f"sqlite:///{(tmp_path / 'mlruns.db').as_posix()}"
    app = create_app(
        samples_dir=SAMPLES_DIR,
        artifacts_dir=tmp_path / "artifacts",
        tracking_uri=tracking_uri,
        experiment_name="test-bridge",
    )
    client = TestClient(app)

    health = client.get("/health", headers={"Origin": "http://localhost:5173"})
    assert health.status_code == 200
    assert health.headers.get("access-control-allow-origin") == "http://localhost:5173"
    assert health.json()["sample_count"] == 20

    samples = client.get("/samples")
    assert samples.status_code == 200
    assert len(samples.json()) == 20

    detail = client.get("/samples/01_saas_pricing_grid")
    assert detail.status_code == 200
    body = detail.json()
    assert body["doc_id"] == "01_saas_pricing_grid"
    assert "<!DOCTYPE html>" in body["html"]
    assert any(seg["kind"] == "table" for seg in body["segments"])

    assert client.get("/samples/..%2F..%2FAGENTS.md").status_code in {400, 404}
    assert client.get("/samples/nonexistent_doc").status_code == 404


def test_bridge_traces_and_reviews_end_to_end(tmp_path: Path) -> None:
    tracking_uri = f"sqlite:///{(tmp_path / 'mlruns.db').as_posix()}"
    artifacts_dir = tmp_path / "artifacts"
    artifacts_dir.mkdir(parents=True)
    trace_id = _create_trace_in_sqlite(tracking_uri)

    html = (SAMPLES_DIR / "01_saas_pricing_grid.html").read_text(encoding="utf-8")
    table_seg = next(s for s in parse_html_segments(html, "01_saas_pricing_grid") if s.kind == "table")
    trace = AgentTrace(
        segment=table_seg,
        spoken_text="The Starter plan is free and Growth costs twenty-nine dollars per month.",
        reading_mode="detailed",
        lineage=LineageFields(
            corpus_version="abc1234",
            parser_version="py-html-v1.0",
            prompt_uri="prompts:/table-to-speech/1",
            trace_id=trace_id,
            label_source="teacher_agent",
            model_artifact_id="teacher:demo-model",
            provider_base_url="https://api.example-provider.com/v1",
        ),
        created_at_iso="2026-12-26T15:00:00Z",
    )
    (artifacts_dir / "traces.jsonl").write_text(trace.model_dump_json() + "\n", encoding="utf-8")

    app = create_app(
        samples_dir=SAMPLES_DIR,
        artifacts_dir=artifacts_dir,
        tracking_uri=tracking_uri,
        experiment_name="test-bridge",
    )
    client = TestClient(app)

    traces_resp = client.get("/traces", params={"doc_id": "01_saas_pricing_grid"})
    assert traces_resp.status_code == 200
    assert len(traces_resp.json()) == 1
    assert traces_resp.json()[0]["lineage"]["trace_id"] == trace_id

    single_resp = client.get(f"/traces/{trace_id}")
    assert single_resp.status_code == 200
    assert single_resp.json()["lineage"]["trace_id"] == trace_id

    post1 = client.post("/reviews", json=_review_payload(trace_id))
    assert post1.status_code == 201
    assert post1.json()["mlflow_logged"] is True

    # Confirm MLflow 3 recorded two distinct HUMAN assessments matching spoken_clarity + voice_delivery.
    mlflow_trace = mlflow.get_trace(trace_id, flush=True)
    assert mlflow_trace is not None
    assessments = {
        a.name: (a.feedback.value, a.source.source_type) for a in mlflow_trace.info.assessments
    }
    assert assessments["spoken_clarity"] == ("yes", "HUMAN")
    assert assessments["voice_delivery"] == ("no", "HUMAN")

    # Immutable append check on second POST.
    post2 = client.post(
        "/reviews",
        json=_review_payload(
            trace_id,
            review_id="rev-002",
            verdict="edit",
            script_listenability="fail",
            voice_delivery="pass",
            edited_spoken_text="The Starter plan is zero dollars per month.",
        ),
    )
    assert post2.status_code == 201

    labels_path = artifacts_dir / "labels.jsonl"
    lines = labels_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0])["review_id"] == "rev-001"
    assert json.loads(lines[1])["review_id"] == "rev-002"
    assert_file_is_pii_safe(labels_path)

    # Latest review is attached when fetching trace.
    updated_trace = client.get(f"/traces/{trace_id}").json()
    assert updated_trace["human_review"]["review_id"] == "rev-002"

    # Safe MLflow-only trace fallback exposes no artifactLocation path.
    only_mlflow_tid = _create_trace_in_sqlite(tracking_uri)
    fb_resp = client.get(f"/traces/{only_mlflow_tid}")
    assert fb_resp.status_code == 200
    assert "mlflow.artifactLocation" not in fb_resp.json()["tags"]
    assert "mlflow.user" not in fb_resp.json()["metadata"]


def test_bridge_review_rejects_missing_trace_invalid_schema_and_pii(tmp_path: Path) -> None:
    tracking_uri = f"sqlite:///{(tmp_path / 'mlruns.db').as_posix()}"
    artifacts_dir = tmp_path / "artifacts"
    trace_id = _create_trace_in_sqlite(tracking_uri)

    app = create_app(
        samples_dir=SAMPLES_DIR,
        artifacts_dir=artifacts_dir,
        tracking_uri=tracking_uri,
        experiment_name="test-bridge",
    )
    client = TestClient(app)

    missing_resp = client.post("/reviews", json=_review_payload("tr-missing-999"))
    assert missing_resp.status_code == 404
    assert not (artifacts_dir / "labels.jsonl").exists()

    extra_field = _review_payload(trace_id)
    extra_field["mlflow.user"] = "should-fail"
    assert client.post("/reviews", json=extra_field).status_code == 422

    empty_edit = _review_payload(trace_id, verdict="edit", edited_spoken_text="   ")
    assert client.post("/reviews", json=empty_edit).status_code == 422

    bad_note = "Check /" + "home/alice/notes.txt or alice" + "@gmail.com"
    pii_resp = client.post("/reviews", json=_review_payload(trace_id, notes=bad_note))
    assert pii_resp.status_code == 400
    assert not (artifacts_dir / "labels.jsonl").exists()
