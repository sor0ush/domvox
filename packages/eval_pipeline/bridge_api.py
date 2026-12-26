"""FastAPI review bridge serving corpus samples, traces, and MLflow 3 human feedback."""

from __future__ import annotations

import fcntl
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import mlflow
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from mlflow.entities import AssessmentSource, AssessmentSourceType
from mlflow.exceptions import MlflowException
from pydantic import ValidationError

from contracts.schema import AgentTrace, HumanReview, ReadingMode
from packages.eval_pipeline.clients import REPO_ROOT, load_project_env
from packages.eval_pipeline.html_parser import extract_html_title, parse_html_segments
from packages.eval_pipeline.mlflow_tracking import DEFAULT_EXPERIMENT_NAME, configure_mlflow
from packages.eval_pipeline.privacy import assert_file_is_pii_safe

DEFAULT_CORS_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:4173",
    "http://127.0.0.1:4173",
]
_SAFE_TRACE_METADATA_ALLOWLIST = (
    "corpus_version",
    "parser_version",
    "prompt_uri",
    "trace_id",
    "label_source",
    "model_artifact_id",
    "provider_base_url",
)
_SAFE_TRACE_TAG_ALLOWLIST = (
    "doc_id",
    "segment_id",
    "block_kind",
    "reading_mode",
    "mlflow.traceName",
    "mlflow.linkedPrompts",
)


def _read_jsonl_models(path: Path, model_cls: type[Any]) -> list[Any]:
    if not path.is_file():
        return []
    items: list[Any] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            items.append(model_cls.model_validate_json(line))
        except ValidationError:
            continue
    return items


def _latest_reviews_by_trace(reviews: list[HumanReview]) -> dict[str, HumanReview]:
    mapping: dict[str, HumanReview] = {}
    for review in reviews:
        mapping[review.trace_id] = review
    return mapping


def _sanitize_mlflow_trace(trace: Any) -> dict[str, Any]:
    info = trace.info
    raw_meta = dict(info.trace_metadata or {})
    raw_tags = dict(info.tags or {})
    metadata = {k: raw_meta[k] for k in _SAFE_TRACE_METADATA_ALLOWLIST if k in raw_meta}
    tags = {k: raw_tags[k] for k in _SAFE_TRACE_TAG_ALLOWLIST if k in raw_tags}
    assessments = []
    for item in getattr(info, "assessments", None) or []:
        feedback = getattr(item, "feedback", None)
        source = getattr(item, "source", None)
        assessments.append(
            {
                "name": getattr(item, "name", None),
                "value": getattr(feedback, "value", None) if feedback is not None else None,
                "rationale": getattr(item, "rationale", None),
                "source_type": getattr(source, "source_type", None) if source is not None else None,
            }
        )
    return {
        "trace_id": info.trace_id,
        "state": str(info.state),
        "execution_time_ms": getattr(info, "execution_duration", None),
        "metadata": metadata,
        "tags": tags,
        "assessments": assessments,
        "request_preview": raw_meta.get("mlflow.traceInputs"),
        "response_preview": raw_meta.get("mlflow.traceOutputs"),
    }


def _assert_payload_pii_safe(json_line: str) -> None:
    fd, tmp_name = tempfile.mkstemp(prefix=".review_check_", suffix=".jsonl")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(json_line + "\n")
        assert_file_is_pii_safe(tmp_path)
    finally:
        tmp_path.unlink(missing_ok=True)


def _append_immutable_jsonl(path: Path, json_line: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            handle.write(json_line + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _build_review_metadata(review: HumanReview) -> dict[str, str]:
    meta: dict[str, str] = {
        "review_id": review.review_id,
        "doc_id": review.doc_id,
        "segment_id": review.segment_id,
        "verdict": review.verdict,
        "script_listenability": review.script_listenability,
        "voice_delivery": review.voice_delivery,
        "failure_tags": ",".join(review.failure_tags),
        "tts_engine": review.tts_engine,
        "corpus_version": review.lineage.corpus_version,
        "parser_version": review.lineage.parser_version,
        "prompt_uri": review.lineage.prompt_uri,
        "label_source": review.lineage.label_source,
        "model_artifact_id": review.lineage.model_artifact_id,
    }
    if review.lineage.provider_base_url:
        meta["provider_base_url"] = review.lineage.provider_base_url
    return meta


def _build_script_rationale(review: HumanReview) -> str:
    parts = [f"verdict={review.verdict}", f"script_listenability={review.script_listenability}"]
    if review.failure_tags:
        parts.append(f"tags={','.join(review.failure_tags)}")
    if review.notes:
        parts.append(review.notes)
    return " | ".join(parts)


def _build_voice_rationale(review: HumanReview) -> str:
    parts = [f"tts_engine={review.tts_engine}", f"voice_delivery={review.voice_delivery}"]
    voice_tags = [t for t in review.failure_tags if t in {"bad_prosody", "tts_mispronunciation"}]
    if voice_tags:
        parts.append(f"voice_tags={','.join(voice_tags)}")
    if review.notes:
        parts.append(review.notes)
    return " | ".join(parts)


def _resolve_sample_file(samples_dir: Path, doc_id: str) -> Path:
    if not doc_id or "/" in doc_id or "\\" in doc_id or ".." in doc_id:
        raise HTTPException(status_code=400, detail="Invalid sample doc_id.")
    base_dir = samples_dir.resolve()
    candidates = sorted(p for p in base_dir.glob("*.html") if p.is_file())
    for candidate in candidates:
        if candidate.stem == doc_id or candidate.name == doc_id:
            if candidate.resolve().parent == base_dir:
                return candidate
    raise HTTPException(status_code=404, detail=f"Sample '{doc_id}' not found.")


def create_app(
    *,
    samples_dir: Path | None = None,
    artifacts_dir: Path | None = None,
    tracking_uri: str | None = None,
    experiment_name: str = DEFAULT_EXPERIMENT_NAME,
    cors_origins: list[str] | None = None,
) -> FastAPI:
    """Create the FastAPI review bridge with injectable paths and tracking URI."""
    app = FastAPI(title="domvox Review Bridge", version="0.1.0")
    app.state.samples_dir = (samples_dir or (REPO_ROOT / "corpus" / "samples")).resolve()
    app.state.artifacts_dir = (artifacts_dir or (REPO_ROOT / "artifacts")).resolve()
    app.state.tracking_uri = tracking_uri
    app.state.experiment_name = experiment_name

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins if cors_origins is not None else list(DEFAULT_CORS_ORIGINS),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def _traces_path() -> Path:
        return Path(app.state.artifacts_dir) / "traces.jsonl"

    def _labels_path() -> Path:
        return Path(app.state.artifacts_dir) / "labels.jsonl"

    def _ensure_mlflow() -> None:
        configure_mlflow(
            tracking_uri=app.state.tracking_uri,
            experiment_name=app.state.experiment_name,
        )

    @app.get("/health")
    def health() -> dict[str, Any]:
        sample_count = len(list(Path(app.state.samples_dir).glob("*.html")))
        trace_count = len(_read_jsonl_models(_traces_path(), AgentTrace))
        review_count = len(_read_jsonl_models(_labels_path(), HumanReview))
        return {
            "status": "ok",
            "sample_count": sample_count,
            "trace_count": trace_count,
            "review_count": review_count,
        }

    @app.get("/samples")
    def list_samples() -> list[dict[str, Any]]:
        samples_path = Path(app.state.samples_dir)
        if not samples_path.is_dir():
            return []
        items: list[dict[str, Any]] = []
        for path in sorted(samples_path.glob("*.html")):
            if not path.is_file():
                continue
            html_text = path.read_text(encoding="utf-8")
            items.append(
                {
                    "doc_id": path.stem,
                    "filename": path.name,
                    "title": extract_html_title(html_text) or path.stem,
                    "char_count": len(html_text),
                }
            )
        return items

    @app.get("/samples/{doc_id}")
    def get_sample(doc_id: str) -> dict[str, Any]:
        path = _resolve_sample_file(Path(app.state.samples_dir), doc_id)
        html_text = path.read_text(encoding="utf-8")
        segments = parse_html_segments(html_text, path.stem)
        return {
            "doc_id": path.stem,
            "filename": path.name,
            "title": extract_html_title(html_text) or path.stem,
            "char_count": len(html_text),
            "html": html_text,
            "segments": [seg.model_dump() for seg in segments],
        }

    @app.get("/traces")
    def list_traces(
        doc_id: str | None = None,
        segment_id: str | None = None,
        reading_mode: ReadingMode | None = None,
        limit: int = Query(default=100, ge=1, le=500),
        include_mlflow: bool = False,
    ) -> list[dict[str, Any]]:
        traces: list[AgentTrace] = _read_jsonl_models(_traces_path(), AgentTrace)
        latest_reviews = _latest_reviews_by_trace(_read_jsonl_models(_labels_path(), HumanReview))

        filtered: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        for trace in traces:
            if doc_id and trace.segment.doc_id != doc_id:
                continue
            if segment_id and trace.segment.segment_id != segment_id:
                continue
            if reading_mode and trace.reading_mode != reading_mode:
                continue
            review = latest_reviews.get(trace.lineage.trace_id)
            if review is not None:
                trace = trace.model_copy(update={"human_review": review})
            seen_ids.add(trace.lineage.trace_id)
            filtered.append(trace.model_dump())
            if len(filtered) >= limit:
                return filtered

        if include_mlflow and len(filtered) < limit:
            _ensure_mlflow()
            mlflow_traces = mlflow.search_traces(
                max_results=limit - len(filtered),
                return_type="list",
                flush=True,
            )
            for item in mlflow_traces:
                if item.info.trace_id in seen_ids:
                    continue
                sanitized = _sanitize_mlflow_trace(item)
                tags = sanitized["tags"]
                if doc_id and tags.get("doc_id") != doc_id:
                    continue
                if segment_id and tags.get("segment_id") != segment_id:
                    continue
                if reading_mode and tags.get("reading_mode") != reading_mode:
                    continue
                filtered.append(sanitized)
                if len(filtered) >= limit:
                    break

        return filtered

    @app.get("/traces/{trace_id}")
    def get_trace(trace_id: str) -> dict[str, Any]:
        traces: list[AgentTrace] = _read_jsonl_models(_traces_path(), AgentTrace)
        latest_reviews = _latest_reviews_by_trace(_read_jsonl_models(_labels_path(), HumanReview))
        for trace in traces:
            if trace.lineage.trace_id == trace_id:
                review = latest_reviews.get(trace_id)
                if review is not None:
                    trace = trace.model_copy(update={"human_review": review})
                return trace.model_dump()

        _ensure_mlflow()
        mlflow_trace = mlflow.get_trace(trace_id, silent=True, flush=True)
        if mlflow_trace is not None:
            return _sanitize_mlflow_trace(mlflow_trace)

        raise HTTPException(status_code=404, detail=f"Trace '{trace_id}' not found.")

    @app.get("/reviews")
    def list_reviews(
        trace_id: str | None = None,
        doc_id: str | None = None,
        limit: int = Query(default=200, ge=1, le=1000),
    ) -> list[dict[str, Any]]:
        reviews: list[HumanReview] = _read_jsonl_models(_labels_path(), HumanReview)
        results: list[dict[str, Any]] = []
        for review in reviews:
            if trace_id and review.trace_id != trace_id:
                continue
            if doc_id and review.doc_id != doc_id:
                continue
            results.append(review.model_dump())
            if len(results) >= limit:
                break
        return results

    @app.post("/reviews", status_code=201, response_model=HumanReview)
    def submit_review(review: HumanReview) -> HumanReview:
        persisted = review.model_copy(update={"mlflow_logged": True})
        try:
            _assert_payload_pii_safe(persisted.model_dump_json())
        except RuntimeError as exc:
            raise HTTPException(
                status_code=400,
                detail="Review payload rejected by PII/secret guard.",
            ) from exc

        _ensure_mlflow()
        source = AssessmentSource(
            source_type=AssessmentSourceType.HUMAN,
            source_id="domvox-reviewer",
        )
        metadata = _build_review_metadata(persisted)

        try:
            # Match judge scorer name "spoken_clarity" using Guidelines YES/NO values.
            mlflow.log_feedback(
                trace_id=persisted.trace_id,
                name="spoken_clarity",
                value="yes" if persisted.script_listenability == "pass" else "no",
                source=source,
                rationale=_build_script_rationale(persisted),
                metadata=metadata,
            )
            mlflow.log_feedback(
                trace_id=persisted.trace_id,
                name="voice_delivery",
                value="yes" if persisted.voice_delivery == "pass" else "no",
                source=source,
                rationale=_build_voice_rationale(persisted),
                metadata=metadata,
            )
        except MlflowException as exc:
            if exc.error_code == "RESOURCE_DOES_NOT_EXIST":
                raise HTTPException(
                    status_code=404,
                    detail=f"Trace '{persisted.trace_id}' not found in MLflow tracking store.",
                ) from exc
            raise HTTPException(
                status_code=502,
                detail=f"MLflow feedback logging failed: {exc.error_code}",
            ) from exc

        _append_immutable_jsonl(_labels_path(), persisted.model_dump_json())
        return persisted

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    load_project_env()
    uvicorn.run(app, host="127.0.0.1", port=8000)
