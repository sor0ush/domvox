"""Frozen shared contracts for domvox (source of truth mirrored in contracts/schema.ts).

All models use `extra="forbid"` so unexpected fields (for example `mlflow.user` or
`mlflow.source.*` metadata) are rejected instead of leaking into datasets or logs.
"""

from __future__ import annotations

from typing import Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

BlockKind = Literal["prose", "table", "math", "heading", "list", "code", "caption"]
ReadingMode = Literal["detailed", "summary"]
LabelSource = Literal[
    "manual_html_curated",
    "teacher_agent",
    "human_audio_verified",
    "calibrated_judge_v1",
    "verifiers_and_judge",
    "student_onnx",
    "baseline_naive",
]
ReviewVerdict = Literal["approve", "reject", "edit"]
QualityFlag = Literal["pass", "fail"]
FailureTag = Literal[
    "dropped_number",
    "robotic_repetition",
    "hallucinated_fact",
    "bad_prosody",
    "raw_syntax",
    "tts_mispronunciation",
]
DatasetSplit = Literal["train", "val", "test"]
ModelBackend = Literal[
    "naive_js",
    "base_qwen3.5_0.8b",
    "finetuned_onnx",
    "teacher_frontier",
]


def _validate_provider_base_url(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    if not stripped:
        return None
    parsed = urlsplit(stripped)
    if not parsed.scheme or not parsed.netloc:
        raise ValueError("provider_base_url must be a valid URL with scheme and host.")
    if "@" in parsed.netloc:
        raise ValueError("provider_base_url must not contain embedded credentials.")
    if parsed.query or parsed.fragment:
        raise ValueError("provider_base_url must not contain query parameters or fragments.")
    return stripped


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class LineageFields(StrictModel):
    corpus_version: str = Field(min_length=1)
    parser_version: str = Field(min_length=1)
    prompt_uri: str = Field(min_length=1)
    trace_id: str = Field(min_length=1)
    label_source: LabelSource
    model_artifact_id: str = Field(min_length=1)
    provider_base_url: str | None = None

    @field_validator("provider_base_url")
    @classmethod
    def check_provider_base_url(cls, value: str | None) -> str | None:
        return _validate_provider_base_url(value)


class SurroundingContext(StrictModel):
    document_title: str | None = None
    heading_path: list[str] = Field(default_factory=list)
    preceding_text: str | None = None
    following_text: str | None = None
    caption: str | None = None


class SegmentBlock(StrictModel):
    segment_id: str = Field(min_length=1)
    doc_id: str = Field(min_length=1)
    order_index: int = Field(ge=0)
    kind: BlockKind
    raw_html: str = Field(min_length=1)
    plain_text: str = Field(min_length=1)
    surrounding_context: SurroundingContext = Field(default_factory=SurroundingContext)
    reading_mode: ReadingMode = "detailed"
    char_count: int = Field(ge=0)
    row_count: int | None = Field(default=None, ge=0)


class VerifierCheckResult(StrictModel):
    name: str = Field(min_length=1)
    passed: bool
    score: float = Field(ge=0.0, le=1.0)
    details: str = ""


class DeterministicChecks(StrictModel):
    all_passed: bool
    numeric_parity: float = Field(ge=0.0, le=1.0)
    tts_hygiene: float = Field(ge=0.0, le=1.0)
    length_budget: float = Field(ge=0.0, le=1.0)
    checks: list[VerifierCheckResult] = Field(default_factory=list)


class HumanReview(StrictModel):
    review_id: str = Field(min_length=1)
    trace_id: str = Field(min_length=1)
    doc_id: str = Field(min_length=1)
    segment_id: str = Field(min_length=1)
    verdict: ReviewVerdict
    script_listenability: QualityFlag
    voice_delivery: QualityFlag
    edited_spoken_text: str | None = None
    failure_tags: list[FailureTag] = Field(default_factory=list)
    notes: str = ""
    tts_engine: str = "neutts-mini-1-wasm"
    listened_duration_ms: float | None = Field(default=None, ge=0.0)
    recorded_at_iso: str = Field(min_length=1)
    mlflow_logged: bool = False
    lineage: LineageFields

    @model_validator(mode="after")
    def validate_review_integrity(self) -> "HumanReview":
        if self.verdict == "edit" and not (
            self.edited_spoken_text and self.edited_spoken_text.strip()
        ):
            raise ValueError("edited_spoken_text must be non-empty when verdict is 'edit'.")
        if self.trace_id != self.lineage.trace_id:
            raise ValueError("HumanReview.trace_id must match lineage.trace_id.")
        return self


class JudgeReview(StrictModel):
    trace_id: str = Field(min_length=1)
    scorer_name: str = Field(min_length=1)
    passed: bool
    score: float | None = Field(default=None, ge=0.0, le=1.0)
    rationale: str = Field(min_length=1)
    failure_tags: list[FailureTag] = Field(default_factory=list)
    judge_model: str = Field(min_length=1)
    judge_input_tokens: int | None = Field(default=None, ge=0)
    judge_output_tokens: int | None = Field(default=None, ge=0)
    aligned_version: str | None = None
    lineage: LineageFields

    @model_validator(mode="after")
    def validate_trace_id_match(self) -> "JudgeReview":
        if self.trace_id != self.lineage.trace_id:
            raise ValueError("JudgeReview.trace_id must match lineage.trace_id.")
        return self


class AgentTrace(StrictModel):
    segment: SegmentBlock
    spoken_text: str = Field(min_length=1)
    reading_mode: ReadingMode = "detailed"
    lineage: LineageFields
    deterministic_checks: DeterministicChecks | None = None
    judge_review: JudgeReview | None = None
    human_review: HumanReview | None = None
    latency_ms: float | None = Field(default=None, ge=0.0)
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    estimated_cost_usd: float | None = Field(default=None, ge=0.0)
    created_at_iso: str = Field(min_length=1)

    @model_validator(mode="after")
    def validate_attached_review_trace_ids(self) -> "AgentTrace":
        if self.judge_review is not None and self.judge_review.trace_id != self.lineage.trace_id:
            raise ValueError("AgentTrace.judge_review.trace_id must match lineage.trace_id.")
        if self.human_review is not None and self.human_review.trace_id != self.lineage.trace_id:
            raise ValueError("AgentTrace.human_review.trace_id must match lineage.trace_id.")
        return self


class DatasetExportRow(StrictModel):
    """Strict public-safe export allowlist (rejects mlflow.user and mlflow.source.*)."""

    row_id: str = Field(min_length=1)
    split: DatasetSplit
    doc_id: str = Field(min_length=1)
    segment_id: str = Field(min_length=1)
    block_kind: BlockKind
    reading_mode: ReadingMode = "detailed"
    surrounding_context: SurroundingContext = Field(default_factory=SurroundingContext)
    raw_html: str = Field(min_length=1)
    plain_text: str = Field(min_length=1)
    chosen_spoken_text: str = Field(min_length=1)
    rejected_spoken_text: str | None = None
    script_listenability: QualityFlag | None = None
    voice_delivery: QualityFlag | None = None
    failure_tags: list[FailureTag] = Field(default_factory=list)
    deterministic_checks: DeterministicChecks
    judge_passed: bool | None = None
    judge_rationale: str | None = None
    corpus_version: str = Field(min_length=1)
    parser_version: str = Field(min_length=1)
    prompt_uri: str = Field(min_length=1)
    trace_id: str = Field(min_length=1)
    label_source: LabelSource
    model_artifact_id: str = Field(min_length=1)
    provider_base_url: str | None = None

    @field_validator("provider_base_url")
    @classmethod
    def check_provider_base_url(cls, value: str | None) -> str | None:
        return _validate_provider_base_url(value)


class EvalBenchmarkSummary(StrictModel):
    backend: ModelBackend
    corpus_version: str = Field(min_length=1)
    parser_version: str = Field(min_length=1)
    prompt_uri: str = Field(min_length=1)
    model_artifact_id: str = Field(min_length=1)
    sample_count: int = Field(ge=1)
    numeric_parity_rate: float = Field(ge=0.0, le=1.0)
    tts_hygiene_rate: float = Field(ge=0.0, le=1.0)
    judge_pass_rate: float = Field(ge=0.0, le=1.0)
    p50_latency_ms: float = Field(ge=0.0)
    p95_latency_ms: float = Field(ge=0.0)
    total_estimated_cost_usd: float = Field(ge=0.0)
