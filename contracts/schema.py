"""Frozen shared contracts for domvox (source of truth mirrored in contracts/schema.ts).

All models use `extra="forbid"` so unexpected fields (for example `mlflow.user` or
`mlflow.source.*` metadata) are rejected instead of leaking into datasets or logs.
"""

from __future__ import annotations

from typing import Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

BlockKind = Literal["prose", "table", "math", "heading", "list", "code", "caption"]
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
FailureTag = Literal[
    "wrong_number",
    "missing_unit",
    "misaligned_cell",
    "markdown_or_html_leak",
    "filler_phrase",
    "too_long",
    "unnatural_prosody",
    "math_misread",
    "truncated",
    "other",
]
DatasetSplit = Literal["train", "val", "test"]
ModelBackend = Literal[
    "naive_js",
    "base_qwen3_0.6b",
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


class DomSegment(StrictModel):
    segment_id: str = Field(min_length=1)
    doc_id: str = Field(min_length=1)
    order_index: int = Field(ge=0)
    kind: BlockKind
    raw_html: str = Field(min_length=1)
    plain_text: str = Field(min_length=1)
    context_heading: str | None = None
    char_count: int = Field(ge=0)


class VerifierCheckResult(StrictModel):
    name: str = Field(min_length=1)
    passed: bool
    score: float = Field(ge=0.0, le=1.0)
    details: str = ""


class DeterministicVerification(StrictModel):
    all_passed: bool
    numeric_parity: float = Field(ge=0.0, le=1.0)
    tts_hygiene: float = Field(ge=0.0, le=1.0)
    length_budget: float = Field(ge=0.0, le=1.0)
    checks: list[VerifierCheckResult] = Field(default_factory=list)


class SpokenRewriteTrace(StrictModel):
    segment: DomSegment
    spoken_text: str = Field(min_length=1)
    lineage: LineageFields
    verification: DeterministicVerification | None = None
    latency_ms: float | None = Field(default=None, ge=0.0)
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    estimated_cost_usd: float | None = Field(default=None, ge=0.0)
    created_at_iso: str = Field(min_length=1)


class HumanReviewSubmission(StrictModel):
    trace_id: str = Field(min_length=1)
    doc_id: str = Field(min_length=1)
    segment_id: str = Field(min_length=1)
    verdict: ReviewVerdict
    edited_spoken_text: str | None = None
    failure_tags: list[FailureTag] = Field(default_factory=list)
    notes: str = ""
    tts_engine: str = "supertonic-tts-2-onnx"
    listened_duration_ms: float | None = Field(default=None, ge=0.0)
    lineage: LineageFields

    @model_validator(mode="after")
    def require_edited_text_for_edit(self) -> "HumanReviewSubmission":
        if self.verdict == "edit" and not (self.edited_spoken_text and self.edited_spoken_text.strip()):
            raise ValueError("edited_spoken_text must be non-empty when verdict is 'edit'.")
        return self


class HumanReviewRecord(HumanReviewSubmission):
    review_id: str = Field(min_length=1)
    recorded_at_iso: str = Field(min_length=1)
    mlflow_logged: bool = False


class JudgeAssessment(StrictModel):
    trace_id: str = Field(min_length=1)
    scorer_name: str = Field(min_length=1)
    passed: bool
    score: float | None = Field(default=None, ge=0.0, le=1.0)
    rationale: str = Field(min_length=1)
    judge_model: str = Field(min_length=1)
    judge_input_tokens: int | None = Field(default=None, ge=0)
    judge_output_tokens: int | None = Field(default=None, ge=0)


class DatasetExportRow(StrictModel):
    """Strict public-safe export allowlist (rejects mlflow.user and mlflow.source.*)."""

    row_id: str = Field(min_length=1)
    split: DatasetSplit
    doc_id: str = Field(min_length=1)
    segment_id: str = Field(min_length=1)
    block_kind: BlockKind
    context_heading: str | None = None
    raw_html: str = Field(min_length=1)
    plain_text: str = Field(min_length=1)
    chosen_spoken_text: str = Field(min_length=1)
    rejected_spoken_text: str | None = None
    failure_tags: list[FailureTag] = Field(default_factory=list)
    verification: DeterministicVerification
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
