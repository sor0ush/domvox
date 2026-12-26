"""Multi-step MLflow 3 traced Teacher Agent and spoken_clarity judge smoke runner."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import sys
import tempfile
import threading
import time
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import mlflow
import mlflow.genai
from mlflow.entities.model_registry import PromptVersion
from mlflow.genai.scorers import Guidelines

from contracts.schema import (
    AgentTrace,
    DeterministicChecks,
    JudgeReview,
    LineageFields,
    SegmentBlock,
)
from packages.eval_pipeline.clients import (
    REPO_ROOT,
    get_judge_model,
    get_teacher_base_url,
    get_teacher_client,
    get_teacher_models,
    load_project_env,
)
from packages.eval_pipeline.html_parser import (
    PARSER_VERSION,
    inspect_html_structure,
    parse_html_segments,
)
from packages.eval_pipeline.mlflow_tracking import (
    DEFAULT_EXPERIMENT_NAME,
    configure_mlflow,
    get_corpus_version,
)
from packages.eval_pipeline.privacy import assert_file_is_pii_safe
from packages.eval_pipeline.verifiers import (
    length_budget,
    numeric_parity,
    run_deterministic_verifiers,
    tts_hygiene,
)

PROMPT_NAME = "table-to-speech"
PROMPT_ALIAS = "production"  # MLflow 3.19 reserves alias names like "v1".
MAX_SMOKE_BATCH = 5
MAX_BATCH_SIZE = 3000
LARGE_TABLE_ROW_THRESHOLD = 15
DEFAULT_TEACHER_MAX_TOKENS = 4096
_AUTOLOG_LOCK = threading.Lock()
_AUTOLOG_ENABLED = False

TABLE_TO_SPEECH_TEMPLATE = """You are a clear, natural voice narrator converting a structured HTML section (table, formula, code, or list) inside a longer article into fluent spoken prose for a hands-free listener with no screen.

Rules (follow every rule strictly):
- Output ONLY the spoken prose to read aloud. Zero markdown, zero bullet lists, zero headings, zero backticks, zero pipe characters, zero LaTeX backslashes, zero raw HTML tags or entities, zero arrows or checkmarks, and zero chatbot chatter or meta-labels (never say "Sure", "Here is the spoken version", "Summary:", or "Spoken version:").
- Orient the eyes-free listener smoothly in the flow of the article using the surrounding context (document title, section heading, caption, or preceding sentence). Use natural spoken transitions such as "Here we have a table comparing...", "Next is a pricing table...", or "Here is the formula for..." instead of stiff screen captions like "This table shows...", "This table lists...", "This table summarizes...", or "This is a table of...", or jumping cold into raw symbols.
- For tables: bind every value cleanly to its column header, row label, colspan/rowspan group, and unit/currency (dollars, USD in millions, euros, percent, milliseconds, basis points, gigabytes, tokens per second, per month). Group naturally by entity or row so a listener without a screen can follow easily without robotic "For X: ... For Y: ..." colon repetition. Stay strictly faithful to labels in the table and surrounding context—never invent outside category labels or classifications not supported by the source (for example, do not group a vitamin under minerals).
- For math formulas: open with a brief spoken signpost naming what the formula represents when context provides it, then read the equation ONCE in clean spoken English (for example "one over sigma", "one half", "squared", "square root of", "the quantity x minus mu over sigma"). Never drop a numerator like "one", never say "open parenthesis" or "close parenthesis", and never repeat the same equation twice with "In other words...".
- Ignore hidden .katex-html fallback nodes and footnote superscript markers when reading math or tables.
- For detailed reading mode (reading_mode="detailed"): preserve EVERY numeric value, unit, currency, and percentage from the source accurately.
- For summary reading mode (reading_mode="summary"): give a concise 50 to 150 word spoken overview orienting the listener to what the table covers, naming every unit/currency family in the headers, and citing grounded key figures or ranges without inventing any numbers.

Context:
- Reading mode: {{ reading_mode }}
- Block kind: {{ block_kind }}
- Surrounding context: {{ surrounding_context }}
- Structure summary: {{ structure_summary }}

Source HTML:
{{ raw_html }}
"""

SPOKEN_CLARITY_GUIDELINES = [
    (
        "The output must sound like a natural hands-free voice narrator seamlessly reading a section inside an article. "
        "When `surrounding_context.preceding_text` already introduces the equation or table (for example ending with 'is:' or 'is given by:'), "
        "continuing directly into the spoken formula or table without repeating a redundant lead-in is natural and acceptable; "
        "otherwise orient the listener smoothly (such as 'Here we have a table...' or 'Next up is...') rather than using stiff screen captions "
        "('This table shows...'), raw cell-by-cell dumps, or robotic 'For X: ...' repetition."
    ),
    (
        "Units, currencies, percentages, and table/caption header meanings must be accurately bound to their row or entity values without inventing ungrounded facts. "
        "Context details present in `surrounding_context` (such as `document_title`, `heading_path`, `caption`, or `preceding_text`, e.g., serving size or probe description) are valid grounding, NOT hallucinations, "
        "and silent HTML superscript footnote markers such as `<sup>1</sup>` should be omitted. "
        "When `reading_mode` is 'detailed', preserve all source data numbers (including leading 'one' in math fractions) and read math formulas once cleanly without 'open/close parenthesis' syntax. "
        "When `reading_mode` is 'summary', a concise high-level overview naming the units/currencies and grounded key figures or ranges is expected—omitting intermediate table cells is intentional and must NOT be penalized."
    ),
    (
        "The output must contain no markdown syntax, no LaTeX backslashes or delimiters, no raw HTML tags or entities, "
        "no unpronounced symbols/checkmarks, and no chatbot meta-chatter or meta-labels."
    ),
]

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def ensure_table_to_speech_prompt() -> PromptVersion:
    """Register or load the versioned table-to-speech prompt and point alias 'production'."""
    alias_uri = f"prompts:/{PROMPT_NAME}@{PROMPT_ALIAS}"
    existing = mlflow.genai.load_prompt(alias_uri, allow_missing=True)
    if existing is not None and existing.template == TABLE_TO_SPEECH_TEMPLATE:
        return existing

    prompt_version = mlflow.genai.register_prompt(
        name=PROMPT_NAME,
        template=TABLE_TO_SPEECH_TEMPLATE,
        commit_message="Register domvox table-to-speech teacher prompt",
        tags={"project": "domvox", "task": "table-to-speech"},
    )
    mlflow.genai.set_prompt_alias(
        name=PROMPT_NAME,
        alias=PROMPT_ALIAS,
        version=prompt_version.version,
    )
    return prompt_version


def enable_openai_autolog() -> None:
    """Enable MLflow 3 OpenAI autologging once in a thread-safe manner."""
    global _AUTOLOG_ENABLED
    if _AUTOLOG_ENABLED:
        return
    with _AUTOLOG_LOCK:
        if _AUTOLOG_ENABLED:
            return
        mlflow.openai.autolog(silent=True)
        _AUTOLOG_ENABLED = True


def _clean_llm_output(
    text: str | None,
    *,
    model: str | None = None,
    finish_reason: str | None = None,
    has_reasoning: bool = False,
) -> str:
    ctx_parts: list[str] = []
    if model:
        ctx_parts.append(f"model={model}")
    if finish_reason:
        ctx_parts.append(f"finish_reason={finish_reason}")
    if has_reasoning:
        ctx_parts.append("has_reasoning=True")
    ctx_suffix = f" ({', '.join(ctx_parts)})" if ctx_parts else ""

    if not text:
        raise ValueError(f"Teacher model returned empty message content{ctx_suffix}.")
    cleaned = _THINK_BLOCK_RE.sub("", text).strip()
    if "<think>" in cleaned.lower():
        raise ValueError(f"Teacher model truncated inside unclosed <think> block{ctx_suffix}.")
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in {'"', "'"}:
        cleaned = cleaned[1:-1].strip()
    cleaned = (
        cleaned.replace("\u2011", "-")
        .replace("\u00a0", " ")
        .replace("\u202f", " ")
        .replace("\u2009", " ")
        .strip()
    )
    if not cleaned:
        raise ValueError(
            f"Teacher model returned empty content after stripping reasoning tags{ctx_suffix}."
        )
    return cleaned


def parse_teacher_models_arg(raw: str | None) -> list[str] | None:
    """Parse a comma-separated --teacher-models CLI string into deduplicated IDs."""
    if raw is None:
        return None
    stripped = raw.strip()
    if not stripped:
        return None
    models: list[str] = []
    seen: set[str] = set()
    for part in stripped.split(","):
        name = part.strip()
        if name and name not in seen:
            seen.add(name)
            models.append(name)
    return models or None


def assign_teachers_to_segments(
    segments: list[SegmentBlock],
    teacher_models: list[str],
    *,
    assignment: str = "stratified",
) -> list[tuple[SegmentBlock, str]]:
    """Assign teacher models to segments using 'stratified' round-robin or 'all' overlap."""
    if not teacher_models:
        raise ValueError("teacher_models must contain at least one model ID.")
    if assignment not in {"stratified", "all"}:
        raise ValueError(f"Unsupported assignment mode: {assignment!r} (expected 'stratified' or 'all').")
    if assignment == "all":
        return [(seg, model) for model in teacher_models for seg in segments]

    bucket_counters: dict[tuple[str, str], int] = {}
    tasks: list[tuple[SegmentBlock, str]] = []
    for seg in segments:
        bucket = (seg.kind, seg.reading_mode)
        pos = bucket_counters.get(bucket, 0)
        tasks.append((seg, teacher_models[pos % len(teacher_models)]))
        bucket_counters[bucket] = pos + 1
    return tasks


def _summarize_by_teacher(traces: Iterable[AgentTrace]) -> dict[str, dict[str, Any]]:
    stats: dict[str, dict[str, Any]] = {}
    for trace in traces:
        key = trace.lineage.model_artifact_id
        entry = stats.setdefault(
            key,
            {
                "trace_count": 0,
                "passed_count": 0,
                "pass_rate": 0.0,
                "input_tokens": 0,
                "output_tokens": 0,
            },
        )
        entry["trace_count"] += 1
        if trace.deterministic_checks and trace.deterministic_checks.all_passed:
            entry["passed_count"] += 1
        entry["input_tokens"] += trace.input_tokens or 0
        entry["output_tokens"] += trace.output_tokens or 0
    for entry in stats.values():
        cnt = entry["trace_count"]
        entry["pass_rate"] = round(entry["passed_count"] / cnt, 4) if cnt else 0.0
    return dict(sorted(stats.items()))


def _extract_usage(response: Any) -> tuple[int, int]:
    usage = getattr(response, "usage", None)
    if usage is None:
        return 0, 0
    in_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
    out_tok = int(getattr(usage, "completion_tokens", 0) or 0)
    return in_tok, out_tok


def _format_context(segment: SegmentBlock) -> str:
    ctx = segment.surrounding_context
    payload = {
        "document_title": ctx.document_title,
        "heading_path": ctx.heading_path,
        "caption": ctx.caption,
        "preceding_text": ctx.preceding_text,
        "following_text": ctx.following_text,
    }
    return json.dumps(payload, ensure_ascii=False)


def _avg_verifier_score(checks: DeterministicChecks) -> float:
    return (checks.numeric_parity + checks.tts_hygiene + checks.length_budget) / 3.0


@mlflow.trace(name="inspect_html_structure", span_type="TOOL")
def inspect_segment_structure(segment: SegmentBlock) -> dict[str, Any]:
    """Step 1: inspect HTML headers, spans, KaTeX/MathML flags, and reading mode."""
    return inspect_html_structure(
        segment.raw_html,
        kind=segment.kind,
        reading_mode=segment.reading_mode,
        row_count=segment.row_count,
        caption=segment.surrounding_context.caption,
    )


@mlflow.trace(name="draft_spoken_prose")
def draft_spoken_prose(
    segment: SegmentBlock,
    structure: dict[str, Any],
    prompt_uri: str,
    *,
    client: Any,
    model: str,
    max_tokens: int = DEFAULT_TEACHER_MAX_TOKENS,
) -> tuple[str, str, int, int]:
    """Step 2: load registered MLflow prompt inside trace and draft natural spoken prose."""
    prompt = mlflow.genai.load_prompt(prompt_uri)
    rendered = prompt.format(
        reading_mode=segment.reading_mode,
        block_kind=segment.kind,
        surrounding_context=_format_context(segment),
        structure_summary=json.dumps(structure, ensure_ascii=False),
        raw_html=segment.raw_html,
    )
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": rendered}],
        max_tokens=max_tokens,
    )
    choice = response.choices[0]
    raw_content = choice.message.content
    finish_reason = getattr(choice, "finish_reason", None)
    has_reasoning = bool(getattr(choice.message, "reasoning_content", None))
    in_tok, out_tok = _extract_usage(response)
    return (
        _clean_llm_output(
            raw_content,
            model=model,
            finish_reason=finish_reason,
            has_reasoning=has_reasoning,
        ),
        prompt.uri,
        in_tok,
        out_tok,
    )


@mlflow.trace(name="verify_spoken_prose", span_type="EVALUATOR")
def verify_spoken_prose(segment: SegmentBlock, spoken_text: str) -> DeterministicChecks:
    """Step 3: run deterministic numeric_parity, tts_hygiene, and length_budget checks."""
    return run_deterministic_verifiers(
        segment.raw_html,
        spoken_text,
        reading_mode=segment.reading_mode,
        kind=segment.kind,
        row_count=segment.row_count,
    )


@mlflow.trace(name="self_repair_spoken_prose")
def self_repair_spoken_prose(
    segment: SegmentBlock,
    structure: dict[str, Any],
    failed_draft: str,
    checks: DeterministicChecks,
    *,
    client: Any,
    model: str,
    max_tokens: int = DEFAULT_TEACHER_MAX_TOKENS,
) -> tuple[str, int, int]:
    """Step 4: perform a single targeted repair when any deterministic verifier fails."""
    failures = [
        f"- {c.name} (score={c.score}): {c.details}"
        for c in checks.checks
        if not c.passed
    ]
    repair_prompt = (
        "Revise the spoken read-aloud draft below to fix ALL listed verifier failures.\n"
        "Output ONLY the corrected natural spoken prose for a hands-free listener "
        "(zero markdown, zero LaTeX, zero HTML/glyphs, zero chatbot chatter or labels).\n\n"
        f"Reading mode: {segment.reading_mode}\n"
        f"Block kind: {segment.kind}\n"
        f"Structure summary: {json.dumps(structure, ensure_ascii=False)}\n\n"
        "Verifier failures to fix:\n"
        + "\n".join(failures)
        + "\n\nPrevious draft:\n"
        + failed_draft
        + "\n\nSource HTML:\n"
        + segment.raw_html
    )
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": repair_prompt}],
        max_tokens=max_tokens,
    )
    choice = response.choices[0]
    raw_content = choice.message.content
    finish_reason = getattr(choice, "finish_reason", None)
    has_reasoning = bool(getattr(choice.message, "reasoning_content", None))
    in_tok, out_tok = _extract_usage(response)
    return (
        _clean_llm_output(
            raw_content,
            model=model,
            finish_reason=finish_reason,
            has_reasoning=has_reasoning,
        ),
        in_tok,
        out_tok,
    )


def run_teacher_agent(
    segment: SegmentBlock,
    *,
    prompt_uri: str | None = None,
    corpus_version: str | None = None,
    max_tokens: int = DEFAULT_TEACHER_MAX_TOKENS,
    teacher_model: str | None = None,
    client_override: tuple[Any, str] | None = None,
    provider_base_url_override: str | None = None,
) -> AgentTrace:
    """Execute the traced multi-step Teacher Agent on one SegmentBlock."""
    if client_override is not None:
        client, model = client_override
        provider_base_url = provider_base_url_override
    else:
        enable_openai_autolog()
        if teacher_model is None:
            client, model = get_teacher_client()
        else:
            client, model = get_teacher_client(model=teacher_model)
        provider_base_url = get_teacher_base_url()

    resolved_corpus_version = corpus_version or get_corpus_version()
    target_prompt_uri = prompt_uri or f"prompts:/{PROMPT_NAME}@{PROMPT_ALIAS}"
    model_artifact_id = f"teacher:{model}"

    state: dict[str, Any] = {}
    started = time.perf_counter()

    @mlflow.trace(name="teacher_agent")
    def _pipeline(doc_id: str, segment_id: str, reading_mode: str, raw_html: str) -> dict[str, Any]:
        del doc_id, segment_id, reading_mode, raw_html
        structure = inspect_segment_structure(segment)
        draft_text, resolved_prompt_uri, in_tok, out_tok = draft_spoken_prose(
            segment,
            structure,
            target_prompt_uri,
            client=client,
            model=model,
            max_tokens=max_tokens,
        )
        checks = verify_spoken_prose(segment, draft_text)
        final_text = draft_text
        final_checks = checks
        repaired = False

        if not checks.all_passed:
            repaired_text, rep_in, rep_out = self_repair_spoken_prose(
                segment,
                structure,
                draft_text,
                checks,
                client=client,
                model=model,
                max_tokens=max_tokens,
            )
            in_tok += rep_in
            out_tok += rep_out
            repaired_checks = verify_spoken_prose(segment, repaired_text)
            if repaired_checks.all_passed or (
                _avg_verifier_score(repaired_checks) >= _avg_verifier_score(checks)
            ):
                final_text = repaired_text
                final_checks = repaired_checks
            repaired = True

        trace_id = mlflow.get_active_trace_id() or ""
        trace_metadata = {
            "corpus_version": resolved_corpus_version,
            "parser_version": PARSER_VERSION,
            "prompt_uri": resolved_prompt_uri,
            "trace_id": trace_id,
            "label_source": "teacher_agent",
            "model_artifact_id": model_artifact_id,
        }
        if provider_base_url:
            trace_metadata["provider_base_url"] = provider_base_url

        mlflow.update_current_trace(
            metadata=trace_metadata,
            tags={
                "doc_id": segment.doc_id,
                "segment_id": segment.segment_id,
                "block_kind": segment.kind,
                "reading_mode": segment.reading_mode,
                "teacher_model": model,
                "repaired": str(repaired).lower(),
            },
        )
        state.update(
            {
                "trace_id": trace_id,
                "prompt_uri": resolved_prompt_uri,
                "spoken_text": final_text,
                "checks": final_checks,
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "repaired": repaired,
            }
        )
        return {
            "spoken_text": final_text,
            "reading_mode": segment.reading_mode,
            "repaired": repaired,
            "all_passed": final_checks.all_passed,
        }

    _pipeline(segment.doc_id, segment.segment_id, segment.reading_mode, segment.raw_html)
    latency_ms = round((time.perf_counter() - started) * 1000.0, 2)

    lineage = LineageFields(
        corpus_version=resolved_corpus_version,
        parser_version=PARSER_VERSION,
        prompt_uri=state["prompt_uri"],
        trace_id=state["trace_id"],
        label_source="teacher_agent",
        model_artifact_id=model_artifact_id,
        provider_base_url=provider_base_url,
    )
    return AgentTrace(
        segment=segment,
        spoken_text=state["spoken_text"],
        reading_mode=segment.reading_mode,
        lineage=lineage,
        deterministic_checks=state["checks"],
        latency_ms=latency_ms,
        input_tokens=state["input_tokens"],
        output_tokens=state["output_tokens"],
        estimated_cost_usd=0.0,
        created_at_iso=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    )


def build_spoken_clarity_judge(model: str | None = None) -> Guidelines:
    """Build the cross-family Guidelines judge strictly via clients.get_judge_model()."""
    judge_model = model if model is not None else get_judge_model()
    return Guidelines(
        name="spoken_clarity",
        guidelines=SPOKEN_CLARITY_GUIDELINES,
        model=judge_model,
    )


def _extract_judge_feedback(eval_result: Any, scorer_name: str) -> dict[str, Any]:
    run_id = getattr(eval_result, "run_id", None)
    if run_id:
        traces = mlflow.search_traces(run_id=run_id, return_type="list", flush=True)
        for tr in traces:
            for assessment in getattr(tr.info, "assessments", None) or []:
                if getattr(assessment, "name", None) != scorer_name:
                    continue
                fb = getattr(assessment, "feedback", None)
                value = getattr(fb, "value", None) if fb is not None else None
                rationale = getattr(assessment, "rationale", None) or ""
                meta = dict(getattr(assessment, "metadata", None) or {})
                return {
                    "value": value,
                    "rationale": rationale,
                    "metadata": meta,
                }

    result_df = getattr(eval_result, "result_df", None)
    if result_df is not None and not result_df.empty:
        row = result_df.iloc[0]
        value = row.get(f"{scorer_name}/value")
        rationale = row.get(f"{scorer_name}/rationale") or ""
        return {"value": value, "rationale": str(rationale), "metadata": {}}

    raise RuntimeError(f"Could not locate '{scorer_name}' assessment in evaluation result.")


def run_judge_smoke_test(
    trace: AgentTrace,
    *,
    judge_model: str | None = None,
) -> JudgeReview:
    """Run a 1-item mlflow.genai.evaluate() smoke test using Guidelines('spoken_clarity')."""
    resolved_model = judge_model if judge_model is not None else get_judge_model()
    judge = build_spoken_clarity_judge(model=resolved_model)
    dataset = [
        {
            "inputs": {
                "doc_id": trace.segment.doc_id,
                "segment_id": trace.segment.segment_id,
                "kind": trace.segment.kind,
                "reading_mode": trace.reading_mode,
                "row_count": trace.segment.row_count,
                "surrounding_context": trace.segment.surrounding_context.model_dump(),
                "raw_html": trace.segment.raw_html,
            },
            "outputs": trace.spoken_text,
        }
    ]
    eval_result = mlflow.genai.evaluate(
        data=dataset,
        scorers=[judge, numeric_parity, tts_hygiene, length_budget],
    )
    extracted = _extract_judge_feedback(eval_result, "spoken_clarity")
    val_str = str(extracted["value"]).strip().lower()
    passed = val_str in {"yes", "true", "pass", "1", "1.0"}
    meta = extracted["metadata"]

    in_tok = meta.get("mlflow.assessment.judgeInputTokens")
    out_tok = meta.get("mlflow.assessment.judgeOutputTokens")
    rationale = str(extracted["rationale"]).strip() or f"spoken_clarity={val_str}"

    return JudgeReview(
        trace_id=trace.lineage.trace_id,
        scorer_name="spoken_clarity",
        passed=passed,
        score=1.0 if passed else 0.0,
        rationale=rationale,
        failure_tags=[],
        judge_model=resolved_model,
        judge_input_tokens=int(in_tok) if isinstance(in_tok, (int, float, str)) and str(in_tok).isdigit() else None,
        judge_output_tokens=int(out_tok) if isinstance(out_tok, (int, float, str)) and str(out_tok).isdigit() else None,
        lineage=trace.lineage,
    )


def save_agent_traces_jsonl(traces: Iterable[AgentTrace], output_path: Path) -> Path:
    """Validate AgentTrace rows, PII-scan, and write atomically."""
    validated = [AgentTrace.model_validate(item) for item in traces]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".traces_", suffix=".jsonl", dir=str(output_path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            for trace in validated:
                handle.write(trace.model_dump_json() + "\n")
        assert_file_is_pii_safe(tmp_path)
        os.replace(tmp_path, output_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return output_path


def select_smoke_segments(samples_dir: Path, max_samples: int = 3) -> list[SegmentBlock]:
    """Select up to 5 diverse smoke-test segments (default 3: table, math, large summary)."""
    if max_samples < 1 or max_samples > MAX_SMOKE_BATCH:
        raise ValueError(
            f"Budget guard: max_samples must be between 1 and {MAX_SMOKE_BATCH} (got {max_samples})."
        )

    candidates: list[SegmentBlock] = []

    p1 = samples_dir / "01_saas_pricing_grid.html"
    if p1.is_file():
        segs1 = parse_html_segments(p1.read_text(encoding="utf-8"), p1.stem)
        table1 = next((s for s in segs1 if s.kind == "table"), None)
        if table1 is not None:
            candidates.append(table1.model_copy(update={"reading_mode": "detailed"}))

    p2 = samples_dir / "04_katex_calculus_and_algebra.html"
    if p2.is_file():
        segs2 = parse_html_segments(p2.read_text(encoding="utf-8"), p2.stem)
        math2 = next(
            (s for s in segs2 if s.kind == "math" and re.search(r"\d", s.plain_text)),
            next((s for s in segs2 if s.kind == "math"), None),
        )
        if math2 is not None:
            candidates.append(math2.model_copy(update={"reading_mode": "detailed"}))

    p3 = samples_dir / "06_large_28row_benchmark_table.html"
    if p3.is_file():
        segs3 = parse_html_segments(p3.read_text(encoding="utf-8"), p3.stem)
        table3 = next((s for s in segs3 if s.kind == "table"), None)
        if table3 is not None:
            candidates.append(table3.model_copy(update={"reading_mode": "summary"}))

    if len(candidates) < max_samples:
        for path in sorted(samples_dir.glob("*.html")):
            if len(candidates) >= max_samples:
                break
            segs = parse_html_segments(path.read_text(encoding="utf-8"), path.stem)
            for seg in segs:
                if seg.kind in {"table", "math"} and seg.segment_id not in {
                    c.segment_id for c in candidates
                }:
                    candidates.append(seg)
                    break

    return candidates[:max_samples]


def select_batch_segments(
    samples_dir: Path,
    max_samples: int = 48,
    *,
    include_both_table_modes: bool = True,
) -> list[SegmentBlock]:
    """Select table/math blocks across corpus samples (primary + optional table summaries)."""
    if max_samples < 1 or max_samples > MAX_BATCH_SIZE:
        raise ValueError(
            f"Budget guard: batch max_samples must be between 1 and {MAX_BATCH_SIZE} (got {max_samples})."
        )

    primary: list[SegmentBlock] = []
    secondary: list[SegmentBlock] = []
    for path in sorted(samples_dir.glob("*.html")):
        segs = parse_html_segments(path.read_text(encoding="utf-8"), path.stem)
        for seg in segs:
            if seg.kind == "table":
                is_large = (seg.row_count or 0) >= LARGE_TABLE_ROW_THRESHOLD
                if is_large:
                    primary.append(seg.model_copy(update={"reading_mode": "summary"}))
                else:
                    primary.append(seg.model_copy(update={"reading_mode": "detailed"}))
                    if include_both_table_modes:
                        secondary.append(seg.model_copy(update={"reading_mode": "summary"}))
            elif seg.kind == "math":
                primary.append(seg.model_copy(update={"reading_mode": "detailed"}))

    return (primary + secondary)[:max_samples]


def _load_existing_traces(path: Path) -> list[AgentTrace]:
    if not path.is_file():
        return []
    traces: list[AgentTrace] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        traces.append(AgentTrace.model_validate_json(line))
    return traces


def run_batch_generation(
    max_samples: int = 48,
    *,
    include_both_table_modes: bool = True,
    resume: bool = False,
    samples_dir: Path | None = None,
    artifacts_dir: Path | None = None,
    output_path: Path | None = None,
    workers: int = 1,
    checkpoint_every: int | None = None,
    tracking_uri: str | None = None,
    experiment_name: str = DEFAULT_EXPERIMENT_NAME,
    max_tokens: int = DEFAULT_TEACHER_MAX_TOKENS,
    teacher_models: list[str] | None = None,
    assignment: str = "stratified",
    client_override: tuple[Any, str] | None = None,
    provider_base_url_override: str | None = None,
) -> tuple[list[AgentTrace], list[dict[str, str]]]:
    """Run resumable, checkpointed Teacher Agent batch generation."""
    if max_samples < 1 or max_samples > MAX_BATCH_SIZE:
        raise ValueError(
            f"Budget guard: batch max_samples must be 1..{MAX_BATCH_SIZE} (got {max_samples})."
        )

    resolved_workers = max(1, min(8, workers))
    if client_override is None:
        load_project_env()
        active_models = list(teacher_models) if teacher_models else get_teacher_models()
        enable_openai_autolog()
        shared_client: Any = None
        for model_id in active_models:
            validated_client, _ = get_teacher_client(model=model_id)
            if shared_client is None:
                shared_client = validated_client
        shared_base_url: str | None = get_teacher_base_url()
    else:
        shared_client = client_override[0]
        active_models = list(teacher_models) if teacher_models else [client_override[1]]
        shared_base_url = provider_base_url_override

    configure_mlflow(tracking_uri=tracking_uri, experiment_name=experiment_name)
    prompt_version = ensure_table_to_speech_prompt()

    resolved_samples = samples_dir or (REPO_ROOT / "corpus" / "samples")
    resolved_artifacts = artifacts_dir or (REPO_ROOT / "artifacts")
    resolved_output = output_path or (resolved_artifacts / "traces.jsonl")
    segments = select_batch_segments(
        resolved_samples,
        max_samples=max_samples,
        include_both_table_modes=include_both_table_modes,
    )
    tasks = assign_teachers_to_segments(segments, active_models, assignment=assignment)
    corpus_version = get_corpus_version()

    traces: list[AgentTrace] = _load_existing_traces(resolved_output) if resume else []
    if assignment == "all":
        completed_keys: set[tuple[str, ...]] = {
            (
                t.segment.doc_id,
                t.segment.segment_id,
                t.reading_mode,
                t.lineage.prompt_uri,
                t.lineage.model_artifact_id,
            )
            for t in traces
        }
    else:
        completed_keys = {
            (t.segment.doc_id, t.segment.segment_id, t.reading_mode, t.lineage.prompt_uri)
            for t in traces
        }
    errors: list[dict[str, str]] = []
    total = len(tasks)
    resolved_ckpt = (
        checkpoint_every
        if checkpoint_every is not None and checkpoint_every >= 1
        else (1 if total <= 10 else 10)
    )

    pending: list[tuple[int, SegmentBlock, str, tuple[str, ...]]] = []
    for idx, (segment, assigned_model) in enumerate(tasks, start=1):
        artifact_id = f"teacher:{assigned_model}"
        key: tuple[str, ...] = (
            (segment.doc_id, segment.segment_id, segment.reading_mode, prompt_version.uri, artifact_id)
            if assignment == "all"
            else (segment.doc_id, segment.segment_id, segment.reading_mode, prompt_version.uri)
        )
        if key in completed_keys:
            print(
                f"[{idx}/{total}] {segment.doc_id} {segment.kind} {segment.reading_mode} "
                f"model={assigned_model} SKIP (cached)",
                file=sys.stderr,
                flush=True,
            )
            continue
        pending.append((idx, segment, assigned_model, key))

    lock = threading.Lock()
    new_count = 0
    last_saved_count = 0
    backoff_delays = (2.0, 5.0)

    def _process_one(
        idx: int, segment: SegmentBlock, assigned_model: str, key: tuple[str, ...]
    ) -> None:
        nonlocal new_count, last_saved_count
        last_exc: Exception | None = None
        trace: AgentTrace | None = None
        for attempt in range(3):
            try:
                trace = run_teacher_agent(
                    segment,
                    prompt_uri=prompt_version.uri,
                    corpus_version=corpus_version,
                    max_tokens=max_tokens,
                    client_override=(shared_client, assigned_model),
                    provider_base_url_override=shared_base_url,
                )
                break
            except Exception as exc:
                last_exc = exc
                if attempt < 2 and client_override is None:
                    time.sleep(backoff_delays[attempt])

        if trace is None:
            err_msg = str(last_exc) if last_exc is not None else "unknown error"
            with lock:
                errors.append(
                    {
                        "doc_id": segment.doc_id,
                        "segment_id": segment.segment_id,
                        "reading_mode": segment.reading_mode,
                        "teacher_model": assigned_model,
                        "error": err_msg,
                    }
                )
                print(
                    f"[{idx}/{total}] {segment.doc_id} {segment.kind} {segment.reading_mode} "
                    f"model={assigned_model} ERROR: {err_msg}",
                    file=sys.stderr,
                    flush=True,
                )
            return

        with lock:
            traces.append(trace)
            completed_keys.add(key)
            new_count += 1
            if new_count - last_saved_count >= resolved_ckpt:
                save_agent_traces_jsonl(traces, resolved_output)
                last_saved_count = new_count
            checks = trace.deterministic_checks
            all_passed = checks.all_passed if checks else False
            np_score = checks.numeric_parity if checks else 0.0
            hyg_score = checks.tts_hygiene if checks else 0.0
            lb_score = checks.length_budget if checks else 0.0
            latency_s = (trace.latency_ms or 0.0) / 1000.0
            print(
                f"[{idx}/{total}] {segment.doc_id} {segment.kind} {segment.reading_mode} "
                f"model={assigned_model} pass={all_passed} ({np_score}/{hyg_score}/{lb_score}) "
                f"{latency_s:.1f}s {trace.input_tokens or 0}/{trace.output_tokens or 0} tok",
                file=sys.stderr,
                flush=True,
            )

    try:
        if resolved_workers == 1 or len(pending) <= 1:
            for idx, segment, assigned_model, key in pending:
                _process_one(idx, segment, assigned_model, key)
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=resolved_workers) as pool:
                futures = [
                    pool.submit(_process_one, idx, segment, assigned_model, key)
                    for idx, segment, assigned_model, key in pending
                ]
                for future in concurrent.futures.as_completed(futures):
                    future.result()
    finally:
        with lock:
            if new_count > last_saved_count:
                save_agent_traces_jsonl(traces, resolved_output)
                last_saved_count = new_count

    return traces, errors


def run_smoke_test(
    max_samples: int = 3,
    *,
    run_judge_on_first: bool = True,
    samples_dir: Path | None = None,
    artifacts_dir: Path | None = None,
    output_path: Path | None = None,
    tracking_uri: str | None = None,
    experiment_name: str = DEFAULT_EXPERIMENT_NAME,
    teacher_models: list[str] | None = None,
    max_tokens: int = DEFAULT_TEACHER_MAX_TOKENS,
) -> tuple[list[AgentTrace], JudgeReview | None]:
    """Run the budget-capped Teacher Agent smoke test plus optional Judge smoke test."""
    if max_samples < 1 or max_samples > MAX_SMOKE_BATCH:
        raise ValueError(
            f"Budget guard: smoke test max_samples must be 1..{MAX_SMOKE_BATCH} (got {max_samples})."
        )

    load_project_env()
    if teacher_models is not None:
        if not teacher_models:
            raise ValueError("teacher_models must contain at least one model ID.")
        for model_id in teacher_models:
            get_teacher_client(model=model_id)

    configure_mlflow(tracking_uri=tracking_uri, experiment_name=experiment_name)
    prompt_version = ensure_table_to_speech_prompt()

    resolved_samples = samples_dir or (REPO_ROOT / "corpus" / "samples")
    resolved_artifacts = artifacts_dir or (REPO_ROOT / "artifacts")
    resolved_output = output_path or (resolved_artifacts / "smoke_traces.jsonl")
    segments = select_smoke_segments(resolved_samples, max_samples=max_samples)
    corpus_version = get_corpus_version()

    traces: list[AgentTrace] = []
    judge_review: JudgeReview | None = None

    if teacher_models is None:
        for segment in segments:
            trace = run_teacher_agent(
                segment,
                prompt_uri=prompt_version.uri,
                corpus_version=corpus_version,
                max_tokens=max_tokens,
            )
            traces.append(trace)
        if run_judge_on_first and traces:
            judge_review = run_judge_smoke_test(traces[0])
            traces[0] = traces[0].model_copy(update={"judge_review": judge_review})
    else:
        for model_id in teacher_models:
            first_idx: int | None = None
            for segment in segments:
                trace = run_teacher_agent(
                    segment,
                    prompt_uri=prompt_version.uri,
                    corpus_version=corpus_version,
                    max_tokens=max_tokens,
                    teacher_model=model_id,
                )
                if first_idx is None:
                    first_idx = len(traces)
                traces.append(trace)
                checks = trace.deterministic_checks
                all_passed = checks.all_passed if checks else False
                latency_s = (trace.latency_ms or 0.0) / 1000.0
                print(
                    f"[smoke {model_id}] {segment.doc_id} {segment.kind} {segment.reading_mode} "
                    f"pass={all_passed} {latency_s:.1f}s "
                    f"{trace.input_tokens or 0}/{trace.output_tokens or 0} tok",
                    file=sys.stderr,
                    flush=True,
                )
            if run_judge_on_first and first_idx is not None:
                jr = run_judge_smoke_test(traces[first_idx])
                traces[first_idx] = traces[first_idx].model_copy(update={"judge_review": jr})
                if judge_review is None:
                    judge_review = jr

    save_agent_traces_jsonl(traces, resolved_output)
    return traces, judge_review


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run domvox Teacher Agent smoke or batch generation.")
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument("--smoke", action="store_true", help="Run <=3-sample Teacher + 1-item Judge smoke test.")
    mode_group.add_argument("--batch", action="store_true", help="Run resumable Teacher batch generation (T-12/T-15).")
    parser.add_argument("--max-samples", type=int, default=None, help="Sample cap (default 3 for --smoke, 48 for --batch).")
    parser.add_argument("--samples-dir", type=Path, default=None, help="Directory of standalone HTML samples.")
    parser.add_argument("--output", type=Path, default=None, help="Output JSONL path.")
    parser.add_argument("--workers", type=int, default=1, help="Concurrent Teacher workers for --batch (1..8).")
    parser.add_argument("--checkpoint-every", type=int, default=None, help="Save JSONL every N completed traces.")
    parser.add_argument("--teacher-models", type=str, default=None, help="Comma-separated Teacher model IDs (optional).")
    parser.add_argument(
        "--assignment",
        choices=("stratified", "all"),
        default="stratified",
        help="How to assign --teacher-models across segments ('stratified' or 'all').",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_TEACHER_MAX_TOKENS,
        help=f"Max completion tokens per Teacher call (default {DEFAULT_TEACHER_MAX_TOKENS}).",
    )
    parser.add_argument("--skip-judge", action="store_true", help="Skip the 1-item Judge smoke test.")
    parser.add_argument("--resume", action="store_true", help="Resume --batch from existing output JSONL.")
    parser.add_argument("--primary-only", action="store_true", help="Generate primary mode only per table/math block.")
    args = parser.parse_args(argv)

    parsed_models = parse_teacher_models_arg(args.teacher_models)

    if args.batch:
        resolved_max = args.max_samples if args.max_samples is not None else 48
        traces, errors = run_batch_generation(
            max_samples=resolved_max,
            include_both_table_modes=not args.primary_only,
            resume=args.resume,
            samples_dir=args.samples_dir,
            output_path=args.output,
            workers=args.workers,
            checkpoint_every=args.checkpoint_every,
            max_tokens=args.max_tokens,
            teacher_models=parsed_models,
            assignment=args.assignment,
        )
        total = len(traces)
        passed = sum(1 for t in traces if t.deterministic_checks and t.deterministic_checks.all_passed)
        np_avg = round(sum((t.deterministic_checks.numeric_parity if t.deterministic_checks else 0.0) for t in traces) / total, 4) if total else 0.0
        hyg_avg = round(sum((t.deterministic_checks.tts_hygiene if t.deterministic_checks else 0.0) for t in traces) / total, 4) if total else 0.0
        lb_avg = round(sum((t.deterministic_checks.length_budget if t.deterministic_checks else 0.0) for t in traces) / total, 4) if total else 0.0
        failed_items = [
            {
                "doc_id": t.segment.doc_id,
                "segment_id": t.segment.segment_id,
                "kind": t.segment.kind,
                "reading_mode": t.reading_mode,
                "model_artifact_id": t.lineage.model_artifact_id,
                "failures": [
                    {"name": c.name, "score": c.score, "details": c.details}
                    for c in (t.deterministic_checks.checks if t.deterministic_checks else [])
                    if not c.passed
                ],
            }
            for t in traces
            if not (t.deterministic_checks and t.deterministic_checks.all_passed)
        ]
        summary = {
            "trace_count": total,
            "error_count": len(errors),
            "passed_count": passed,
            "pass_rate": round(passed / total, 4) if total else 0.0,
            "avg_numeric_parity": np_avg,
            "avg_tts_hygiene": hyg_avg,
            "avg_length_budget": lb_avg,
            "total_input_tokens": sum(t.input_tokens or 0 for t in traces),
            "total_output_tokens": sum(t.output_tokens or 0 for t in traces),
            "by_teacher": _summarize_by_teacher(traces),
            "corpus_version": traces[-1].lineage.corpus_version if traces else get_corpus_version(),
            "prompt_uri": traces[-1].lineage.prompt_uri if traces else None,
            "failed_items": failed_items,
            "errors": errors,
        }
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    resolved_max = args.max_samples if args.max_samples is not None else 3
    traces, judge_review = run_smoke_test(
        max_samples=resolved_max,
        run_judge_on_first=not args.skip_judge,
        samples_dir=args.samples_dir,
        output_path=args.output,
        teacher_models=parsed_models,
        max_tokens=args.max_tokens,
    )
    summary = {
        "trace_count": len(traces),
        "by_teacher": _summarize_by_teacher(traces),
        "traces": [
            {
                "trace_id": t.lineage.trace_id,
                "model_artifact_id": t.lineage.model_artifact_id,
                "doc_id": t.segment.doc_id,
                "segment_id": t.segment.segment_id,
                "kind": t.segment.kind,
                "reading_mode": t.reading_mode,
                "prompt_uri": t.lineage.prompt_uri,
                "all_passed": t.deterministic_checks.all_passed if t.deterministic_checks else None,
                "numeric_parity": t.deterministic_checks.numeric_parity if t.deterministic_checks else None,
                "tts_hygiene": t.deterministic_checks.tts_hygiene if t.deterministic_checks else None,
                "length_budget": t.deterministic_checks.length_budget if t.deterministic_checks else None,
                "latency_ms": t.latency_ms,
                "input_tokens": t.input_tokens,
                "output_tokens": t.output_tokens,
                "word_count": len(t.spoken_text.split()),
                "verifier_details": [
                    {"name": c.name, "passed": c.passed, "details": c.details}
                    for c in (t.deterministic_checks.checks if t.deterministic_checks else [])
                ],
                "spoken_text": t.spoken_text,
            }
            for t in traces
        ],
        "judge_review": (
            {
                "trace_id": judge_review.trace_id,
                "scorer_name": judge_review.scorer_name,
                "passed": judge_review.passed,
                "score": judge_review.score,
                "judge_input_tokens": judge_review.judge_input_tokens,
                "judge_output_tokens": judge_review.judge_output_tokens,
                "rationale": judge_review.rationale,
            }
            if judge_review is not None
            else None
        ),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
