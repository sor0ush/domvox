"""Held-out 4-way benchmark pipeline for T-19 (frozen 185-row test split).

Evaluates all four ModelBackend arms identically:
  1. naive_js
  2. base_qwen3.5_0.8b
  3. finetuned_onnx
  4. teacher_frontier

Scores every output with deterministic verifiers (`numeric_parity`, `tts_hygiene`,
`length_budget`) and the calibrated cross-family MLflow 3 `spoken_clarity` Judge
(`mlflow.genai.evaluate()` + `Guidelines`), validates summaries against
`contracts.schema.EvalBenchmarkSummary`, computes exact paired McNemar tests,
logs summary runs to local SQLite MLflow 3 (`sqlite:///mlruns.db`), and saves
a PII-checked `artifacts/t19_benchmark_report.json`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import mlflow
import mlflow.genai
from mlflow.genai.scorers import Guidelines
from pydantic import Field

from contracts.schema import (
    BlockKind,
    DatasetExportRow,
    DeterministicChecks,
    EvalBenchmarkSummary,
    ModelBackend,
    ReadingMode,
    SegmentBlock,
    StrictModel,
)
from packages.eval_pipeline.clients import REPO_ROOT, get_judge_model, load_project_env
from packages.eval_pipeline.eval_suite import (
    JUDGE_RUBRIC_ALIAS,
    JUDGE_RUBRIC_PROMPT_NAME,
    SPOKEN_CLARITY_SCORER_NAME,
    CalibrationItem,
    _extract_eval_outcomes,
    _save_json_atomic,
)
from packages.eval_pipeline.html_parser import inspect_html_structure
from packages.eval_pipeline.mlflow_tracking import configure_mlflow
from packages.eval_pipeline.privacy import assert_file_is_pii_safe
from packages.eval_pipeline.teacher_agent import (
    SPOKEN_CLARITY_GUIDELINES,
    ensure_table_to_speech_prompt,
    run_teacher_agent,
)
from packages.eval_pipeline.verifiers import run_deterministic_verifiers

BENCHMARK_EXPERIMENT_NAME = "domvox-benchmark-t19"
BACKENDS_ORDER: tuple[ModelBackend, ...] = (
    "naive_js",
    "base_qwen3.5_0.8b",
    "finetuned_onnx",
    "teacher_frontier",
)
PAIRED_COMPARISONS: tuple[tuple[ModelBackend, ModelBackend], ...] = (
    ("finetuned_onnx", "base_qwen3.5_0.8b"),
    ("finetuned_onnx", "naive_js"),
    ("finetuned_onnx", "teacher_frontier"),
)
DEFAULT_FRONTIER_MODEL = "moonshotai/Kimi-K2.6"

# Conservative (input, output) USD per 1M tokens for budget tracking.
MODEL_PRICING_USD_PER_M: dict[str, tuple[float, float]] = {
    "moonshotai/Kimi-K2.6": (0.75, 3.50),
    "zai-org/GLM-5.4": (1.40, 4.40),
    "zai-org/GLM-5.3": (0.90, 3.20),
    "moonshotai/Kimi-K3.1-Pro": (2.30, 11.50),
    "deepseek-ai/DeepSeek-V4.1-Flash": (0.20, 0.75),
}
_STARTER_DOC_RE = re.compile(r"^\d{2}_")


class BenchmarkPrediction(StrictModel):
    """Single prediction row produced by one benchmark backend arm."""

    row_id: str = Field(min_length=1)
    doc_id: str = Field(min_length=1)
    segment_id: str = Field(min_length=1)
    block_kind: BlockKind
    reading_mode: ReadingMode
    backend: ModelBackend
    spoken_text: str = ""
    latency_ms: float = Field(ge=0.0)
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    estimated_cost_usd: float = Field(default=0.0, ge=0.0)
    corpus_version: str = Field(min_length=1)
    parser_version: str = Field(min_length=1)
    prompt_uri: str = Field(min_length=1)
    model_artifact_id: str = Field(min_length=1)
    provider_base_url: str | None = None


class ScoredBenchmarkItem(StrictModel):
    """Prediction augmented with deterministic checks and calibrated Judge verdict."""

    row_id: str = Field(min_length=1)
    doc_id: str = Field(min_length=1)
    segment_id: str = Field(min_length=1)
    block_kind: BlockKind
    reading_mode: ReadingMode
    backend: ModelBackend
    spoken_text: str = ""
    latency_ms: float = Field(ge=0.0)
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    estimated_cost_usd: float = Field(default=0.0, ge=0.0)
    corpus_version: str = Field(min_length=1)
    parser_version: str = Field(min_length=1)
    prompt_uri: str = Field(min_length=1)
    model_artifact_id: str = Field(min_length=1)
    provider_base_url: str | None = None
    deterministic_checks: DeterministicChecks
    judge_passed: bool
    judge_rationale: str = ""
    judge_input_tokens: int | None = Field(default=None, ge=0)
    judge_output_tokens: int | None = Field(default=None, ge=0)
    judge_model: str = Field(min_length=1)


def _strip_model_prefix(model_id: str) -> str:
    cleaned = model_id.strip()
    for prefix in ("openai:/", "teacher:", "base:", "onnx:"):
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix) :]
    return cleaned


def estimate_cost_usd(model_id: str, input_tokens: int, output_tokens: int) -> float:
    bare = _strip_model_prefix(model_id)
    pricing = MODEL_PRICING_USD_PER_M.get(bare)
    if pricing is None:
        return 0.0
    in_rate, out_rate = pricing
    return round((input_tokens * in_rate + output_tokens * out_rate) / 1_000_000.0, 6)


def compute_percentile(values: list[float], pct: float) -> float:
    """Linear-interpolated percentile over numeric values."""
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo = int(idx)
    hi = min(lo + 1, len(ordered) - 1)
    frac = idx - lo
    return round(ordered[lo] + (ordered[hi] - ordered[lo]) * frac, 3)


def mcnemar_exact_pvalue(b: int, c: int) -> float:
    """Two-sided exact McNemar test p-value via binomial sum (no scipy dependency)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Sum binomial tails for both sides; clamp to 1.0.
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2.0**n)
    return round(min(1.0, 2.0 * tail), 6)


def _read_jsonl(path: Path, model_cls: type[Any]) -> list[Any]:
    if not path.is_file():
        return []
    rows: list[Any] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        stripped = raw_line.strip()
        if stripped:
            rows.append(model_cls.model_validate_json(stripped))
    return rows


def _save_jsonl_atomic(items: list[Any], output_path: Path, *, check_pii: bool = True) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".t19_", suffix=".jsonl", dir=str(output_path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            for item in items:
                if hasattr(item, "model_dump_json"):
                    handle.write(item.model_dump_json() + "\n")
                else:
                    handle.write(json.dumps(item, ensure_ascii=False) + "\n")
        if check_pii:
            assert_file_is_pii_safe(tmp_path)
        os.replace(tmp_path, output_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return output_path


def _check_map(checks: DeterministicChecks) -> dict[str, bool]:
    return {c.name: c.passed for c in checks.checks}


def reconstruct_segment_from_export_row(
    row: DatasetExportRow,
    order_index: int = 0,
) -> SegmentBlock:
    """Reconstruct SegmentBlock with computed table row_count for fair evaluation."""
    row_count: int | None = None
    if row.block_kind == "table":
        meta = inspect_html_structure(
            row.raw_html,
            kind=row.block_kind,
            reading_mode=row.reading_mode,
            caption=row.surrounding_context.caption,
        )
        raw_rc = meta.get("row_count")
        row_count = int(raw_rc) if isinstance(raw_rc, int) else None
    return SegmentBlock(
        segment_id=row.segment_id,
        doc_id=row.doc_id,
        order_index=order_index,
        kind=row.block_kind,
        raw_html=row.raw_html,
        plain_text=row.plain_text,
        surrounding_context=row.surrounding_context,
        reading_mode=row.reading_mode,
        char_count=len(row.plain_text),
        row_count=row_count,
    )


def run_naive_js_benchmark(
    test_path: Path,
    out_path: Path,
    *,
    max_items: int | None = None,
) -> dict[str, Any]:
    """Run apps/workbench/scripts/run_naive_baseline.ts via Bun."""
    workbench_dir = REPO_ROOT / "apps" / "workbench"
    cmd = [
        "bun",
        "run",
        "scripts/run_naive_baseline.ts",
        "--input",
        str(test_path.resolve()),
        "--output",
        str(out_path.resolve()),
    ]
    if max_items is not None:
        cmd.extend(["--max-items", str(max_items)])
    proc = subprocess.run(cmd, cwd=str(workbench_dir), capture_output=True, text=True, check=True)
    return json.loads(proc.stdout.strip())


def run_frontier_teacher_benchmark(
    test_path: Path,
    out_path: Path,
    *,
    frontier_model: str = DEFAULT_FRONTIER_MODEL,
    max_tokens: int = 8192,
    workers: int = 4,
    resume: bool = True,
    max_items: int | None = None,
    checkpoint_every: int = 5,
    tracking_uri: str | None = None,
    experiment_name: str = BENCHMARK_EXPERIMENT_NAME,
    client_override: tuple[Any, str] | None = None,
    prompt_uri_override: str | None = None,
) -> dict[str, Any]:
    """Generate teacher_frontier predictions on the frozen test split with resumable checkpoints."""
    rows: list[DatasetExportRow] = _read_jsonl(test_path, DatasetExportRow)
    if max_items is not None:
        rows = rows[:max_items]
    if not rows:
        raise ValueError(f"No DatasetExportRow items loaded from {test_path}")

    if client_override is None:
        load_project_env()
    configure_mlflow(tracking_uri=tracking_uri, experiment_name=experiment_name)
    resolved_prompt_uri = prompt_uri_override or ensure_table_to_speech_prompt().uri

    existing_by_id: dict[str, BenchmarkPrediction] = {}
    if resume and out_path.is_file():
        for prev in _read_jsonl(out_path, BenchmarkPrediction):
            if prev.spoken_text.strip():
                existing_by_id[prev.row_id] = prev

    pending: list[tuple[int, DatasetExportRow]] = [
        (idx, row) for idx, row in enumerate(rows) if row.row_id not in existing_by_id
    ]
    predictions_by_id = dict(existing_by_id)
    errors: list[dict[str, str]] = []
    max_workers = max(1, min(8, workers))
    step_size = max(1, checkpoint_every)

    def _run_one(item: tuple[int, DatasetExportRow]) -> BenchmarkPrediction:
        idx, row = item
        segment = reconstruct_segment_from_export_row(row, order_index=idx)
        trace = run_teacher_agent(
            segment,
            prompt_uri=resolved_prompt_uri,
            corpus_version=row.corpus_version,
            max_tokens=max_tokens,
            teacher_model=frontier_model if client_override is None else None,
            client_override=client_override,
        )
        in_tok = int(trace.input_tokens or 0)
        out_tok = int(trace.output_tokens or 0)
        cost_usd = estimate_cost_usd(trace.lineage.model_artifact_id, in_tok, out_tok)
        return BenchmarkPrediction(
            row_id=row.row_id,
            doc_id=row.doc_id,
            segment_id=row.segment_id,
            block_kind=row.block_kind,
            reading_mode=row.reading_mode,
            backend="teacher_frontier",
            spoken_text=trace.spoken_text,
            latency_ms=float(trace.latency_ms or 0.0),
            input_tokens=in_tok,
            output_tokens=out_tok,
            estimated_cost_usd=cost_usd,
            corpus_version=row.corpus_version,
            parser_version=trace.lineage.parser_version,
            prompt_uri=trace.lineage.prompt_uri,
            model_artifact_id=trace.lineage.model_artifact_id,
            provider_base_url=trace.lineage.provider_base_url,
        )

    completed_now = 0
    for start in range(0, len(pending), step_size):
        chunk = pending[start : start + step_size]
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            future_map = {pool.submit(_run_one, item): item for item in chunk}
            for future in concurrent.futures.as_completed(future_map):
                _, row = future_map[future]
                try:
                    pred = future.result()
                    predictions_by_id[pred.row_id] = pred
                    completed_now += 1
                except Exception as exc:
                    errors.append({"row_id": row.row_id, "doc_id": row.doc_id, "error": str(exc)})
                    print(
                        f"[frontier error] {row.doc_id} ({row.row_id}): {exc}",
                        file=sys.stderr,
                        flush=True,
                    )

        ordered = [predictions_by_id[r.row_id] for r in rows if r.row_id in predictions_by_id]
        _save_jsonl_atomic(ordered, out_path)
        print(
            f"[frontier {len(ordered)}/{len(rows)}] completed_now={completed_now} "
            f"errors={len(errors)} saved={out_path}",
            file=sys.stderr,
            flush=True,
        )

    ordered = [predictions_by_id[r.row_id] for r in rows if r.row_id in predictions_by_id]
    if not pending:
        _save_jsonl_atomic(ordered, out_path)

    total_in = sum(p.input_tokens for p in ordered)
    total_out = sum(p.output_tokens for p in ordered)
    total_cost = round(sum(p.estimated_cost_usd for p in ordered), 6)
    n = len(ordered)
    projected_185_cost = round((total_cost / n) * 185.0, 4) if n else 0.0
    latencies = [p.latency_ms for p in ordered]
    return {
        "backend": "teacher_frontier",
        "frontier_model": frontier_model,
        "output_path": str(out_path),
        "target_count": len(rows),
        "completed_count": n,
        "completed_this_run": completed_now,
        "error_count": len(errors),
        "errors": errors,
        "total_input_tokens": total_in,
        "total_output_tokens": total_out,
        "total_estimated_cost_usd": total_cost,
        "projected_185_cost_usd": projected_185_cost,
        "p50_latency_ms": compute_percentile(latencies, 50.0),
        "p95_latency_ms": compute_percentile(latencies, 95.0),
    }


def _score_arm_predictions(
    backend: ModelBackend,
    test_rows: list[DatasetExportRow],
    predictions: list[BenchmarkPrediction],
    *,
    scored_out_path: Path,
    judge_scorer: Any,
    judge_model_name: str,
    chunk_size: int,
    max_workers: int,
    resume: bool,
    scorer_override: Any | None,
) -> list[ScoredBenchmarkItem]:
    test_by_id = {r.row_id: r for r in test_rows}
    pred_by_id = {p.row_id: p for p in predictions}
    expected_ids = set(test_by_id)
    actual_ids = set(pred_by_id)
    if expected_ids != actual_ids:
        missing = sorted(expected_ids - actual_ids)[:5]
        extra = sorted(actual_ids - expected_ids)[:5]
        raise RuntimeError(
            f"Prediction set mismatch for backend={backend!r}: "
            f"expected={len(expected_ids)} actual={len(actual_ids)} "
            f"missing_sample={missing} extra_sample={extra}"
        )

    existing_scored: dict[str, ScoredBenchmarkItem] = {}
    if resume and scored_out_path.is_file():
        for prev in _read_jsonl(scored_out_path, ScoredBenchmarkItem):
            existing_scored[prev.row_id] = prev

    os.environ["MLFLOW_GENAI_EVAL_MAX_WORKERS"] = str(max(1, min(8, max_workers)))
    scored_by_id: dict[str, ScoredBenchmarkItem] = {}
    to_judge: list[tuple[DatasetExportRow, BenchmarkPrediction, DeterministicChecks]] = []

    for idx, row in enumerate(test_rows):
        pred = pred_by_id[row.row_id]
        seg = reconstruct_segment_from_export_row(row, order_index=idx)
        checks = run_deterministic_verifiers(
            row.raw_html,
            pred.spoken_text,
            reading_mode=row.reading_mode,
            kind=row.block_kind,
            row_count=seg.row_count,
        )
        prev = existing_scored.get(row.row_id)
        if prev is not None and prev.spoken_text == pred.spoken_text:
            scored_by_id[row.row_id] = prev.model_copy(
                update={
                    "deterministic_checks": checks,
                    "latency_ms": pred.latency_ms,
                    "estimated_cost_usd": pred.estimated_cost_usd,
                }
            )
            continue

        if not pred.spoken_text.strip():
            scored_by_id[row.row_id] = ScoredBenchmarkItem(
                **pred.model_dump(),
                deterministic_checks=checks,
                judge_passed=False,
                judge_rationale="Empty output.",
                judge_input_tokens=0,
                judge_output_tokens=0,
                judge_model=judge_model_name,
            )
            continue

        to_judge.append((row, pred, checks))

    resolved_chunk = max(1, chunk_size)
    total_to_judge = len(to_judge)
    judged_now = 0
    backoff_delays = (10.0, 20.0)

    for start in range(0, total_to_judge, resolved_chunk):
        batch = to_judge[start : start + resolved_chunk]
        batch_items = [
            CalibrationItem(
                item_id=f"{backend}::{row.row_id}",
                trace_id=f"{backend}::{row.row_id}",
                doc_id=row.doc_id,
                segment_id=row.segment_id,
                kind=row.block_kind,
                reading_mode=row.reading_mode,
                row_count=reconstruct_segment_from_export_row(row).row_count,
                surrounding_context=row.surrounding_context.model_dump(),
                raw_html=row.raw_html,
                spoken_text=pred.spoken_text,
                expected_pass=True,
                category=f"{row.block_kind}_{row.reading_mode}",
            )
            for row, pred, _ in batch
        ]
        eval_data = [
            {
                "inputs": {
                    "item_id": item.item_id,
                    "doc_id": item.doc_id,
                    "segment_id": item.segment_id,
                    "kind": item.kind,
                    "reading_mode": item.reading_mode,
                    "row_count": item.row_count,
                    "surrounding_context": item.surrounding_context,
                    "raw_html": item.raw_html,
                },
                "outputs": item.spoken_text,
            }
            for item in batch_items
        ]
        outcomes: dict[str, dict[str, Any]] | None = None
        last_exc: Exception | None = None
        max_attempts = 3 if scorer_override is None else 1
        for attempt in range(max_attempts):
            try:
                eval_result = mlflow.genai.evaluate(data=eval_data, scorers=[judge_scorer])
                outcomes = _extract_eval_outcomes(
                    eval_result, batch_items, SPOKEN_CLARITY_SCORER_NAME
                )
                break
            except Exception as exc:
                last_exc = exc
                if attempt + 1 < max_attempts:
                    delay = backoff_delays[min(attempt, len(backoff_delays) - 1)]
                    print(
                        f"[t19 judge retry {attempt + 1}/{max_attempts - 1}] {backend} "
                        f"chunk@{start} failed ({exc}); sleeping {delay:.0f}s",
                        file=sys.stderr,
                        flush=True,
                    )
                    time.sleep(delay)
        if outcomes is None:
            raise last_exc if last_exc is not None else RuntimeError("Judge chunk failed.")

        chunk_pass = 0
        for row, pred, checks in batch:
            out = outcomes[f"{backend}::{row.row_id}"]
            passed = bool(out["judge_pass"])
            if passed:
                chunk_pass += 1
            scored_by_id[row.row_id] = ScoredBenchmarkItem(
                **pred.model_dump(),
                deterministic_checks=checks,
                judge_passed=passed,
                judge_rationale=str(out["rationale"]).strip()
                or f"{SPOKEN_CLARITY_SCORER_NAME}={out['raw_value']}",
                judge_input_tokens=out["judge_input_tokens"],
                judge_output_tokens=out["judge_output_tokens"],
                judge_model=judge_model_name,
            )

        judged_now += len(batch)
        ordered = [scored_by_id[r.row_id] for r in test_rows if r.row_id in scored_by_id]
        _save_jsonl_atomic(ordered, scored_out_path)
        print(
            f"[t19 {backend} {judged_now}/{total_to_judge}] chunk={len(batch)} "
            f"passed={chunk_pass}/{len(batch)} saved={scored_out_path}",
            file=sys.stderr,
            flush=True,
        )

    ordered = [scored_by_id[r.row_id] for r in test_rows]
    _save_jsonl_atomic(ordered, scored_out_path)
    return ordered


def _summarize_bucket(items: list[ScoredBenchmarkItem]) -> dict[str, Any]:
    n = len(items)
    if n == 0:
        return {"count": 0}
    np_pass = sum(1 for x in items if _check_map(x.deterministic_checks).get("numeric_parity"))
    hyg_pass = sum(1 for x in items if _check_map(x.deterministic_checks).get("tts_hygiene"))
    len_pass = sum(1 for x in items if _check_map(x.deterministic_checks).get("length_budget"))
    det_pass = sum(1 for x in items if x.deterministic_checks.all_passed)
    j_pass = sum(1 for x in items if x.judge_passed)
    both_pass = sum(1 for x in items if x.deterministic_checks.all_passed and x.judge_passed)
    return {
        "count": n,
        "numeric_parity_rate": round(np_pass / n, 4),
        "tts_hygiene_rate": round(hyg_pass / n, 4),
        "length_budget_rate": round(len_pass / n, 4),
        "det_all_passed_rate": round(det_pass / n, 4),
        "judge_pass_rate": round(j_pass / n, 4),
        "both_passed_rate": round(both_pass / n, 4),
    }


def _compute_arm_summary(
    backend: ModelBackend,
    items: list[ScoredBenchmarkItem],
    judge_model_name: str,
) -> tuple[EvalBenchmarkSummary, dict[str, Any]]:
    n = len(items)
    latencies = [x.latency_ms for x in items]
    np_pass = sum(1 for x in items if _check_map(x.deterministic_checks).get("numeric_parity"))
    hyg_pass = sum(1 for x in items if _check_map(x.deterministic_checks).get("tts_hygiene"))
    len_pass = sum(1 for x in items if _check_map(x.deterministic_checks).get("length_budget"))
    det_pass = sum(1 for x in items if x.deterministic_checks.all_passed)
    j_pass = sum(1 for x in items if x.judge_passed)
    both_pass = sum(1 for x in items if x.deterministic_checks.all_passed and x.judge_passed)
    total_cost = round(sum(x.estimated_cost_usd for x in items), 6)

    contract_summary = EvalBenchmarkSummary(
        backend=backend,
        corpus_version=items[0].corpus_version,
        parser_version=items[0].parser_version,
        prompt_uri=items[0].prompt_uri,
        model_artifact_id=items[0].model_artifact_id,
        sample_count=n,
        numeric_parity_rate=round(np_pass / n, 4),
        tts_hygiene_rate=round(hyg_pass / n, 4),
        judge_pass_rate=round(j_pass / n, 4),
        p50_latency_ms=compute_percentile(latencies, 50.0),
        p95_latency_ms=compute_percentile(latencies, 95.0),
        total_estimated_cost_usd=total_cost,
    )

    by_kind_mode_groups: dict[str, list[ScoredBenchmarkItem]] = defaultdict(list)
    by_cohort_groups: dict[str, list[ScoredBenchmarkItem]] = defaultdict(list)
    for item in items:
        by_kind_mode_groups[f"{item.block_kind}_{item.reading_mode}"].append(item)
        cohort = "starter_holdout" if _STARTER_DOC_RE.match(item.doc_id) else "generated_holdout"
        by_cohort_groups[cohort].append(item)

    j_in_tok = sum(x.judge_input_tokens or 0 for x in items)
    j_out_tok = sum(x.judge_output_tokens or 0 for x in items)
    extended: dict[str, Any] = {
        **contract_summary.model_dump(),
        "det_all_passed_rate": round(det_pass / n, 4),
        "length_budget_rate": round(len_pass / n, 4),
        "both_passed_rate": round(both_pass / n, 4),
        "mean_numeric_parity_score": round(
            sum(x.deterministic_checks.numeric_parity for x in items) / n, 4
        ),
        "mean_tts_hygiene_score": round(
            sum(x.deterministic_checks.tts_hygiene for x in items) / n, 4
        ),
        "empty_output_count": sum(1 for x in items if not x.spoken_text.strip()),
        "avg_word_count": round(sum(len(x.spoken_text.split()) for x in items) / n, 1),
        "total_input_tokens": sum(x.input_tokens for x in items),
        "total_output_tokens": sum(x.output_tokens for x in items),
        "judge_input_tokens": j_in_tok,
        "judge_output_tokens": j_out_tok,
        "estimated_judge_cost_usd": estimate_cost_usd(judge_model_name, j_in_tok, j_out_tok),
        "by_kind_mode": {
            k: _summarize_bucket(v) for k, v in sorted(by_kind_mode_groups.items())
        },
        "by_cohort": {k: _summarize_bucket(v) for k, v in sorted(by_cohort_groups.items())},
    }
    return contract_summary, extended


def compute_paired_comparisons(
    scored_by_backend: dict[ModelBackend, list[ScoredBenchmarkItem]],
) -> dict[str, dict[str, Any]]:
    """Compute two-sided exact McNemar comparisons across paired held-out rows."""
    metric_extractors = {
        "judge_pass_rate": lambda x: bool(x.judge_passed),
        "numeric_parity_rate": lambda x: bool(
            _check_map(x.deterministic_checks).get("numeric_parity")
        ),
        "tts_hygiene_rate": lambda x: bool(_check_map(x.deterministic_checks).get("tts_hygiene")),
        "both_passed_rate": lambda x: bool(x.deterministic_checks.all_passed and x.judge_passed),
    }
    results: dict[str, dict[str, Any]] = {}
    for cand, base in PAIRED_COMPARISONS:
        cand_map = {x.row_id: x for x in scored_by_backend[cand]}
        base_map = {x.row_id: x for x in scored_by_backend[base]}
        row_ids = sorted(set(cand_map) & set(base_map))
        n = len(row_ids)
        comp_metrics: dict[str, Any] = {}
        for metric_name, fn in metric_extractors.items():
            cand_only = 0
            base_only = 0
            cand_wins = 0
            base_wins = 0
            for rid in row_ids:
                c_ok = fn(cand_map[rid])
                b_ok = fn(base_map[rid])
                if c_ok:
                    cand_wins += 1
                if b_ok:
                    base_wins += 1
                if c_ok and not b_ok:
                    cand_only += 1
                elif b_ok and not c_ok:
                    base_only += 1
            comp_metrics[metric_name] = {
                "n": n,
                "candidate_rate": round(cand_wins / n, 4) if n else 0.0,
                "baseline_rate": round(base_wins / n, 4) if n else 0.0,
                "delta": round((cand_wins - base_wins) / n, 4) if n else 0.0,
                "candidate_only_pass": cand_only,
                "baseline_only_pass": base_only,
                "mcnemar_exact_p": mcnemar_exact_pvalue(cand_only, base_only),
            }
        results[f"{cand}_vs_{base}"] = comp_metrics
    return results


def _log_arm_to_mlflow(
    contract_summary: EvalBenchmarkSummary,
    extended: dict[str, Any],
    judge_model_name: str,
) -> str:
    if mlflow.active_run() is not None:
        mlflow.end_run()
    with mlflow.start_run(run_name=f"t19-{contract_summary.backend}") as run:
        mlflow.log_params(
            {
                "backend": contract_summary.backend,
                "corpus_version": contract_summary.corpus_version,
                "parser_version": contract_summary.parser_version,
                "prompt_uri": contract_summary.prompt_uri,
                "model_artifact_id": contract_summary.model_artifact_id,
                "judge_model": judge_model_name,
                "sample_count": str(contract_summary.sample_count),
            }
        )
        mlflow.log_metrics(
            {
                "numeric_parity_rate": contract_summary.numeric_parity_rate,
                "tts_hygiene_rate": contract_summary.tts_hygiene_rate,
                "length_budget_rate": extended["length_budget_rate"],
                "det_all_passed_rate": extended["det_all_passed_rate"],
                "judge_pass_rate": contract_summary.judge_pass_rate,
                "both_passed_rate": extended["both_passed_rate"],
                "mean_numeric_parity_score": extended["mean_numeric_parity_score"],
                "mean_tts_hygiene_score": extended["mean_tts_hygiene_score"],
                "p50_latency_ms": contract_summary.p50_latency_ms,
                "p95_latency_ms": contract_summary.p95_latency_ms,
                "total_estimated_cost_usd": contract_summary.total_estimated_cost_usd,
            }
        )
        return str(run.info.run_id)


def evaluate_four_way_benchmark(
    *,
    test_path: Path | None = None,
    preds_dir: Path | None = None,
    report_out: Path | None = None,
    chunk_size: int = 25,
    max_workers: int = 4,
    resume: bool = True,
    tracking_uri: str | None = None,
    experiment_name: str = BENCHMARK_EXPERIMENT_NAME,
    scorer_override: Any | None = None,
    judge_model_override: str | None = None,
) -> dict[str, Any]:
    """Score all 4 ModelBackend prediction files identically and write the T-19 report."""
    if scorer_override is None:
        load_project_env()
    configure_mlflow(tracking_uri=tracking_uri, experiment_name=experiment_name)

    resolved_test = test_path or (REPO_ROOT / "artifacts" / "dataset_export" / "data" / "test.jsonl")
    resolved_dir = preds_dir or (REPO_ROOT / "artifacts" / "t19")
    resolved_report = report_out or (REPO_ROOT / "artifacts" / "t19_benchmark_report.json")

    test_rows: list[DatasetExportRow] = _read_jsonl(resolved_test, DatasetExportRow)
    if not test_rows:
        raise ValueError(f"Test split is empty: {resolved_test}")

    if scorer_override is not None:
        judge_scorer = scorer_override
        resolved_judge_model = judge_model_override or "override-scorer"
    else:
        resolved_judge_model = judge_model_override or get_judge_model()
        judge_scorer = Guidelines(
            name=SPOKEN_CLARITY_SCORER_NAME,
            guidelines=list(SPOKEN_CLARITY_GUIDELINES),
            model=resolved_judge_model,
        )

    scored_by_backend: dict[ModelBackend, list[ScoredBenchmarkItem]] = {}
    summaries: dict[str, dict[str, Any]] = {}
    extended_by_backend: dict[str, dict[str, Any]] = {}
    mlflow_run_ids: dict[str, str] = {}

    for backend in BACKENDS_ORDER:
        pred_path = resolved_dir / f"{backend}_preds.jsonl"
        predictions: list[BenchmarkPrediction] = _read_jsonl(pred_path, BenchmarkPrediction)
        if not predictions:
            raise FileNotFoundError(f"Missing or empty prediction file for {backend}: {pred_path}")

        scored_items = _score_arm_predictions(
            backend,
            test_rows,
            predictions,
            scored_out_path=resolved_dir / f"scored_{backend}.jsonl",
            judge_scorer=judge_scorer,
            judge_model_name=resolved_judge_model,
            chunk_size=chunk_size,
            max_workers=max_workers,
            resume=resume,
            scorer_override=scorer_override,
        )
        scored_by_backend[backend] = scored_items
        contract_summary, extended = _compute_arm_summary(
            backend, scored_items, resolved_judge_model
        )
        run_id = _log_arm_to_mlflow(contract_summary, extended, resolved_judge_model)
        mlflow_run_ids[backend] = run_id
        summaries[backend] = contract_summary.model_dump()
        extended["mlflow_run_id"] = run_id
        extended_by_backend[backend] = extended

    paired_comparisons = compute_paired_comparisons(scored_by_backend)
    total_gen_cost = round(sum(s["total_estimated_cost_usd"] for s in summaries.values()), 6)
    total_judge_in = sum(e["judge_input_tokens"] for e in extended_by_backend.values())
    total_judge_out = sum(e["judge_output_tokens"] for e in extended_by_backend.values())
    total_judge_cost = round(
        sum(e["estimated_judge_cost_usd"] for e in extended_by_backend.values()), 6
    )

    report: dict[str, Any] = {
        "recorded_at_iso": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "experiment_name": experiment_name,
        "test_row_count": len(test_rows),
        "judge_model": resolved_judge_model,
        "judge_rubric_uri": f"prompts:/{JUDGE_RUBRIC_PROMPT_NAME}/1@{JUDGE_RUBRIC_ALIAS}",
        "mlflow_run_ids": mlflow_run_ids,
        "summaries": summaries,
        "backends": extended_by_backend,
        "paired_comparisons": paired_comparisons,
        "totals": {
            "total_generation_cost_usd": total_gen_cost,
            "total_judge_input_tokens": total_judge_in,
            "total_judge_output_tokens": total_judge_out,
            "total_judge_estimated_cost_usd": total_judge_cost,
            "total_estimated_cost_usd": round(total_gen_cost + total_judge_cost, 6),
        },
    }
    _save_json_atomic(report, resolved_report)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run domvox T-19 held-out 4-way benchmark.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run-naive-js", action="store_true")
    mode.add_argument("--run-frontier", action="store_true")
    mode.add_argument("--evaluate", action="store_true")

    default_test = REPO_ROOT / "artifacts" / "dataset_export" / "data" / "test.jsonl"
    parser.add_argument("--test-path", type=Path, default=default_test)
    parser.add_argument("--preds-dir", type=Path, default=REPO_ROOT / "artifacts" / "t19")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--report-out", type=Path, default=REPO_ROOT / "artifacts" / "t19_benchmark_report.json"
    )
    parser.add_argument("--frontier-model", type=str, default=DEFAULT_FRONTIER_MODEL)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-items", type=int, default=None)
    parser.add_argument("--chunk-size", type=int, default=25)
    parser.add_argument("--max-workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)

    if args.run_naive_js:
        out_path = args.output or (args.preds_dir / "naive_js_preds.jsonl")
        summary = run_naive_js_benchmark(args.test_path, out_path, max_items=args.max_items)
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    if args.run_frontier:
        out_path = args.output or (args.preds_dir / "teacher_frontier_preds.jsonl")
        summary = run_frontier_teacher_benchmark(
            args.test_path,
            out_path,
            frontier_model=args.frontier_model,
            max_tokens=args.max_tokens,
            workers=args.workers,
            resume=args.resume,
            max_items=args.max_items,
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0 if summary["error_count"] == 0 else 1

    report = evaluate_four_way_benchmark(
        test_path=args.test_path,
        preds_dir=args.preds_dir,
        report_out=args.report_out,
        chunk_size=args.chunk_size,
        max_workers=args.max_workers,
        resume=args.resume,
    )
    compact = {
        "test_row_count": report["test_row_count"],
        "summaries": report["summaries"],
        "paired_comparisons": report["paired_comparisons"],
        "totals": report["totals"],
    }
    print(json.dumps(compact, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
