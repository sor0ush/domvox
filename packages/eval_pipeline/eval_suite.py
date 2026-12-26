"""MLflow 3 cross-family Judge calibration suite (T-14).

Uses MLflow 3 GenAI APIs only (`mlflow.genai.evaluate`, `Guidelines`, `.register()`,
Prompt Registry). Routes judge configuration strictly through `clients.py`.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import sys

import mlflow
import mlflow.genai
from mlflow.entities.model_registry import PromptVersion
from mlflow.genai.scorers import Guidelines

from contracts.schema import AgentTrace, HumanReview, JudgeReview, StrictModel
from packages.eval_pipeline.clients import (
    REPO_ROOT,
    get_judge_base_url,
    get_judge_model,
    load_project_env,
)
from packages.eval_pipeline.html_parser import parse_html_segments
from packages.eval_pipeline.mlflow_tracking import DEFAULT_EXPERIMENT_NAME, configure_mlflow
from packages.eval_pipeline.privacy import assert_file_is_pii_safe
from packages.eval_pipeline.teacher_agent import SPOKEN_CLARITY_GUIDELINES, save_agent_traces_jsonl
from packages.eval_pipeline.verifiers import (
    length_budget,
    numeric_parity,
    run_deterministic_verifiers,
    tts_hygiene,
)

JUDGE_RUBRIC_PROMPT_NAME = "judge-rubric"
JUDGE_RUBRIC_ALIAS = "aligned-v1"
SPOKEN_CLARITY_SCORER_NAME = "spoken_clarity"
DEFAULT_AGREEMENT_GATE = 0.75


class CalibrationItem(StrictModel):
    item_id: str
    trace_id: str
    doc_id: str
    segment_id: str
    kind: str
    reading_mode: str
    row_count: int | None = None
    surrounding_context: dict[str, Any] = {}
    raw_html: str
    spoken_text: str
    expected_pass: bool
    category: str
    rationale_note: str = ""


def _read_jsonl(path: Path, model_cls: type[Any]) -> list[Any]:
    if not path.is_file():
        return []
    rows: list[Any] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if line:
            rows.append(model_cls.model_validate_json(line))
    return rows


def _select_positive_traces(
    traces: list[AgentTrace],
    reviews_by_trace: dict[str, HumanReview],
    n_positive: int,
) -> list[AgentTrace]:
    approved = [
        t
        for t in traces
        if t.lineage.trace_id in reviews_by_trace
        and reviews_by_trace[t.lineage.trace_id].verdict == "approve"
        and reviews_by_trace[t.lineage.trace_id].script_listenability == "pass"
    ]
    approved.sort(
        key=lambda t: (
            0 if (t.deterministic_checks and t.deterministic_checks.all_passed) else 1,
            0 if t.segment.doc_id == "06_large_28row_benchmark_table" else 1,
            t.segment.doc_id,
            t.segment.segment_id,
            t.reading_mode,
        )
    )

    buckets: dict[tuple[str, str], list[AgentTrace]] = defaultdict(list)
    for t in approved:
        buckets[(t.segment.kind, t.reading_mode)].append(t)

    # Stratified pick across table/detailed, table/summary, and math/detailed.
    target_order = [
        ("table", "detailed", max(1, n_positive // 2)),
        ("table", "summary", max(1, n_positive // 4)),
        ("math", "detailed", max(1, n_positive - max(1, n_positive // 2) - max(1, n_positive // 4))),
    ]
    selected: list[AgentTrace] = []
    selected_ids: set[str] = set()
    used_docs_in_bucket: dict[tuple[str, str], set[str]] = defaultdict(set)

    for kind, mode, quota in target_order:
        bucket = buckets.get((kind, mode), [])
        for trace in bucket:
            if len([s for s in selected if (s.segment.kind, s.reading_mode) == (kind, mode)]) >= quota:
                break
            if trace.segment.doc_id in used_docs_in_bucket[(kind, mode)]:
                continue
            if trace.lineage.trace_id in selected_ids:
                continue
            selected.append(trace)
            selected_ids.add(trace.lineage.trace_id)
            used_docs_in_bucket[(kind, mode)].add(trace.segment.doc_id)

    for trace in approved:
        if len(selected) >= n_positive:
            break
        if trace.lineage.trace_id in selected_ids:
            continue
        selected.append(trace)
        selected_ids.add(trace.lineage.trace_id)

    return selected[:n_positive]


def _build_negative_items(samples_dir: Path, n_negative: int) -> list[CalibrationItem]:
    def _first_seg(filename: str, kind: str):
        path = samples_dir / filename
        segs = parse_html_segments(path.read_text(encoding="utf-8"), path.stem)
        return next(s for s in segs if s.kind == kind)

    specs: list[tuple[str, str, str, str, str, str, str]] = [
        (
            "neg-01-naive-saas",
            "01_saas_pricing_grid.html",
            "table",
            "detailed",
            "naive_robotic_dump",
            (
                "Table: Monthly subscription tiers (USD, billed annually). "
                "Columns are Feature, Starter, Growth, Scale, Enterprise. "
                "Feature Monthly base price; Starter: $0, Growth: $29/mo, Scale: $149/mo, Enterprise: Custom. "
                "Feature Included seats; Starter: 2, Growth: 10, Scale: 50, Enterprise: Unlimited. "
                "Feature Audit log retention; Starter: not applicable, Growth: 30 days, Scale: 1 year, Enterprise: 7 years. "
                "Feature SSO / SAML 2.0; Starter: not applicable, Growth: not applicable, Scale: included, Enterprise: included. "
                "Feature 99.95% uptime SLA; Starter: not applicable, Growth: not applicable, Scale: not applicable, Enterprise: included."
            ),
            "Robotic Naive JS cell-by-cell dump repeating 'not applicable' and raw symbols.",
        ),
        (
            "neg-02-naive-financial",
            "02_financial_units_in_header.html",
            "table",
            "detailed",
            "naive_robotic_dump",
            (
                "This table shows numbers. Columns are Row, A, B, C, D. "
                "For Row 1: 412, 489, 18.7, 94. "
                "For Row 2: 185, 210, 13.5, 42. "
                "For Row 3: 63, 71, 12.7, 15."
            ),
            "Stiff screen caption, robotic 'For Row X:' repetition, missing currency/unit headers.",
        ),
        (
            "neg-03-naive-hardware",
            "10_hardware_spec_matrix_colspan.html",
            "table",
            "detailed",
            "naive_robotic_dump",
            (
                "Table. Row 1: A100; 80; 2.0; 312; not applicable. "
                "Row 2: H100; 80; 3.35; 989; not applicable. "
                "Row 3: L40S; 48; 0.864; 362; not applicable. "
                "Row 4: L4; 24; 0.30; 121; not applicable."
            ),
            "Flat cell dump ignoring colspan header grouping and dropping all hardware units.",
        ),
        (
            "neg-04-dropped-math",
            "04_katex_calculus_and_algebra.html",
            "math",
            "detailed",
            "dropped_numbers_or_math",
            (
                "f of x equals over sigma square root two pi times e to the open parenthesis "
                "minus half open parenthesis x minus mu over sigma close parenthesis squared close parenthesis. "
                "In other words, f of x equals over sigma square root two pi times e to the minus half x minus mu over sigma squared."
            ),
            "Drops leading 'one' numerator, uses open/close parenthesis syntax, and reads equation twice.",
        ),
        (
            "neg-05-dropped-numbers",
            "11_api_rate_limits_and_quotas.html",
            "table",
            "detailed",
            "dropped_numbers_or_math",
            (
                "Here we have a table of API rate limits. The Starter plan allows a modest number of requests, "
                "while higher tiers allow more traffic. For Enterprise, the limit is 999,999 requests per second "
                "at a flat fee of 777 dollars per month."
            ),
            "Drops actual source quota numbers and hallucinates ungrounded figures.",
        ),
        (
            "neg-06-raw-latex",
            "05_mathml_linear_algebra.html",
            "math",
            "detailed",
            "tts_hygiene_violation",
            (
                r"Here is the formula: $$A \mathbf{x} = \lambda \mathbf{x}$$ with "
                r"\frac{1}{\sigma \sqrt{2\pi}} and \sum_{i=1}^{n} x_i^2."
            ),
            "Contains raw LaTeX backslashes and $$ delimiters unpronounceable by TTS.",
        ),
        (
            "neg-07-markdown-pipes",
            "15_cloud_storage_tiered_pricing.html",
            "table",
            "detailed",
            "tts_hygiene_violation",
            (
                "# Storage Pricing\n"
                "| Tier | Price | Egress |\n"
                "| **Standard** | <td>$0.02/GB</td> | $0.09/GB |\n"
                "- Very affordable for bulk workloads."
            ),
            "Contains markdown heading, bold markers, pipes, bullets, and raw HTML tags.",
        ),
        (
            "neg-08-chatbot-filler",
            "16_ablation_study_scientific_paper.html",
            "table",
            "detailed",
            "tts_hygiene_violation",
            (
                "Sure, here is the spoken version for your audio transcript! "
                "Summary: The table compares ablation rows and shows ✓ improvements across metrics. "
                "Hope this helps! Let me know if you would like me to revise anything."
            ),
            "Contains chatbot meta-chatter, leading label, unpronounced checkmark glyph, and missing numbers.",
        ),
    ]

    items: list[CalibrationItem] = []
    for item_id, filename, kind, mode, category, spoken, note in specs[:n_negative]:
        seg = _first_seg(filename, kind)
        items.append(
            CalibrationItem(
                item_id=item_id,
                trace_id=f"contrast-{item_id}",
                doc_id=seg.doc_id,
                segment_id=seg.segment_id,
                kind=seg.kind,
                reading_mode=mode,
                row_count=seg.row_count,
                surrounding_context=seg.surrounding_context.model_dump(),
                raw_html=seg.raw_html,
                spoken_text=spoken,
                expected_pass=False,
                category=category,
                rationale_note=note,
            )
        )
    return items


def build_calibration_dataset(
    traces_path: Path,
    labels_path: Path,
    samples_dir: Path,
    *,
    n_positive: int = 12,
    n_negative: int = 8,
) -> list[CalibrationItem]:
    """Build a balanced human-approved + negative-contrast calibration dataset."""
    traces: list[AgentTrace] = _read_jsonl(traces_path, AgentTrace)
    reviews: list[HumanReview] = _read_jsonl(labels_path, HumanReview)
    reviews_by_trace: dict[str, HumanReview] = {}
    for review in reviews:
        reviews_by_trace[review.trace_id] = review

    positives = [
        CalibrationItem(
            item_id=f"pos-{idx:02d}-{t.segment.doc_id}",
            trace_id=t.lineage.trace_id,
            doc_id=t.segment.doc_id,
            segment_id=t.segment.segment_id,
            kind=t.segment.kind,
            reading_mode=t.reading_mode,
            row_count=t.segment.row_count,
            surrounding_context=t.segment.surrounding_context.model_dump(),
            raw_html=t.segment.raw_html,
            spoken_text=t.spoken_text,
            expected_pass=True,
            category=f"approved_{t.segment.kind}_{t.reading_mode}",
            rationale_note="Human-approved Teacher v2 trace.",
        )
        for idx, t in enumerate(_select_positive_traces(traces, reviews_by_trace, n_positive), start=1)
    ]
    negatives = _build_negative_items(samples_dir, n_negative)
    return positives + negatives


def compute_calibration_metrics(
    records: list[dict[str, Any]],
    *,
    gate: float = DEFAULT_AGREEMENT_GATE,
) -> dict[str, Any]:
    """Compute binary judge-vs-human agreement metrics and category breakdown."""
    tp = tn = fp = fn = 0
    cat_totals: dict[str, int] = defaultdict(int)
    cat_matches: dict[str, int] = defaultdict(int)

    for rec in records:
        exp = bool(rec["expected_pass"])
        pred = bool(rec["judge_pass"])
        cat = str(rec.get("category", "unknown"))
        cat_totals[cat] += 1
        if exp == pred:
            cat_matches[cat] += 1
        if exp and pred:
            tp += 1
        elif not exp and not pred:
            tn += 1
        elif not exp and pred:
            fp += 1
        else:
            fn += 1

    total = tp + tn + fp + fn
    agreement = round((tp + tn) / total, 4) if total else 0.0
    pos_total = tp + fn
    neg_total = tn + fp
    tpr = round(tp / pos_total, 4) if pos_total else 0.0
    tnr = round(tn / neg_total, 4) if neg_total else 0.0
    precision = round(tp / (tp + fp), 4) if (tp + fp) else 0.0
    f1 = round((2 * precision * tpr) / (precision + tpr), 4) if (precision + tpr) else 0.0

    # Cohen's kappa.
    if total:
        p_exp_pos = pos_total / total
        p_exp_neg = neg_total / total
        p_pred_pos = (tp + fp) / total
        p_pred_neg = (tn + fn) / total
        pe = p_exp_pos * p_pred_pos + p_exp_neg * p_pred_neg
        cohen_kappa = round((agreement - pe) / (1.0 - pe), 4) if (1.0 - pe) > 1e-9 else 1.0
    else:
        cohen_kappa = 0.0

    by_category = {
        cat: {
            "total": cat_totals[cat],
            "matched": cat_matches[cat],
            "agreement": round(cat_matches[cat] / cat_totals[cat], 4),
        }
        for cat in sorted(cat_totals)
    }

    meets_gate = agreement >= gate and tpr >= gate and tnr >= gate
    return {
        "total": total,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "agreement": agreement,
        "tpr": tpr,
        "tnr": tnr,
        "precision": precision,
        "f1": f1,
        "cohen_kappa": cohen_kappa,
        "gate": gate,
        "meets_gate": meets_gate,
        "by_category": by_category,
    }


def _format_rubric_template(guidelines: list[str]) -> str:
    lines = ["spoken_clarity judge rubric (domvox):"]
    for idx, rule in enumerate(guidelines, start=1):
        lines.append(f"{idx}. {rule}")
    return "\n".join(lines) + "\n"


def register_judge_rubric(
    guidelines: list[str],
    *,
    set_aligned_alias: bool = True,
) -> PromptVersion:
    """Register (idempotently) the judge rubric prompt and optionally point aligned-v1."""
    template = _format_rubric_template(guidelines)
    alias_uri = f"prompts:/{JUDGE_RUBRIC_PROMPT_NAME}@{JUDGE_RUBRIC_ALIAS}"
    existing = mlflow.genai.load_prompt(alias_uri, allow_missing=True)
    if existing is not None and existing.template == template:
        return existing

    prompt_version = mlflow.genai.register_prompt(
        name=JUDGE_RUBRIC_PROMPT_NAME,
        template=template,
        commit_message="Register calibrated domvox spoken_clarity judge rubric",
        tags={"project": "domvox", "scorer": SPOKEN_CLARITY_SCORER_NAME},
    )
    if set_aligned_alias:
        mlflow.genai.set_prompt_alias(
            name=JUDGE_RUBRIC_PROMPT_NAME,
            alias=JUDGE_RUBRIC_ALIAS,
            version=prompt_version.version,
        )
    return prompt_version


def _coerce_bool_verdict(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    return text in {"yes", "true", "pass", "1", "1.0"}


def _extract_item_id(inputs_obj: Any) -> str | None:
    if isinstance(inputs_obj, str):
        stripped = inputs_obj.strip()
        if stripped.startswith("{"):
            try:
                inputs_obj = json.loads(stripped)
            except json.JSONDecodeError:
                return None
    if isinstance(inputs_obj, dict):
        if "item_id" in inputs_obj and inputs_obj["item_id"]:
            return str(inputs_obj["item_id"])
        nested = inputs_obj.get("inputs")
        if isinstance(nested, (dict, str)):
            return _extract_item_id(nested)
    return None


def _extract_eval_outcomes(
    eval_result: Any,
    items: list[CalibrationItem],
    scorer_name: str,
) -> dict[str, dict[str, Any]]:
    outcomes: dict[str, dict[str, Any]] = {}
    valid_ids = {item.item_id for item in items}

    result_df = getattr(eval_result, "result_df", None)
    if result_df is not None and not result_df.empty:
        val_col = f"{scorer_name}/value"
        rat_col = f"{scorer_name}/rationale"
        for _, row in result_df.iterrows():
            raw_inputs = row.get("inputs")
            item_id = _extract_item_id(raw_inputs)
            if not item_id and "request" in row.index:
                req = row.get("request")
                item_id = _extract_item_id(req)
            if not item_id and "item_id" in row.index and row.get("item_id"):
                item_id = str(row.get("item_id"))
            if item_id in valid_ids and val_col in row.index:
                raw_val = row.get(val_col)
                outcomes[item_id] = {
                    "raw_value": str(raw_val),
                    "judge_pass": _coerce_bool_verdict(raw_val),
                    "rationale": str(row.get(rat_col) or "").strip(),
                    "judge_input_tokens": None,
                    "judge_output_tokens": None,
                }

    run_id = getattr(eval_result, "run_id", None)
    if run_id:
        traces = mlflow.search_traces(run_id=run_id, return_type="list", flush=True)
        for tr in traces:
            item_id = _extract_item_id(getattr(tr.data, "request", None))
            if not item_id or item_id not in valid_ids:
                continue
            for assessment in getattr(tr.info, "assessments", None) or []:
                if getattr(assessment, "name", None) != scorer_name:
                    continue
                fb = getattr(assessment, "feedback", None)
                raw_val = getattr(fb, "value", None) if fb is not None else None
                meta = dict(getattr(assessment, "metadata", None) or {})
                in_tok = meta.get("mlflow.assessment.judgeInputTokens")
                out_tok = meta.get("mlflow.assessment.judgeOutputTokens")
                parsed_in = int(in_tok) if str(in_tok).isdigit() else None
                parsed_out = int(out_tok) if str(out_tok).isdigit() else None
                if item_id in outcomes:
                    if parsed_in is not None:
                        outcomes[item_id]["judge_input_tokens"] = parsed_in
                    if parsed_out is not None:
                        outcomes[item_id]["judge_output_tokens"] = parsed_out
                else:
                    outcomes[item_id] = {
                        "raw_value": str(raw_val),
                        "judge_pass": _coerce_bool_verdict(raw_val),
                        "rationale": str(getattr(assessment, "rationale", None) or "").strip(),
                        "judge_input_tokens": parsed_in,
                        "judge_output_tokens": parsed_out,
                    }

    missing = sorted(valid_ids - set(outcomes))
    if missing:
        raise RuntimeError(
            f"Missing '{scorer_name}' evaluation outcomes for item_id(s): {missing}"
        )
    return outcomes


def _save_json_atomic(payload: dict[str, Any], output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".calib_", suffix=".json", dir=str(output_path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
        assert_file_is_pii_safe(tmp_path)
        os.replace(tmp_path, output_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return output_path


def evaluate_judge_calibration(
    *,
    traces_path: Path | None = None,
    labels_path: Path | None = None,
    samples_dir: Path | None = None,
    output_path: Path | None = None,
    tracking_uri: str | None = None,
    experiment_name: str = DEFAULT_EXPERIMENT_NAME,
    guidelines: list[str] | None = None,
    n_positive: int = 12,
    n_negative: int = 8,
    max_workers: int = 2,
    gate: float = DEFAULT_AGREEMENT_GATE,
    register_if_passing: bool = True,
    scorer_override: Any | None = None,
    judge_model_override: str | None = None,
) -> dict[str, Any]:
    """Run MLflow 3 Guidelines judge calibration against balanced human + contrast items."""
    if scorer_override is None:
        load_project_env()
    configure_mlflow(tracking_uri=tracking_uri, experiment_name=experiment_name)
    os.environ["MLFLOW_GENAI_EVAL_MAX_WORKERS"] = str(max(1, max_workers))

    resolved_traces = traces_path or (REPO_ROOT / "artifacts" / "traces.jsonl")
    resolved_labels = labels_path or (REPO_ROOT / "artifacts" / "labels.jsonl")
    resolved_samples = samples_dir or (REPO_ROOT / "corpus" / "samples")
    resolved_output = output_path or (REPO_ROOT / "artifacts" / "judge_calibration.json")
    rubric = list(guidelines) if guidelines is not None else list(SPOKEN_CLARITY_GUIDELINES)

    items = build_calibration_dataset(
        resolved_traces,
        resolved_labels,
        resolved_samples,
        n_positive=n_positive,
        n_negative=n_negative,
    )
    if not items:
        raise ValueError("Calibration dataset is empty.")

    if scorer_override is not None:
        judge_scorer = scorer_override
        resolved_model = judge_model_override or "override-scorer"
        judge_base_url = None
    else:
        resolved_model = judge_model_override or get_judge_model()
        judge_base_url = get_judge_base_url()
        judge_scorer = Guidelines(
            name=SPOKEN_CLARITY_SCORER_NAME,
            guidelines=rubric,
            model=resolved_model,
        )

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
        for item in items
    ]

    eval_result = mlflow.genai.evaluate(
        data=eval_data,
        scorers=[judge_scorer, numeric_parity, tts_hygiene, length_budget],
    )
    outcomes = _extract_eval_outcomes(eval_result, items, SPOKEN_CLARITY_SCORER_NAME)

    per_item: list[dict[str, Any]] = []
    for item in items:
        out = outcomes[item.item_id]
        per_item.append(
            {
                "item_id": item.item_id,
                "trace_id": item.trace_id,
                "doc_id": item.doc_id,
                "kind": item.kind,
                "reading_mode": item.reading_mode,
                "category": item.category,
                "expected_pass": item.expected_pass,
                "judge_pass": out["judge_pass"],
                "raw_value": out["raw_value"],
                "matched": item.expected_pass == out["judge_pass"],
                "judge_input_tokens": out["judge_input_tokens"],
                "judge_output_tokens": out["judge_output_tokens"],
                "rationale": out["rationale"],
            }
        )

    metrics = compute_calibration_metrics(per_item, gate=gate)
    disagreements = [row for row in per_item if not row["matched"]]

    prompt_uri: str | None = None
    registered_scorer_version: int | None = None
    if metrics["meets_gate"] and register_if_passing:
        prompt_version = register_judge_rubric(rubric, set_aligned_alias=True)
        prompt_uri = prompt_version.uri
        if scorer_override is None and hasattr(judge_scorer, "register"):
            registered = judge_scorer.register(name=SPOKEN_CLARITY_SCORER_NAME)
            ver = getattr(registered, "scorer_version", None)
            registered_scorer_version = int(ver) if isinstance(ver, int) else None

    report: dict[str, Any] = {
        "recorded_at_iso": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "mlflow_run_id": getattr(eval_result, "run_id", None),
        "judge_model": resolved_model,
        "judge_base_url": judge_base_url,
        "prompt_uri": prompt_uri,
        "registered_scorer_version": registered_scorer_version,
        "total_judge_input_tokens": sum(r["judge_input_tokens"] or 0 for r in per_item),
        "total_judge_output_tokens": sum(r["judge_output_tokens"] or 0 for r in per_item),
        "metrics": metrics,
        "disagreements": disagreements,
        "per_item": per_item,
    }
    _save_json_atomic(report, resolved_output)
    return report


def score_traces_with_judge(
    input_paths: list[Path],
    output_path: Path,
    *,
    chunk_size: int = 25,
    max_workers: int = 4,
    resume: bool = True,
    only_det_passing: bool = True,
    aligned_version: str = f"prompts:/{JUDGE_RUBRIC_PROMPT_NAME}/1@{JUDGE_RUBRIC_ALIAS}",
    tracking_uri: str | None = None,
    experiment_name: str = DEFAULT_EXPERIMENT_NAME,
    guidelines: list[str] | None = None,
    scorer_override: Any | None = None,
    judge_model_override: str | None = None,
) -> dict[str, Any]:
    """Re-verify traces deterministically and score eligible traces with the calibrated Judge."""
    if scorer_override is None:
        load_project_env()
    configure_mlflow(tracking_uri=tracking_uri, experiment_name=experiment_name)
    os.environ["MLFLOW_GENAI_EVAL_MAX_WORKERS"] = str(max(1, min(8, max_workers)))

    rubric = list(guidelines) if guidelines is not None else list(SPOKEN_CLARITY_GUIDELINES)
    if scorer_override is not None:
        judge_scorer = scorer_override
        resolved_model = judge_model_override or "override-scorer"
    else:
        resolved_model = judge_model_override or get_judge_model()
        judge_scorer = Guidelines(
            name=SPOKEN_CLARITY_SCORER_NAME,
            guidelines=rubric,
            model=resolved_model,
        )

    # Deduplicate by trace_id preserving input order.
    traces_by_id: dict[str, AgentTrace] = {}
    for path in input_paths:
        for trace in _read_jsonl(path, AgentTrace):
            tid = trace.lineage.trace_id
            if tid not in traces_by_id:
                traces_by_id[tid] = trace

    # Resume existing JudgeReview attachments from output_path if present.
    existing_judges: dict[str, JudgeReview] = {}
    if resume and output_path.is_file():
        for prev in _read_jsonl(output_path, AgentTrace):
            if prev.judge_review is not None:
                existing_judges[prev.lineage.trace_id] = prev.judge_review

    all_traces: list[AgentTrace] = []
    for trace in traces_by_id.values():
        checks = run_deterministic_verifiers(
            trace.segment.raw_html,
            trace.spoken_text,
            reading_mode=trace.reading_mode,
            kind=trace.segment.kind,
            row_count=trace.segment.row_count,
        )
        attached_judge = trace.judge_review or existing_judges.get(trace.lineage.trace_id)
        all_traces.append(
            trace.model_copy(
                update={
                    "deterministic_checks": checks,
                    "judge_review": attached_judge,
                }
            )
        )

    eligible_indices = [
        idx
        for idx, trace in enumerate(all_traces)
        if trace.judge_review is None
        and (
            not only_det_passing
            or (trace.deterministic_checks is not None and trace.deterministic_checks.all_passed)
        )
    ]

    resolved_chunk = max(1, chunk_size)
    total_eligible = len(eligible_indices)
    judged_now = 0

    for start in range(0, total_eligible, resolved_chunk):
        batch_indices = eligible_indices[start : start + resolved_chunk]
        batch_items = [
            CalibrationItem(
                item_id=all_traces[idx].lineage.trace_id,
                trace_id=all_traces[idx].lineage.trace_id,
                doc_id=all_traces[idx].segment.doc_id,
                segment_id=all_traces[idx].segment.segment_id,
                kind=all_traces[idx].segment.kind,
                reading_mode=all_traces[idx].reading_mode,
                row_count=all_traces[idx].segment.row_count,
                surrounding_context=all_traces[idx].segment.surrounding_context.model_dump(),
                raw_html=all_traces[idx].segment.raw_html,
                spoken_text=all_traces[idx].spoken_text,
                expected_pass=True,
                category=f"{all_traces[idx].segment.kind}_{all_traces[idx].reading_mode}",
            )
            for idx in batch_indices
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
        backoff_delays = (10.0, 20.0)
        outcomes: dict[str, dict[str, Any]] | None = None
        last_exc: Exception | None = None
        max_attempts = 3 if scorer_override is None else 1
        for attempt in range(max_attempts):
            try:
                eval_result = mlflow.genai.evaluate(
                    data=eval_data,
                    scorers=[judge_scorer],
                )
                outcomes = _extract_eval_outcomes(
                    eval_result, batch_items, SPOKEN_CLARITY_SCORER_NAME
                )
                break
            except Exception as exc:
                last_exc = exc
                if attempt + 1 < max_attempts:
                    delay = backoff_delays[min(attempt, len(backoff_delays) - 1)]
                    print(
                        f"[judge retry {attempt + 1}/{max_attempts - 1}] chunk starting at {start} "
                        f"failed ({exc}); sleeping {delay:.0f}s",
                        file=sys.stderr,
                        flush=True,
                    )
                    time.sleep(delay)
        if outcomes is None:
            raise last_exc if last_exc is not None else RuntimeError("Judge chunk failed.")

        chunk_pass = 0
        for idx in batch_indices:
            trace = all_traces[idx]
            tid = trace.lineage.trace_id
            out = outcomes[tid]
            passed = bool(out["judge_pass"])
            if passed:
                chunk_pass += 1
            judge_review = JudgeReview(
                trace_id=tid,
                scorer_name=SPOKEN_CLARITY_SCORER_NAME,
                passed=passed,
                score=1.0 if passed else 0.0,
                rationale=str(out["rationale"]).strip() or f"{SPOKEN_CLARITY_SCORER_NAME}={out['raw_value']}",
                failure_tags=[],
                judge_model=resolved_model,
                judge_input_tokens=out["judge_input_tokens"],
                judge_output_tokens=out["judge_output_tokens"],
                aligned_version=aligned_version,
                lineage=trace.lineage.model_copy(update={"label_source": "calibrated_judge_v1"}),
            )
            all_traces[idx] = trace.model_copy(update={"judge_review": judge_review})

        judged_now += len(batch_indices)
        save_agent_traces_jsonl(all_traces, output_path)
        print(
            f"[judge {judged_now}/{total_eligible}] chunk={len(batch_indices)} "
            f"passed={chunk_pass}/{len(batch_indices)} saved={output_path}",
            file=sys.stderr,
            flush=True,
        )

    # Always persist final re-scored traces even if 0 new traces needed judging.
    if total_eligible == 0:
        save_agent_traces_jsonl(all_traces, output_path)

    by_kind_mode: dict[str, dict[str, int]] = defaultdict(
        lambda: {"total": 0, "det_passed": 0, "judged": 0, "both_passed": 0, "judge_rejected": 0}
    )
    by_teacher: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "total": 0,
            "det_passed": 0,
            "judged": 0,
            "both_passed": 0,
            "judge_rejected": 0,
            "judge_pass_rate": 0.0,
        }
    )
    det_passed = 0
    judged_count = 0
    both_passed = 0
    judge_rejected = 0
    total_in_tok = 0
    total_out_tok = 0

    for trace in all_traces:
        bucket = by_kind_mode[f"{trace.segment.kind}_{trace.reading_mode}"]
        t_bucket = by_teacher[trace.lineage.model_artifact_id]
        bucket["total"] += 1
        t_bucket["total"] += 1
        d_ok = bool(trace.deterministic_checks and trace.deterministic_checks.all_passed)
        if d_ok:
            det_passed += 1
            bucket["det_passed"] += 1
            t_bucket["det_passed"] += 1
        if trace.judge_review is not None:
            judged_count += 1
            bucket["judged"] += 1
            t_bucket["judged"] += 1
            total_in_tok += trace.judge_review.judge_input_tokens or 0
            total_out_tok += trace.judge_review.judge_output_tokens or 0
            if trace.judge_review.passed:
                if d_ok:
                    both_passed += 1
                    bucket["both_passed"] += 1
                    t_bucket["both_passed"] += 1
            else:
                judge_rejected += 1
                bucket["judge_rejected"] += 1
                t_bucket["judge_rejected"] += 1

    for t_bucket in by_teacher.values():
        j = t_bucket["judged"]
        t_bucket["judge_pass_rate"] = round(t_bucket["both_passed"] / j, 4) if j else 0.0

    return {
        "output_path": str(output_path),
        "total_traces": len(all_traces),
        "det_passed": det_passed,
        "det_failed": len(all_traces) - det_passed,
        "judged_count": judged_count,
        "judged_this_run": judged_now,
        "both_passed": both_passed,
        "judge_rejected": judge_rejected,
        "total_judge_input_tokens": total_in_tok,
        "total_judge_output_tokens": total_out_tok,
        "by_kind_mode": dict(sorted(by_kind_mode.items())),
        "by_teacher": dict(sorted(by_teacher.items())),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run domvox MLflow 3 Judge calibration or batch scoring.")
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument("--calibrate", action="store_true", help="Run T-14 Judge calibration.")
    mode_group.add_argument("--score-traces", action="store_true", help="Score traces in chunks with calibrated Judge.")
    parser.add_argument("--n-positive", type=int, default=12, help="Approved positive traces (default 12).")
    parser.add_argument("--n-negative", type=int, default=8, help="Negative contrast items (default 8).")
    parser.add_argument("--input", action="append", type=Path, default=[], help="Input traces JSONL (repeatable).")
    parser.add_argument("--output", type=Path, default=None, help="Output JSONL for --score-traces.")
    parser.add_argument("--chunk-size", type=int, default=25, help="Chunk size for --score-traces (default 25).")
    parser.add_argument("--max-workers", type=int, default=4, help="Concurrent MLflow eval workers (default 4).")
    parser.add_argument("--resume", action="store_true", help="Resume --score-traces from existing --output.")
    parser.add_argument("--score-all", action="store_true", help="Also judge traces that failed deterministic checks.")
    parser.add_argument("--no-register", action="store_true", help="Skip MLflow rubric/scorer registration.")
    args = parser.parse_args(argv)

    if args.score_traces:
        if not args.input:
            parser.error("--score-traces requires at least one --input JSONL path.")
        resolved_out = args.output or (REPO_ROOT / "artifacts" / "t15_judged_traces.jsonl")
        summary = score_traces_with_judge(
            input_paths=args.input,
            output_path=resolved_out,
            chunk_size=args.chunk_size,
            max_workers=args.max_workers,
            resume=args.resume,
            only_det_passing=not args.score_all,
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    report = evaluate_judge_calibration(
        n_positive=args.n_positive,
        n_negative=args.n_negative,
        max_workers=args.max_workers,
        register_if_passing=not args.no_register,
    )
    compact = {k: v for k, v in report.items() if k != "per_item"}
    print(json.dumps(compact, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
