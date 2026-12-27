"""T-16 dataset splitter, multi-teacher eval summary, strict PII-safe exporter, and HF Hub push."""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import tempfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from contracts.schema import (
    AgentTrace,
    DatasetExportRow,
    DatasetSplit,
    HumanReview,
    LabelSource,
)
from packages.eval_pipeline.clients import REPO_ROOT, get_hub_api, load_project_env
from packages.eval_pipeline.privacy import assert_file_is_pii_safe, export_dataset_rows_jsonl
from packages.eval_pipeline.teacher_agent import save_agent_traces_jsonl

_GEN_DOC_RE = re.compile(r"^(gen2?)_\d+_(.+)_\d+$")
_UPLOAD_FILES = (
    "README.md",
    "data/train.jsonl",
    "data/val.jsonl",
    "data/test.jsonl",
    "data/rejected_traces.jsonl",
)


def _read_jsonl(path: Path, model_cls: type[Any]) -> list[Any]:
    if not path.is_file():
        return []
    rows: list[Any] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if line:
            rows.append(model_cls.model_validate_json(line))
    return rows


def _save_json_atomic(payload: dict[str, Any], output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".json_", suffix=".json", dir=str(output_path.parent))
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


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = int(round((len(ordered) - 1) * pct))
    idx = max(0, min(len(ordered) - 1, idx))
    return round(ordered[idx], 2)


def _doc_stratum(doc_id: str) -> tuple[str, str] | None:
    """Return (prefix_group, family) for generated docs, or None for starter held-out docs."""
    match = _GEN_DOC_RE.match(doc_id)
    if match:
        return (match.group(1), match.group(2))
    if doc_id.startswith("gen2_"):
        return ("gen2", "other")
    if doc_id.startswith("gen_"):
        return ("gen", "other")
    return None


def _load_latest_reviews(labels_path: Path | None) -> dict[str, HumanReview]:
    if labels_path is None or not labels_path.is_file():
        return {}
    by_trace: dict[str, HumanReview] = {}
    for review in _read_jsonl(labels_path, HumanReview):
        prev = by_trace.get(review.trace_id)
        if prev is None or review.recorded_at_iso >= prev.recorded_at_iso:
            by_trace[review.trace_id] = review
    return by_trace


def compute_eval_summary(traces: list[AgentTrace]) -> dict[str, Any]:
    """Compute overall, per-teacher, and per-(kind, reading_mode) eval statistics."""
    unique_docs = {t.segment.doc_id for t in traces}
    det_passed = 0
    judged_count = 0
    both_passed = 0
    judge_rejected = 0
    t_in_total = 0
    t_out_total = 0
    j_in_total = 0
    j_out_total = 0

    by_kind_mode: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "total": 0,
            "det_passed": 0,
            "judged": 0,
            "both_passed": 0,
            "judge_rejected": 0,
            "judge_pass_rate": 0.0,
        }
    )
    teacher_acc: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "total": 0,
            "det_passed": 0,
            "judged": 0,
            "both_passed": 0,
            "judge_rejected": 0,
            "latencies": [],
            "input_tokens": [],
            "output_tokens": [],
            "word_counts": [],
            "by_kind_mode": defaultdict(
                lambda: {
                    "total": 0,
                    "det_passed": 0,
                    "judged": 0,
                    "both_passed": 0,
                    "judge_rejected": 0,
                    "judge_pass_rate": 0.0,
                }
            ),
        }
    )

    for trace in traces:
        km = f"{trace.segment.kind}_{trace.reading_mode}"
        mid = trace.lineage.model_artifact_id
        d_ok = bool(trace.deterministic_checks and trace.deterministic_checks.all_passed)
        km_entry = by_kind_mode[km]
        t_entry = teacher_acc[mid]
        t_km_entry = t_entry["by_kind_mode"][km]

        km_entry["total"] += 1
        t_entry["total"] += 1
        t_km_entry["total"] += 1
        t_in_total += trace.input_tokens or 0
        t_out_total += trace.output_tokens or 0
        if trace.latency_ms is not None:
            t_entry["latencies"].append(float(trace.latency_ms))
        t_entry["input_tokens"].append(float(trace.input_tokens or 0))
        t_entry["output_tokens"].append(float(trace.output_tokens or 0))
        t_entry["word_counts"].append(float(len(trace.spoken_text.split())))

        if d_ok:
            det_passed += 1
            km_entry["det_passed"] += 1
            t_entry["det_passed"] += 1
            t_km_entry["det_passed"] += 1

        jr = trace.judge_review
        if jr is not None:
            judged_count += 1
            km_entry["judged"] += 1
            t_entry["judged"] += 1
            t_km_entry["judged"] += 1
            j_in_total += jr.judge_input_tokens or 0
            j_out_total += jr.judge_output_tokens or 0
            if jr.passed:
                if d_ok:
                    both_passed += 1
                    km_entry["both_passed"] += 1
                    t_entry["both_passed"] += 1
                    t_km_entry["both_passed"] += 1
            else:
                judge_rejected += 1
                km_entry["judge_rejected"] += 1
                t_entry["judge_rejected"] += 1
                t_km_entry["judge_rejected"] += 1

    for entry in by_kind_mode.values():
        j = entry["judged"]
        entry["judge_pass_rate"] = round(entry["both_passed"] / j, 4) if j else 0.0

    by_teacher: dict[str, dict[str, Any]] = {}
    for mid, acc in sorted(teacher_acc.items()):
        tot = acc["total"]
        judged = acc["judged"]
        km_out: dict[str, dict[str, Any]] = {}
        for km, km_val in sorted(acc["by_kind_mode"].items()):
            j_km = km_val["judged"]
            km_val["judge_pass_rate"] = round(km_val["both_passed"] / j_km, 4) if j_km else 0.0
            km_out[km] = dict(km_val)
        by_teacher[mid] = {
            "total": tot,
            "det_passed": acc["det_passed"],
            "det_pass_rate": round(acc["det_passed"] / tot, 4) if tot else 0.0,
            "judged": judged,
            "both_passed": acc["both_passed"],
            "judge_rejected": acc["judge_rejected"],
            "judge_pass_rate": round(acc["both_passed"] / judged, 4) if judged else 0.0,
            "p50_latency_ms": _percentile(acc["latencies"], 0.50),
            "p95_latency_ms": _percentile(acc["latencies"], 0.95),
            "avg_input_tokens": round(sum(acc["input_tokens"]) / tot, 1) if tot else 0.0,
            "avg_output_tokens": round(sum(acc["output_tokens"]) / tot, 1) if tot else 0.0,
            "avg_spoken_words": round(sum(acc["word_counts"]) / tot, 1) if tot else 0.0,
            "by_kind_mode": km_out,
        }

    total_traces = len(traces)
    return {
        "recorded_at_iso": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "total_traces": total_traces,
        "unique_docs": len(unique_docs),
        "det_passed": det_passed,
        "det_pass_rate": round(det_passed / total_traces, 4) if total_traces else 0.0,
        "judged_count": judged_count,
        "both_passed": both_passed,
        "judge_rejected": judge_rejected,
        "overall_verified_rate": round(both_passed / total_traces, 4) if total_traces else 0.0,
        "total_teacher_input_tokens": t_in_total,
        "total_teacher_output_tokens": t_out_total,
        "total_judge_input_tokens": j_in_total,
        "total_judge_output_tokens": j_out_total,
        "by_teacher": by_teacher,
        "by_kind_mode": dict(sorted(by_kind_mode.items())),
    }


def assign_doc_splits(
    doc_ids: set[str],
    *,
    seed: int = 42,
) -> dict[str, DatasetSplit]:
    """Deterministically assign doc_ids to train/val/test with zero doc leakage.

    Starter docs (non-`gen_`/`gen2_`) are pinned 100% to `test`. Generated docs are
    stratified by `(prefix_group, family)` into roughly 80/10/10 train/val/test.
    """
    assignments: dict[str, DatasetSplit] = {}
    strata: dict[tuple[str, str], list[str]] = defaultdict(list)

    for doc_id in sorted(doc_ids):
        stratum = _doc_stratum(doc_id)
        if stratum is None:
            assignments[doc_id] = "test"
        else:
            strata[stratum].append(doc_id)

    rng = random.Random(seed)
    for stratum_key in sorted(strata.keys()):
        docs = list(strata[stratum_key])
        rng.shuffle(docs)
        n = len(docs)
        if n == 1:
            n_val, n_test = 0, 0
        elif n == 2:
            n_val, n_test = 0, 1
        else:
            n_val = max(1, round(n * 0.10))
            n_test = max(1, round(n * 0.10))
            while n - n_val - n_test < 1:
                if n_val > n_test:
                    n_val -= 1
                else:
                    n_test -= 1

        for doc_id in docs[:n_val]:
            assignments[doc_id] = "val"
        for doc_id in docs[n_val : n_val + n_test]:
            assignments[doc_id] = "test"
        for doc_id in docs[n_val + n_test :]:
            assignments[doc_id] = "train"

    return assignments


def _to_export_row(
    trace: AgentTrace,
    split: DatasetSplit,
    review: HumanReview | None,
) -> DatasetExportRow:
    if trace.deterministic_checks is None or trace.judge_review is None:
        raise ValueError(f"Trace {trace.lineage.trace_id} is missing deterministic or judge checks.")
    if review is not None and review.verdict == "edit" and review.edited_spoken_text:
        chosen_text = review.edited_spoken_text
    else:
        chosen_text = trace.spoken_text

    if review is not None and review.verdict in {"approve", "edit"}:
        label_source: LabelSource = "human_audio_verified"
    else:
        label_source = "verifiers_and_judge"

    return DatasetExportRow(
        row_id=f"row-{trace.lineage.trace_id}",
        split=split,
        doc_id=trace.segment.doc_id,
        segment_id=trace.segment.segment_id,
        block_kind=trace.segment.kind,
        reading_mode=trace.reading_mode,
        surrounding_context=trace.segment.surrounding_context,
        raw_html=trace.segment.raw_html,
        plain_text=trace.segment.plain_text,
        chosen_spoken_text=chosen_text,
        rejected_spoken_text=None,
        script_listenability=review.script_listenability if review is not None else None,
        voice_delivery=review.voice_delivery if review is not None else None,
        failure_tags=list(review.failure_tags) if review is not None else [],
        deterministic_checks=trace.deterministic_checks,
        judge_passed=trace.judge_review.passed,
        judge_rationale=trace.judge_review.rationale,
        corpus_version=trace.lineage.corpus_version,
        parser_version=trace.lineage.parser_version,
        prompt_uri=trace.lineage.prompt_uri,
        trace_id=trace.lineage.trace_id,
        label_source=label_source,
        model_artifact_id=trace.lineage.model_artifact_id,
        provider_base_url=trace.lineage.provider_base_url,
    )


def _render_dataset_card(
    manifest: dict[str, Any],
    eval_summary: dict[str, Any],
    *,
    repo_name: str,
) -> str:
    split_rows = manifest["split_row_counts"]
    split_docs = manifest["split_doc_counts"]
    by_teacher = eval_summary["by_teacher"]

    teacher_lines = [
        "| Teacher (`model_artifact_id`) | Total | Det Pass | Judged | Verified (`both_passed`) | Judge Pass Rate | Avg Out Tok |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for mid, stats in sorted(by_teacher.items()):
        teacher_lines.append(
            f"| `{mid}` | {stats['total']} | {stats['det_passed']} ({stats['det_pass_rate']:.1%}) "
            f"| {stats['judged']} | {stats['both_passed']} | {stats['judge_pass_rate']:.1%} "
            f"| {stats['avg_output_tokens']:.0f} |"
        )

    return (
        "---\n"
        "license: apache-2.0\n"
        "task_categories:\n"
        "  - text-generation\n"
        "language:\n"
        "  - en\n"
        "tags:\n"
        "  - domvox\n"
        "  - read-aloud\n"
        "  - table-to-speech\n"
        "  - math-to-speech\n"
        "  - synthetic\n"
        "configs:\n"
        "  - config_name: default\n"
        "    data_files:\n"
        "      - split: train\n"
        "        path: data/train.jsonl\n"
        "      - split: validation\n"
        "        path: data/val.jsonl\n"
        "      - split: test\n"
        "        path: data/test.jsonl\n"
        "---\n\n"
        f"# domvox Traces (`<hf-user>/{repo_name}`)\n\n"
        "100% synthetic, PII-free, layout-aware HTML (`table`, `math`) to natural eyes-free spoken prose dataset "
        "for distilling compact browser-runnable TTS rewriters (default student: `Qwen/Qwen3.5-0.8B` 4-bit ONNX).\n\n"
        "## Splits (Zero Document Leakage)\n\n"
        "All splits are partitioned at the **document level** (`doc_id`). Every curated starter article from "
        "`corpus/samples/` is held out strictly in `test`.\n\n"
        "| Split | Rows | Unique Docs | Purpose |\n"
        "|---|---:|---:|---|\n"
        f"| `train` | {split_rows['train']} | {split_docs['train']} | Multi-teacher SFT training |\n"
        f"| `validation` | {split_rows['val']} | {split_docs['val']} | Hyperparameter / checkpoint selection |\n"
        f"| `test` | {split_rows['test']} | {split_docs['test']} | Held-out 4-way eval (includes all starter HTML samples) |\n"
        f"| `rejected_traces.jsonl` | {manifest['rejected_traces_count']} | — | Judge-rejected contrasts (DPO archive, excluded from default splits) |\n\n"
        "## Teacher & Cross-Family Judge Verification\n\n"
        + "\n".join(teacher_lines)
        + "\n\n"
        "Every row preserves strict lineage (`corpus_version`, `parser_version`, `prompt_uri`, `trace_id`, "
        "`label_source`, `model_artifact_id`, and sanitized `provider_base_url`) under `DatasetExportRow` "
        "(`extra=\"forbid\"`).\n\n"
        "## Usage\n\n"
        "```python\n"
        "from datasets import load_dataset\n\n"
        f'ds = load_dataset("<hf-user>/{repo_name}")\n'
        'print(ds["train"][0]["chosen_spoken_text"])\n'
        "```\n"
    )


def export_dataset_bundle(
    traces_path: Path,
    *,
    labels_path: Path | None = None,
    out_dir: Path,
    manifest_out: Path,
    eval_summary_out: Path,
    seed: int = 42,
    repo_name: str = "domvox-traces",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build eval summary, doc-level split JSONLs, rejected archive, README, and manifest."""
    traces = _read_jsonl(traces_path, AgentTrace)
    if not traces:
        raise ValueError(f"No traces found in {traces_path}.")

    reviews_by_trace = _load_latest_reviews(labels_path)
    eval_summary = compute_eval_summary(traces)
    _save_json_atomic(eval_summary, eval_summary_out)

    eligible: list[AgentTrace] = []
    rejected_traces: list[AgentTrace] = []
    for trace in traces:
        review = reviews_by_trace.get(trace.lineage.trace_id)
        d_ok = bool(trace.deterministic_checks and trace.deterministic_checks.all_passed)
        jr = trace.judge_review
        if jr is not None and not jr.passed:
            rejected_traces.append(trace)
        elif d_ok and jr is not None and jr.passed:
            if review is not None and review.verdict == "reject":
                rejected_traces.append(trace)
            else:
                eligible.append(trace)

    doc_ids = {t.segment.doc_id for t in eligible}
    doc_splits = assign_doc_splits(doc_ids, seed=seed)

    rows_by_split: dict[DatasetSplit, list[DatasetExportRow]] = {
        "train": [],
        "val": [],
        "test": [],
    }
    docs_by_split: dict[DatasetSplit, set[str]] = {
        "train": set(),
        "val": set(),
        "test": set(),
    }
    for trace in eligible:
        split = doc_splits[trace.segment.doc_id]
        review = reviews_by_trace.get(trace.lineage.trace_id)
        rows_by_split[split].append(_to_export_row(trace, split, review))
        docs_by_split[split].add(trace.segment.doc_id)

    # Hard zero-leakage assertions.
    assert docs_by_split["train"].isdisjoint(docs_by_split["val"])
    assert docs_by_split["train"].isdisjoint(docs_by_split["test"])
    assert docs_by_split["val"].isdisjoint(docs_by_split["test"])

    starter_docs = {d for d in doc_ids if _doc_stratum(d) is None}
    assert starter_docs.issubset(docs_by_split["test"])

    data_dir = out_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    for split_name in ("train", "val", "test"):
        export_dataset_rows_jsonl(rows_by_split[split_name], data_dir / f"{split_name}.jsonl")
    save_agent_traces_jsonl(rejected_traces, data_dir / "rejected_traces.jsonl")

    by_teacher_by_split: dict[str, dict[str, int]] = {}
    by_kind_mode_by_split: dict[str, dict[str, int]] = {}
    v1_qwen4_counts: dict[str, int] = {}
    human_verified_count = 0

    for split_name in ("train", "val", "test"):
        t_counts = Counter(r.model_artifact_id for r in rows_by_split[split_name])
        km_counts = Counter(f"{r.block_kind}_{r.reading_mode}" for r in rows_by_split[split_name])
        by_teacher_by_split[split_name] = dict(sorted(t_counts.items()))
        by_kind_mode_by_split[split_name] = dict(sorted(km_counts.items()))
        v1_qwen4_counts[split_name] = sum(
            v for k, v in t_counts.items() if "qwen4" in k.lower()
        )
        human_verified_count += sum(
            1 for r in rows_by_split[split_name] if r.label_source == "human_audio_verified"
        )

    manifest: dict[str, Any] = {
        "recorded_at_iso": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "seed": seed,
        "zero_doc_leakage": True,
        "starter_docs_held_out_in_test": len(starter_docs),
        "split_row_counts": {k: len(v) for k, v in rows_by_split.items()},
        "split_doc_counts": {k: len(v) for k, v in docs_by_split.items()},
        "by_teacher_by_split": by_teacher_by_split,
        "by_kind_mode_by_split": by_kind_mode_by_split,
        "v1_qwen4_counts_by_split": v1_qwen4_counts,
        "rejected_traces_count": len(rejected_traces),
        "human_verified_row_count": human_verified_count,
        "pushed_to_hub": False,
        "hub_repo_placeholder": f"<hf-user>/{repo_name}",
        "uploaded_files": [],
    }

    readme_path = out_dir / "README.md"
    readme_path.write_text(
        _render_dataset_card(manifest, eval_summary, repo_name=repo_name),
        encoding="utf-8",
    )
    assert_file_is_pii_safe(readme_path)
    _save_json_atomic(manifest, manifest_out)
    return manifest, eval_summary


def push_dataset_to_hub(
    out_dir: Path,
    *,
    repo_name: str = "domvox-traces",
    hub_api_override: Any | None = None,
) -> list[str]:
    """Push PII-checked dataset files to HF Hub via HF_HUB_TOKEN only (never logs handle)."""
    for rel_path in _UPLOAD_FILES:
        local_file = out_dir / rel_path
        if not local_file.is_file():
            raise FileNotFoundError(f"Expected export file missing: {local_file}")
        assert_file_is_pii_safe(local_file)

    if hub_api_override is None:
        load_project_env()
        api = get_hub_api()
    else:
        api = hub_api_override

    whoami = api.whoami()
    namespace = str(whoami.get("name", "")).strip()
    if not namespace:
        raise RuntimeError("Could not determine HF Hub namespace from get_hub_api().whoami().")
    repo_id = f"{namespace}/{repo_name}"

    api.create_repo(repo_id=repo_id, repo_type="dataset", exist_ok=True, private=False)
    uploaded: list[str] = []
    for rel_path in _UPLOAD_FILES:
        local_file = out_dir / rel_path
        api.upload_file(
            path_or_fileobj=str(local_file),
            path_in_repo=rel_path,
            repo_id=repo_id,
            repo_type="dataset",
            commit_message=f"[T-16] Upload sanitized {rel_path}",
        )
        uploaded.append(rel_path)

    remote_files = set(api.list_repo_files(repo_id=repo_id, repo_type="dataset"))
    missing = [rel for rel in _UPLOAD_FILES if rel not in remote_files]
    if missing:
        raise RuntimeError(f"HF Hub verification failed; missing remote files: {missing}")
    return uploaded


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compute multi-teacher eval summary, split/export T-16 dataset, and optionally push to HF Hub."
    )
    parser.add_argument(
        "--traces",
        type=Path,
        default=REPO_ROOT / "artifacts" / "t15_v2_judged_traces.jsonl",
        help="Input judged traces JSONL.",
    )
    parser.add_argument(
        "--labels",
        type=Path,
        default=REPO_ROOT / "artifacts" / "labels.jsonl",
        help="Optional human review labels JSONL.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "artifacts" / "dataset_export",
        help="Local export bundle directory.",
    )
    parser.add_argument(
        "--manifest-out",
        type=Path,
        default=REPO_ROOT / "artifacts" / "t16_dataset_manifest.json",
        help="Sanitized manifest JSON output path.",
    )
    parser.add_argument(
        "--eval-summary-out",
        type=Path,
        default=REPO_ROOT / "artifacts" / "t15_v2_eval_summary.json",
        help="Sanitized eval summary JSON output path.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic split PRNG seed.")
    parser.add_argument("--repo-name", type=str, default="domvox-traces", help="HF dataset repo name.")
    parser.add_argument("--push-to-hub", action="store_true", help="Push export bundle via HF_HUB_TOKEN.")
    args = parser.parse_args(argv)

    manifest, eval_summary = export_dataset_bundle(
        args.traces,
        labels_path=args.labels,
        out_dir=args.out_dir,
        manifest_out=args.manifest_out,
        eval_summary_out=args.eval_summary_out,
        seed=args.seed,
        repo_name=args.repo_name,
    )

    if args.push_to_hub:
        uploaded = push_dataset_to_hub(args.out_dir, repo_name=args.repo_name)
        manifest["pushed_to_hub"] = True
        manifest["uploaded_files"] = uploaded
        _save_json_atomic(manifest, args.manifest_out)

    print(
        json.dumps(
            {
                "manifest": manifest,
                "eval_summary": {
                    k: v for k, v in eval_summary.items() if k != "recorded_at_iso"
                },
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
