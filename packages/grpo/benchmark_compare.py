"""Official cross-family DeepSeek-V4.1-Flash T-19 comparator for GRPO checkpoints.

Credential isolation:
- Uses packages/eval_pipeline/clients.py::get_judge_model() (OPENAI_BASE_URL + OPENAI_API_KEY).
- Never reads HF_TOKEN or HF_HUB_TOKEN.
- Enforces hard cumulative Router spend cap (default <= $3.85 < $4.00).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import tempfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import mlflow
from mlflow.genai.scorers import Guidelines

from contracts.schema import DatasetExportRow
from packages.eval_pipeline.benchmark import (
    BenchmarkPrediction,
    ScoredBenchmarkItem,
    _check_map,
    _read_jsonl,
    _score_arm_predictions,
    compute_percentile,
    estimate_cost_usd,
    mcnemar_exact_pvalue,
)
from packages.eval_pipeline.clients import REPO_ROOT, get_judge_model, load_project_env
from packages.eval_pipeline.eval_suite import (
    JUDGE_RUBRIC_ALIAS,
    JUDGE_RUBRIC_PROMPT_NAME,
    SPOKEN_CLARITY_SCORER_NAME,
)
from packages.eval_pipeline.mlflow_tracking import configure_mlflow
from packages.eval_pipeline.privacy import assert_file_is_pii_safe
from packages.eval_pipeline.teacher_agent import SPOKEN_CLARITY_GUIDELINES
from packages.grpo import DEFAULT_ROUTER_HARD_CAP_USD
from packages.grpo.seeds import load_seed_registry
from packages.grpo.teacher_ood_gen import DEFAULT_LEDGER_PATH, load_spend_ledger, record_router_spend

GRPO_EXPERIMENT_NAME = "domvox-benchmark-grpo"
EST_COST_PER_185_CHECKPOINT_USD = 0.42
_STARTER_DOC_RE = re.compile(r"^\d{2}_")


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


def _compute_metrics(arm_id: str, items: list[ScoredBenchmarkItem], judge_model: str) -> dict[str, Any]:
    n = len(items)
    lats = [x.latency_ms for x in items]
    base = _summarize_bucket(items)
    by_cat: dict[str, list[ScoredBenchmarkItem]] = defaultdict(list)
    by_cohort: dict[str, list[ScoredBenchmarkItem]] = defaultdict(list)
    for it in items:
        by_cat[f"{it.block_kind}_{it.reading_mode}"].append(it)
        cohort = "starter_holdout" if _STARTER_DOC_RE.match(it.doc_id) else "generated_holdout"
        by_cohort[cohort].append(it)
    j_in = sum(x.judge_input_tokens or 0 for x in items)
    j_out = sum(x.judge_output_tokens or 0 for x in items)
    return {
        "arm_id": arm_id,
        "model_artifact_id": items[0].model_artifact_id,
        **base,
        "mean_numeric_parity_score": round(sum(x.deterministic_checks.numeric_parity for x in items) / n, 4),
        "p50_latency_ms": compute_percentile(lats, 50.0),
        "p95_latency_ms": compute_percentile(lats, 95.0),
        "avg_word_count": round(sum(len(x.spoken_text.split()) for x in items) / n, 1),
        "judge_input_tokens": j_in,
        "judge_output_tokens": j_out,
        "estimated_judge_cost_usd": estimate_cost_usd(judge_model, j_in, j_out),
        "by_kind_mode": {k: _summarize_bucket(v) for k, v in sorted(by_cat.items())},
        "by_cohort": {k: _summarize_bucket(v) for k, v in sorted(by_cohort.items())},
    }


def _paired_vs(cand_items: list[ScoredBenchmarkItem], base_items: list[ScoredBenchmarkItem]) -> dict[str, Any]:
    cm = {x.row_id: x for x in cand_items}
    bm = {x.row_id: x for x in base_items}
    ids = sorted(set(cm) & set(bm))
    n = len(ids)
    out: dict[str, Any] = {}
    for metric_name, fn in (
        ("judge_pass_rate", lambda x: bool(x.judge_passed)),
        ("numeric_parity_rate", lambda x: bool(_check_map(x.deterministic_checks).get("numeric_parity"))),
        ("both_passed_rate", lambda x: bool(x.deterministic_checks.all_passed and x.judge_passed)),
    ):
        co = bo = cw = bw = 0
        for rid in ids:
            a, b = fn(cm[rid]), fn(bm[rid])
            cw += int(a)
            bw += int(b)
            if a and not b:
                co += 1
            elif b and not a:
                bo += 1
        out[metric_name] = {
            "n": n,
            "candidate_rate": round(cw / n, 4) if n else 0.0,
            "baseline_rate": round(bw / n, 4) if n else 0.0,
            "delta": round((cw - bw) / n, 4) if n else 0.0,
            "candidate_only_pass": co,
            "baseline_only_pass": bo,
            "mcnemar_exact_p": mcnemar_exact_pvalue(co, bo),
        }
    return out


def _save_text_atomic(text: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".grpo_rep_", suffix=dest.suffix, dir=str(dest.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        assert_file_is_pii_safe(tmp_path)
        os.replace(tmp_path, dest)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def render_markdown_report(report: dict[str, Any]) -> str:
    seeds = report.get("seeds_registry", {})
    arms = report["arms"]
    ranked = report["ranked_grpo_arms"]
    baselines = ("naive_js", "base_qwen3.5_0.8b", "finetuned_onnx", "teacher_frontier")

    lines = [
        "# DomVox GRPO Multi-Config & Multi-Seed Benchmark Report",
        "",
        f"- **Test split:** `n = {report['test_row_count']}` frozen held-out rows (`Sor0ush/domvox-traces` `data/test.jsonl`)",
        f"- **Judge:** `{report['judge_model']}` (`{report['judge_rubric_uri']}`)",
        f"- **Total Router API spend:** `${report['router_spend_total_usd']:.4f}` (hard cap `${report['router_hard_cap_usd']:.2f}`)",
        "",
        "## Headline Comparison (All Baselines + Evaluated GRPO Checkpoints)",
        "",
        "| Arm | Judge `spoken_clarity` | `numeric_parity` | `tts_hygiene` | Both Passed | `starter_holdout` (J/NP) | `table_summary` (J/NP) | p50 CPU/GPU ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key in list(baselines) + ranked:
        if key not in arms:
            continue
        a = arms[key]
        sh = a["by_cohort"].get("starter_holdout", {})
        ts = a["by_kind_mode"].get("table_summary", {})
        lines.append(
            f"| `{key}` | {a['judge_pass_rate']*100:.2f}% | {a['numeric_parity_rate']*100:.2f}% | "
            f"{a['tts_hygiene_rate']*100:.2f}% | **{a['both_passed_rate']*100:.2f}%** | "
            f"{sh.get('judge_pass_rate',0)*100:.1f}% / {sh.get('numeric_parity_rate',0)*100:.1f}% | "
            f"{ts.get('judge_pass_rate',0)*100:.1f}% / {ts.get('numeric_parity_rate',0)*100:.1f}% | "
            f"{a['p50_latency_ms']:.1f} |"
        )

    lines += ["", "## Paired Exact McNemar Tests vs. SFT (`finetuned_onnx`)", ""]
    lines += [
        "| GRPO Arm | Δ Judge vs SFT | `p` (Judge) | Δ Both vs SFT | `p` (Both) | Δ NP vs SFT |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key in ranked:
        comp = report["paired_vs_sft"][key]
        dj, db, dn = comp["judge_pass_rate"], comp["both_passed_rate"], comp["numeric_parity_rate"]
        lines.append(
            f"| `{key}` | {dj['delta']*100:+.2f} pts | {dj['mcnemar_exact_p']:.6f} | "
            f"{db['delta']*100:+.2f} pts | {db['mcnemar_exact_p']:.6f} | {dn['delta']*100:+.2f} pts |"
        )

    lines += ["", "## Chrome Extension Model Recommendation", ""]
    for idx, rec in enumerate(report.get("recommendations", []), start=1):
        lines.append(f"{idx}. **{rec['tier']}:** `{rec['arm_id']}` — {rec['reason']}")

    if seeds:
        lines += ["", "## Creative Random Seed Registry", "", "| Run ID | Codename | Seed | Config |", "|---|---|---:|---|"]
        for rid, entry in sorted(seeds.items()):
            lines.append(f"| `{rid}` | `{entry.get('codename','')}` | `{entry.get('seed','')}` | `{entry.get('config_summary','')}` |")

    return "\n".join(lines) + "\n"


def run_benchmark_compare(
    *,
    arms: list[str],
    eval_dir: Path,
    report_json: Path,
    report_md: Path,
    hard_cap_usd: float = DEFAULT_ROUTER_HARD_CAP_USD,
    chunk_size: int = 25,
    max_workers: int = 4,
    resume: bool = True,
    ledger_path: Path = DEFAULT_LEDGER_PATH,
) -> dict[str, Any]:
    load_project_env()
    configure_mlflow(experiment_name=GRPO_EXPERIMENT_NAME)
    judge_model = get_judge_model()
    judge_scorer = Guidelines(
        name=SPOKEN_CLARITY_SCORER_NAME,
        guidelines=list(SPOKEN_CLARITY_GUIDELINES),
        model=judge_model,
    )

    test_rows: list[DatasetExportRow] = _read_jsonl(REPO_ROOT / "artifacts" / "dataset_export" / "data" / "test.jsonl", DatasetExportRow)
    t19_dir = REPO_ROOT / "artifacts" / "t19"
    scored_baselines: dict[str, list[ScoredBenchmarkItem]] = {}
    arms_summary: dict[str, Any] = {}
    for base_name in ("naive_js", "base_qwen3.5_0.8b", "finetuned_onnx", "teacher_frontier"):
        items = _read_jsonl(t19_dir / f"scored_{base_name}.jsonl", ScoredBenchmarkItem)
        scored_baselines[base_name] = items
        arms_summary[base_name] = _compute_metrics(base_name, items, judge_model)

    evaluated_grpo: dict[str, list[ScoredBenchmarkItem]] = {}
    paired_vs_sft: dict[str, Any] = {}
    paired_vs_base: dict[str, Any] = {}
    mlflow_run_ids: dict[str, str] = {}

    for arm_id in arms:
        scored_out = eval_dir / f"scored_{arm_id}.jsonl"
        pred_path = eval_dir / f"{arm_id}_preds.jsonl"
        if not pred_path.is_file():
            raise FileNotFoundError(f"Missing predictions for {arm_id}: {pred_path}")

        ledger = load_spend_ledger(ledger_path)
        already_scored = scored_out.is_file() and len(_read_jsonl(scored_out, ScoredBenchmarkItem)) == len(test_rows)
        if not already_scored and float(ledger["total_usd"]) + EST_COST_PER_185_CHECKPOINT_USD > hard_cap_usd:
            print(
                f"[budget-cap] Stopping before {arm_id}: spent=${ledger['total_usd']:.4f} + est=${EST_COST_PER_185_CHECKPOINT_USD:.2f} > cap=${hard_cap_usd:.2f}",
                flush=True,
            )
            break

        predictions = _read_jsonl(pred_path, BenchmarkPrediction)
        scored_items = _score_arm_predictions(
            "finetuned_onnx",
            test_rows,
            predictions,
            scored_out_path=scored_out,
            judge_scorer=judge_scorer,
            judge_model_name=judge_model,
            chunk_size=chunk_size,
            max_workers=max_workers,
            resume=resume,
            scorer_override=None,
        )
        metrics = _compute_metrics(arm_id, scored_items, judge_model)
        if not already_scored:
            record_router_spend(
                category="deepseek_t19_eval",
                model=judge_model,
                input_tokens=metrics["judge_input_tokens"],
                output_tokens=metrics["judge_output_tokens"],
                estimated_cost_usd=metrics["estimated_judge_cost_usd"],
                note=f"arm={arm_id}",
                ledger_path=ledger_path,
            )

        evaluated_grpo[arm_id] = scored_items
        arms_summary[arm_id] = metrics
        paired_vs_sft[arm_id] = _paired_vs(scored_items, scored_baselines["finetuned_onnx"])
        paired_vs_base[arm_id] = _paired_vs(scored_items, scored_baselines["base_qwen3.5_0.8b"])

        if mlflow.active_run() is not None:
            mlflow.end_run()
        with mlflow.start_run(run_name=f"grpo-{arm_id}") as run:
            mlflow.log_params({"arm_id": arm_id, "model_artifact_id": metrics["model_artifact_id"], "judge_model": judge_model})
            mlflow.log_metrics(
                {
                    "judge_pass_rate": metrics["judge_pass_rate"],
                    "numeric_parity_rate": metrics["numeric_parity_rate"],
                    "tts_hygiene_rate": metrics["tts_hygiene_rate"],
                    "both_passed_rate": metrics["both_passed_rate"],
                    "p50_latency_ms": metrics["p50_latency_ms"],
                }
            )
            mlflow_run_ids[arm_id] = str(run.info.run_id)

    ranked = sorted(
        evaluated_grpo.keys(),
        key=lambda k: (
            arms_summary[k]["both_passed_rate"],
            arms_summary[k]["judge_pass_rate"],
            arms_summary[k]["by_cohort"].get("starter_holdout", {}).get("judge_pass_rate", 0.0),
            arms_summary[k]["numeric_parity_rate"],
        ),
        reverse=True,
    )

    recommendations: list[dict[str, str]] = []
    if ranked:
        top = ranked[0]
        top_m = arms_summary[top]
        sft_m = arms_summary["finetuned_onnx"]
        recommendations.append(
            {
                "tier": "Recommended Default",
                "arm_id": top,
                "reason": (
                    f"Highest overall Both Passed ({top_m['both_passed_rate']*100:.2f}% vs SFT {sft_m['both_passed_rate']*100:.2f}%), "
                    f"Judge {top_m['judge_pass_rate']*100:.2f}%, NP {top_m['numeric_parity_rate']*100:.2f}%, ~667 MB q4 browser bundle."
                ),
            }
        )
        best_ood = max(
            ranked,
            key=lambda k: arms_summary[k]["by_cohort"].get("starter_holdout", {}).get("judge_pass_rate", 0.0),
        )
        if best_ood != top:
            om = arms_summary[best_ood]
            recommendations.append(
                {
                    "tier": "Best Real-Web OOD",
                    "arm_id": best_ood,
                    "reason": (
                        f"Highest starter_holdout Judge ({om['by_cohort']['starter_holdout']['judge_pass_rate']*100:.1f}%), "
                        f"Both {om['both_passed_rate']*100:.2f}%."
                    ),
                }
            )
        best_np = max(ranked, key=lambda k: arms_summary[k]["numeric_parity_rate"])
        if best_np not in {r["arm_id"] for r in recommendations}:
            nm = arms_summary[best_np]
            recommendations.append(
                {
                    "tier": "Highest Numeric Fidelity",
                    "arm_id": best_np,
                    "reason": f"Numeric parity {nm['numeric_parity_rate']*100:.2f}%, Both {nm['both_passed_rate']*100:.2f}%.",
                }
            )

    final_ledger = load_spend_ledger(ledger_path)
    report: dict[str, Any] = {
        "recorded_at_iso": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "experiment_name": GRPO_EXPERIMENT_NAME,
        "test_row_count": len(test_rows),
        "judge_model": judge_model,
        "judge_rubric_uri": f"prompts:/{JUDGE_RUBRIC_PROMPT_NAME}/1@{JUDGE_RUBRIC_ALIAS}",
        "router_hard_cap_usd": hard_cap_usd,
        "router_spend_total_usd": float(final_ledger["total_usd"]),
        "mlflow_run_ids": mlflow_run_ids,
        "ranked_grpo_arms": ranked,
        "arms": arms_summary,
        "paired_vs_sft": paired_vs_sft,
        "paired_vs_base": paired_vs_base,
        "recommendations": recommendations,
        "seeds_registry": load_seed_registry(),
    }
    _save_text_atomic(json.dumps(report, indent=2, ensure_ascii=False) + "\n", report_json)
    _save_text_atomic(render_markdown_report(report), report_md)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score GRPO checkpoints with official DeepSeek-V4.1-Flash Judge.")
    parser.add_argument("--arms", nargs="+", required=True)
    parser.add_argument("--eval-dir", type=Path, default=REPO_ROOT / "artifacts" / "grpo" / "eval_out")
    parser.add_argument("--report-json", type=Path, default=REPO_ROOT / "artifacts" / "grpo" / "grpo_benchmark_report.json")
    parser.add_argument("--report-md", type=Path, default=REPO_ROOT / "docs" / "grpo_benchmark_report.md")
    parser.add_argument("--hard-cap-usd", type=float, default=DEFAULT_ROUTER_HARD_CAP_USD)
    parser.add_argument("--chunk-size", type=int, default=25)
    parser.add_argument("--max-workers", type=int, default=4)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args(argv)

    rep = run_benchmark_compare(
        arms=args.arms,
        eval_dir=args.eval_dir,
        report_json=args.report_json,
        report_md=args.report_md,
        hard_cap_usd=args.hard_cap_usd,
        chunk_size=args.chunk_size,
        max_workers=args.max_workers,
        resume=not args.no_resume,
    )
    print(json.dumps({"ranked_grpo_arms": rep["ranked_grpo_arms"], "router_spend_total_usd": rep["router_spend_total_usd"], "recommendations": rep["recommendations"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
