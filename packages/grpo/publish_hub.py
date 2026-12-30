"""Promote winning epochs, publish GRPO repos/benchmark dataset publicly, and build DomVox HF Collection.

Credential isolation:
- Uses packages/eval_pipeline/clients.py::get_hub_api() (HF_HUB_TOKEN only).
- NEVER modifies Sor0ush/domvox-qwen3.5-0.8b-onnx or Sor0ush/domvox-traces (adds them read-only to collection).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any

from huggingface_hub import CommitOperationAdd, CommitOperationCopy

from packages.eval_pipeline.clients import REPO_ROOT, get_hub_api, load_project_env
from packages.eval_pipeline.privacy import assert_file_is_pii_safe
from packages.grpo import (
    DEFAULT_COLLECTION_TITLE,
    DEFAULT_DATASET_REPO_NAME,
    DEFAULT_GRPO_BENCHMARK_DATASET_NAME,
    DEFAULT_SFT_REPO_NAME,
)
from packages.grpo.export_bundle import assert_repo_not_protected


_ARTIFACT_RE = re.compile(r"^onnx:[^/]+/([^@]+)@([^:]+):q4$")
_PRESERVED_MAIN_ONLY = {"README.md", "grpo_benchmark_report.json", ".gitattributes"}


def parse_arm_repo_and_branch(
    arm_id: str,
    model_artifact_id: str | None,
    seeds: dict[str, Any],
) -> tuple[str, str, str]:
    """Return (run_id, repo_name, branch) from artifact ID with suffix fallback."""
    match = _ARTIFACT_RE.match(str(model_artifact_id or "").strip())
    if match:
        repo_name, branch = match.group(1), match.group(2)
        for rid, entry in seeds.items():
            if entry.get("repo_name") == repo_name:
                return rid, repo_name, branch
        prefix = "domvox-qwen3.5-0.8b-"
        rid = repo_name[len(prefix) :] if repo_name.startswith(prefix) else repo_name
        return rid, repo_name, branch

    if arm_id.endswith("-ep1"):
        rid, br = arm_id[:-4], "epoch-1"
    elif arm_id.endswith("-ep2"):
        rid, br = arm_id[:-4], "epoch-2"
    elif "-stopped-s" in arm_id:
        rid, step_part = arm_id.split("-stopped-s", 1)
        br = f"stopped-s{step_part}"
    else:
        rid, br = arm_id, "main"
    entry = seeds.get(rid, {})
    repo_name = entry.get("repo_name") or f"domvox-qwen3.5-0.8b-{rid}"
    return rid, repo_name, br


def _render_final_model_card(
    *,
    namespace: str,
    repo_name: str,
    run_id: str,
    seed_entry: dict[str, Any],
    winning_branch: str,
    preserved_branches: list[str],
    report: dict[str, Any],
    run_arms: list[str],
) -> str:
    arms = report["arms"]
    sft = arms["finetuned_onnx"]
    base = arms["base_qwen3.5_0.8b"]
    frontier = arms["teacher_frontier"]
    model_id = f"{namespace}/{repo_name}"

    table_rows = [
        f"| `base_qwen3.5_0.8b` | {base['judge_pass_rate']*100:.2f}% | {base['numeric_parity_rate']*100:.2f}% | {base['both_passed_rate']*100:.2f}% | {base['by_cohort']['starter_holdout']['judge_pass_rate']*100:.1f}% |",
        f"| `finetuned_onnx` (SFT baseline) | {sft['judge_pass_rate']*100:.2f}% | {sft['numeric_parity_rate']*100:.2f}% | {sft['both_passed_rate']*100:.2f}% | {sft['by_cohort']['starter_holdout']['judge_pass_rate']*100:.1f}% |",
    ]
    for arm_id in run_arms:
        if arm_id in arms:
            a = arms[arm_id]
            table_rows.append(
                f"| **`{arm_id}`** | **{a['judge_pass_rate']*100:.2f}%** | **{a['numeric_parity_rate']*100:.2f}%** | **{a['both_passed_rate']*100:.2f}%** | **{a['by_cohort']['starter_holdout']['judge_pass_rate']*100:.1f}%** |"
            )
    table_rows.append(
        f"| `teacher_frontier` (`GLM-5.4`) | {frontier['judge_pass_rate']*100:.2f}% | {frontier['numeric_parity_rate']*100:.2f}% | {frontier['both_passed_rate']*100:.2f}% | {frontier['by_cohort']['starter_holdout']['judge_pass_rate']*100:.1f}% |"
    )

    return (
        "---\n"
        "license: apache-2.0\n"
        "base_model: Qwen/Qwen3.5-0.8B\n"
        "library_name: transformers\n"
        "pipeline_tag: text-generation\n"
        "tags:\n"
        "  - transformers.js\n"
        "  - onnx\n"
        "  - safetensors\n"
        "  - q4\n"
        "  - webgpu\n"
        "  - wasm\n"
        "  - grpo\n"
        "  - trl\n"
        "  - domvox\n"
        "  - table-to-speech\n"
        "  - math-to-speech\n"
        "---\n\n"
        f"# domvox Qwen3.5-0.8B GRPO (`{model_id}`)\n\n"
        "Dual-format release for 100% browser-runnable layout-aware Read-Aloud narration "
        "(HTML tables & KaTeX/MathML math -> natural spoken prose):\n"
        "- **Browser ONNX (`q4` ONNX-OPT split graph, ~667 MB):** WebGPU (no `shader-f16` required) & WASM CPU.\n"
        "- **Full BF16 `model.safetensors` (~1.75 GB):** Indexed directly on Hugging Face Model List & Tensor Viewer, compatible with `transformers` / `vllm`.\n\n"
        "## Reproducibility Metadata\n\n"
        f"- **Run ID:** `{run_id}` (`{seed_entry.get('codename', '')}`)\n"
        f"- **Random Seed:** `{seed_entry.get('seed', '')}` (cryptographically drawn via `secrets.randbelow`)\n"
        f"- **Config:** `{seed_entry.get('config_summary', '')}`\n"
        f"- **Promoted `main` branch:** `{winning_branch}` (preserved incremental branches: {', '.join(f'`{b}`' for b in preserved_branches)})\n"
        f"- **Benchmark dataset:** `{namespace}/{DEFAULT_GRPO_BENCHMARK_DATASET_NAME}`\n\n"
        "## Held-Out T-19 Benchmark (`n = 185`, `DeepSeek-V4.1-Flash` Calibrated Judge)\n\n"
        "| Arm | Judge `spoken_clarity` | `numeric_parity` | Both Passed | `starter_holdout` Judge |\n"
        "|---|---:|---:|---:|---:|\n"
        + "\n".join(table_rows)
        + "\n\n## Metrics & Stage-2 Continuation\n\n"
        "- **`J / NP`:** `J` = calibrated `DeepSeek-V4.1-Flash` Judge `spoken_clarity` pass rate; "
        "`NP` = deterministic `numeric_parity` verifier pass rate.\n"
        "- **Stop reason (`stopped-s195`):** `grpo-sft-r1-stopped-s195` stopped at the upfront 115-minute wall-clock cap "
        "while still improving (`0.8814 -> 0.9091 -> 0.9268`, `kl=0.0273`), not due to degradation.\n"
        "- **Continuing training:** Warm-start directly from the merged BF16 `model.safetensors` with a fresh LoRA "
        "(`r=16, a=32`), lower LR (`5e-6`–`8e-6`), and `beta=0.04`–`0.06` plus fresh OOD/`table_summary` prompts. "
        f"See [`{namespace}/{DEFAULT_GRPO_BENCHMARK_DATASET_NAME}`](https://huggingface.co/datasets/{namespace}/{DEFAULT_GRPO_BENCHMARK_DATASET_NAME}) "
        "for the full ablation report and Stage-2 continuation guide.\n"
        "\n## Browser Usage (Transformers.js v4)\n\n"
        "```js\n"
        'import { AutoModelForCausalLM, AutoTokenizer } from "@huggingface/transformers";\n\n'
        f'const modelId = "{model_id}";\n'
        "const tokenizer = await AutoTokenizer.from_pretrained(modelId);\n"
        'const model = await AutoModelForCausalLM.from_pretrained(modelId, { dtype: "q4", device: "webgpu" });\n'
        "```\n\n"
        "## Python Usage (`model.safetensors`)\n\n"
        "```python\n"
        "from transformers import AutoModelForCausalLM, AutoTokenizer\n\n"
        f'model_id = "{model_id}"\n'
        "tokenizer = AutoTokenizer.from_pretrained(model_id)\n"
        "model = AutoModelForCausalLM.from_pretrained(model_id)\n"
        "```\n"
    )


def publish_all(
    *,
    report_json: Path,
    report_md: Path,
    eval_dir: Path,
    pool_path: Path,
    seeds_path: Path,
    make_public: bool = True,
) -> dict[str, Any]:
    load_project_env()
    api = get_hub_api()
    namespace = str(api.whoami().get("name", "")).strip()
    if not namespace:
        raise RuntimeError("Could not resolve HF Hub namespace.")

    report = json.loads(report_json.read_text(encoding="utf-8"))
    seeds = json.loads(seeds_path.read_text(encoding="utf-8")).get("runs", {})
    arms = report["arms"]

    # Group evaluated GRPO arms by (run_id, repo_name) using model_artifact_id.
    run_to_arms: dict[tuple[str, str], list[tuple[str, str]]] = {}
    for arm_id in report.get("ranked_grpo_arms", []):
        artifact_id = arms.get(arm_id, {}).get("model_artifact_id")
        rid, repo_name, br = parse_arm_repo_and_branch(arm_id, artifact_id, seeds)
        run_to_arms.setdefault((rid, repo_name), []).append((arm_id, br))

    extra_stage2_models = [
        {
            "run_id": "grpo-s2-r2-cont",
            "repo_name": "domvox-qwen3.5-0.8b-grpo-s2-r2-cont",
            "winning_branch": "stopped-s19",
            "preserved_branches": ["stopped-s19"],
            "note": "Stage-2 high-NP partial (r2 warm-start · local triage NP 96.8%, det 95.1%, Both 89.7%)",
        },
        {
            "run_id": "grpo-s2-sft-v2",
            "repo_name": "domvox-qwen3.5-0.8b-grpo-s2-sft-v2",
            "winning_branch": "stopped-s120",
            "preserved_branches": ["epoch-1", "stopped-s120"],
            "note": "Stage-2 fresh SFT+v2 (local triage NP 93.0%, craft_v2 84.9%, local_J 88.1%)",
        },
    ]
    round1_immutable = {
        "domvox-qwen3.5-0.8b-grpo-sft-r1",
        "domvox-qwen3.5-0.8b-grpo-sft-r2",
        "domvox-qwen3.5-0.8b-grpo-sel-r3",
        "domvox-qwen3.5-0.8b-grpo-base-r4",
    }

    published_models: list[dict[str, Any]] = []
    for (run_id, repo_name), arm_pairs in sorted(run_to_arms.items()):
        entry = seeds.get(run_id, {})
        assert_repo_not_protected(repo_name)
        repo_id = f"{namespace}/{repo_name}"

        best_arm, win_branch = max(
            arm_pairs,
            key=lambda p: (
                arms[p[0]]["both_passed_rate"],
                arms[p[0]]["judge_pass_rate"],
                arms[p[0]]["numeric_parity_rate"],
            ),
        )
        if repo_name in round1_immutable:
            info = api.model_info(repo_id)
            published_models.append(
                {
                    "repo_id": repo_id,
                    "run_id": run_id,
                    "best_arm": best_arm,
                    "winning_branch": win_branch,
                    "private": bool(info.private),
                    "safetensors_indexed": info.safetensors is not None,
                    "judge_pass_rate": arms[best_arm]["judge_pass_rate"],
                    "both_passed_rate": arms[best_arm]["both_passed_rate"],
                    "numeric_parity_rate": arms[best_arm]["numeric_parity_rate"],
                }
            )
            continue
        preserved_branches = sorted({p[1] for p in arm_pairs})
        card = _render_final_model_card(
            namespace=namespace,
            repo_name=repo_name,
            run_id=run_id,
            seed_entry=entry,
            winning_branch=win_branch,
            preserved_branches=preserved_branches,
            report=report,
            run_arms=[p[0] for p in arm_pairs],
        )
        with tempfile.TemporaryDirectory(prefix="domvox_pub_") as tmp_dir:
            readme_p = Path(tmp_dir) / "README.md"
            readme_p.write_text(card, encoding="utf-8")
            assert_file_is_pii_safe(readme_p)
            assert_file_is_pii_safe(report_json)
            ops: list[CommitOperationAdd | CommitOperationCopy] = []
            if win_branch != "main":
                for repo_file in api.list_repo_files(repo_id=repo_id, repo_type="model", revision=win_branch):
                    if repo_file in _PRESERVED_MAIN_ONLY:
                        continue
                    ops.append(
                        CommitOperationCopy(
                            src_path_in_repo=repo_file,
                            path_in_repo=repo_file,
                            src_revision=win_branch,
                        )
                    )
            ops.extend(
                [
                    CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=str(readme_p)),
                    CommitOperationAdd(path_in_repo="grpo_benchmark_report.json", path_or_fileobj=str(report_json)),
                ]
            )
            api.create_commit(
                repo_id=repo_id,
                repo_type="model",
                revision="main",
                operations=ops,
                commit_message=f"[GRPO] Publish final model card and T-19 comparison (winner={win_branch})",
            )
            if make_public:
                api.update_repo_settings(repo_id=repo_id, repo_type="model", private=False)

        info = api.model_info(repo_id)
        published_models.append(
            {
                "repo_id": repo_id,
                "run_id": run_id,
                "best_arm": best_arm,
                "winning_branch": win_branch,
                "private": bool(info.private),
                "safetensors_indexed": info.safetensors is not None,
                "judge_pass_rate": arms[best_arm]["judge_pass_rate"],
                "both_passed_rate": arms[best_arm]["both_passed_rate"],
                "numeric_parity_rate": arms[best_arm]["numeric_parity_rate"],
            }
        )

    # Also publish Stage-2 local-triaged repos publicly (dual-format card + winner on main).
    for sm in extra_stage2_models:
        run_id = sm["run_id"]
        repo_name = sm["repo_name"]
        win_branch = sm["winning_branch"]
        entry = seeds.get(run_id, {})
        assert_repo_not_protected(repo_name)
        repo_id = f"{namespace}/{repo_name}"
        if not api.repo_exists(repo_id, repo_type="model"):
            continue
        card = _render_final_model_card(
            namespace=namespace,
            repo_name=repo_name,
            run_id=run_id,
            seed_entry=entry,
            winning_branch=win_branch,
            preserved_branches=list(sm["preserved_branches"]),
            report=report,
            run_arms=[],
        )
        card += f"\n\n## Stage-2 Local Triage Note\n\n{sm['note']}.\n"
        with tempfile.TemporaryDirectory(prefix="domvox_s2pub_") as tmp_dir:
            readme_p = Path(tmp_dir) / "README.md"
            readme_p.write_text(card, encoding="utf-8")
            assert_file_is_pii_safe(readme_p)
            ops_s2: list[CommitOperationAdd | CommitOperationCopy] = []
            for repo_file in api.list_repo_files(repo_id=repo_id, repo_type="model", revision=win_branch):
                if repo_file in _PRESERVED_MAIN_ONLY:
                    continue
                ops_s2.append(CommitOperationCopy(src_path_in_repo=repo_file, path_in_repo=repo_file, src_revision=win_branch))
            ops_s2.append(CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=str(readme_p)))
            api.create_commit(
                repo_id=repo_id,
                repo_type="model",
                revision="main",
                operations=ops_s2,
                commit_message=f"[GRPO] Publish Stage-2 model card (winner={win_branch})",
            )
            if make_public:
                api.update_repo_settings(repo_id=repo_id, repo_type="model", private=False)
        info = api.model_info(repo_id)
        published_models.append(
            {
                "repo_id": repo_id,
                "run_id": run_id,
                "best_arm": f"{run_id}-{win_branch}",
                "winning_branch": win_branch,
                "private": bool(info.private),
                "safetensors_indexed": info.safetensors is not None,
                "judge_pass_rate": None,
                "both_passed_rate": None,
                "numeric_parity_rate": None,
            }
        )

    # Publish benchmark dataset repo.
    bench_repo_id = f"{namespace}/{DEFAULT_GRPO_BENCHMARK_DATASET_NAME}"
    api.create_repo(repo_id=bench_repo_id, repo_type="dataset", private=not make_public, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="domvox_ds_") as tmp_dir:
        ds_readme = Path(tmp_dir) / "README.md"
        ds_readme.write_text(
            "---\nlicense: apache-2.0\ntags:\n  - domvox\n  - grpo\n  - benchmark\n---\n\n"
            + report_md.read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        assert_file_is_pii_safe(ds_readme)
        assert_file_is_pii_safe(report_md)
        ops = [
            CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=str(ds_readme)),
            CommitOperationAdd(path_in_repo="grpo_benchmark_report.md", path_or_fileobj=str(report_md)),
            CommitOperationAdd(path_in_repo="grpo_benchmark_report.json", path_or_fileobj=str(report_json)),
            CommitOperationAdd(path_in_repo="seeds_registry.json", path_or_fileobj=str(seeds_path)),
            CommitOperationAdd(path_in_repo="data/grpo_train_pool.jsonl", path_or_fileobj=str(pool_path)),
        ]
        assert_file_is_pii_safe(report_json)
        assert_file_is_pii_safe(seeds_path)
        assert_file_is_pii_safe(pool_path)
        for extra_name in ("stage2_local_triage.json", "stage2_partial_triage.json", "grpo_stage2_pool.jsonl"):
            extra_p = REPO_ROOT / "artifacts" / "grpo" / extra_name
            if extra_p.is_file():
                assert_file_is_pii_safe(extra_p)
                dest_in_repo = f"data/{extra_name}" if extra_name.endswith(".jsonl") else extra_name
                ops.append(CommitOperationAdd(path_in_repo=dest_in_repo, path_or_fileobj=str(extra_p)))
        for p in sorted(eval_dir.glob("*_preds.jsonl")) + sorted(eval_dir.glob("scored_*.jsonl")):
            assert_file_is_pii_safe(p)
            sub = "eval_predictions" if p.name.endswith("_preds.jsonl") else "eval_scored"
            ops.append(CommitOperationAdd(path_in_repo=f"{sub}/{p.name}", path_or_fileobj=str(p)))
        api.create_commit(
            repo_id=bench_repo_id,
            repo_type="dataset",
            operations=ops,
            commit_message="[GRPO] Publish multi-config/multi-seed benchmark report, pool, and scored outputs",
        )
        if make_public:
            api.update_repo_settings(repo_id=bench_repo_id, repo_type="dataset", private=False)

    # Create ONE public DomVox collection and add ALL DomVox repos.
    collection = api.create_collection(
        title=DEFAULT_COLLECTION_TITLE,
        namespace=namespace,
        description=(
            "Browser-runnable layout-aware Read-Aloud models (Qwen3.5-0.8B SFT + multi-seed GRPO "
            "safetensors/q4 ONNX), datasets, and benchmarks."
        ),
        private=not make_public,
        exists_ok=True,
    )
    slug = collection.slug
    sft_repo_id = f"{namespace}/{DEFAULT_SFT_REPO_NAME}"
    traces_repo_id = f"{namespace}/{DEFAULT_DATASET_REPO_NAME}"
    desired_items: list[tuple[str, str, str]] = [
        (f"{namespace}/domvox-qwen3.5-0.8b-grpo-sft-r1", "model", "#1 Overall Default · stopped-s195 · J 76.2%, NP 96.2%, Both 74.1%"),
        (f"{namespace}/domvox-qwen3.5-0.8b-grpo-s2-r1-cont", "model", "#2 Stage-2 Math Specialist · epoch-1 · J 74.6%, NP 95.1%, Both 73.5% (math 69.1/100%)"),
        (f"{namespace}/domvox-qwen3.5-0.8b-grpo-s2-r1-explore", "model", "#3 Stage-2 Summary Specialist · stopped-s89 · J 75.1%, NP 95.1%, Both 73.0% (sum 62.0%)"),
        (f"{namespace}/domvox-qwen3.5-0.8b-grpo-sft-r2", "model", "#4 Round-1 Runner-Up · epoch-1 · J 73.5%, NP 95.7%, Both 71.9%"),
        (sft_repo_id, "model", "SFT baseline (untouched · J 68.7%, NP 89.7%, Both 66.0%)"),
        (f"{namespace}/domvox-qwen3.5-0.8b-grpo-s2-r2-cont", "model", "Stage-2 high-NP partial (r2 warm-start · local triage NP 96.8%, det 95.1%, Both 89.7%)"),
        (f"{namespace}/domvox-qwen3.5-0.8b-grpo-s2-sft-v2", "model", "Stage-2 fresh SFT+v2 (local triage NP 93.0%, craft_v2 84.9%, local_J 88.1%)"),
        (f"{namespace}/domvox-qwen3.5-0.8b-grpo-sel-r3", "model", "Ablation: selective-linear 150 (lr=1.5e-6) · J 63.8%, NP 87.0%, Both 61.1%"),
        (f"{namespace}/domvox-qwen3.5-0.8b-grpo-base-r4", "model", "Ablation: cold-start RLVR from base · J 17.8%, NP 82.2% (+35.1 vs base)"),
        (bench_repo_id, "dataset", "Full R1+S2 report, J/NP legend, triage JSONs, pools & continuation guide"),
        (traces_repo_id, "dataset", "Multi-teacher verified SFT/eval traces (1,220/152/185, untouched)"),
    ]
    desired_ids = {item_id for item_id, _, _ in desired_items}
    for m in published_models:
        if m["repo_id"] not in desired_ids:
            note = f"{m['best_arm']} · J {m['judge_pass_rate']*100:.1f}%, NP {m['numeric_parity_rate']*100:.1f}%, Both {m['both_passed_rate']*100:.1f}%"
            desired_items.append((m["repo_id"], "model", note))
            desired_ids.add(m["repo_id"])

    for item_id, item_type, note in desired_items:
        api.add_collection_item(slug, item_id, item_type, note=note, exists_ok=True)

    refreshed = api.get_collection(slug)
    obj_by_id = {it.item_id: it.item_object_id for it in refreshed.items}
    for pos, (item_id, _, note) in enumerate(desired_items):
        obj_id = obj_by_id.get(item_id)
        if obj_id:
            api.update_collection_item(slug, obj_id, note=note, position=pos)

    return {
        "collection_slug": slug,
        "benchmark_dataset": bench_repo_id,
        "published_models": published_models,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Publish verified GRPO models, benchmark dataset, and DomVox HF Collection.")
    parser.add_argument("--report-json", type=Path, default=REPO_ROOT / "artifacts" / "grpo" / "grpo_benchmark_report.json")
    parser.add_argument("--report-md", type=Path, default=REPO_ROOT / "docs" / "grpo_benchmark_report.md")
    parser.add_argument("--eval-dir", type=Path, default=REPO_ROOT / "artifacts" / "grpo" / "eval_out")
    parser.add_argument("--pool-path", type=Path, default=REPO_ROOT / "artifacts" / "grpo" / "grpo_train_pool.jsonl")
    parser.add_argument("--seeds-path", type=Path, default=REPO_ROOT / "artifacts" / "grpo" / "seeds_registry.json")
    parser.add_argument("--keep-private", action="store_true")
    args = parser.parse_args(argv)

    result = publish_all(
        report_json=args.report_json,
        report_md=args.report_md,
        eval_dir=args.eval_dir,
        pool_path=args.pool_path,
        seeds_path=args.seeds_path,
        make_public=not args.keep_private,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
