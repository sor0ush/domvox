"""Render and publish the domvox Qwen3.5-0.8B ONNX Model Card with T-19 benchmark results.

Also patches:
- `generation_config.json` (both <|endoftext|> and <|im_end|> stop tokens)
- `tokenizer_config.json` (embeds `chat_template` so `@huggingface/transformers@^4.3.2`
  can call `tokenizer.apply_chat_template(..., { enable_thinking: false })` directly)
- `onnx/model_q4f16.onnx` (only if still present on `main`, resolving symbolic
  `kv_cache_dim` to concrete `head_dim=256`)

Credential isolation:
- Uses packages/eval_pipeline/clients.py::get_hub_api() (HF_HUB_TOKEN only).
- Uses the public Hugging Face handle `Sor0ush` by default (never logs tokens or secrets).
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from huggingface_hub import CommitOperationAdd, hf_hub_download

from packages.eval_pipeline.clients import REPO_ROOT, get_hub_api, load_project_env
from packages.eval_pipeline.privacy import assert_file_is_pii_safe

DEFAULT_HF_NAMESPACE = "Sor0ush"
DEFAULT_MODEL_REPO_NAME = "domvox-qwen3.5-0.8b-onnx"
DEFAULT_DATASET_REPO_NAME = "domvox-traces"
DEFAULT_MODEL_REPO_ID = f"{DEFAULT_HF_NAMESPACE}/{DEFAULT_MODEL_REPO_NAME}"
DEFAULT_DATASET_REPO_ID = f"{DEFAULT_HF_NAMESPACE}/{DEFAULT_DATASET_REPO_NAME}"
STOP_TOKEN_IDS = [248044, 248046]


def _fmt_pct(rate: float) -> str:
    return f"{rate * 100.0:.2f}%"


def _fmt_p(p_val: float) -> str:
    if p_val < 1e-6:
        return "< 1e-6"
    return f"{p_val:.6f}"


def patch_transformers_js_configs(
    gen_cfg: dict[str, Any],
    tok_cfg: dict[str, Any],
    chat_template: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return patched copies of generation_config.json and tokenizer_config.json."""
    next_gen = dict(gen_cfg)
    next_gen["eos_token_id"] = list(STOP_TOKEN_IDS)
    next_tok = dict(tok_cfg)
    next_tok["chat_template"] = chat_template
    return next_gen, next_tok


def patch_onnx_kv_cache_dim_proto(proto: Any, head_dim: int = 256) -> int:
    """Replace symbolic kv_cache_dim/head_dim params with concrete head_dim in an ONNX proto."""
    replaced = 0
    stack = [proto.graph]
    while stack:
        graph = stack.pop()
        for vi in list(graph.input) + list(graph.output) + list(graph.value_info):
            if not vi.type.HasField("tensor_type"):
                continue
            for dim in vi.type.tensor_type.shape.dim:
                if dim.dim_param in {"kv_cache_dim", "head_dim"}:
                    dim.ClearField("dim_param")
                    dim.dim_value = int(head_dim)
                    replaced += 1
        for node in getattr(graph, "node", ()):
            for attr in getattr(node, "attribute", ()):
                if hasattr(attr, "HasField") and attr.HasField("g"):
                    stack.append(attr.g)
                if getattr(attr, "graphs", None):
                    stack.extend(attr.graphs)
    return replaced


def patch_onnx_kv_cache_dim_file(
    src_path: Path,
    dst_path: Path,
    *,
    head_dim: int = 256,
) -> int:
    """Patch symbolic KV dims in an ONNX graph header while keeping external_data untouched."""
    import onnx

    proto = onnx.load(str(src_path), load_external_data=False)
    orig_ext = [
        (init.name, [(kv.key, kv.value) for kv in init.external_data])
        for init in proto.graph.initializer
    ]
    replaced = patch_onnx_kv_cache_dim_proto(proto, head_dim=head_dim)
    onnx.save(proto, str(dst_path))

    reloaded = onnx.load(str(dst_path), load_external_data=False)
    new_ext = [
        (init.name, [(kv.key, kv.value) for kv in init.external_data])
        for init in reloaded.graph.initializer
    ]
    if new_ext != orig_ext:
        raise RuntimeError("ONNX external_data initializer metadata changed during kv_cache_dim patch.")
    return replaced


def render_model_card(
    train_result: dict[str, Any],
    benchmark_report: dict[str, Any],
    *,
    webgpu_export_result: dict[str, Any] | None = None,
    namespace: str = DEFAULT_HF_NAMESPACE,
    model_repo_name: str = DEFAULT_MODEL_REPO_NAME,
    dataset_repo_name: str = DEFAULT_DATASET_REPO_NAME,
) -> str:
    """Render the HF Model Card / docs/model_card.md markdown."""
    resolved_ns = namespace.strip() or DEFAULT_HF_NAMESPACE
    model_repo_id = f"{resolved_ns}/{model_repo_name}"
    dataset_repo_id = f"{resolved_ns}/{dataset_repo_name}"
    train_meta = train_result["train"]
    export_meta = train_result["export"]
    bundle_mb = (
        webgpu_export_result["total_mb"]
        if webgpu_export_result and "total_mb" in webgpu_export_result
        else export_meta["total_mb"]
    )
    bundle_quant = "q4" if webgpu_export_result else export_meta["quantization"]
    summaries = benchmark_report["summaries"]
    backends = benchmark_report["backends"]
    paired = benchmark_report["paired_comparisons"]
    totals = benchmark_report["totals"]
    n = int(benchmark_report["test_row_count"])

    labels = {
        "naive_js": "`naive_js`",
        "base_qwen3.5_0.8b": "`base_qwen3.5_0.8b`",
        "finetuned_onnx": "**`finetuned_onnx` (`q4f16` CUDA eval)**",
        "teacher_frontier": "`teacher_frontier` (`zai-org/GLM-5.4`)",
    }

    bench_rows: list[str] = []
    for key in ("naive_js", "base_qwen3.5_0.8b", "finetuned_onnx", "teacher_frontier"):
        s = summaries[key]
        b = backends[key]
        bench_rows.append(
            f"| {labels[key]} | {_fmt_pct(s['judge_pass_rate'])} | "
            f"{_fmt_pct(s['numeric_parity_rate'])} | {_fmt_pct(s['tts_hygiene_rate'])} | "
            f"{_fmt_pct(b['both_passed_rate'])} | {s['p50_latency_ms']:.1f} / {s['p95_latency_ms']:.1f} ms | "
            f"${s['total_estimated_cost_usd']:.3f} |"
        )

    ft_vs_base = paired["finetuned_onnx_vs_base_qwen3.5_0.8b"]
    ft_vs_naive = paired["finetuned_onnx_vs_naive_js"]
    ft_vs_teacher = paired["finetuned_onnx_vs_teacher_frontier"]

    cat_rows: list[str] = []
    for cat in ("table_detailed", "math_detailed", "table_summary"):
        ft_c = backends["finetuned_onnx"]["by_kind_mode"][cat]
        base_c = backends["base_qwen3.5_0.8b"]["by_kind_mode"][cat]
        t_c = backends["teacher_frontier"]["by_kind_mode"][cat]
        cat_rows.append(
            f"| `{cat}` | {ft_c['count']} | "
            f"{_fmt_pct(base_c['judge_pass_rate'])} / {_fmt_pct(base_c['numeric_parity_rate'])} | "
            f"**{_fmt_pct(ft_c['judge_pass_rate'])} / {_fmt_pct(ft_c['numeric_parity_rate'])}** | "
            f"{_fmt_pct(t_c['judge_pass_rate'])} / {_fmt_pct(t_c['numeric_parity_rate'])} |"
        )

    cohort_rows: list[str] = []
    for cohort in ("generated_holdout", "starter_holdout"):
        ft_h = backends["finetuned_onnx"]["by_cohort"][cohort]
        base_h = backends["base_qwen3.5_0.8b"]["by_cohort"][cohort]
        t_h = backends["teacher_frontier"]["by_cohort"][cohort]
        cohort_rows.append(
            f"| `{cohort}` | {ft_h['count']} | "
            f"{_fmt_pct(base_h['judge_pass_rate'])} / {_fmt_pct(base_h['numeric_parity_rate'])} | "
            f"**{_fmt_pct(ft_h['judge_pass_rate'])} / {_fmt_pct(ft_h['numeric_parity_rate'])}** | "
            f"{_fmt_pct(t_h['judge_pass_rate'])} / {_fmt_pct(t_h['numeric_parity_rate'])} |"
        )

    return (
        "---\n"
        "license: apache-2.0\n"
        "base_model: Qwen/Qwen3.5-0.8B\n"
        "library_name: transformers.js\n"
        "tags:\n"
        "  - domvox\n"
        "  - onnx\n"
        "  - q4\n"
        "  - webgpu\n"
        "  - wasm\n"
        "  - table-to-speech\n"
        "  - math-to-speech\n"
        "---\n\n"
        f"# domvox Qwen3.5-0.8B ONNX (`{model_repo_id}`)\n\n"
        f"4-bit (`{bundle_quant}`, ONNX-OPT split graph) `Qwen/Qwen3.5-0.8B` fine-tuned with LoRA SFT "
        f"(completion-only loss, `enable_thinking=False`) on `{dataset_repo_id}` for 100% "
        "browser-runnable layout-aware Read-Aloud narration of HTML tables and KaTeX/MathML formulas.\n\n"
        "## Training & Export Summary\n\n"
        f"- **Base model:** `{train_meta['base_model']}` (text-only `qwen3_5` causal LM loading, no vision tower)\n"
        f"- **Dataset:** `{dataset_repo_id}` (multi-teacher verified SFT positives: "
        "`Qwen/Qwen4-35B-A3B`, `google/gemma-4-31B-it`, `openai/gpt-oss-120b`, `zai-org/GLM-5.3-Flash`)\n"
        f"- **Training / validation rows:** `{train_meta['train_rows']}` / `{train_meta['val_rows']}` "
        f"(doc-level split, zero doc leakage)\n"
        f"- **Optimization:** `{train_meta['num_train_epochs']}` epochs (`{train_meta['steps_completed']}` steps), "
        f"`lr={train_meta['learning_rate']}`, LoRA `r={train_meta['lora_r']}` / `alpha={train_meta['lora_alpha']}` "
        f"across all {len(train_meta['lora_target_modules'])} hybrid Qwen3.5 projections\n"
        f"- **Loss:** `train_loss={train_meta['train_loss']}`, `eval_loss={train_meta['eval_loss']}`\n"
        f"- **Browser ONNX bundle (`main`):** `{bundle_mb} MB` (`< {export_meta['max_size_mb']} MB` browser cap; "
        "`onnx/embed_tokens_q4.onnx{,_data}` + `onnx/decoder_model_merged_q4.onnx{,_data}`, "
        "built by transplanting all 150 merged LoRA `MatMulNBits` matrices into "
        "`onnx-community/Qwen3.5-0.8B-ONNX-OPT` `q4`)\n"
        "- **Archived branches:** `lora-adapter` (PEFT adapter) and `ort-genai-q4f16` (previous "
        f"`{export_meta['quantization']}` single-graph checkpoint used in the `T-19` CUDA evaluation)\n\n"
        f"## Held-Out 4-Way Benchmark (`T-19`, `n = {n}` Frozen Test Rows)\n\n"
        "Evaluated identically with deterministic verifiers (`numeric_parity`, `tts_hygiene`, `length_budget`) "
        f"and the calibrated cross-family MLflow 3 `spoken_clarity` Judge (`{benchmark_report['judge_model']}`, "
        f"`{benchmark_report['judge_rubric_uri']}`). The `finetuned_onnx` arm ran the **actual exported 4-bit "
        "`q4f16` ONNX graph** on NVIDIA L4 (`CUDAExecutionProvider`, `ort_fallback_reason=null`).\n\n"
        "| Backend | `spoken_clarity` Judge | `numeric_parity` | `tts_hygiene` | Both Passed | p50 / p95 Latency | Gen Cost |\n"
        "|---|---:|---:|---:|---:|---:|---:|\n"
        + "\n".join(bench_rows)
        + "\n\n"
        f"*Total evaluation API cost:* `${totals['total_estimated_cost_usd']:.3f}` "
        f"(`${totals['total_generation_cost_usd']:.3f}` frontier generation + "
        f"`${totals['total_judge_estimated_cost_usd']:.3f}` across 740 Judge verdicts).\n\n"
        "### Exact Paired McNemar Tests (`finetuned_onnx` vs. Baselines)\n\n"
        f"- **vs. `base_qwen3.5_0.8b`:** Judge **`+{ft_vs_base['judge_pass_rate']['delta']*100:.2f} pts`** "
        f"(`{ft_vs_base['judge_pass_rate']['candidate_only_pass']}` vs `{ft_vs_base['judge_pass_rate']['baseline_only_pass']}`, "
        f"`p {_fmt_p(ft_vs_base['judge_pass_rate']['mcnemar_exact_p'])}`), "
        f"numeric parity **`+{ft_vs_base['numeric_parity_rate']['delta']*100:.2f} pts`** "
        f"(`p {_fmt_p(ft_vs_base['numeric_parity_rate']['mcnemar_exact_p'])}`), "
        f"TTS hygiene **`+{ft_vs_base['tts_hygiene_rate']['delta']*100:.2f} pts`** "
        f"(`p {_fmt_p(ft_vs_base['tts_hygiene_rate']['mcnemar_exact_p'])}`).\n"
        f"- **vs. `naive_js`:** Judge **`+{ft_vs_naive['judge_pass_rate']['delta']*100:.2f} pts`** "
        f"(`{ft_vs_naive['judge_pass_rate']['candidate_only_pass']}` vs `{ft_vs_naive['judge_pass_rate']['baseline_only_pass']}`, "
        f"`p {_fmt_p(ft_vs_naive['judge_pass_rate']['mcnemar_exact_p'])}`), "
        f"numeric parity `{ft_vs_naive['numeric_parity_rate']['delta']*100:.2f} pts` "
        f"(`p {_fmt_p(ft_vs_naive['numeric_parity_rate']['mcnemar_exact_p'])}`, not significant).\n"
        f"- **vs. `teacher_frontier` (`zai-org/GLM-5.4`):** Judge "
        f"`{ft_vs_teacher['judge_pass_rate']['delta']*100:.2f} pts` "
        f"(`p {_fmt_p(ft_vs_teacher['judge_pass_rate']['mcnemar_exact_p'])}`), "
        f"numeric parity `{ft_vs_teacher['numeric_parity_rate']['delta']*100:.2f} pts` "
        f"(`p {_fmt_p(ft_vs_teacher['numeric_parity_rate']['mcnemar_exact_p'])}`).\n\n"
        "### Category Breakdown (Judge / Numeric Parity)\n\n"
        "| Slice | `n` | `base_qwen3.5_0.8b` | `finetuned_onnx` | `teacher_frontier` |\n"
        "|---|---:|---:|---:|---:|\n"
        + "\n".join(cat_rows)
        + "\n\n"
        "### Holdout Cohort Breakdown (Judge / Numeric Parity)\n\n"
        "| Cohort | `n` | `base_qwen3.5_0.8b` | `finetuned_onnx` | `teacher_frontier` |\n"
        "|---|---:|---:|---:|---:|\n"
        + "\n".join(cohort_rows)
        + "\n\n"
        "## Browser Usage (Transformers.js v4 WebGPU & WASM)\n\n"
        "> **Runtime notes:** `main` ships the `q4` (FP32 activations, 4-bit asymmetric `MatMulNBits` weights) "
        "`onnx-community/Qwen3.5-0.8B-ONNX-OPT` split graph (`embed_tokens_q4` + `decoder_model_merged_q4`), "
        "which runs on **WebGPU (no `shader-f16` required) AND WASM CPU** and matches the live Hugging Face "
        "`webml-community/Qwen3.5-WebGPU` Space. The `T-19` 4-way CUDA benchmark above evaluated the same merged "
        "LoRA weights exported via `onnxruntime-genai` (archived on branch `ort-genai-q4f16`). "
        "On `@huggingface/transformers@4.3.2`, override `model._get_text_only_rope_index()` to fix the "
        "`mrope_position_deltas` sign bug (`+ seqLen` instead of `- seqLen`; see "
        "`apps/workbench/src/llm/runtimePatch.ts`).\n\n"
        "```js\n"
        'import { AutoModelForCausalLM, AutoTokenizer, env } from "@huggingface/transformers";\n\n'
        "env.allowLocalModels = false;\n"
        "env.useBrowserCache = true;\n"
        "if (env.backends?.onnx?.wasm) env.backends.onnx.wasm.proxy = false;\n\n"
        f'const modelId = "{model_repo_id}";\n'
        "const tokenizer = await AutoTokenizer.from_pretrained(modelId);\n"
        "const model = await AutoModelForCausalLM.from_pretrained(modelId, {\n"
        '  dtype: "q4",\n'
        '  device: "webgpu", // or "wasm"\n'
        "});\n"
        "const prompt = tokenizer.apply_chat_template(messages, {\n"
        "  tokenize: false,\n"
        "  add_generation_prompt: true,\n"
        "  enable_thinking: false,\n"
        "});\n"
        "const inputs = tokenizer(prompt, { add_special_tokens: false });\n"
        "const outputs = await model.generate({\n"
        "  ...inputs,\n"
        "  max_new_tokens: 512,\n"
        "  do_sample: false,\n"
        "  eos_token_id: [248044, 248046],\n"
        "});\n"
        "const generated = outputs.slice(null, [inputs.input_ids.dims.at(-1), null]);\n"
        "const spoken = tokenizer.decode(generated[0], { skip_special_tokens: true }).trim();\n"
        "```\n\n"
        "## Limitations & Next Iteration Notes\n\n"
        "- The frozen `starter_holdout` cohort (32 rows from 19 unseen hand-crafted HTML layouts) scores "
        "`37.50%` Judge / `68.75%` numeric parity (`3x` the zero-shot base model's `12.50%`), while the "
        "in-distribution unseen `generated_holdout` cohort (153 rows) scores `75.16%` / `94.12%`.\n"
        "- `table_summary` (`52.00%` Judge, `86.0%` length budget) and out-of-distribution table layouts are "
        "the highest-leverage targets for a future v2 SFT/DPO iteration.\n"
        "- Runtime callers should apply a deterministic JS numeric-parity and TTS-hygiene guardrail with "
        "automatic fallback to a structured template when any number or symbol check fails.\n"
    )


def _write_text_atomic(text: str, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".mcard_", suffix=output_path.suffix, dir=str(output_path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        assert_file_is_pii_safe(tmp_path)
        os.replace(tmp_path, output_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return output_path


def update_and_publish_model_card(
    *,
    train_result_path: Path | None = None,
    benchmark_report_path: Path | None = None,
    webgpu_export_result_path: Path | None = None,
    output_path: Path | None = None,
    namespace: str = DEFAULT_HF_NAMESPACE,
    model_repo_name: str = DEFAULT_MODEL_REPO_NAME,
    dataset_repo_name: str = DEFAULT_DATASET_REPO_NAME,
    push_to_hub: bool = False,
    hub_api_override: Any | None = None,
) -> dict[str, Any]:
    resolved_train = train_result_path or (REPO_ROOT / "artifacts" / "t17_hf_job_result.json")
    resolved_bench = benchmark_report_path or (REPO_ROOT / "artifacts" / "t19_benchmark_report.json")
    resolved_webgpu = webgpu_export_result_path or (REPO_ROOT / "artifacts" / "t20_webgpu_q4_export_result.json")
    resolved_out = output_path or (REPO_ROOT / "docs" / "model_card.md")

    train_result = json.loads(resolved_train.read_text(encoding="utf-8"))
    benchmark_report = json.loads(resolved_bench.read_text(encoding="utf-8"))
    webgpu_export_result = (
        json.loads(resolved_webgpu.read_text(encoding="utf-8"))
        if resolved_webgpu.is_file()
        else None
    )
    resolved_namespace = namespace.strip() or DEFAULT_HF_NAMESPACE
    markdown = render_model_card(
        train_result,
        benchmark_report,
        webgpu_export_result=webgpu_export_result,
        namespace=resolved_namespace,
        model_repo_name=model_repo_name,
        dataset_repo_name=dataset_repo_name,
    )
    _write_text_atomic(markdown, resolved_out)
    assert_file_is_pii_safe(resolved_bench)

    uploaded_files: list[str] = []
    patched_onnx_kv_dims = 0
    if push_to_hub:
        if hub_api_override is None:
            load_project_env()
            api = get_hub_api()
        else:
            api = hub_api_override
        hf_hub_token = os.environ.get("HF_HUB_TOKEN", "").strip()
        if not hf_hub_token:
            raise ValueError("Required environment variable 'HF_HUB_TOKEN' is missing or empty.")

        api_namespace = str(api.whoami().get("name", "")).strip()
        if not api_namespace:
            raise RuntimeError("Could not resolve HF Hub namespace from get_hub_api().whoami().")
        resolved_namespace = api_namespace
        model_repo_id = f"{resolved_namespace}/{model_repo_name}"

        hub_markdown = render_model_card(
            train_result,
            benchmark_report,
            webgpu_export_result=webgpu_export_result,
            namespace=resolved_namespace,
            model_repo_name=model_repo_name,
            dataset_repo_name=dataset_repo_name,
        )
        if hub_markdown != markdown:
            markdown = hub_markdown
            _write_text_atomic(markdown, resolved_out)

        remote_files = set(api.list_repo_files(repo_id=model_repo_id, repo_type="model"))
        cfg_path = Path(
            hf_hub_download(
                repo_id=model_repo_id,
                filename="config.json",
                repo_type="model",
                token=hf_hub_token,
            )
        )
        gen_path = Path(
            hf_hub_download(
                repo_id=model_repo_id,
                filename="generation_config.json",
                repo_type="model",
                token=hf_hub_token,
            )
        )
        tok_path = Path(
            hf_hub_download(
                repo_id=model_repo_id,
                filename="tokenizer_config.json",
                repo_type="model",
                token=hf_hub_token,
            )
        )
        tpl_path = (
            Path(
                hf_hub_download(
                    repo_id=model_repo_id,
                    filename="chat_template.jinja",
                    repo_type="model",
                    token=hf_hub_token,
                )
            )
            if "chat_template.jinja" in remote_files
            else None
        )
        model_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        head_dim = int((model_cfg.get("text_config") or {}).get("head_dim") or model_cfg.get("head_dim") or 256)
        tok_cfg_raw = json.loads(tok_path.read_text(encoding="utf-8"))
        chat_tpl_text = (
            tpl_path.read_text(encoding="utf-8")
            if tpl_path is not None
            else str(tok_cfg_raw.get("chat_template") or "")
        )
        gen_cfg, tok_cfg = patch_transformers_js_configs(
            json.loads(gen_path.read_text(encoding="utf-8")),
            tok_cfg_raw,
            chat_tpl_text,
        )

        with tempfile.TemporaryDirectory(prefix="domvox_mcard_") as tmp_dir_str:
            tmp_dir = Path(tmp_dir_str)
            readme_tmp = _write_text_atomic(markdown, tmp_dir / "README.md")
            gen_tmp = _write_text_atomic(
                json.dumps(gen_cfg, indent=2, ensure_ascii=False) + "\n",
                tmp_dir / "generation_config.json",
            )
            tok_tmp = _write_text_atomic(
                json.dumps(tok_cfg, indent=2, ensure_ascii=False) + "\n",
                tmp_dir / "tokenizer_config.json",
            )
            operations = [
                CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=str(readme_tmp)),
                CommitOperationAdd(
                    path_in_repo="generation_config.json", path_or_fileobj=str(gen_tmp)
                ),
                CommitOperationAdd(
                    path_in_repo="tokenizer_config.json", path_or_fileobj=str(tok_tmp)
                ),
                CommitOperationAdd(
                    path_in_repo="t19_benchmark_report.json",
                    path_or_fileobj=str(resolved_bench),
                ),
            ]
            uploaded_files = [
                "README.md",
                "generation_config.json",
                "tokenizer_config.json",
                "t19_benchmark_report.json",
            ]

            if "onnx/model_q4f16.onnx" in remote_files:
                onnx_path = Path(
                    hf_hub_download(
                        repo_id=model_repo_id,
                        filename="onnx/model_q4f16.onnx",
                        repo_type="model",
                        token=hf_hub_token,
                    )
                )
                patched_onnx_tmp = tmp_dir / "model_q4f16.onnx"
                patched_onnx_kv_dims = patch_onnx_kv_cache_dim_file(
                    onnx_path, patched_onnx_tmp, head_dim=head_dim
                )
                if patched_onnx_kv_dims > 0:
                    operations.append(
                        CommitOperationAdd(
                            path_in_repo="onnx/model_q4f16.onnx",
                            path_or_fileobj=str(patched_onnx_tmp),
                        )
                    )
                    uploaded_files.append("onnx/model_q4f16.onnx")

            api.create_commit(
                repo_id=model_repo_id,
                repo_type="model",
                operations=operations,
                commit_message=(
                    "[T-20] Update model card for WebGPU/WASM q4 ONNX-OPT bundle"
                ),
            )

    return {
        "docs_path": str(resolved_out.relative_to(REPO_ROOT))
        if resolved_out.is_relative_to(REPO_ROOT)
        else resolved_out.name,
        "model_repo_id": f"{resolved_namespace}/{model_repo_name}",
        "pushed_to_hub": bool(push_to_hub),
        "uploaded_files": uploaded_files,
        "patched_onnx_kv_dims": patched_onnx_kv_dims,
        "eos_token_id": STOP_TOKEN_IDS,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Update docs/model_card.md and HF Hub model card.")
    parser.add_argument("--push-to-hub", action="store_true")
    parser.add_argument("--namespace", type=str, default=DEFAULT_HF_NAMESPACE)
    parser.add_argument("--model-repo-name", type=str, default=DEFAULT_MODEL_REPO_NAME)
    parser.add_argument("--dataset-repo-name", type=str, default=DEFAULT_DATASET_REPO_NAME)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    summary = update_and_publish_model_card(
        output_path=args.output,
        namespace=args.namespace,
        model_repo_name=args.model_repo_name,
        dataset_repo_name=args.dataset_repo_name,
        push_to_hub=args.push_to_hub,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
