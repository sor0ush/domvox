# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "torch>=2.6.0",
#   "transformers>=5.2.0",
#   "trl>=0.16.0",
#   "peft>=0.15.0",
#   "accelerate>=1.4.0",
#   "datasets>=3.4.0",
#   "huggingface-hub>=0.30.0",
#   "safetensors>=0.5.0",
#   "sentencepiece>=0.2.0",
#   "protobuf>=4.25.0",
#   "trackio>=0.47.1",
#   "onnx>=1.17.0",
#   "onnx-ir>=0.1.0",
#   "onnxscript>=0.2.0",
#   "onnxruntime>=1.32.0",
#   "onnxruntime-genai>=0.20.0",
# ]
# ///
"""Self-contained Hugging Face Jobs worker for domvox Qwen3.5-0.8B LoRA SFT + 4-bit ONNX export.

Zero repo-local imports so HfApi.run_uv_job() can execute this single file directly.
Credential isolation:
- Uses HF_HUB_TOKEN exclusively (never reads HF_TOKEN).
- Strips HF_TOKEN, TEACHER_API_KEY, OPENAI_API_KEY, and JUDGE_API_KEY from subprocesses.
- Never prints or writes the resolved Hub namespace (uses <hf-user> placeholders).
"""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

DEFAULT_BASE_MODEL = "Qwen/Qwen3.5-0.8B"
DEFAULT_QUANTIZATION = "q4f16"
DEFAULT_QUANT_BLOCK_SIZE = 32
MAX_EXPORT_SIZE_MB = 850
VALID_QUANTIZATIONS = ("q4f16", "q4")
RESULT_PREFIX = "DOMVOX_JOB_RESULT_JSON="

# Kept verbatim in sync with packages/training/modal_train.py.
QWEN35_LORA_TARGET_MODULES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "in_proj_qkv",
    "in_proj_z",
    "out_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)

STUDENT_SYSTEM_PROMPT = (
    "You are a natural voice narrator converting a structured HTML section inside a longer article "
    "into fluent spoken prose for a hands-free listener with no screen. "
    "Output ONLY the spoken prose to read aloud: zero markdown, zero bullet lists, zero backticks, "
    "zero pipe characters, zero LaTeX backslashes, zero raw HTML tags or entities, zero arrows or "
    "checkmarks, and zero chatbot chatter or meta-labels. "
    "Use surrounding context to open with a brief spoken transition (such as 'Here we have a table...' "
    "or 'Here is the formula for...') rather than stiff captions like 'This table shows...'. "
    "Bind every table cell to its header, row/entity label, span group, and unit without robotic "
    "repetition, and read math formulas once cleanly in natural English without 'open/close parenthesis'. "
    "Stay strictly faithful to labels in the source and surrounding context without inventing unsupported "
    "category classifications. "
    "Ignore hidden .katex-html nodes and footnote superscript markers. "
    "In detailed mode, preserve every number, unit, currency, and percentage accurately; in summary "
    "mode, give a concise grounded overview naming every header unit/currency family and key figures."
)

_TOKENIZER_EXPORT_FILES = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
    "chat_template.jinja",
)
_BLOCKED_SUBPROCESS_ENV_KEYS = (
    "HF_TOKEN",
    "TEACHER_API_KEY",
    "OPENAI_API_KEY",
    "JUDGE_API_KEY",
)
_GENAI_CACHE_NAME_RE = re.compile(r"^(past|present)\.(\d+)\.(conv|recurrent)$")
_REQUIRED_ROW_KEYS = (
    "raw_html",
    "chosen_spoken_text",
    "block_kind",
    "reading_mode",
    "surrounding_context",
)


def _get_hf_hub_token(*, required: bool = False) -> str | None:
    """Read HF_HUB_TOKEN exclusively."""
    token = os.environ.get("HF_HUB_TOKEN", "").strip()
    if required and not token:
        raise ValueError("Required secret HF_HUB_TOKEN is missing or empty.")
    return token or None


def _build_sanitized_subprocess_env() -> dict[str, str]:
    """Build subprocess env with inference keys and legacy token removed."""
    env = dict(os.environ)
    for key in _BLOCKED_SUBPROCESS_ENV_KEYS:
        env.pop(key, None)
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["LOGNAME"] = "domvox"
    return env


def _format_user_prompt(row: dict[str, Any]) -> str:
    context = row.get("surrounding_context") or {}
    context_json = json.dumps(context, ensure_ascii=False)
    reading_mode = row.get("reading_mode", "detailed")
    block_kind = row.get("block_kind", "table")
    raw_html = row.get("raw_html", "")
    return (
        f"Reading mode: {reading_mode}\n"
        f"Block kind: {block_kind}\n"
        f"Surrounding context: {context_json}\n\n"
        f"Source HTML:\n{raw_html}"
    )


def format_student_messages(
    row: dict[str, Any],
    *,
    include_target: bool = True,
) -> list[dict[str, str]]:
    """Build chat messages for 1-pass student SFT or generation."""
    messages = [
        {"role": "system", "content": STUDENT_SYSTEM_PROMPT},
        {"role": "user", "content": _format_user_prompt(row)},
    ]
    if include_target:
        messages.append({"role": "assistant", "content": str(row["chosen_spoken_text"])})
    return messages


def render_chat_text(
    tokenizer: Any,
    messages: list[dict[str, str]],
    *,
    add_generation_prompt: bool = False,
) -> str:
    """Apply chat template with enable_thinking=False (falling back if unsupported)."""
    try:
        return str(
            tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
                enable_thinking=False,
            )
        )
    except TypeError:
        return str(
            tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
            )
        )


def build_prompt_completion_example(tokenizer: Any, row: dict[str, Any]) -> dict[str, str]:
    """Return completion-only {'prompt', 'completion'} pair rendered with enable_thinking=False."""
    prompt_text = render_chat_text(
        tokenizer,
        format_student_messages(row, include_target=False),
        add_generation_prompt=True,
    )
    full_text = render_chat_text(
        tokenizer,
        format_student_messages(row, include_target=True),
        add_generation_prompt=False,
    )
    if full_text.startswith(prompt_text):
        completion = full_text[len(prompt_text) :]
    else:
        eos = getattr(tokenizer, "eos_token", "") or ""
        completion = f"{row['chosen_spoken_text']}{eos}"
    return {"prompt": prompt_text, "completion": completion}


def build_synthetic_dry_run_rows(count: int = 10) -> list[dict[str, Any]]:
    """Build PII-free synthetic table/math/summary rows for quick GPU dry-runs."""
    if count < 2:
        raise ValueError("count must be at least 2 so train/val splits are non-empty.")
    templates: list[dict[str, Any]] = [
        {
            "doc_id": "dry_01_pricing",
            "block_kind": "table",
            "reading_mode": "detailed",
            "surrounding_context": {
                "document_title": "Cloud Pricing Tiers",
                "heading_path": ["Pricing"],
                "caption": "Monthly plan pricing in USD",
                "preceding_text": None,
                "following_text": None,
            },
            "raw_html": (
                "<table><caption>Monthly plan pricing in USD</caption>"
                "<thead><tr><th>Plan</th><th>Price</th><th>Seats</th></tr></thead>"
                "<tbody><tr><td>Starter</td><td>$0/mo</td><td>2</td></tr>"
                "<tr><td>Team</td><td>$29/mo</td><td>10</td></tr></tbody></table>"
            ),
            "chosen_spoken_text": (
                "Here is the monthly plan pricing in US dollars. Starter is free at zero dollars "
                "per month with 2 seats, and Team is 29 dollars per month with 10 seats."
            ),
        },
        {
            "doc_id": "dry_02_latency",
            "block_kind": "table",
            "reading_mode": "detailed",
            "surrounding_context": {
                "document_title": "API Latency Report",
                "heading_path": ["Performance"],
                "caption": "Latency percentiles in ms",
                "preceding_text": None,
                "following_text": None,
            },
            "raw_html": (
                "<table><caption>Latency percentiles in ms</caption>"
                "<thead><tr><th>Region</th><th>p50 (ms)</th><th>p95 (ms)</th></tr></thead>"
                "<tbody><tr><td>East</td><td>14</td><td>38</td></tr>"
                "<tr><td>West</td><td>19</td><td>47</td></tr></tbody></table>"
            ),
            "chosen_spoken_text": (
                "Here are latency percentiles in milliseconds. In the East region, p50 is 14 milliseconds "
                "and p95 is 38 milliseconds. In the West region, p50 is 19 milliseconds and p95 is 47 milliseconds."
            ),
        },
        {
            "doc_id": "dry_03_katex",
            "block_kind": "math",
            "reading_mode": "detailed",
            "surrounding_context": {
                "document_title": "Algebra Notes",
                "heading_path": ["Quadratics"],
                "caption": None,
                "preceding_text": "The quadratic equation is given by:",
                "following_text": None,
            },
            "raw_html": (
                '<span class="katex-display"><span class="katex">'
                '<span class="katex-mathml"><math xmlns="http://www.w3.org/1998/Math/MathML">'
                "<mrow><msup><mi>x</mi><mn>2</mn></msup><mo>+</mo><mn>5</mn><mi>x</mi>"
                "<mo>+</mo><mn>6</mn><mo>=</mo><mn>0</mn></mrow></math></span>"
                '<span class="katex-html" aria-hidden="true">x^2 + 5x + 6 = 0</span>'
                "</span></span>"
            ),
            "chosen_spoken_text": "x squared plus five x plus six equals zero.",
        },
        {
            "doc_id": "dry_04_summary",
            "block_kind": "table",
            "reading_mode": "summary",
            "surrounding_context": {
                "document_title": "Quarterly Throughput Summary",
                "heading_path": ["Benchmarks"],
                "caption": "Throughput in tok/s and uptime percentage",
                "preceding_text": None,
                "following_text": None,
            },
            "raw_html": (
                "<table><caption>Throughput (tok/s) and uptime (%)</caption>"
                "<thead><tr><th>Node</th><th>Throughput (tok/s)</th><th>Uptime %</th></tr></thead>"
                "<tbody>"
                + "".join(
                    f"<tr><td>Node-{i:02d}</td><td>{100 + i * 5}</td><td>{99.0 + (i % 9) * 0.1:.1f}%</td></tr>"
                    for i in range(1, 13)
                )
                + "</tbody></table>"
            ),
            "chosen_spoken_text": (
                "Here is a summary of 12 synthetic compute nodes covering throughput in tokens per second "
                "and uptime percentage. Throughput ranges from 105 to 160 tokens per second, while uptime "
                "spans 99.0 to 99.8 percent across all nodes."
            ),
        },
        {
            "doc_id": "dry_05_mathml",
            "block_kind": "math",
            "reading_mode": "detailed",
            "surrounding_context": {
                "document_title": "Probability Reference",
                "heading_path": ["Expectation"],
                "caption": None,
                "preceding_text": None,
                "following_text": None,
            },
            "raw_html": (
                '<math xmlns="http://www.w3.org/1998/Math/MathML" display="block">'
                "<mrow><mi>E</mi><mo>=</mo><mn>0.5</mn><mo>&middot;</mo><mn>10</mn>"
                "<mo>+</mo><mn>0.5</mn><mo>&middot;</mo><mn>20</mn><mo>=</mo><mn>15</mn></mrow></math>"
            ),
            "chosen_spoken_text": (
                "Here is the expected value formula: E equals 0.5 times 10 plus 0.5 times 20, which equals 15."
            ),
        },
    ]
    rows: list[dict[str, Any]] = []
    for idx in range(count):
        item = dict(templates[idx % len(templates)])
        item["row_id"] = f"dry-row-{idx + 1:03d}"
        item["corpus_version"] = "synthetic-dry-run"
        item["parser_version"] = "py-html-v1.0"
        item["prompt_uri"] = "prompts:/table-to-speech/dry-run"
        item["model_artifact_id"] = f"student:{DEFAULT_BASE_MODEL}"
        rows.append(item)
    return rows


def _validate_row_dict(row: dict[str, Any], source_label: str) -> dict[str, Any]:
    missing = [k for k in _REQUIRED_ROW_KEYS if k not in row or row[k] is None]
    if missing:
        raise ValueError(f"Row in {source_label} missing required keys: {missing}")
    if not str(row["chosen_spoken_text"]).strip():
        raise ValueError(f"Row in {source_label} has empty chosen_spoken_text.")
    return row


def _read_jsonl_file(path: Path, *, teacher_filter: str | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    needle = teacher_filter.strip().lower() if teacher_filter and teacher_filter.strip() else None
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        parsed = json.loads(stripped)
        if needle and needle not in str(parsed.get("model_artifact_id", "")).lower():
            continue
        rows.append(_validate_row_dict(parsed, path.name))
    return rows


def load_hub_dataset_splits(
    dataset_repo_id: str,
    token: str,
    *,
    teacher_filter: str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Download data/train.jsonl and data/val.jsonl from HF Hub dataset repo."""
    from huggingface_hub import hf_hub_download

    train_path = Path(
        hf_hub_download(
            repo_id=dataset_repo_id,
            filename="data/train.jsonl",
            repo_type="dataset",
            token=token,
        )
    )
    val_path = Path(
        hf_hub_download(
            repo_id=dataset_repo_id,
            filename="data/val.jsonl",
            repo_type="dataset",
            token=token,
        )
    )
    train_rows = _read_jsonl_file(train_path, teacher_filter=teacher_filter)
    val_rows = _read_jsonl_file(val_path, teacher_filter=teacher_filter)
    if not train_rows:
        raise ValueError(f"No training rows loaded from dataset (teacher_filter={teacher_filter!r}).")
    return train_rows, val_rows


def _filter_supported_kwargs(cls_or_fn: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    sig = inspect.signature(cls_or_fn)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return dict(kwargs)
    allowed = set(sig.parameters)
    return {k: v for k, v in kwargs.items() if k in allowed}


def _resolve_lora_target_modules(model: Any) -> list[str] | str:
    """Intersect Qwen3.5 LoRA targets with actual Linear leaf names; fallback to all-linear."""
    import torch

    found: set[str] = set()
    wanted = set(QWEN35_LORA_TARGET_MODULES)
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear):
            leaf = name.rsplit(".", 1)[-1]
            if leaf in wanted:
                found.add(leaf)
    if not found:
        return "all-linear"
    return [m for m in QWEN35_LORA_TARGET_MODULES if m in found]


def _load_causal_lm_compat(
    auto_model_cls: Any,
    model_id: str,
    *,
    dtype: Any,
    device_map: str,
    token: str | None,
) -> Any:
    """Load text-only CausalLM with transformers v5 composite Qwen3_5Config handling."""
    from transformers import AutoConfig

    cfg_kwargs: dict[str, Any] = {"token": token} if token else {}
    hf_config = AutoConfig.from_pretrained(model_id, **cfg_kwargs)
    if hasattr(hf_config, "text_config") and hf_config.text_config is not None:
        hf_config = hf_config.text_config

    common_kwargs: dict[str, Any] = {"device_map": device_map, "config": hf_config}
    if token:
        common_kwargs["token"] = token
    try:
        return auto_model_cls.from_pretrained(model_id, dtype=dtype, **common_kwargs)
    except TypeError:
        return auto_model_cls.from_pretrained(model_id, torch_dtype=dtype, **common_kwargs)


def _check_generated_hygiene(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    has_think = "<think" in cleaned.lower()
    has_markup = bool(
        re.search(r"(```|`|\*\*|\$\$|\\[a-zA-Z]+|<[a-zA-Z][^>]*>|\|)", cleaned)
    )
    return {
        "word_count": len(cleaned.split()),
        "empty": len(cleaned) == 0,
        "has_think": has_think,
        "has_markup": has_markup,
        "preview": cleaned[:220],
    }


def _run_generation_sanity_check(
    model: Any,
    tokenizer: Any,
    val_rows: list[dict[str, Any]],
    *,
    max_items: int,
) -> dict[str, Any]:
    import torch

    sample_rows = val_rows[:max_items]
    if not sample_rows:
        return {"sample_count": 0}

    model.config.use_cache = True
    model.eval()
    device = next(model.parameters()).device
    results: list[dict[str, Any]] = []
    for row in sample_rows:
        prompt = render_chat_text(
            tokenizer,
            format_student_messages(row, include_target=False),
            add_generation_prompt=True,
        )
        encoded = tokenizer(prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            generated_ids = model.generate(
                **encoded,
                do_sample=False,
                max_new_tokens=256,
                pad_token_id=tokenizer.pad_token_id,
            )
        new_tokens = generated_ids[0][encoded["input_ids"].shape[1] :]
        decoded = tokenizer.decode(new_tokens, skip_special_tokens=True)
        stats = _check_generated_hygiene(decoded)
        stats["block_kind"] = row.get("block_kind")
        stats["reading_mode"] = row.get("reading_mode")
        results.append(stats)

    n = len(results)
    return {
        "sample_count": n,
        "avg_word_count": round(sum(r["word_count"] for r in results) / n, 1),
        "empty_count": sum(1 for r in results if r["empty"]),
        "think_tag_count": sum(1 for r in results if r["has_think"]),
        "markdown_or_latex_count": sum(1 for r in results if r["has_markup"]),
        "samples": results,
    }


def _build_genai_export_command(
    merged_dir: str | Path,
    raw_onnx_dir: str | Path,
    ort_cache_dir: str | Path,
    *,
    quantization: str = DEFAULT_QUANTIZATION,
    block_size: int = DEFAULT_QUANT_BLOCK_SIZE,
) -> list[str]:
    """Build onnxruntime_genai.models.builder CLI command for Qwen3.5 INT4 export."""
    if quantization not in VALID_QUANTIZATIONS:
        raise ValueError(
            f"Unsupported quantization {quantization!r}; expected one of {VALID_QUANTIZATIONS}."
        )
    execution_provider = "webgpu" if quantization == "q4f16" else "cpu"
    return [
        sys.executable,
        "-m",
        "onnxruntime_genai.models.builder",
        "-i",
        str(merged_dir),
        "-o",
        str(raw_onnx_dir),
        "-p",
        "int4",
        "-e",
        execution_provider,
        "-c",
        str(ort_cache_dir),
        "--extra_options",
        f"filename=model_{quantization}.onnx",
        "exclude_mtp=true",
        "op_types_to_quantize=MatMul/Gather",
        f"block_size={block_size}",
        "hf_token=false",
    ]


def _rewrite_cache_name_for_transformers_js(name: str) -> str:
    match = _GENAI_CACHE_NAME_RE.match(name)
    if match is None:
        return name
    prefix, layer_idx, state_kind = match.groups()
    return f"{prefix}_{state_kind}.{layer_idx}"


def _build_transformers_js_config(
    base_config: dict[str, Any],
    *,
    quantization: str = DEFAULT_QUANTIZATION,
) -> dict[str, Any]:
    cfg = dict(base_config)
    cfg["architectures"] = ["Qwen3_5ForCausalLM"]
    cfg["model_type"] = "qwen3_5_text"

    tjs_cfg = dict(cfg.get("transformers.js_config") or {})
    tjs_cfg["use_external_data_format"] = {"model": 1}
    if quantization == "q4f16":
        kv_dtypes = dict(tjs_cfg.get("kv_cache_dtype") or {})
        kv_dtypes["q4f16"] = "float16"
        tjs_cfg["kv_cache_dtype"] = kv_dtypes
    cfg["transformers.js_config"] = tjs_cfg
    return cfg


def _iter_onnx_graphs(root_graph: Any) -> list[Any]:
    graphs: list[Any] = []
    stack = [root_graph]
    while stack:
        graph = stack.pop()
        graphs.append(graph)
        for node in graph.node:
            for attr in node.attribute:
                if attr.HasField("g"):
                    stack.append(attr.g)
                if attr.graphs:
                    stack.extend(attr.graphs)
    return graphs


def _iter_external_data_refs(proto: Any) -> list[str]:
    import onnx

    refs: list[str] = []
    seen: set[str] = set()
    graphs = _iter_onnx_graphs(proto.graph)
    for fn in getattr(proto, "functions", ()):
        for node in fn.node:
            for attr in node.attribute:
                if attr.HasField("g"):
                    graphs.extend(_iter_onnx_graphs(attr.g))
                if attr.graphs:
                    for g in attr.graphs:
                        graphs.extend(_iter_onnx_graphs(g))
    for graph in graphs:
        for init in graph.initializer:
            if init.data_location == onnx.TensorProto.EXTERNAL:
                for entry in init.external_data:
                    if entry.key == "location" and entry.value not in seen:
                        seen.add(entry.value)
                        refs.append(entry.value)
    return refs


def _resolve_kv_cache_dim_in_graph(proto: Any, head_dim: int) -> int:
    """Replace symbolic kv_cache_dim/head_dim params with a concrete integer dimension."""
    replaced = 0
    for graph in _iter_onnx_graphs(proto.graph):
        for vi in list(graph.input) + list(graph.output) + list(graph.value_info):
            if not vi.type.HasField("tensor_type"):
                continue
            for dim in vi.type.tensor_type.shape.dim:
                if dim.dim_param in {"kv_cache_dim", "head_dim"}:
                    dim.ClearField("dim_param")
                    dim.dim_value = int(head_dim)
                    replaced += 1
    return replaced


def _repackage_genai_export_for_transformers_js(
    raw_onnx_dir: Path,
    merged_dir: Path,
    export_dir: Path,
    *,
    base_config: dict[str, Any],
    quantization: str,
) -> None:
    import onnx

    onnx_filename = f"model_{quantization}.onnx"
    src_onnx = raw_onnx_dir / onnx_filename
    if not src_onnx.is_file():
        raise RuntimeError(
            f"onnxruntime_genai.models.builder did not produce expected file {src_onnx}"
        )

    old_data_name = f"{onnx_filename}.data"
    new_data_name = f"model_{quantization}.onnx_data"
    src_data = raw_onnx_dir / old_data_name
    out_onnx_dir = export_dir / "onnx"
    out_onnx_dir.mkdir(parents=True, exist_ok=True)
    if src_data.is_file():
        shutil.move(str(src_data), str(out_onnx_dir / new_data_name))

    proto = onnx.load(str(src_onnx), load_external_data=False)
    for graph in _iter_onnx_graphs(proto.graph):
        for init in graph.initializer:
            if init.data_location == onnx.TensorProto.EXTERNAL:
                for entry in init.external_data:
                    if entry.key == "location" and entry.value == old_data_name:
                        entry.value = new_data_name
        for vi in list(graph.input) + list(graph.output) + list(graph.value_info):
            vi.name = _rewrite_cache_name_for_transformers_js(vi.name)
        for node in graph.node:
            for idx, name in enumerate(node.input):
                node.input[idx] = _rewrite_cache_name_for_transformers_js(name)
            for idx, name in enumerate(node.output):
                node.output[idx] = _rewrite_cache_name_for_transformers_js(name)

    for fn in getattr(proto, "functions", ()):
        for node in fn.node:
            for attr in node.attribute:
                subgraphs = []
                if attr.HasField("g"):
                    subgraphs.append(attr.g)
                if attr.graphs:
                    subgraphs.extend(attr.graphs)
                for sg in subgraphs:
                    for sub in _iter_onnx_graphs(sg):
                        for init in sub.initializer:
                            if init.data_location == onnx.TensorProto.EXTERNAL:
                                for entry in init.external_data:
                                    if entry.key == "location" and entry.value == old_data_name:
                                        entry.value = new_data_name

    _resolve_kv_cache_dim_in_graph(proto, int(base_config.get("head_dim") or 256))
    (out_onnx_dir / onnx_filename).write_bytes(proto.SerializeToString())
    del proto
    gc.collect()

    final_cfg = _build_transformers_js_config(base_config, quantization=quantization)
    (export_dir / "config.json").write_text(json.dumps(final_cfg, indent=2) + "\n", encoding="utf-8")

    for filename in _TOKENIZER_EXPORT_FILES:
        if filename == "config.json":
            continue
        candidate = merged_dir / filename
        if not candidate.is_file():
            candidate = raw_onnx_dir / filename
        if candidate.is_file():
            shutil.copy2(candidate, export_dir / filename)


def verify_onnx_export(
    export_dir: str | Path,
    *,
    quantization: str = DEFAULT_QUANTIZATION,
    max_size_bytes: int = MAX_EXPORT_SIZE_MB * 1_000_000,
    verify_ort_load: bool = True,
) -> dict[str, Any]:
    """Verify exported Transformers.js ONNX files exist, fit size cap, and load cleanly."""
    root = Path(export_dir)
    if not root.is_dir():
        raise RuntimeError(f"Export directory does not exist: {root}")

    config_path = root / "config.json"
    if not config_path.is_file() or config_path.stat().st_size == 0:
        raise RuntimeError(f"Missing required config.json in {root}")

    tokenizer_candidates = ("tokenizer.json", "tokenizer_config.json")
    if not any(
        (root / name).is_file() and (root / name).stat().st_size > 0
        for name in tokenizer_candidates
    ):
        raise RuntimeError(f"Missing tokenizer files ({tokenizer_candidates}) in {root}")

    onnx_dir = root / "onnx"
    pattern = f"*_{quantization}.onnx"
    onnx_files = sorted(onnx_dir.glob(pattern)) if onnx_dir.is_dir() else []
    if not onnx_files:
        raise RuntimeError(f"No quantized ONNX graph matching onnx/{pattern} found in {root}")
    for onnx_file in onnx_files:
        if onnx_file.stat().st_size == 0:
            raise RuntimeError(f"Exported ONNX graph is empty: {onnx_file}")

    for data_file in sorted(onnx_dir.glob(f"*_{quantization}.onnx_data")):
        if data_file.stat().st_size == 0:
            raise RuntimeError(f"Exported ONNX external data file is empty: {data_file}")

    file_sizes: dict[str, int] = {}
    total_bytes = 0
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        size = path.stat().st_size
        rel = path.relative_to(root).as_posix()
        file_sizes[rel] = size
        total_bytes += size

    total_mb = round(total_bytes / 1_000_000, 2)
    max_mb = round(max_size_bytes / 1_000_000, 2)
    if total_bytes > max_size_bytes:
        breakdown = ", ".join(
            f"{rel}={round(sz / 1_000_000, 2)}MB" for rel, sz in file_sizes.items()
        )
        raise RuntimeError(
            f"Exported ONNX bundle is {total_mb} MB, exceeding limit of {max_mb} MB: {breakdown}"
        )

    ort_verified: list[str] = []
    ort_ep_note: str | None = None
    if verify_ort_load:
        import onnx
        import onnxruntime as ort

        for onnx_file in onnx_files:
            proto = onnx.load(str(onnx_file), load_external_data=False)
            input_names = {vi.name for vi in proto.graph.input}
            output_names = {vi.name for vi in proto.graph.output}
            if "input_ids" not in input_names:
                raise RuntimeError(f"ONNX graph {onnx_file.name} missing input 'input_ids'.")
            if "logits" not in output_names:
                raise RuntimeError(f"ONNX graph {onnx_file.name} missing output 'logits'.")
            for ext_name in _iter_external_data_refs(proto):
                ext_path = onnx_file.parent / ext_name
                if not ext_path.is_file() or ext_path.stat().st_size == 0:
                    raise RuntimeError(
                        f"Missing or empty external data file '{ext_name}' for {onnx_file.name}."
                    )
            del proto

            try:
                session = ort.InferenceSession(str(onnx_file), providers=["CPUExecutionProvider"])
                del session
                ort_verified.append(onnx_file.relative_to(root).as_posix())
            except Exception as exc:
                msg = str(exc)
                if quantization == "q4f16" and (
                    "NOT_IMPLEMENTED" in msg or "GatedDeltaNet" in msg
                ):
                    ort_ep_note = (
                        f"Skipped CPUExecutionProvider check for WebGPU q4f16 graph ({onnx_file.name})."
                    )
                else:
                    raise

    result: dict[str, Any] = {
        "quantization": quantization,
        "onnx_files": [p.relative_to(root).as_posix() for p in onnx_files],
        "ort_verified_files": ort_verified,
        "total_bytes": total_bytes,
        "total_mb": total_mb,
        "max_size_mb": max_mb,
        "file_count": len(file_sizes),
        "file_sizes_mb": {k: round(v / 1_000_000, 2) for k, v in file_sizes.items()},
    }
    if ort_ep_note is not None:
        result["ort_ep_note"] = ort_ep_note
    return result


def _render_model_card(manifest: dict[str, Any], *, model_repo_name: str, dataset_repo_name: str) -> str:
    train_meta = manifest["train"]
    export_meta = manifest["export"]
    return (
        "---\n"
        "license: apache-2.0\n"
        "base_model: Qwen/Qwen3.5-0.8B\n"
        "library_name: transformers.js\n"
        "tags:\n"
        "  - domvox\n"
        "  - onnx\n"
        "  - q4f16\n"
        "  - webgpu\n"
        "  - table-to-speech\n"
        "  - math-to-speech\n"
        "---\n\n"
        f"# domvox Qwen3.5-0.8B ONNX (`<hf-user>/{model_repo_name}`)\n\n"
        f"4-bit (`{export_meta['quantization']}`) text-only `Qwen/Qwen3.5-0.8B` fine-tuned with LoRA SFT "
        f"(completion-only loss, `enable_thinking=False`) on `<hf-user>/{dataset_repo_name}` for 100% browser-runnable "
        "layout-aware Read-Aloud narration of HTML tables and math formulas.\n\n"
        "## Training & Export Summary\n\n"
        f"- **Base model:** `{train_meta['base_model']}` (text-only backbone, no vision tower)\n"
        f"- **Training rows:** `{train_meta['train_rows']}` (validation: `{train_meta['val_rows']}`)\n"
        f"- **Steps completed:** `{train_meta['steps_completed']}`\n"
        f"- **Train loss:** `{train_meta['train_loss']}`\n"
        f"- **Eval loss:** `{train_meta['eval_loss']}`\n"
        f"- **ONNX bundle size:** `{export_meta['total_mb']} MB` (`< {export_meta['max_size_mb']} MB` browser cap)\n"
        "- **LoRA adapter archive:** stored on branch `lora-adapter`\n"
    )


def run_job_pipeline(args: argparse.Namespace) -> dict[str, Any]:
    """Execute end-to-end LoRA SFT + CPU merge + 4-bit ONNX export + optional Hub push."""
    import torch
    from datasets import Dataset
    from huggingface_hub import HfApi
    from peft import LoraConfig, PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["LOGNAME"] = "domvox"

    token = _get_hf_hub_token(required=bool(args.push_to_hub or not args.dry_run))
    api: HfApi | None = HfApi(token=token) if token else None
    namespace: str | None = None
    if api is not None and (args.push_to_hub or not args.dry_run):
        namespace = str(api.whoami().get("name", "")).strip()
        if not namespace:
            raise RuntimeError("Could not resolve HF Hub namespace from HF_HUB_TOKEN.")

    cuda_available = bool(torch.cuda.is_available())
    gpu_name = torch.cuda.get_device_name(0) if cuda_available else None
    if args.dry_run:
        all_rows = build_synthetic_dry_run_rows(count=10)
        train_rows = all_rows[:8]
        val_rows = all_rows[8:]
        max_steps = 2 if args.max_steps <= 0 else args.max_steps
        max_length = min(args.max_length, 512)
        batch_size = 2
        grad_accum = 1
        lora_r = 8
        lora_alpha = 16
        epochs = 1.0
    else:
        assert namespace is not None and token is not None
        dataset_repo_id = f"{namespace}/{args.dataset_repo_name}"
        train_rows, val_rows = load_hub_dataset_splits(
            dataset_repo_id,
            token=token,
            teacher_filter=args.teacher_filter,
        )
        max_steps = args.max_steps
        max_length = args.max_length
        batch_size = args.batch_size
        grad_accum = args.grad_accum
        lora_r = args.lora_r
        lora_alpha = args.lora_alpha
        epochs = args.num_train_epochs

    with tempfile.TemporaryDirectory(prefix="domvox_hf_job_") as tmp_root_str:
        work_dir = Path(tmp_root_str)
        adapter_dir = work_dir / "adapter"
        merged_dir = work_dir / "merged_hf"
        raw_onnx_dir = work_dir / "raw_onnx"
        ort_cache_dir = work_dir / "ort_cache"
        export_dir = work_dir / "export"
        for d in (adapter_dir, merged_dir, raw_onnx_dir, ort_cache_dir, export_dir):
            d.mkdir(parents=True, exist_ok=True)

        tok_kwargs = {"token": token} if token else {}
        tokenizer = AutoTokenizer.from_pretrained(args.base_model, **tok_kwargs)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        use_bf16 = cuda_available and torch.cuda.is_bf16_supported()
        load_dtype = torch.bfloat16 if use_bf16 else torch.float16
        model = _load_causal_lm_compat(
            AutoModelForCausalLM,
            args.base_model,
            dtype=load_dtype,
            device_map="auto",
            token=token,
        )
        model.config.use_cache = False

        resolved_targets = _resolve_lora_target_modules(model)
        peft_config = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=resolved_targets,
            bias="none",
            task_type="CAUSAL_LM",
        )

        train_examples = [build_prompt_completion_example(tokenizer, r) for r in train_rows]
        val_examples = [build_prompt_completion_example(tokenizer, r) for r in val_rows]
        train_ds = Dataset.from_list(train_examples)
        val_ds = Dataset.from_list(val_examples) if val_examples else None

        sft_kwargs: dict[str, Any] = {
            "output_dir": str(work_dir / "sft_work"),
            "per_device_train_batch_size": batch_size,
            "per_device_eval_batch_size": max(1, min(batch_size, 2)),
            "gradient_accumulation_steps": grad_accum,
            "learning_rate": args.learning_rate,
            "lr_scheduler_type": "cosine",
            "warmup_ratio": 0.05,
            "weight_decay": 0.01,
            "num_train_epochs": epochs,
            "max_steps": max_steps,
            "logging_steps": 1 if args.dry_run else 10,
            "eval_strategy": "no" if args.dry_run or val_ds is None else "epoch",
            "save_strategy": "no" if args.dry_run or val_ds is None else "epoch",
            "load_best_model_at_end": bool(not args.dry_run and val_ds is not None),
            "metric_for_best_model": "eval_loss",
            "greater_is_better": False,
            "save_total_limit": 2,
            "gradient_checkpointing": True,
            "gradient_checkpointing_kwargs": {"use_reentrant": False},
            "bf16": use_bf16,
            "fp16": not use_bf16,
            "report_to": "none",
            "optim": "adamw_torch",
            "completion_only_loss": True,
        }
        sft_sig = inspect.signature(SFTConfig)
        if "max_length" in sft_sig.parameters:
            sft_kwargs["max_length"] = max_length
        elif "max_seq_length" in sft_sig.parameters:
            sft_kwargs["max_seq_length"] = max_length

        sft_config = SFTConfig(**_filter_supported_kwargs(SFTConfig, sft_kwargs))
        trainer_kwargs = _filter_supported_kwargs(
            SFTTrainer,
            {
                "model": model,
                "args": sft_config,
                "train_dataset": train_ds,
                "eval_dataset": val_ds,
                "processing_class": tokenizer,
                "peft_config": peft_config,
            },
        )
        trainer = SFTTrainer(**trainer_kwargs)
        train_output = trainer.train()
        steps_completed = int(trainer.state.global_step)
        train_loss = round(float(train_output.training_loss), 5)

        eval_loss: float | None = None
        if val_ds is not None:
            eval_metrics = trainer.evaluate()
            if "eval_loss" in eval_metrics and eval_metrics["eval_loss"] is not None:
                eval_loss = round(float(eval_metrics["eval_loss"]), 5)

        active_model = trainer.model
        active_model.save_pretrained(str(adapter_dir))
        tokenizer.save_pretrained(str(adapter_dir))

        sanity = _run_generation_sanity_check(
            active_model,
            tokenizer,
            val_rows,
            max_items=1 if args.dry_run else 3,
        )

        del trainer, active_model, model
        gc.collect()
        if cuda_available:
            torch.cuda.empty_cache()

        # Merge LoRA on CPU float32 and export 4-bit ONNX via onnxruntime-genai.
        base_cpu = _load_causal_lm_compat(
            AutoModelForCausalLM,
            args.base_model,
            dtype=torch.float32,
            device_map="cpu",
            token=token,
        )
        peft_model = PeftModel.from_pretrained(base_cpu, str(adapter_dir))
        merged = peft_model.merge_and_unload()
        merged.save_pretrained(str(merged_dir), safe_serialization=True)
        merged_tok = AutoTokenizer.from_pretrained(str(adapter_dir), **tok_kwargs)
        merged_tok.save_pretrained(str(merged_dir))
        del merged, peft_model, base_cpu
        gc.collect()

        merged_config_path = merged_dir / "config.json"
        merged_config = json.loads(merged_config_path.read_text(encoding="utf-8"))
        builder_config = dict(merged_config)
        builder_config["architectures"] = ["Qwen3_5ForConditionalGeneration"]
        builder_config["model_type"] = "qwen3_5_text"
        merged_config_path.write_text(json.dumps(builder_config, indent=2) + "\n", encoding="utf-8")

        export_cmd = _build_genai_export_command(
            merged_dir,
            raw_onnx_dir,
            ort_cache_dir,
            quantization=args.quantization,
            block_size=DEFAULT_QUANT_BLOCK_SIZE,
        )
        subprocess.run(export_cmd, check=True, env=_build_sanitized_subprocess_env())

        _repackage_genai_export_for_transformers_js(
            raw_onnx_dir,
            merged_dir,
            export_dir,
            base_config=merged_config,
            quantization=args.quantization,
        )
        export_meta = verify_onnx_export(
            export_dir,
            quantization=args.quantization,
            max_size_bytes=args.max_export_size_mb * 1_000_000,
            verify_ort_load=True,
        )

        train_meta = {
            "base_model": args.base_model,
            "dry_run": bool(args.dry_run),
            "cuda_available": cuda_available,
            "gpu_name": gpu_name,
            "dataset_repo_placeholder": f"<hf-user>/{args.dataset_repo_name}",
            "teacher_filter": args.teacher_filter,
            "train_rows": len(train_rows),
            "val_rows": len(val_rows),
            "steps_completed": steps_completed,
            "num_train_epochs": epochs,
            "max_length": max_length,
            "batch_size": batch_size,
            "grad_accum": grad_accum,
            "learning_rate": args.learning_rate,
            "lora_r": lora_r,
            "lora_alpha": lora_alpha,
            "lora_target_modules": resolved_targets,
            "train_loss": train_loss,
            "eval_loss": eval_loss,
            "generation_sanity": sanity,
        }
        result: dict[str, Any] = {
            "train": train_meta,
            "export": export_meta,
            "pushed_to_hub": False,
            "model_repo_placeholder": f"<hf-user>/{args.model_repo_name}",
            "lora_branch": "lora-adapter" if args.push_to_hub else None,
        }

        (export_dir / "training_manifest.json").write_text(
            json.dumps(result, indent=2) + "\n",
            encoding="utf-8",
        )
        (export_dir / "README.md").write_text(
            _render_model_card(
                result,
                model_repo_name=args.model_repo_name,
                dataset_repo_name=args.dataset_repo_name,
            ),
            encoding="utf-8",
        )

        if args.push_to_hub:
            assert api is not None and namespace is not None
            model_repo_id = f"{namespace}/{args.model_repo_name}"
            api.create_repo(repo_id=model_repo_id, repo_type="model", exist_ok=True, private=False)
            api.upload_folder(
                folder_path=str(export_dir),
                repo_id=model_repo_id,
                repo_type="model",
                commit_message=f"[T-17] Upload {args.quantization} ONNX export ({args.base_model})",
            )
            api.create_branch(
                repo_id=model_repo_id,
                branch="lora-adapter",
                repo_type="model",
                exist_ok=True,
            )
            api.upload_folder(
                folder_path=str(adapter_dir),
                repo_id=model_repo_id,
                repo_type="model",
                revision="lora-adapter",
                commit_message=f"[T-17] Archive LoRA adapter ({args.base_model})",
            )
            result["pushed_to_hub"] = True

    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="HF Jobs worker for domvox Qwen3.5-0.8B training.")
    parser.add_argument("--dry-run", action="store_true", help="Run 2-step synthetic smoke test.")
    parser.add_argument("--base-model", type=str, default=DEFAULT_BASE_MODEL)
    parser.add_argument("--dataset-repo-name", type=str, default="domvox-traces")
    parser.add_argument("--model-repo-name", type=str, default="domvox-qwen3.5-0.8b-onnx")
    parser.add_argument("--teacher-filter", type=str, default=None)
    parser.add_argument("--quantization", choices=VALID_QUANTIZATIONS, default=DEFAULT_QUANTIZATION)
    parser.add_argument("--num-train-epochs", type=float, default=3.0)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--max-export-size-mb", type=int, default=MAX_EXPORT_SIZE_MB)
    parser.add_argument("--push-to-hub", action="store_true")
    args = parser.parse_args(argv)

    if args.dry_run and args.push_to_hub:
        raise ValueError("--push-to-hub cannot be combined with --dry-run.")

    result = run_job_pipeline(args)
    print(RESULT_PREFIX + json.dumps(result, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
