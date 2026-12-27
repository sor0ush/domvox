# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "torch>=2.6.0",
#   "transformers>=5.2.0",
#   "accelerate>=1.4.0",
#   "huggingface-hub>=0.30.0",
#   "safetensors>=0.5.0",
#   "sentencepiece>=0.2.0",
#   "protobuf>=4.25.0",
#   "numpy>=1.26.0",
#   "onnxruntime-gpu>=1.32.0",
#   "nvidia-curand>=10.4",
# ]
# ///
"""Self-contained Hugging Face Jobs worker for T-19 dual-model evaluation.

Evaluates on the frozen held-out test split (data/test.jsonl):
- Arm A: base_qwen3.5_0.8b (zero-shot Qwen/Qwen3.5-0.8B BF16/FP16 PyTorch)
- Arm B: finetuned_onnx (actual exported q4f16 ONNX graph via onnxruntime)

Zero repo-local imports so HfApi.run_uv_job() can run this single file directly.
Credential isolation:
- Reads HF_HUB_TOKEN exclusively (never reads HF_TOKEN).
- Never prints or writes the resolved Hub namespace (uses <hf-user> placeholders).
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import os
import re
import site
import time
from pathlib import Path
from typing import Any

DEFAULT_BASE_MODEL = "Qwen/Qwen3.5-0.8B"
DEFAULT_DATASET_REPO_NAME = "domvox-traces"
DEFAULT_MODEL_REPO_NAME = "domvox-qwen3.5-0.8b-onnx"
DEFAULT_QUANTIZATION = "q4f16"
DEFAULT_EVAL_BRANCH = "eval-t19"
DEFAULT_MAX_NEW_TOKENS = 640
STUDENT_PROMPT_URI = "prompts:/student-system-prompt/1"
RESULT_PREFIX = "DOMVOX_EVAL_RESULT_JSON="

# Kept verbatim in sync with packages/training/hf_train_worker.py.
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

_REQUIRED_ROW_KEYS = (
    "row_id",
    "doc_id",
    "segment_id",
    "raw_html",
    "block_kind",
    "reading_mode",
    "surrounding_context",
    "corpus_version",
)
_ORT_NUMPY_DTYPES = {
    "tensor(float16)": "float16",
    "tensor(float)": "float32",
    "tensor(double)": "float64",
    "tensor(int64)": "int64",
    "tensor(int32)": "int32",
    "tensor(bool)": "bool",
}


def _get_hf_hub_token(*, required: bool = True) -> str | None:
    token = os.environ.get("HF_HUB_TOKEN", "").strip()
    if required and not token:
        raise ValueError("Required secret HF_HUB_TOKEN is missing or empty.")
    return token or None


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


def format_student_messages(row: dict[str, Any]) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": STUDENT_SYSTEM_PROMPT},
        {"role": "user", "content": _format_user_prompt(row)},
    ]


def render_chat_text(
    tokenizer: Any,
    messages: list[dict[str, str]],
    *,
    add_generation_prompt: bool = True,
) -> str:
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


def resolve_stop_token_ids(config: Any, tokenizer: Any) -> list[int]:
    """Collect both <|endoftext|> (config) and <|im_end|> (tokenizer) stop token IDs."""
    stop_ids: set[int] = set()
    candidates: list[Any] = [
        getattr(config, "eos_token_id", None),
        getattr(tokenizer, "eos_token_id", None),
    ]
    convert = getattr(tokenizer, "convert_tokens_to_ids", None)
    if callable(convert):
        for tok in ("<|im_end|>", "<|endoftext|>"):
            try:
                candidates.append(convert(tok))
            except Exception:
                pass
    for candidate in candidates:
        if isinstance(candidate, (list, tuple)):
            for item in candidate:
                if isinstance(item, int) and item >= 0:
                    stop_ids.add(item)
        elif isinstance(candidate, int) and candidate >= 0:
            stop_ids.add(candidate)
    if not stop_ids:
        raise RuntimeError("Could not determine any valid stop_token_id for generation.")
    return sorted(stop_ids)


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


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo = int(idx)
    hi = min(lo + 1, len(ordered) - 1)
    frac = idx - lo
    return round(ordered[lo] + (ordered[hi] - ordered[lo]) * frac, 2)


def _summarize_arm(predictions: list[dict[str, Any]]) -> dict[str, Any]:
    latencies = [float(p["latency_ms"]) for p in predictions]
    checks = [_check_generated_hygiene(str(p["spoken_text"])) for p in predictions]
    n = len(predictions)
    return {
        "count": n,
        "p50_latency_ms": _percentile(latencies, 50.0),
        "p95_latency_ms": _percentile(latencies, 95.0),
        "total_latency_s": round(sum(latencies) / 1000.0, 2),
        "avg_word_count": round(sum(c["word_count"] for c in checks) / n, 1) if n else 0.0,
        "empty_count": sum(1 for c in checks if c["empty"]),
        "think_tag_count": sum(1 for c in checks if c["has_think"]),
        "markdown_or_latex_count": sum(1 for c in checks if c["has_markup"]),
        "total_input_tokens": sum(int(p["input_tokens"]) for p in predictions),
        "total_output_tokens": sum(int(p["output_tokens"]) for p in predictions),
        "samples": [
            {
                "doc_id": predictions[i]["doc_id"],
                "block_kind": predictions[i]["block_kind"],
                "reading_mode": predictions[i]["reading_mode"],
                "latency_ms": predictions[i]["latency_ms"],
                "output_tokens": predictions[i]["output_tokens"],
                **checks[i],
            }
            for i in range(min(3, n))
        ],
    }


def _load_causal_lm_compat(
    auto_model_cls: Any,
    model_id: str,
    *,
    dtype: Any,
    device_map: str,
    token: str | None,
) -> Any:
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


def _read_test_rows(path: Path, *, max_items: int | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        parsed = json.loads(stripped)
        missing = [k for k in _REQUIRED_ROW_KEYS if k not in parsed]
        if missing:
            raise ValueError(f"Row in {path.name} missing required keys: {missing}")
        rows.append(parsed)
    if max_items is not None:
        rows = rows[:max_items]
    if not rows:
        raise ValueError(f"No rows loaded from {path}")
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _present_to_past_name(name: str) -> str | None:
    if name.startswith("present."):
        return "past_key_values." + name[len("present.") :]
    if name.startswith("present_conv."):
        return "past_conv." + name[len("present_conv.") :]
    if name.startswith("present_recurrent."):
        return "past_recurrent." + name[len("present_recurrent.") :]
    return None


def _build_initial_onnx_cache(
    session: Any,
    *,
    num_kv_heads: int,
    head_dim: int,
) -> dict[str, Any]:
    """Initialize empty KV + zero conv/recurrent states from session.get_inputs()."""
    import numpy as np

    cache: dict[str, Any] = {}
    for inp in session.get_inputs():
        name = str(inp.name)
        if name in {"input_ids", "attention_mask", "position_ids"}:
            continue
        dtype_name = _ORT_NUMPY_DTYPES.get(str(inp.type), "float16")
        np_dtype = getattr(np, dtype_name)
        raw_shape = list(inp.shape)

        if name.startswith("past_key_values."):
            resolved_heads = raw_shape[1] if len(raw_shape) > 1 and isinstance(raw_shape[1], int) else num_kv_heads
            resolved_dim = raw_shape[3] if len(raw_shape) > 3 and isinstance(raw_shape[3], int) else head_dim
            cache[name] = np.zeros((1, resolved_heads, 0, resolved_dim), dtype=np_dtype)
        elif name.startswith("past_conv.") or name.startswith("past_recurrent."):
            shape: list[int] = [1]
            for dim in raw_shape[1:]:
                if not isinstance(dim, int):
                    raise ValueError(
                        f"Unexpected symbolic dimension {dim!r} in state input {name}: {raw_shape}"
                    )
                shape.append(dim)
            cache[name] = np.zeros(tuple(shape), dtype=np_dtype)
        else:
            raise ValueError(f"Unsupported ONNX input tensor name: {name!r}")
    return cache


def generate_onnx_greedy(
    session: Any,
    prompt_token_ids: list[int],
    *,
    num_kv_heads: int,
    head_dim: int,
    stop_token_ids: list[int],
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
) -> list[int]:
    """Run autoregressive greedy decoding on the exported Qwen3.5 hybrid ONNX graph."""
    import numpy as np

    if not prompt_token_ids:
        raise ValueError("prompt_token_ids must be non-empty.")

    stop_set = set(stop_token_ids)
    output_names = [str(out.name) for out in session.get_outputs()]
    logits_idx = output_names.index("logits")
    cache_map: list[tuple[int, str]] = []
    for idx, out_name in enumerate(output_names):
        past_name = _present_to_past_name(out_name)
        if past_name is not None:
            cache_map.append((idx, past_name))

    cache = _build_initial_onnx_cache(
        session,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
    )
    prompt_len = len(prompt_token_ids)
    input_ids = np.asarray([prompt_token_ids], dtype=np.int64)
    attention_mask = np.ones((1, prompt_len), dtype=np.int64)
    position_ids = np.broadcast_to(
        np.arange(prompt_len, dtype=np.int64)[None, None, :],
        (3, 1, prompt_len),
    ).copy()

    feeds: dict[str, Any] = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "position_ids": position_ids,
        **cache,
    }
    outputs = session.run(output_names, feeds)
    logits = outputs[logits_idx]
    next_tok = int(np.argmax(logits[0, -1, :]))

    for out_idx, past_name in cache_map:
        cache[past_name] = outputs[out_idx]

    generated: list[int] = []
    for _ in range(max_new_tokens):
        if next_tok in stop_set:
            break
        generated.append(next_tok)
        if len(generated) >= max_new_tokens:
            break
        past_len = prompt_len + len(generated) - 1
        feeds = {
            "input_ids": np.asarray([[next_tok]], dtype=np.int64),
            "attention_mask": np.ones((1, past_len + 1), dtype=np.int64),
            "position_ids": np.full((3, 1, 1), past_len, dtype=np.int64),
            **cache,
        }
        outputs = session.run(output_names, feeds)
        logits = outputs[logits_idx]
        next_tok = int(np.argmax(logits[0, -1, :]))
        for out_idx, past_name in cache_map:
            cache[past_name] = outputs[out_idx]

    return generated


def _preload_nvidia_cuda_libs() -> None:
    """Expose PyTorch/pip nvidia wheel libraries so ORT CUDA EP can locate CUDA 12/cuDNN."""
    lib_dirs: list[str] = []
    for root in site.getsitepackages():
        nvidia_root = Path(root) / "nvidia"
        if not nvidia_root.is_dir():
            continue
        for lib_dir in sorted(nvidia_root.glob("*/lib")):
            if lib_dir.is_dir():
                lib_dirs.append(str(lib_dir))
    if lib_dirs:
        existing = os.environ.get("LD_LIBRARY_PATH", "")
        parts = [p for p in existing.split(":") if p]
        merged = lib_dirs + [p for p in parts if p not in lib_dirs]
        os.environ["LD_LIBRARY_PATH"] = ":".join(merged)
        for lib_dir in lib_dirs:
            for so_path in sorted(Path(lib_dir).glob("*.so*")):
                try:
                    ctypes.CDLL(str(so_path), mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    pass


def _create_onnx_session(
    onnx_path: Path,
    *,
    num_kv_heads: int,
    head_dim: int,
    stop_token_ids: list[int],
) -> tuple[Any, list[str], str | None]:
    import onnxruntime as ort

    _preload_nvidia_cuda_libs()
    preload = getattr(ort, "preload_dlls", None)
    if callable(preload):
        try:
            preload()
        except Exception as exc:
            print(f"[ort preload_dlls warning] {exc}", flush=True)

    fallback_reason: str | None = None
    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    available = set(ort.get_available_providers())
    if "CUDAExecutionProvider" in available:
        try:
            session = ort.InferenceSession(
                str(onnx_path),
                sess_options=sess_opts,
                providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
            )
            # Smoke-run a 1-token prefill to ensure every hybrid op runs cleanly.
            generate_onnx_greedy(
                session,
                [1],
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                stop_token_ids=stop_token_ids,
                max_new_tokens=1,
            )
            return session, list(session.get_providers()), None
        except Exception as exc:
            fallback_reason = f"CUDA EP failed: {exc}"
            print(f"[ort fallback] {fallback_reason}", flush=True)
    else:
        fallback_reason = f"CUDAExecutionProvider not in available providers: {sorted(available)}"

    cpu_opts = ort.SessionOptions()
    cpu_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    cpu_opts.intra_op_num_threads = os.cpu_count() or 8
    session = ort.InferenceSession(
        str(onnx_path),
        sess_options=cpu_opts,
        providers=["CPUExecutionProvider"],
    )
    return session, list(session.get_providers()), fallback_reason


def _run_base_arm(
    rows: list[dict[str, Any]],
    *,
    base_model: str,
    max_new_tokens: int,
    token: str,
) -> tuple[list[dict[str, Any]], list[int]]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(base_model, token=token)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    cuda_available = bool(torch.cuda.is_available())
    use_bf16 = cuda_available and torch.cuda.is_bf16_supported()
    load_dtype = torch.bfloat16 if use_bf16 else torch.float16
    model = _load_causal_lm_compat(
        AutoModelForCausalLM,
        base_model,
        dtype=load_dtype,
        device_map="auto",
        token=token,
    )
    model.config.use_cache = True
    model.eval()
    stop_token_ids = resolve_stop_token_ids(model.config, tokenizer)
    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else stop_token_ids[0]
    device = next(model.parameters()).device

    # Untimed warmup pass.
    warmup_prompt = render_chat_text(tokenizer, format_student_messages(rows[0]), add_generation_prompt=True)
    warmup_enc = tokenizer(warmup_prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        model.generate(
            **warmup_enc,
            do_sample=False,
            max_new_tokens=8,
            eos_token_id=stop_token_ids,
            pad_token_id=pad_token_id,
        )
    if cuda_available:
        torch.cuda.synchronize()

    predictions: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        prompt = render_chat_text(tokenizer, format_student_messages(row), add_generation_prompt=True)
        enc = tokenizer(prompt, return_tensors="pt").to(device)
        in_tok = int(enc["input_ids"].shape[1])
        if cuda_available:
            torch.cuda.synchronize()
        started = time.perf_counter()
        with torch.no_grad():
            gen = model.generate(
                **enc,
                do_sample=False,
                max_new_tokens=max_new_tokens,
                eos_token_id=stop_token_ids,
                pad_token_id=pad_token_id,
            )
        if cuda_available:
            torch.cuda.synchronize()
        latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
        new_ids = gen[0][in_tok:]
        out_tok = int(new_ids.shape[0])
        spoken = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
        predictions.append(
            {
                "row_id": row["row_id"],
                "doc_id": row["doc_id"],
                "segment_id": row["segment_id"],
                "block_kind": row["block_kind"],
                "reading_mode": row["reading_mode"],
                "backend": "base_qwen3.5_0.8b",
                "spoken_text": spoken,
                "latency_ms": latency_ms,
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "estimated_cost_usd": 0.0,
                "corpus_version": row["corpus_version"],
                "parser_version": "py-html-v1.0",
                "prompt_uri": STUDENT_PROMPT_URI,
                "model_artifact_id": f"base:{base_model}",
                "provider_base_url": None,
            }
        )
        if (idx + 1) % 25 == 0 or (idx + 1) == len(rows):
            print(f"[base {idx + 1}/{len(rows)}] lat={latency_ms}ms out={out_tok}", flush=True)

    del model, tokenizer
    gc.collect()
    if cuda_available:
        torch.cuda.empty_cache()
    return predictions, stop_token_ids


def _run_onnx_arm(
    rows: list[dict[str, Any]],
    *,
    model_repo_id: str,
    model_repo_name: str,
    quantization: str,
    max_new_tokens: int,
    token: str,
) -> tuple[list[dict[str, Any]], list[str], str | None, list[int]]:
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    onnx_rel = f"onnx/model_{quantization}.onnx"
    data_rel = f"onnx/model_{quantization}.onnx_data"
    # Materialize into a flat directory (no HF cache cross-blob symlinks) so ORT accepts external data.
    model_dir = Path("/tmp/domvox_onnx_model")
    if model_dir.exists():
        import shutil

        shutil.rmtree(model_dir)
    local_dir = Path(
        snapshot_download(
            repo_id=model_repo_id,
            repo_type="model",
            token=token,
            local_dir=str(model_dir),
            allow_patterns=[
                "config.json",
                "generation_config.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "chat_template.jinja",
                onnx_rel,
                data_rel,
            ],
        )
    )
    cfg = json.loads((local_dir / "config.json").read_text(encoding="utf-8"))
    num_kv_heads = int(cfg["num_key_value_heads"])
    head_dim = int(cfg["head_dim"])
    tokenizer = AutoTokenizer.from_pretrained(str(local_dir))
    stop_token_ids = resolve_stop_token_ids(type("Cfg", (), {"eos_token_id": cfg.get("eos_token_id")}), tokenizer)

    session, active_providers, fallback_reason = _create_onnx_session(
        local_dir / onnx_rel,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        stop_token_ids=stop_token_ids,
    )
    print(f"[onnx providers] active={active_providers} fallback={fallback_reason}", flush=True)

    # Untimed warmup pass.
    warmup_prompt = render_chat_text(tokenizer, format_student_messages(rows[0]), add_generation_prompt=True)
    warmup_ids = tokenizer(warmup_prompt, add_special_tokens=False)["input_ids"]
    generate_onnx_greedy(
        session,
        warmup_ids,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        stop_token_ids=stop_token_ids,
        max_new_tokens=8,
    )

    predictions: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        prompt = render_chat_text(tokenizer, format_student_messages(row), add_generation_prompt=True)
        prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        in_tok = len(prompt_ids)
        started = time.perf_counter()
        out_ids = generate_onnx_greedy(
            session,
            prompt_ids,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            stop_token_ids=stop_token_ids,
            max_new_tokens=max_new_tokens,
        )
        latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
        spoken = tokenizer.decode(out_ids, skip_special_tokens=True).strip()
        predictions.append(
            {
                "row_id": row["row_id"],
                "doc_id": row["doc_id"],
                "segment_id": row["segment_id"],
                "block_kind": row["block_kind"],
                "reading_mode": row["reading_mode"],
                "backend": "finetuned_onnx",
                "spoken_text": spoken,
                "latency_ms": latency_ms,
                "input_tokens": in_tok,
                "output_tokens": len(out_ids),
                "estimated_cost_usd": 0.0,
                "corpus_version": row["corpus_version"],
                "parser_version": "py-html-v1.0",
                "prompt_uri": STUDENT_PROMPT_URI,
                "model_artifact_id": f"onnx:<hf-user>/{model_repo_name}@{quantization}",
                "provider_base_url": None,
            }
        )
        if (idx + 1) % 25 == 0 or (idx + 1) == len(rows):
            print(f"[onnx {idx + 1}/{len(rows)}] lat={latency_ms}ms out={len(out_ids)}", flush=True)

    del session
    gc.collect()
    return predictions, active_providers, fallback_reason, stop_token_ids


def run_eval_pipeline(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    from huggingface_hub import HfApi, hf_hub_download

    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["LOGNAME"] = "domvox"

    token = _get_hf_hub_token(required=True)
    assert token is not None
    api = HfApi(token=token)
    namespace = str(api.whoami().get("name", "")).strip()
    if not namespace:
        raise RuntimeError("Could not resolve HF Hub namespace from HF_HUB_TOKEN.")

    dataset_repo_id = f"{namespace}/{args.dataset_repo_name}"
    model_repo_id = f"{namespace}/{args.model_repo_name}"

    test_path = Path(
        hf_hub_download(
            repo_id=dataset_repo_id,
            filename="data/test.jsonl",
            repo_type="dataset",
            token=token,
        )
    )
    rows = _read_test_rows(test_path, max_items=args.max_items)
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None

    base_preds, base_stop_ids = _run_base_arm(
        rows,
        base_model=args.base_model,
        max_new_tokens=args.max_new_tokens,
        token=token,
    )
    onnx_preds, ort_providers, ort_fallback, onnx_stop_ids = _run_onnx_arm(
        rows,
        model_repo_id=model_repo_id,
        model_repo_name=args.model_repo_name,
        quantization=args.quantization,
        max_new_tokens=args.max_new_tokens,
        token=token,
    )

    result: dict[str, Any] = {
        "smoke": bool(args.smoke),
        "item_count": len(rows),
        "max_new_tokens": args.max_new_tokens,
        "gpu_name": gpu_name,
        "cuda_available": bool(torch.cuda.is_available()),
        "dataset_repo_placeholder": f"<hf-user>/{args.dataset_repo_name}",
        "model_repo_placeholder": f"<hf-user>/{args.model_repo_name}",
        "quantization": args.quantization,
        "base_stop_token_ids": base_stop_ids,
        "onnx_stop_token_ids": onnx_stop_ids,
        "ort_active_providers": ort_providers,
        "ort_fallback_reason": ort_fallback,
        "base_qwen3.5_0.8b": _summarize_arm(base_preds),
        "finetuned_onnx": _summarize_arm(onnx_preds),
        "pushed_results": False,
        "eval_branch": args.eval_branch if args.push_results else None,
    }

    if args.push_results:
        out_dir = Path("/tmp/domvox_eval_t19")
        out_dir.mkdir(parents=True, exist_ok=True)
        base_file = out_dir / "t19_base_qwen3.5_0.8b.jsonl"
        onnx_file = out_dir / "t19_finetuned_onnx.jsonl"
        meta_file = out_dir / "t19_hf_eval_meta.json"
        _write_jsonl(base_file, base_preds)
        _write_jsonl(onnx_file, onnx_preds)
        meta_file.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        api.create_branch(
            repo_id=dataset_repo_id,
            branch=args.eval_branch,
            repo_type="dataset",
            exist_ok=True,
        )
        for local_file in (base_file, onnx_file, meta_file):
            api.upload_file(
                path_or_fileobj=str(local_file),
                path_in_repo=local_file.name,
                repo_id=dataset_repo_id,
                repo_type="dataset",
                revision=args.eval_branch,
                commit_message=f"[T-19] Upload {local_file.name}",
            )
        result["pushed_results"] = True

    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="HF Jobs worker for T-19 dual-model evaluation.")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--max-items", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument("--base-model", type=str, default=DEFAULT_BASE_MODEL)
    parser.add_argument("--dataset-repo-name", type=str, default=DEFAULT_DATASET_REPO_NAME)
    parser.add_argument("--model-repo-name", type=str, default=DEFAULT_MODEL_REPO_NAME)
    parser.add_argument("--quantization", type=str, default=DEFAULT_QUANTIZATION)
    parser.add_argument("--eval-branch", type=str, default=DEFAULT_EVAL_BRANCH)
    parser.add_argument("--push-results", action="store_true")
    args = parser.parse_args(argv)

    if args.smoke and args.push_results:
        raise ValueError("--push-results cannot be combined with --smoke.")
    if args.smoke and args.max_items is None:
        args.max_items = 3

    result = run_eval_pipeline(args)
    print(RESULT_PREFIX + json.dumps(result, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
