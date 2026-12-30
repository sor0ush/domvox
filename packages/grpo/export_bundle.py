"""Dual-format exporter: BF16 model.safetensors + browser q4 ONNX-OPT bundle.

Produces one unified Hugging Face repo bundle that BOTH:
1. Appears in the Hugging Face model list / Tensor Viewer with full BF16
   `Qwen3_5ForConditionalGeneration` safetensors (`model.safetensors`, ~1.75 GB), AND
2. Runs directly in browsers via `@huggingface/transformers` v4 WebGPU/WASM using
   `onnx/embed_tokens_q4.onnx{,_data}` + `onnx/decoder_model_merged_q4.onnx{,_data}` (~667 MB).

Credential isolation:
- Reads `HF_HUB_TOKEN` exclusively (never `HF_TOKEN`).
- Refuses to push to protected existing repos (`domvox-qwen3.5-0.8b-onnx`, `domvox-traces`).
"""

from __future__ import annotations

import gc
import json
import os
import re
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_BASE_MODEL = "Qwen/Qwen3.5-0.8B"
DEFAULT_OPT_TEMPLATE_REPO = "onnx-community/Qwen3.5-0.8B-ONNX-OPT"
DEFAULT_BLOCK_SIZE = 32
EXPECTED_LINEAR_MATRIX_COUNT = 150
MAX_ONNX_BUNDLE_BYTES = 850_000_000
STOP_TOKEN_IDS = (248044, 248046)
PROTECTED_REPO_NAMES = frozenset({"domvox-qwen3.5-0.8b-onnx", "domvox-traces"})

# Kept verbatim in sync with packages/training/hf_train_worker.py and apps/workbench/src/llm/prompt.ts.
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

_MOD_TO_ONNX = {"linear_attn": "gdn", "self_attn": "attn", "mlp": "mlp"}
_LINEAR_KEY_RE = re.compile(
    r"^(?:base_model\.model\.)?model\.(?:language_model\.)?layers\.(\d+)\.(linear_attn|self_attn|mlp)\.([A-Za-z0-9_]+)(?:\.lora_A)?\.weight$"
)
_SECRET_PATTERN = re.compile(
    rb"hf_[A-Za-z0-9]{25,}|sk-[A-Za-z0-9_-]{20,}|ghp_[A-Za-z0-9]{30,}|AKIA[A-Z0-9]{16}|-----BEGIN [A-Z ]*PRIVATE KEY"
)
_PRIVACY_BLOCK_PATTERN = re.compile(
    rb"router" + rb"\.huggingface\.co|"
    + rb"router_spend" + rb"_total_usd|"
    + rb"router_hard" + rb"_cap_usd|"
    + rb"Billed" + rb"\s+Cost|"
    + rb"Ephemeral" + rb"\s+Apps|"
    + rb"Lor" + rb"\s+spend|"
    + rb"Modal" + rb"\s+billing",
    re.IGNORECASE,
)
_CALIBRATION_TARGETS = (
    "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
    "model.language_model.layers.3.self_attn.q_proj.weight",
    "model.language_model.layers.0.mlp.gate_proj.weight",
)

_SMOKE_TABLE_HTML = """<table>
      <caption>Monthly subscription tiers (USD, billed annually)</caption>
      <thead><tr><th>Feature</th><th>Starter</th><th>Growth</th><th>Scale</th><th>Enterprise</th></tr></thead>
      <tbody>
        <tr><td>Monthly base price</td><td>$0</td><td>$29/mo</td><td>$149/mo</td><td>Custom</td></tr>
        <tr><td>Included seats</td><td>2</td><td>10</td><td>50</td><td>Unlimited</td></tr>
        <tr><td>Monthly API calls</td><td>50,000</td><td>1,000,000</td><td>15,000,000</td><td>Dedicated</td></tr>
        <tr><td>Audit log retention</td><td>—</td><td>30 days</td><td>1 year</td><td>7 years</td></tr>
        <tr><td>SSO / SAML 2.0</td><td>—</td><td>—</td><td>&#10003;</td><td>&#10003;</td></tr>
        <tr><td>99.95% uptime SLA</td><td>—</td><td>—</td><td>—</td><td>&#10003;<sup>1</sup></td></tr>
      </tbody>
    </table>"""

_SMOKE_MATH_HTML = (
    '<span class="katex-display"><span class="katex">'
    '<span class="katex-mathml"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block">'
    "<mrow><mi>A</mi><mo>=</mo><mi>P</mi>"
    '<msup><mrow><mo>(</mo><mn>1</mn><mo>+</mo><mfrac><mi>r</mi><mi>n</mi></mfrac><mo>)</mo></mrow>'
    "<mrow><mi>n</mi><mi>t</mi></mrow></msup></mrow>"
    "</math></span></span></span>"
)


def assert_repo_not_protected(repo_name: str) -> None:
    """Block any accidental write to existing SFT model or dataset repos."""
    bare = repo_name.strip().split("/")[-1]
    if bare in PROTECTED_REPO_NAMES:
        raise RuntimeError(f"Refusing to modify protected repository: {bare!r}")


def map_linear_key_to_base_and_onnx(key: str) -> tuple[str, str]:
    """Map any PEFT/text/VLM Qwen3.5 linear key to (base_safetensors_key, onnx_prefix)."""
    match = _LINEAR_KEY_RE.match(key)
    if match is None:
        raise ValueError(f"Unexpected Qwen3.5 linear key format: {key!r}")
    layer_idx, mod, proj = match.groups()
    onnx_mod = _MOD_TO_ONNX[mod]
    base_key = f"model.language_model.layers.{layer_idx}.{mod}.{proj}.weight"
    onnx_prefix = f"model_layers_{layer_idx}_{onnx_mod}_{proj}_MatMul_weight"
    return base_key, onnx_prefix


def build_dual_format_config(opt_cfg: dict[str, Any]) -> dict[str, Any]:
    """Build unified config.json supporting BOTH transformers safetensors and Transformers.js q4."""
    cfg = dict(opt_cfg)
    cfg["architectures"] = ["Qwen3_5ForConditionalGeneration"]
    cfg["model_type"] = "qwen3_5"
    cfg["transformers.js_config"] = {
        "use_external_data_format": {
            "embed_tokens": 1,
            "decoder_model_merged": 1,
        }
    }
    return cfg


def build_generation_config(base_gen_cfg: dict[str, Any]) -> dict[str, Any]:
    cfg = dict(base_gen_cfg)
    cfg["eos_token_id"] = list(STOP_TOKEN_IDS)
    cfg["do_sample"] = False
    return cfg


def quantize_weight_ort_q4(
    w_out_in: np.ndarray,
    *,
    block_size: int = DEFAULT_BLOCK_SIZE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Quantize a [N, K] weight matrix to ORT MatMulNBits asymmetric UINT4."""
    from onnxruntime.quantization.matmul_nbits_quantizer import quantize_matmul_4bits

    if w_out_in.ndim != 2:
        raise ValueError(f"Expected 2D weight matrix [N, K], got {w_out_in.shape}")
    out_features, in_features = w_out_in.shape
    fp32weight = np.ascontiguousarray(w_out_in.T, dtype=np.float32)
    rows, cols = fp32weight.shape
    kpack = 2
    k_blocks = (rows + block_size - 1) // block_size
    blob_size = (block_size + kpack - 1) // kpack
    padded_rows = k_blocks * block_size
    if padded_rows > rows:
        fp32weight = np.pad(fp32weight, ((0, padded_rows - rows), (0, 0)), mode="constant")

    packed = np.zeros((cols, k_blocks, blob_size), dtype=np.uint8)
    scales = np.zeros((cols, k_blocks), dtype=np.float32)
    zero_point = np.zeros((cols, (k_blocks + kpack - 1) // kpack), dtype=np.uint8)
    quantize_matmul_4bits(packed, fp32weight, scales, zero_point, block_size, cols, rows, False)
    assert packed.shape == (out_features, k_blocks, blob_size)
    assert scales.shape == (out_features, k_blocks)
    assert zero_point.shape == (out_features, (k_blocks + 1) // 2)
    return packed, scales, zero_point


def dequantize_weight_ort_q4(
    packed: np.ndarray,
    scales: np.ndarray,
    zero_point: np.ndarray,
    k: int,
    *,
    block_size: int = DEFAULT_BLOCK_SIZE,
) -> np.ndarray:
    n_out, k_blocks, blob_size = packed.shape
    if blob_size * 2 != block_size:
        raise ValueError(f"Expected blob_size={block_size // 2}, got {blob_size}")
    low = (packed & 0x0F).astype(np.float32)
    high = ((packed >> 4) & 0x0F).astype(np.float32)
    q_vals = np.empty((n_out, k_blocks, block_size), dtype=np.float32)
    q_vals[:, :, 0::2] = low
    q_vals[:, :, 1::2] = high
    zp_low = (zero_point & 0x0F).astype(np.float32)
    zp_high = ((zero_point >> 4) & 0x0F).astype(np.float32)
    zp_full = np.empty((n_out, zero_point.shape[1] * 2), dtype=np.float32)
    zp_full[:, 0::2] = zp_low
    zp_full[:, 1::2] = zp_high
    zp_unpacked = zp_full[:, :k_blocks]
    dequant = (q_vals - zp_unpacked[:, :, None]) * scales.astype(np.float32)[:, :, None]
    return dequant.reshape(n_out, k_blocks * block_size)[:, :k]


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64, copy=False).ravel()
    bf = b.astype(np.float64, copy=False).ravel()
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    if denom == 0.0:
        return 0.0
    return float(np.dot(af, bf) / denom)


def _clean_output(text: str) -> str:
    cleaned = (
        text.replace("\u2011", "-")
        .replace("\u00a0", " ")
        .replace("\u202f", " ")
        .replace("\u2009", " ")
        .strip()
    )
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in {'"', "'"}:
        cleaned = cleaned[1:-1].strip()
    return cleaned


def _format_user_prompt(*, reading_mode: str, block_kind: str, context: dict[str, Any], raw_html: str) -> str:
    ctx_json = json.dumps(
        {
            "document_title": context.get("document_title"),
            "heading_path": context.get("heading_path", []),
            "caption": context.get("caption"),
            "preceding_text": context.get("preceding_text"),
            "following_text": context.get("following_text"),
        }
    )
    return (
        f"Reading mode: {reading_mode}\n"
        f"Block kind: {block_kind}\n"
        f"Surrounding context: {ctx_json}\n\n"
        f"Source HTML:\n{raw_html}"
    )


def _read_external_tensor_map(onnx_path: Path) -> dict[str, tuple[int, list[int], int, int]]:
    import onnx

    proto = onnx.load(str(onnx_path), load_external_data=False)
    mapping: dict[str, tuple[int, list[int], int, int]] = {}
    for init in proto.graph.initializer:
        if init.data_location != onnx.TensorProto.EXTERNAL:
            continue
        ext = {kv.key: kv.value for kv in init.external_data}
        if "offset" not in ext or "length" not in ext:
            continue
        mapping[init.name] = (
            int(init.data_type),
            [int(d) for d in init.dims],
            int(ext["offset"]),
            int(ext["length"]),
        )
    return mapping


def _elem_dtype_to_np(elem_type: int) -> np.dtype[Any]:
    import onnx

    if elem_type == onnx.TensorProto.UINT8:
        return np.dtype(np.uint8)
    if elem_type == onnx.TensorProto.FLOAT:
        return np.dtype(np.float32)
    raise ValueError(f"Unsupported external initializer elem_type={elem_type}")


def _read_slice_array(handle: Any, info: tuple[int, list[int], int, int]) -> np.ndarray:
    elem_type, dims, offset, length = info
    dtype = _elem_dtype_to_np(elem_type)
    handle.seek(offset)
    buf = handle.read(length)
    if len(buf) != length:
        raise RuntimeError(f"Short read at offset={offset}: got {len(buf)}, expected {length}")
    return np.frombuffer(buf, dtype=dtype).copy().reshape(dims)


def _read_safetensors_f32(path: Path, key: str) -> np.ndarray:
    from safetensors import safe_open

    try:
        with safe_open(str(path), framework="numpy") as f:
            return np.asarray(f.get_tensor(key), dtype=np.float32)
    except TypeError:
        with open(path, "rb") as raw:
            hdr_len = int.from_bytes(raw.read(8), "little")
            hdr = json.loads(raw.read(hdr_len).decode("utf-8"))
            meta = hdr[key]
            start, end = meta["data_offsets"]
            dtype_str = meta["dtype"]
            shape = meta["shape"]
            raw.seek(8 + hdr_len + start)
            data = raw.read(end - start)
        if dtype_str == "BF16":
            u16 = np.frombuffer(data, dtype=np.uint16).astype(np.uint32)
            return (u16 << 16).view(np.float32).reshape(shape).copy()
        if dtype_str == "F16":
            return np.frombuffer(data, dtype=np.float16).astype(np.float32).reshape(shape).copy()
        if dtype_str == "F32":
            return np.frombuffer(data, dtype=np.float32).reshape(shape).copy()
        raise RuntimeError(f"Unsupported safetensors dtype {dtype_str} for key {key}")


def _write_bf16_merged_safetensors(
    base_safetensors_path: Path,
    trained_weights_f32: dict[str, np.ndarray],
    output_path: Path,
) -> dict[str, Any]:
    """Copy all 488 base Qwen3.5-0.8B tensors, replacing the 150 trained text linear weights in BF16."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    tensors: dict[str, torch.Tensor] = {}
    replaced = 0
    with safe_open(str(base_safetensors_path), framework="pt", device="cpu") as f:
        for key in f.keys():
            if key in trained_weights_f32:
                tensors[key] = torch.from_numpy(np.ascontiguousarray(trained_weights_f32[key], dtype=np.float32)).to(torch.bfloat16)
                replaced += 1
            else:
                tensors[key] = f.get_tensor(key)

    if replaced != EXPECTED_LINEAR_MATRIX_COUNT:
        raise RuntimeError(
            f"Expected to replace {EXPECTED_LINEAR_MATRIX_COUNT} tensors in model.safetensors, "
            f"replaced {replaced}."
        )
    save_file(tensors, str(output_path), metadata={"format": "pt"})
    total_tensors = len(tensors)
    size_bytes = output_path.stat().st_size
    del tensors
    gc.collect()
    return {
        "total_tensors": total_tensors,
        "replaced_tensors": replaced,
        "size_mb": round(size_bytes / 1_000_000, 2),
    }


def run_ort_greedy_smoke(export_dir: Path, *, max_new_tokens: int = 220) -> dict[str, Any]:
    """Verify exported split q4 ONNX-OPT graph generates clean table and math prose on ORT CPU."""
    import onnxruntime as ort
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(export_dir))
    embed_sess = ort.InferenceSession(str(export_dir / "onnx" / "embed_tokens_q4.onnx"), providers=["CPUExecutionProvider"])
    decoder_sess = ort.InferenceSession(str(export_dir / "onnx" / "decoder_model_merged_q4.onnx"), providers=["CPUExecutionProvider"])
    decoder_inputs_meta = decoder_sess.get_inputs()
    decoder_output_names = [o.name for o in decoder_sess.get_outputs()]

    def _init_empty_state() -> dict[str, np.ndarray]:
        state: dict[str, np.ndarray] = {}
        for meta in decoder_inputs_meta:
            name = meta.name
            if name.startswith("past_conv."):
                state[name] = np.zeros((1, 6144, 3), dtype=np.float32)
            elif name.startswith("past_recurrent."):
                state[name] = np.zeros((1, 16, 128, 128), dtype=np.float32)
            elif name.startswith("past_key_values."):
                state[name] = np.zeros((1, 2, 0, 256), dtype=np.float32)
        return state

    def _next_state(prev_out: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        nxt: dict[str, np.ndarray] = {}
        for out_name, val in prev_out.items():
            if out_name.startswith("present_conv."):
                nxt[out_name.replace("present_conv.", "past_conv.", 1)] = val
            elif out_name.startswith("present_recurrent."):
                nxt[out_name.replace("present_recurrent.", "past_recurrent.", 1)] = val
            elif out_name.startswith("present."):
                nxt[out_name.replace("present.", "past_key_values.", 1)] = val
        return nxt

    def _run_prompt(name: str, user_prompt: str) -> dict[str, Any]:
        started = time.perf_counter()
        messages = [
            {"role": "system", "content": STUDENT_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
        prompt_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        encoded = tokenizer(prompt_text, add_special_tokens=False)
        input_ids = np.array([encoded["input_ids"]], dtype=np.int64)
        prompt_len = int(input_ids.shape[1])

        state = _init_empty_state()
        embeds = embed_sess.run(None, {"input_ids": input_ids})[0]
        feed: dict[str, np.ndarray] = {
            "inputs_embeds": embeds,
            "attention_mask": np.ones((1, prompt_len), dtype=np.int64),
            "position_ids": np.broadcast_to(np.arange(prompt_len, dtype=np.int64)[None, None, :], (3, 1, prompt_len)).copy(),
            "num_logits_to_keep": np.array(1, dtype=np.int64),
            **state,
        }
        out_map = dict(zip(decoder_output_names, decoder_sess.run(decoder_output_names, feed)))
        step0_logits = np.asarray(out_map["logits"], dtype=np.float32)[:, -1, :].ravel()
        nan_count = int(np.isnan(step0_logits).sum())
        inf_count = int(np.isinf(step0_logits).sum())
        top5_idx = np.argsort(step0_logits)[-5:][::-1]
        if nan_count > 0 or inf_count > 0:
            raise RuntimeError(f"[{name}] Step-0 logits contain NaN={nan_count} Inf={inf_count}")
        if int(top5_idx[0]) == 198:
            raise RuntimeError(f"[{name}] Step-0 top-1 token is newline (198)")

        generated: list[int] = []
        next_token = int(top5_idx[0])
        stopped_eos = False
        cur_state = _next_state(out_map)

        for step in range(1, max_new_tokens + 1):
            if next_token in STOP_TOKEN_IDS:
                stopped_eos = True
                break
            generated.append(next_token)
            if step == max_new_tokens:
                break
            step_embeds = embed_sess.run(None, {"input_ids": np.array([[next_token]], dtype=np.int64)})[0]
            total_len = prompt_len + step
            feed = {
                "inputs_embeds": step_embeds,
                "attention_mask": np.ones((1, total_len), dtype=np.int64),
                "position_ids": np.full((3, 1, 1), total_len - 1, dtype=np.int64),
                "num_logits_to_keep": np.array(1, dtype=np.int64),
                **cur_state,
            }
            out_map = dict(zip(decoder_output_names, decoder_sess.run(decoder_output_names, feed)))
            logits = np.asarray(out_map["logits"], dtype=np.float32)[:, -1, :].ravel()
            next_token = int(np.argmax(logits))
            cur_state = _next_state(out_map)

        decoded = _clean_output(tokenizer.decode(generated, skip_special_tokens=True))
        return {
            "prompt_name": name,
            "input_tokens": prompt_len,
            "output_tokens": len(generated),
            "unique_tokens": len(set(generated)),
            "stopped_eos": stopped_eos,
            "latency_ms": round((time.perf_counter() - started) * 1000.0, 1),
            "word_count": len(decoded.split()),
            "text": decoded,
        }

    table_res = _run_prompt(
        "smoke_table",
        _format_user_prompt(
            reading_mode="detailed",
            block_kind="table",
            context={
                "document_title": "Northstar Cloud Pricing",
                "heading_path": ["Platform Pricing Plans"],
                "caption": "Monthly subscription tiers (USD, billed annually)",
                "preceding_text": "All plans include TLS encryption and automated backups.",
                "following_text": None,
            },
            raw_html=_SMOKE_TABLE_HTML,
        ),
    )
    math_res = _run_prompt(
        "smoke_math",
        _format_user_prompt(
            reading_mode="detailed",
            block_kind="math",
            context={
                "document_title": "Compound Interest",
                "heading_path": ["Financial Formulas"],
                "caption": None,
                "preceding_text": "The accumulated balance with periodic compounding is given by:",
                "following_text": None,
            },
            raw_html=_SMOKE_MATH_HTML,
        ),
    )

    if table_res["word_count"] < 20 or table_res["unique_tokens"] < 15:
        raise RuntimeError(f"Table smoke degenerate: {table_res}")
    if math_res["word_count"] < 6 or math_res["unique_tokens"] < 6:
        raise RuntimeError(f"Math smoke degenerate: {math_res}")
    for bad in ("<think", "</think", "**", "|", "`", "<table", "<td"):
        if bad in table_res["text"].lower() or bad in math_res["text"].lower():
            raise RuntimeError(f"Smoke output contains forbidden token {bad!r}")

    return {"table": table_res, "math": math_res}


def render_model_card_stub(
    *,
    repo_name: str,
    run_id: str,
    codename: str,
    seed: int,
    milestone: str,
    config_summary: str,
    onnx_mb: float,
    safetensors_mb: float,
) -> str:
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
        f"# domvox Qwen3.5-0.8B GRPO (`{repo_name}`)\n\n"
        f"Dual-format release (**BF16 `model.safetensors` ~{safetensors_mb} MB** + "
        f"**browser `q4` ONNX-OPT ~{onnx_mb} MB**) for layout-aware Read-Aloud narration of HTML tables "
        "and KaTeX/MathML formulas.\n\n"
        f"- **Run ID:** `{run_id}` (`{codename}`)\n"
        f"- **Random Seed:** `{seed}` (cryptographically drawn)\n"
        f"- **Milestone:** `{milestone}`\n"
        f"- **Config:** `{config_summary}`\n"
        "- **Base Model:** `Qwen/Qwen3.5-0.8B`\n\n"
        "Full comparative benchmark results (Epoch 1 vs Epoch 2 vs SFT vs Base vs Frontier) "
        "will be updated upon completion of the held-out `T-19` evaluation.\n"
    )


def export_dual_format_bundle(
    *,
    trained_weights_f32: dict[str, np.ndarray],
    export_dir: Path,
    base_model_dir: Path,
    opt_template_dir: Path,
    metadata: dict[str, Any],
    run_smoke: bool = True,
    block_size: int = DEFAULT_BLOCK_SIZE,
) -> dict[str, Any]:
    """Build complete dual-format bundle (BF16 model.safetensors + browser q4 ONNX-OPT)."""
    if len(trained_weights_f32) != EXPECTED_LINEAR_MATRIX_COUNT:
        raise RuntimeError(
            f"Expected {EXPECTED_LINEAR_MATRIX_COUNT} trained weight matrices, got {len(trained_weights_f32)}"
        )

    canonical_weights: dict[str, np.ndarray] = {}
    for k, arr in trained_weights_f32.items():
        base_key, _ = map_linear_key_to_base_and_onnx(k)
        canonical_weights[base_key] = np.asarray(arr, dtype=np.float32)

    base_safetensors = base_model_dir / "model.safetensors-00001-of-00001.safetensors"
    if not base_safetensors.is_file():
        base_safetensors = base_model_dir / "model.safetensors"
    if not base_safetensors.is_file():
        raise FileNotFoundError(f"Base safetensors file not found under {base_model_dir}")

    if export_dir.exists():
        shutil.rmtree(export_dir)
    out_onnx_dir = export_dir / "onnx"
    out_onnx_dir.mkdir(parents=True, exist_ok=True)

    # 1. Pre-transplant calibration gate on unmodified base weights vs OPT q4 template.
    ext_map = _read_external_tensor_map(opt_template_dir / "onnx" / "decoder_model_merged_q4.onnx")
    calibration: list[dict[str, Any]] = []
    with open(opt_template_dir / "onnx" / "decoder_model_merged_q4.onnx_data", "rb") as orig_fh:
        for base_key in _CALIBRATION_TARGETS:
            _, onnx_prefix = map_linear_key_to_base_and_onnx(base_key)
            w_base = _read_safetensors_f32(base_safetensors, base_key)
            orig_q = _read_slice_array(orig_fh, ext_map[f"{onnx_prefix}_quant"])
            orig_s = _read_slice_array(orig_fh, ext_map[f"{onnx_prefix}_scales"])
            orig_zp = _read_slice_array(orig_fh, ext_map[f"{onnx_prefix}_zp"])
            our_q, our_s, our_zp = quantize_weight_ort_q4(w_base, block_size=block_size)
            deq_ours = dequantize_weight_ort_q4(our_q, our_s, our_zp, w_base.shape[1], block_size=block_size)
            deq_orig = dequantize_weight_ort_q4(orig_q, orig_s, orig_zp, w_base.shape[1], block_size=block_size)
            cos_orig = cosine_similarity(deq_ours, deq_orig)
            cos_base = cosine_similarity(deq_ours, w_base)
            calibration.append(
                {
                    "onnx_prefix": onnx_prefix,
                    "cos_vs_opt_orig": round(cos_orig, 6),
                    "cos_vs_fp32_base": round(cos_base, 6),
                }
            )
            if cos_orig <= 0.999 or cos_base <= 0.99:
                raise RuntimeError(
                    f"Pre-transplant calibration FAILED for {onnx_prefix}: "
                    f"cos_vs_orig={cos_orig:.6f}, cos_vs_base={cos_base:.6f}"
                )

    # 2. Copy OPT q4 template and transplant all 150 trained matrices in-place.
    shutil.copy2(opt_template_dir / "onnx" / "embed_tokens_q4.onnx", out_onnx_dir / "embed_tokens_q4.onnx")
    shutil.copy2(opt_template_dir / "onnx" / "embed_tokens_q4.onnx_data", out_onnx_dir / "embed_tokens_q4.onnx_data")
    shutil.copy2(opt_template_dir / "onnx" / "decoder_model_merged_q4.onnx", out_onnx_dir / "decoder_model_merged_q4.onnx")
    dst_data_path = out_onnx_dir / "decoder_model_merged_q4.onnx_data"
    shutil.copy2(opt_template_dir / "onnx" / "decoder_model_merged_q4.onnx_data", dst_data_path)

    min_merged_cos = 1.0
    with open(dst_data_path, "r+b") as dst_fh:
        for base_key in sorted(canonical_weights):
            w_final = canonical_weights[base_key]
            _, onnx_prefix = map_linear_key_to_base_and_onnx(base_key)
            packed, scales, zp = quantize_weight_ort_q4(w_final, block_size=block_size)
            deq = dequantize_weight_ort_q4(packed, scales, zp, w_final.shape[1], block_size=block_size)
            cos_val = cosine_similarity(deq, w_final)
            if cos_val < min_merged_cos:
                min_merged_cos = cos_val
            if cos_val <= 0.985:
                raise RuntimeError(f"Quantized weight cosine too low for {onnx_prefix}: {cos_val:.6f}")

            for suffix, arr in (("_quant", packed), ("_scales", scales), ("_zp", zp)):
                init_name = f"{onnx_prefix}{suffix}"
                elem_type, dims, offset, length = ext_map[init_name]
                raw_bytes = np.ascontiguousarray(arr).tobytes()
                if list(arr.shape) != dims or len(raw_bytes) != length:
                    raise RuntimeError(
                        f"Shape/byte mismatch for {init_name}: {list(arr.shape)}/{len(raw_bytes)}B "
                        f"vs {dims}/{length}B (elem={elem_type})"
                    )
                dst_fh.seek(offset)
                dst_fh.write(raw_bytes)

    # 3. Write unified config.json, generation_config.json, tokenizer files & preprocessor configs.
    opt_cfg = json.loads((opt_template_dir / "config.json").read_text(encoding="utf-8"))
    dual_cfg = build_dual_format_config(opt_cfg)
    (export_dir / "config.json").write_text(json.dumps(dual_cfg, indent=2) + "\n", encoding="utf-8")

    gen_cfg = build_generation_config(json.loads((opt_template_dir / "generation_config.json").read_text(encoding="utf-8")))
    (export_dir / "generation_config.json").write_text(json.dumps(gen_cfg, indent=2) + "\n", encoding="utf-8")

    for name in (
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "vocab.json",
        "merges.txt",
        "special_tokens_map.json",
        "preprocessor_config.json",
        "video_preprocessor_config.json",
    ):
        for src_root in (opt_template_dir, base_model_dir):
            cand = src_root / name
            if cand.is_file():
                shutil.copy2(cand, export_dir / name)
                break

    # Embed chat_template inside tokenizer_config.json for Transformers.js v4 compatibility.
    tok_cfg_path = export_dir / "tokenizer_config.json"
    tpl_path = export_dir / "chat_template.jinja"
    if tok_cfg_path.is_file() and tpl_path.is_file():
        tok_cfg = json.loads(tok_cfg_path.read_text(encoding="utf-8"))
        tok_cfg["chat_template"] = tpl_path.read_text(encoding="utf-8")
        tok_cfg_path.write_text(json.dumps(tok_cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # 4. Write full BF16 model.safetensors (all 488 keys matching config.json).
    safetensors_info = _write_bf16_merged_safetensors(
        base_safetensors,
        canonical_weights,
        export_dir / "model.safetensors",
    )

    # 5. Check browser ONNX bundle size (excluding model.safetensors).
    onnx_bytes = sum(p.stat().st_size for p in out_onnx_dir.rglob("*") if p.is_file())
    tokenizer_bytes = (export_dir / "tokenizer.json").stat().st_size if (export_dir / "tokenizer.json").is_file() else 0
    browser_bytes = onnx_bytes + tokenizer_bytes
    if browser_bytes > MAX_ONNX_BUNDLE_BYTES:
        raise RuntimeError(f"Browser q4 ONNX bundle {browser_bytes / 1e6:.2f} MB exceeds 850 MB limit")

    # 6. Run end-to-end ORT CPU greedy smoke gate.
    smoke_res = run_ort_greedy_smoke(export_dir) if run_smoke else None

    onnx_mb = round(browser_bytes / 1_000_000, 2)
    manifest: dict[str, Any] = {
        **metadata,
        "base_model": DEFAULT_BASE_MODEL,
        "opt_template_repo": DEFAULT_OPT_TEMPLATE_REPO,
        "quantization": "q4",
        "transplanted_matrices": len(canonical_weights),
        "min_merged_cos_sim": round(min_merged_cos, 6),
        "calibration": calibration,
        "browser_onnx_bundle_mb": onnx_mb,
        "safetensors": safetensors_info,
        "smoke": smoke_res,
    }
    (export_dir / "training_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (export_dir / "README.md").write_text(
        render_model_card_stub(
            repo_name=str(metadata.get("repo_name", "domvox-grpo")),
            run_id=str(metadata.get("run_id", "unknown")),
            codename=str(metadata.get("codename", "unknown")),
            seed=int(metadata.get("seed", 0)),
            milestone=str(metadata.get("milestone", "unknown")),
            config_summary=str(metadata.get("config_summary", "")),
            onnx_mb=onnx_mb,
            safetensors_mb=float(safetensors_info["size_mb"]),
        ),
        encoding="utf-8",
    )
    return manifest


def scan_export_dir_for_secrets(export_dir: Path, token_value: str | None = None) -> list[str]:
    """Scan all non-weight text/JSON/markdown files in export_dir for secrets."""
    hits: list[str] = []
    tok_bytes = token_value.encode("utf-8") if token_value and len(token_value) > 8 else None
    for path in sorted(export_dir.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix in {".onnx", ".onnx_data", ".safetensors"}:
            continue
        data = path.read_bytes()
        if _SECRET_PATTERN.search(data) or _PRIVACY_BLOCK_PATTERN.search(data) or (tok_bytes and tok_bytes in data):
            hits.append(path.relative_to(export_dir).as_posix())
    return hits


def push_checkpoint_to_hub(
    *,
    export_dir: Path,
    repo_name: str,
    branch: str,
    commit_message: str,
    also_update_main: bool = False,
) -> dict[str, Any]:
    """Secret-scan and push a dual-format bundle to a PRIVATE HF Hub repo branch via HF_HUB_TOKEN."""
    from huggingface_hub import HfApi

    assert_repo_not_protected(repo_name)
    token = os.environ.get("HF_HUB_TOKEN", "").strip()
    if not token:
        raise ValueError("Required secret HF_HUB_TOKEN is missing or empty.")

    hits = scan_export_dir_for_secrets(export_dir, token_value=token)
    if hits:
        raise RuntimeError(f"Secret scan blocked upload; matches in: {hits}")

    api = HfApi(token=token)
    namespace = str(api.whoami().get("name", "")).strip()
    if not namespace:
        raise RuntimeError("Could not resolve HF Hub namespace from HF_HUB_TOKEN.")
    repo_id = f"{namespace}/{repo_name}"

    api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)
    # Refuse to push incremental checkpoints to an already-public repo by accident.
    if not api.model_info(repo_id, token=token).private:
        raise RuntimeError(f"Refusing incremental push: {repo_name} is already public.")

    api.create_branch(repo_id=repo_id, branch=branch, repo_type="model", exist_ok=True, token=token)
    commit_branch = api.upload_folder(
        folder_path=str(export_dir),
        repo_id=repo_id,
        repo_type="model",
        revision=branch,
        commit_message=commit_message,
        token=token,
    )
    main_oid: str | None = None
    if also_update_main and branch != "main":
        commit_main = api.upload_folder(
            folder_path=str(export_dir),
            repo_id=repo_id,
            repo_type="model",
            revision="main",
            commit_message=f"{commit_message} (promote to main)",
            token=token,
        )
        main_oid = str(commit_main.oid)[:12]
    return {
        "repo_name": repo_name,
        "branch": branch,
        "branch_commit": str(commit_branch.oid)[:12],
        "main_commit": main_oid,
    }
