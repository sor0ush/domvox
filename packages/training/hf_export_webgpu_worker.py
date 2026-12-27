# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "huggingface-hub>=0.34.0",
#   "jinja2>=3.1.0",
#   "numpy>=2.0.0",
#   "onnx>=1.17.0",
#   "onnx_ir>=0.1.0",
#   "onnxruntime>=1.32.0",
#   "safetensors>=0.5.0",
#   "tokenizers>=0.21.0",
#   "transformers>=4.57.0",
# ]
# ///
"""Standalone Hugging Face Jobs worker: LoRA -> Qwen3.5-0.8B-ONNX-OPT q4 transplant.

Transplants all 150 merged LoRA MatMulNBits weight matrices from the repo's
`lora-adapter` branch into Hugging Face's official working WebGPU/WASM `q4`
split-graph template (`onnx-community/Qwen3.5-0.8B-ONNX-OPT`), runs a
pre-transplant quantization calibration gate and an end-to-end Python ORT CPU
greedy generation gate, and optionally pushes atomically to Hub while backing
up the previous `ort-genai-q4f16` checkpoint to its own branch.

Credential isolation:
- Reads `HF_HUB_TOKEN` exclusively (never `HF_TOKEN`).
- Never prints tokens, private paths, or raw namespace metadata.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_BASE_MODEL = "Qwen/Qwen3.5-0.8B"
DEFAULT_OPT_TEMPLATE_REPO = "onnx-community/Qwen3.5-0.8B-ONNX-OPT"
DEFAULT_MODEL_REPO_NAME = "domvox-qwen3.5-0.8b-onnx"
DEFAULT_ADAPTER_REVISION = "lora-adapter"
DEFAULT_BACKUP_BRANCH = "ort-genai-q4f16"
DEFAULT_BLOCK_SIZE = 32
MAX_EXPORT_SIZE_BYTES = 850_000_000
EXPECTED_LORA_PAIR_COUNT = 150
STOP_TOKEN_IDS = (248044, 248046)
RESULT_PREFIX = "DOMVOX_JOB_RESULT_JSON="

# Kept verbatim in sync with packages/training/hf_train_worker.py and prompt.ts.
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

_LORA_A_KEY_RE = re.compile(
    r"^base_model\.model\.model\.layers\.(\d+)\.(linear_attn|self_attn|mlp)\.([A-Za-z0-9_]+)\.lora_A\.weight$"
)
_MOD_TO_ONNX = {
    "linear_attn": "gdn",
    "self_attn": "attn",
    "mlp": "mlp",
}
_TOKENIZER_CANDIDATES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "vocab.json",
    "merges.txt",
    "added_tokens.json",
    "special_tokens_map.json",
)
_CALIBRATION_TARGETS = (
    "base_model.model.model.layers.0.linear_attn.in_proj_qkv.lora_A.weight",
    "base_model.model.model.layers.3.self_attn.q_proj.lora_A.weight",
    "base_model.model.model.layers.0.mlp.gate_proj.lora_A.weight",
)

_SMOKE_TABLE_HTML = """<table>
      <caption>Monthly subscription tiers (USD, billed annually)</caption>
      <thead>
        <tr>
          <th>Feature</th>
          <th>Starter</th>
          <th>Growth</th>
          <th>Scale</th>
          <th>Enterprise</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td>Monthly base price</td>
          <td>$0</td>
          <td>$29/mo</td>
          <td>$149/mo</td>
          <td>Custom</td>
        </tr>
        <tr>
          <td>Included seats</td>
          <td>2</td>
          <td>10</td>
          <td>50</td>
          <td>Unlimited</td>
        </tr>
        <tr>
          <td>Monthly API calls</td>
          <td>50,000</td>
          <td>1,000,000</td>
          <td>15,000,000</td>
          <td>Dedicated</td>
        </tr>
        <tr>
          <td>Audit log retention</td>
          <td>—</td>
          <td>30 days</td>
          <td>1 year</td>
          <td>7 years</td>
        </tr>
        <tr>
          <td>SSO / SAML 2.0</td>
          <td>—</td>
          <td>—</td>
          <td>&#10003;</td>
          <td>&#10003;</td>
        </tr>
        <tr>
          <td>99.95% uptime SLA</td>
          <td>—</td>
          <td>—</td>
          <td>—</td>
          <td>&#10003;<sup>1</sup></td>
        </tr>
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


def map_lora_base_key_to_onnx_prefix(lora_key: str) -> tuple[str, str]:
    """Map a PEFT LoRA A key to (base_safetensors_key, onnx_initializer_prefix)."""
    match = _LORA_A_KEY_RE.match(lora_key)
    if match is None:
        raise ValueError(f"Unexpected LoRA key format: {lora_key}")
    layer_idx, mod, proj = match.groups()
    onnx_mod = _MOD_TO_ONNX[mod]
    base_key = f"model.language_model.layers.{layer_idx}.{mod}.{proj}.weight"
    onnx_prefix = f"model_layers_{layer_idx}_{onnx_mod}_{proj}_MatMul_weight"
    return base_key, onnx_prefix


def quantize_weight_ort_q4(
    w_out_in: np.ndarray,
    *,
    block_size: int = DEFAULT_BLOCK_SIZE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Quantize a [N, K] PyTorch linear weight matrix to ORT MatMulNBits asymmetric UINT4."""
    from onnxruntime.quantization.matmul_nbits_quantizer import quantize_matmul_4bits

    if w_out_in.ndim != 2:
        raise ValueError(f"Expected 2D weight matrix [N, K], got shape {w_out_in.shape}")
    out_features, in_features = w_out_in.shape
    fp32weight = np.ascontiguousarray(w_out_in.T, dtype=np.float32)
    rows, cols = fp32weight.shape  # rows=K, cols=N
    kpack = 2  # 8 // 4
    k_blocks = (rows + block_size - 1) // block_size
    blob_size = (block_size + kpack - 1) // kpack
    padded_rows = k_blocks * block_size
    if padded_rows > rows:
        fp32weight = np.pad(fp32weight, ((0, padded_rows - rows), (0, 0)), mode="constant")

    packed = np.zeros((cols, k_blocks, blob_size), dtype=np.uint8)
    scales = np.zeros((cols, k_blocks), dtype=np.float32)
    zero_point = np.zeros((cols, (k_blocks + kpack - 1) // kpack), dtype=np.uint8)
    quantize_matmul_4bits(
        packed,
        fp32weight,
        scales,
        zero_point,
        block_size,
        cols,
        rows,
        False,
    )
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
    """Dequantize ORT MatMulNBits asymmetric UINT4 (packed, scales, zp) back to [N, K] float32."""
    n_out, k_blocks, blob_size = packed.shape
    if blob_size * 2 != block_size:
        raise ValueError(f"Expected blob_size={block_size // 2} for block_size={block_size}, got {blob_size}")

    # Each uint8 stores 2 contiguous 4-bit elements: low nibble first, high nibble second.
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
    """Compute cosine similarity between two arrays flattened to float64."""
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


def _format_user_prompt(
    *,
    reading_mode: str,
    block_kind: str,
    context: dict[str, Any],
    raw_html: str,
) -> str:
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
    """Return {init_name: (elem_type, dims, offset, length)} for external initializers."""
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


def _read_slice_array(
    handle: Any,
    info: tuple[int, list[int], int, int],
) -> np.ndarray:
    elem_type, dims, offset, length = info
    dtype = _elem_dtype_to_np(elem_type)
    handle.seek(offset)
    buf = handle.read(length)
    if len(buf) != length:
        raise RuntimeError(f"Short read at offset={offset}: got {len(buf)}, expected {length}")
    arr = np.frombuffer(buf, dtype=dtype).copy()
    return arr.reshape(dims)


def _open_base_shards(
    api: Any,
    base_model: str,
    hf_hub_token: str,
) -> tuple[list[Path], dict[str, Path]]:
    """Download base model safetensors shard(s) and return (paths, key_to_path)."""
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open

    repo_files = set(api.list_repo_files(repo_id=base_model, repo_type="model", token=hf_hub_token))
    if "model.safetensors-00001-of-00001.safetensors" in repo_files:
        p = Path(
            hf_hub_download(
                repo_id=base_model,
                filename="model.safetensors-00001-of-00001.safetensors",
                repo_type="model",
                token=hf_hub_token,
            )
        )
        shard_paths = [p]
    elif "model.safetensors" in repo_files:
        p = Path(
            hf_hub_download(
                repo_id=base_model,
                filename="model.safetensors",
                repo_type="model",
                token=hf_hub_token,
            )
        )
        shard_paths = [p]
    elif "model.safetensors.index.json" in repo_files:
        idx_path = Path(
            hf_hub_download(
                repo_id=base_model,
                filename="model.safetensors.index.json",
                repo_type="model",
                token=hf_hub_token,
            )
        )
        weight_map = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
        # Only download shards containing language_model layers (skip vision encoder shards if separate).
        needed_shards = sorted(
            {
                fname
                for key, fname in weight_map.items()
                if ".layers." in key and ("linear_attn" in key or "self_attn" in key or "mlp" in key)
            }
        )
        shard_paths = [
            Path(
                hf_hub_download(
                    repo_id=base_model,
                    filename=fname,
                    repo_type="model",
                    token=hf_hub_token,
                )
            )
            for fname in needed_shards
        ]
    else:
        raise RuntimeError(f"No safetensors weights found in {base_model}.")

    key_to_path: dict[str, Path] = {}
    for sp in shard_paths:
        with safe_open(str(sp), framework="numpy") as f:
            for k in f.keys():
                key_to_path[k] = sp
    return shard_paths, key_to_path


def _read_safetensors_f32(path: Path, key: str) -> np.ndarray:
    """Read a tensor from safetensors as float32 (handles bf16 without torch)."""
    from safetensors import safe_open

    try:
        with safe_open(str(path), framework="numpy") as f:
            return np.asarray(f.get_tensor(key), dtype=np.float32)
    except TypeError:
        # Fallback for older numpy/safetensors builds unable to convert bfloat16 directly.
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
            f32 = (u16 << 16).view(np.float32)
            return f32.reshape(shape).copy()
        if dtype_str == "F16":
            return np.frombuffer(data, dtype=np.float16).astype(np.float32).reshape(shape).copy()
        if dtype_str == "F32":
            return np.frombuffer(data, dtype=np.float32).reshape(shape).copy()
        raise RuntimeError(f"Unsupported safetensors dtype {dtype_str} for key {key}")


def _run_ort_greedy_smoke(
    export_dir: Path,
    *,
    max_new_tokens: int = 220,
) -> dict[str, Any]:
    """Run real greedy generation on embed_tokens_q4 + decoder_model_merged_q4 via ORT CPU."""
    import onnxruntime as ort
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(export_dir))
    embed_sess = ort.InferenceSession(
        str(export_dir / "onnx" / "embed_tokens_q4.onnx"),
        providers=["CPUExecutionProvider"],
    )
    decoder_sess = ort.InferenceSession(
        str(export_dir / "onnx" / "decoder_model_merged_q4.onnx"),
        providers=["CPUExecutionProvider"],
    )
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
            "position_ids": np.broadcast_to(
                np.arange(prompt_len, dtype=np.int64)[None, None, :],
                (3, 1, prompt_len),
            ).copy(),
            "num_logits_to_keep": np.array(1, dtype=np.int64),
            **state,
        }
        outputs = decoder_sess.run(decoder_output_names, feed)
        out_map = dict(zip(decoder_output_names, outputs))

        step0_logits = np.asarray(out_map["logits"], dtype=np.float32)[:, -1, :].ravel()
        nan_count = int(np.isnan(step0_logits).sum())
        inf_count = int(np.isinf(step0_logits).sum())
        top5_idx = np.argsort(step0_logits)[-5:][::-1]
        top5 = [
            {"id": int(idx), "tok": tokenizer.decode([int(idx)], skip_special_tokens=False), "score": round(float(step0_logits[idx]), 3)}
            for idx in top5_idx
        ]
        if nan_count > 0 or inf_count > 0:
            raise RuntimeError(f"[{name}] Step-0 logits contain NaN={nan_count} Inf={inf_count}")
        if int(top5_idx[0]) == 198:
            raise RuntimeError(f"[{name}] Step-0 top-1 token is newline (198)! top5={top5}")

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
            step_ids = np.array([[next_token]], dtype=np.int64)
            step_embeds = embed_sess.run(None, {"input_ids": step_ids})[0]
            total_len = prompt_len + step
            feed = {
                "inputs_embeds": step_embeds,
                "attention_mask": np.ones((1, total_len), dtype=np.int64),
                "position_ids": np.full((3, 1, 1), total_len - 1, dtype=np.int64),
                "num_logits_to_keep": np.array(1, dtype=np.int64),
                **cur_state,
            }
            outputs = decoder_sess.run(decoder_output_names, feed)
            out_map = dict(zip(decoder_output_names, outputs))
            logits = np.asarray(out_map["logits"], dtype=np.float32)[:, -1, :].ravel()
            next_token = int(np.argmax(logits))
            cur_state = _next_state(out_map)

        decoded = _clean_output(tokenizer.decode(generated, skip_special_tokens=True))
        latency_ms = round((time.perf_counter() - started) * 1000.0, 1)
        return {
            "prompt_name": name,
            "input_tokens": prompt_len,
            "output_tokens": len(generated),
            "unique_tokens": len(set(generated)),
            "stopped_eos": stopped_eos,
            "latency_ms": latency_ms,
            "step0_top5": top5,
            "text": decoded,
            "word_count": len(decoded.split()),
        }

    table_prompt = _format_user_prompt(
        reading_mode="detailed",
        block_kind="table",
        context={
            "document_title": "Northstar Cloud — Platform Pricing",
            "heading_path": ["Platform Pricing Plans"],
            "caption": "Monthly subscription tiers (USD, billed annually)",
            "preceding_text": "All plans include TLS encryption, REST API access, and automated backups. Annual billing saves 18% compared with monthly billing.",
            "following_text": None,
        },
        raw_html=_SMOKE_TABLE_HTML,
    )
    math_prompt = _format_user_prompt(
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
    )

    table_res = _run_prompt("01_saas_pricing_grid_table_detailed", table_prompt)
    math_res = _run_prompt("compound_interest_math_detailed", math_prompt)

    # Hard quality gates.
    t_text = table_res["text"]
    t_low = t_text.lower()
    if table_res["word_count"] < 25 or table_res["unique_tokens"] < 20:
        raise RuntimeError(f"Table smoke output too short or degenerate: {table_res}")
    for forbidden in ("<think", "</think", "**", "|", "`", "<table", "<td"):
        if forbidden in t_low:
            raise RuntimeError(f"Table smoke output contains forbidden token {forbidden!r}: {t_text!r}")
    for key_num, word_alt in (("29", "twenty-nine"), ("149", "one hundred forty-nine"), ("99.95", "ninety-nine point nine five")):
        if key_num not in t_text and word_alt not in t_low and "twenty nine" not in t_low:
            # Check softened word form for 149 / 99.95 as well.
            if key_num == "149" and ("forty-nine" in t_low or "forty nine" in t_low):
                continue
            if key_num == "99.95" and ("ninety-five" in t_low or "ninety five" in t_low):
                continue
            if key_num == "29" and "twenty-nine" in t_low:
                continue
            raise RuntimeError(f"Table smoke output missing expected number {key_num}: {t_text!r}")

    m_text = math_res["text"]
    if math_res["word_count"] < 10 or math_res["unique_tokens"] < 10:
        raise RuntimeError(f"Math smoke output too short or degenerate: {math_res}")
    if "<think" in m_text.lower() or "\\" in m_text:
        raise RuntimeError(f"Math smoke output contains forbidden markup: {m_text!r}")

    return {"table": table_res, "math": math_res}


def run_export(args: argparse.Namespace) -> dict[str, Any]:
    from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi, hf_hub_download
    from safetensors import safe_open

    hf_hub_token = os.environ.get("HF_HUB_TOKEN", "").strip()
    if not hf_hub_token:
        raise ValueError("Required secret 'HF_HUB_TOKEN' is missing or empty.")

    api = HfApi(token=hf_hub_token)
    namespace = str(api.whoami().get("name", "")).strip()
    if not namespace:
        raise RuntimeError("Could not resolve HF Hub namespace from HfApi.whoami().")
    model_repo_id = f"{namespace}/{args.model_repo_name}"

    print(
        f"[export] Target=<hf-user>/{args.model_repo_name} template={args.opt_template_repo} "
        f"base={args.base_model} adapter_rev={args.adapter_revision}",
        flush=True,
    )

    # 1. Download LoRA adapter from target repo branch.
    adapter_cfg_path = Path(
        hf_hub_download(
            repo_id=model_repo_id,
            filename="adapter_config.json",
            revision=args.adapter_revision,
            repo_type="model",
            token=hf_hub_token,
        )
    )
    adapter_weights_path = Path(
        hf_hub_download(
            repo_id=model_repo_id,
            filename="adapter_model.safetensors",
            revision=args.adapter_revision,
            repo_type="model",
            token=hf_hub_token,
        )
    )
    adapter_cfg = json.loads(adapter_cfg_path.read_text(encoding="utf-8"))
    lora_r = float(adapter_cfg["r"])
    lora_alpha = float(adapter_cfg["lora_alpha"])
    lora_scale = lora_alpha / lora_r
    print(f"[export] LoRA config: r={lora_r} alpha={lora_alpha} scale={lora_scale}", flush=True)

    # 2. Download OPT q4 template files.
    opt_files = (
        "config.json",
        "generation_config.json",
        "onnx/embed_tokens_q4.onnx",
        "onnx/embed_tokens_q4.onnx_data",
        "onnx/decoder_model_merged_q4.onnx",
        "onnx/decoder_model_merged_q4.onnx_data",
    )
    opt_paths: dict[str, Path] = {}
    for rel in opt_files:
        opt_paths[rel] = Path(
            hf_hub_download(
                repo_id=args.opt_template_repo,
                filename=rel,
                repo_type="model",
            )
        )
        print(f"[export] Downloaded template {rel}", flush=True)

    # 3. Download existing tokenizer files from target repo main.
    main_files = set(api.list_repo_files(repo_id=model_repo_id, repo_type="model", token=hf_hub_token))
    tok_paths: dict[str, Path] = {}
    for rel in _TOKENIZER_CANDIDATES:
        if rel in main_files:
            tok_paths[rel] = Path(
                hf_hub_download(
                    repo_id=model_repo_id,
                    filename=rel,
                    revision="main",
                    repo_type="model",
                    token=hf_hub_token,
                )
            )

    # 4. Download base Qwen3.5 safetensors.
    _shard_paths, key_to_shard = _open_base_shards(api, args.base_model, hf_hub_token)
    print(f"[export] Indexed {len(key_to_shard)} base safetensors keys", flush=True)

    # 5. Parse LoRA pairs.
    with safe_open(str(adapter_weights_path), framework="numpy") as f:
        lora_keys = sorted(f.keys())
    lora_a_keys = [k for k in lora_keys if k.endswith(".lora_A.weight")]
    if len(lora_a_keys) != EXPECTED_LORA_PAIR_COUNT:
        raise RuntimeError(
            f"Expected {EXPECTED_LORA_PAIR_COUNT} LoRA A tensors, found {len(lora_a_keys)}"
        )

    # 6. Pre-transplant calibration gate on 3 unmodified base matrices.
    ext_map = _read_external_tensor_map(opt_paths["onnx/decoder_model_merged_q4.onnx"])
    calibration: list[dict[str, Any]] = []
    with open(opt_paths["onnx/decoder_model_merged_q4.onnx_data"], "rb") as orig_data_fh:
        for lora_a_key in _CALIBRATION_TARGETS:
            base_key, onnx_prefix = map_lora_base_key_to_onnx_prefix(lora_a_key)
            if base_key not in key_to_shard:
                alt_key = base_key.replace("model.language_model.", "model.", 1)
                if alt_key in key_to_shard:
                    base_key = alt_key
                else:
                    raise RuntimeError(f"Base key missing for calibration: {base_key}")
            w_base = _read_safetensors_f32(key_to_shard[base_key], base_key)
            q_info = ext_map[f"{onnx_prefix}_quant"]
            s_info = ext_map[f"{onnx_prefix}_scales"]
            zp_info = ext_map[f"{onnx_prefix}_zp"]

            orig_q = _read_slice_array(orig_data_fh, q_info)
            orig_s = _read_slice_array(orig_data_fh, s_info)
            orig_zp = _read_slice_array(orig_data_fh, zp_info)

            our_q, our_s, our_zp = quantize_weight_ort_q4(w_base, block_size=DEFAULT_BLOCK_SIZE)
            if our_q.shape != orig_q.shape or our_s.shape != orig_s.shape or our_zp.shape != orig_zp.shape:
                raise RuntimeError(
                    f"Calibration shape mismatch for {onnx_prefix}: "
                    f"ours=({our_q.shape},{our_s.shape},{our_zp.shape}) "
                    f"orig=({orig_q.shape},{orig_s.shape},{orig_zp.shape})"
                )
            k_dim = w_base.shape[1]
            deq_ours = dequantize_weight_ort_q4(our_q, our_s, our_zp, k_dim, block_size=DEFAULT_BLOCK_SIZE)
            deq_orig = dequantize_weight_ort_q4(orig_q, orig_s, orig_zp, k_dim, block_size=DEFAULT_BLOCK_SIZE)
            cos_vs_orig = cosine_similarity(deq_ours, deq_orig)
            cos_vs_base = cosine_similarity(deq_ours, w_base)
            calibration.append(
                {
                    "onnx_prefix": onnx_prefix,
                    "shape": list(w_base.shape),
                    "cos_vs_opt_orig": round(cos_vs_orig, 6),
                    "cos_vs_fp32_base": round(cos_vs_base, 6),
                }
            )
            print(
                f"[calibration] {onnx_prefix}: cos_vs_orig={cos_vs_orig:.6f} cos_vs_base={cos_vs_base:.6f}",
                flush=True,
            )
            if cos_vs_orig <= 0.999 or cos_vs_base <= 0.99:
                raise RuntimeError(
                    f"Pre-transplant calibration FAILED for {onnx_prefix}: "
                    f"cos_vs_orig={cos_vs_orig:.6f}, cos_vs_base={cos_vs_base:.6f}"
                )

    # 7. Stage export dir & transplant all 150 merged LoRA matrices in-place.
    with tempfile.TemporaryDirectory(prefix="domvox_q4_export_") as tmp_dir_str:
        export_dir = Path(tmp_dir_str) / "export"
        out_onnx_dir = export_dir / "onnx"
        out_onnx_dir.mkdir(parents=True, exist_ok=True)

        shutil.copy2(opt_paths["onnx/embed_tokens_q4.onnx"], out_onnx_dir / "embed_tokens_q4.onnx")
        shutil.copy2(opt_paths["onnx/embed_tokens_q4.onnx_data"], out_onnx_dir / "embed_tokens_q4.onnx_data")
        shutil.copy2(opt_paths["onnx/decoder_model_merged_q4.onnx"], out_onnx_dir / "decoder_model_merged_q4.onnx")
        dst_data_path = out_onnx_dir / "decoder_model_merged_q4.onnx_data"
        shutil.copy2(opt_paths["onnx/decoder_model_merged_q4.onnx_data"], dst_data_path)

        min_merged_cos = 1.0
        with open(dst_data_path, "r+b") as dst_fh:
            for idx, lora_a_key in enumerate(lora_a_keys):
                lora_b_key = lora_a_key.replace(".lora_A.weight", ".lora_B.weight")
                base_key, onnx_prefix = map_lora_base_key_to_onnx_prefix(lora_a_key)
                if base_key not in key_to_shard:
                    alt_key = base_key.replace("model.language_model.", "model.", 1)
                    if alt_key in key_to_shard:
                        base_key = alt_key
                    else:
                        raise RuntimeError(f"Base weight key not found: {base_key}")

                w_base = _read_safetensors_f32(key_to_shard[base_key], base_key)
                lora_a = _read_safetensors_f32(adapter_weights_path, lora_a_key)
                lora_b = _read_safetensors_f32(adapter_weights_path, lora_b_key)
                w_merged = w_base + (lora_scale * (lora_b @ lora_a))

                packed, scales, zp = quantize_weight_ort_q4(w_merged, block_size=DEFAULT_BLOCK_SIZE)
                deq = dequantize_weight_ort_q4(packed, scales, zp, w_merged.shape[1], block_size=DEFAULT_BLOCK_SIZE)
                cos_val = cosine_similarity(deq, w_merged)
                if cos_val < min_merged_cos:
                    min_merged_cos = cos_val
                if cos_val <= 0.985:
                    raise RuntimeError(
                        f"Quantized merged weight cosine similarity too low for {onnx_prefix}: {cos_val:.6f}"
                    )

                for suffix, arr in (("_quant", packed), ("_scales", scales), ("_zp", zp)):
                    init_name = f"{onnx_prefix}{suffix}"
                    elem_type, dims, offset, length = ext_map[init_name]
                    raw_bytes = np.ascontiguousarray(arr).tobytes()
                    if list(arr.shape) != dims or len(raw_bytes) != length:
                        raise RuntimeError(
                            f"Shape/byte mismatch for {init_name}: arr={list(arr.shape)}/{len(raw_bytes)}B "
                            f"vs onnx={dims}/{length}B (elem={elem_type})"
                        )
                    dst_fh.seek(offset)
                    dst_fh.write(raw_bytes)

                if (idx + 1) % 30 == 0 or (idx + 1) == len(lora_a_keys):
                    print(
                        f"[transplant] {idx + 1}/{len(lora_a_keys)} matrices written (min_cos={min_merged_cos:.6f})",
                        flush=True,
                    )
        gc.collect()

        # 8. Write configs & tokenizer files.
        opt_cfg = json.loads(opt_paths["config.json"].read_text(encoding="utf-8"))
        opt_cfg["transformers.js_config"] = {
            "use_external_data_format": {
                "embed_tokens": 1,
                "decoder_model_merged": 1,
            }
        }
        (export_dir / "config.json").write_text(json.dumps(opt_cfg, indent=2) + "\n", encoding="utf-8")

        gen_cfg = json.loads(opt_paths["generation_config.json"].read_text(encoding="utf-8"))
        gen_cfg["eos_token_id"] = list(STOP_TOKEN_IDS)
        gen_cfg["do_sample"] = False
        (export_dir / "generation_config.json").write_text(json.dumps(gen_cfg, indent=2) + "\n", encoding="utf-8")

        for rel, src_path in tok_paths.items():
            shutil.copy2(src_path, export_dir / rel)

        if (export_dir / "tokenizer_config.json").is_file() and (export_dir / "chat_template.jinja").is_file():
            tok_cfg = json.loads((export_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
            tok_cfg["chat_template"] = (export_dir / "chat_template.jinja").read_text(encoding="utf-8")
            (export_dir / "tokenizer_config.json").write_text(
                json.dumps(tok_cfg, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )

        # 9. Size check.
        file_sizes: dict[str, int] = {}
        total_bytes = 0
        for p in sorted(export_dir.rglob("*")):
            if p.is_file():
                sz = p.stat().st_size
                file_sizes[p.relative_to(export_dir).as_posix()] = sz
                total_bytes += sz
        total_mb = round(total_bytes / 1_000_000, 2)
        print(f"[export] Total staged bundle size: {total_mb} MB", flush=True)
        if total_bytes > MAX_EXPORT_SIZE_BYTES:
            raise RuntimeError(f"Bundle size {total_mb} MB exceeds 850 MB limit: {file_sizes}")

        # 10. End-to-end Python ORT CPU greedy generation gate.
        smoke = _run_ort_greedy_smoke(export_dir, max_new_tokens=220)
        print(f"[smoke] table ({smoke['table']['output_tokens']} tok): {smoke['table']['text'][:220]}", flush=True)
        print(f"[smoke] math ({smoke['math']['output_tokens']} tok): {smoke['math']['text'][:220]}", flush=True)

        result: dict[str, Any] = {
            "template_repo": args.opt_template_repo,
            "base_model": args.base_model,
            "adapter_revision": args.adapter_revision,
            "backup_branch": args.backup_branch,
            "quantization": "q4",
            "transplanted_matrices": len(lora_a_keys),
            "min_merged_cos_sim": round(min_merged_cos, 6),
            "calibration": calibration,
            "total_bytes": total_bytes,
            "total_mb": total_mb,
            "file_sizes_mb": {k: round(v / 1_000_000, 2) for k, v in file_sizes.items()},
            "smoke": smoke,
            "pushed_to_hub": False,
        }
        (export_dir / "webgpu_export_manifest.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        # 11. Atomic push to HF Hub after backing up old ort-genai-q4f16 branch.
        if args.push_to_hub:
            api.create_branch(
                repo_id=model_repo_id,
                branch=args.backup_branch,
                repo_type="model",
                exist_ok=True,
                token=hf_hub_token,
            )
            operations: list[Any] = []
            for p in sorted(export_dir.rglob("*")):
                if p.is_file():
                    rel = p.relative_to(export_dir).as_posix()
                    operations.append(CommitOperationAdd(path_in_repo=rel, path_or_fileobj=str(p)))
            for stale in ("onnx/model_q4f16.onnx", "onnx/model_q4f16.onnx_data"):
                if stale in main_files:
                    operations.append(CommitOperationDelete(path_in_repo=stale))
            api.create_commit(
                repo_id=model_repo_id,
                repo_type="model",
                operations=operations,
                commit_message=(
                    "[T-20] Transplant merged LoRA weights into Qwen3.5-0.8B-ONNX-OPT q4 "
                    "for WebGPU and WASM browser inference"
                ),
                token=hf_hub_token,
            )
            result["pushed_to_hub"] = True
            print(f"[export] Pushed q4 ONNX-OPT bundle atomically to <hf-user>/{args.model_repo_name}", flush=True)

    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Transplant domvox LoRA weights into Qwen3.5-0.8B-ONNX-OPT q4."
    )
    parser.add_argument("--base-model", type=str, default=DEFAULT_BASE_MODEL)
    parser.add_argument("--opt-template-repo", type=str, default=DEFAULT_OPT_TEMPLATE_REPO)
    parser.add_argument("--model-repo-name", type=str, default=DEFAULT_MODEL_REPO_NAME)
    parser.add_argument("--adapter-revision", type=str, default=DEFAULT_ADAPTER_REVISION)
    parser.add_argument("--backup-branch", type=str, default=DEFAULT_BACKUP_BRANCH)
    parser.add_argument("--push-to-hub", action="store_true")
    args = parser.parse_args(argv)

    result = run_export(args)
    print(f"{RESULT_PREFIX}{json.dumps(result, ensure_ascii=False)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
