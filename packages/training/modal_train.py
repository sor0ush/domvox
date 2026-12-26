"""Modal LoRA SFT/GRPO training and 4-bit ONNX export app for domvox.

Default student model: Qwen/Qwen3.5-0.8B (text-only backbone via AutoModelForCausalLM).
Credential isolation:
- Uses HF_HUB_TOKEN exclusively via Modal Secret (never HF_TOKEN, never .env upload).
- Strips HF_TOKEN, TEACHER_API_KEY, OPENAI_API_KEY, and JUDGE_API_KEY from subprocesses.
"""

from __future__ import annotations

import gc
import inspect
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import modal

if modal.is_local():
    _REPO_ROOT = str(Path(__file__).resolve().parents[2])
    if _REPO_ROOT not in sys.path:
        sys.path.insert(0, _REPO_ROOT)

from contracts.schema import BlockKind, DatasetExportRow, ReadingMode
from packages.eval_pipeline.verifiers import (
    compute_grpo_reward,
    run_deterministic_verifiers,
    score_length_budget,
    score_numeric_parity,
    score_tts_hygiene,
)

APP_NAME = "domvox-training"
VOLUME_NAME = "domvox-vol"
VOLUME_MOUNT_PATH = "/vol"
HF_CACHE_DIR = f"{VOLUME_MOUNT_PATH}/hf-cache"
CHECKPOINTS_DIR = f"{VOLUME_MOUNT_PATH}/checkpoints"
EXPORTS_DIR = f"{VOLUME_MOUNT_PATH}/exports"
TRACKIO_DIR = f"{VOLUME_MOUNT_PATH}/trackio"

DEFAULT_BASE_MODEL = "Qwen/Qwen3.5-0.8B"
DEFAULT_TIMEOUT_SECONDS = 1800
DEFAULT_TRAIN_GPU = "L4"
DRY_RUN_GPU = "L4"
DRY_RUN_NUM_ROWS = 10
DRY_RUN_MAX_STEPS = 2
MAX_EXPORT_SIZE_MB = 850
MAX_EXPORT_SIZE_BYTES = MAX_EXPORT_SIZE_MB * 1_000_000
DEFAULT_QUANTIZATION = "q4f16"
DEFAULT_QUANT_BLOCK_SIZE = 32
DEFAULT_TRACKIO_PROJECT = "domvox-student"
HF_HUB_SECRET_NAME = os.environ.get("DOMVOX_MODAL_HF_SECRET", "domvox-hf-hub")

VALID_MODES = ("sft", "grpo", "sft+grpo")
VALID_QUANTIZATIONS = ("q4f16", "q4")
GRPO_REWARD_WEIGHTS = (0.55, 0.30, 0.15)

# Covers Qwen3.5 hybrid full attention, Gated DeltaNet linear attention, and SwiGLU MLP.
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
_TBODY_TR_RE = re.compile(r"<tr\b", re.IGNORECASE)
_TBODY_RE = re.compile(r"<tbody>(.*?)</tbody>", re.DOTALL | re.IGNORECASE)
_GENAI_CACHE_NAME_RE = re.compile(r"^(past|present)\.(\d+)\.(conv|recurrent)$")

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)
hf_hub_secret = modal.Secret.from_name(HF_HUB_SECRET_NAME, required_keys=["HF_HUB_TOKEN"])

training_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "torch>=2.6.0",
        "transformers>=5.2.0",
        "trl>=0.16.0",
        "peft>=0.15.0",
        "accelerate>=1.4.0",
        "datasets>=3.4.0",
        "huggingface-hub>=0.30.0",
        "safetensors>=0.5.0",
        "sentencepiece>=0.2.0",
        "protobuf>=4.25.0",
        "trackio>=0.47.1",
        "mlflow>=3.19.0",
        "pydantic>=2.10.0",
        "onnx>=1.17.0",
        "onnx-ir>=0.1.0",
        "onnxscript>=0.2.0",
        "onnxruntime>=1.32.0",
        "onnxruntime-genai>=0.20.0",
    )
    .env(
        {
            "HF_HOME": HF_CACHE_DIR,
            "HF_HUB_CACHE": f"{HF_CACHE_DIR}/hub",
            "TRACKIO_DIR": TRACKIO_DIR,
            "TOKENIZERS_PARALLELISM": "false",
            "MLFLOW_DISABLE_AGENT_HINT": "1",
            "LOGNAME": "domvox",
        }
    )
    .add_local_python_source("contracts", "packages")
)


def _get_hf_hub_token(*, required: bool = False) -> str | None:
    """Read HF_HUB_TOKEN exclusively (never reads global HF_TOKEN)."""
    token = os.environ.get("HF_HUB_TOKEN", "").strip()
    if required and not token:
        raise ValueError(
            "Required secret HF_HUB_TOKEN is missing or empty. "
            "Configure the Modal secret before running Hub-authenticated steps."
        )
    return token or None


def _build_sanitized_subprocess_env() -> dict[str, str]:
    """Build subprocess env with inference keys and HF_TOKEN explicitly removed."""
    env = dict(os.environ)
    for key in _BLOCKED_SUBPROCESS_ENV_KEYS:
        env.pop(key, None)
    env["HF_HOME"] = HF_CACHE_DIR
    env["HF_HUB_CACHE"] = f"{HF_CACHE_DIR}/hub"
    env["TRACKIO_DIR"] = TRACKIO_DIR
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["LOGNAME"] = "domvox"
    env["MLFLOW_DISABLE_AGENT_HINT"] = "1"
    return env


def _infer_row_count(raw_html: str, block_kind: str) -> int | None:
    if block_kind != "table":
        return None
    tbody = _TBODY_RE.search(raw_html)
    if tbody is not None:
        count = len(_TBODY_TR_RE.findall(tbody.group(1)))
        return count if count > 0 else None
    all_rows = len(_TBODY_TR_RE.findall(raw_html))
    return max(0, all_rows - 1) if all_rows > 0 else None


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
    """Build chat messages for 1-pass student SFT or GRPO generation."""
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


def _make_dry_run_row(
    *,
    index: int,
    doc_id: str,
    block_kind: BlockKind,
    reading_mode: ReadingMode,
    document_title: str,
    heading_path: list[str],
    caption: str | None,
    raw_html: str,
    plain_text: str,
    chosen_spoken_text: str,
) -> dict[str, Any]:
    row_count = _infer_row_count(raw_html, block_kind)
    checks = run_deterministic_verifiers(
        raw_html,
        chosen_spoken_text,
        reading_mode=reading_mode,
        kind=block_kind,
        row_count=row_count,
    )
    if not checks.all_passed:
        raise ValueError(
            f"Synthetic dry-run row {index} ({doc_id}) failed deterministic verifiers: "
            f"{checks.model_dump()}"
        )
    row = DatasetExportRow(
        row_id=f"dry-row-{index:03d}",
        split="train",
        doc_id=doc_id,
        segment_id=f"{doc_id}-seg-001",
        block_kind=block_kind,
        reading_mode=reading_mode,
        surrounding_context={
            "document_title": document_title,
            "heading_path": heading_path,
            "preceding_text": None,
            "following_text": None,
            "caption": caption,
        },
        raw_html=raw_html,
        plain_text=plain_text,
        chosen_spoken_text=chosen_spoken_text,
        rejected_spoken_text=None,
        script_listenability="pass",
        voice_delivery="pass",
        failure_tags=[],
        deterministic_checks=checks,
        judge_passed=True,
        judge_rationale="Synthetic dry-run row verified deterministically.",
        corpus_version="synthetic-dry-run",
        parser_version="py-html-v1.0",
        prompt_uri="prompts:/table-to-speech/dry-run",
        trace_id=f"tr-dry-run-{index:03d}",
        label_source="manual_html_curated",
        model_artifact_id=f"student:{DEFAULT_BASE_MODEL}",
        provider_base_url="local://synthetic-dry-run",
    )
    return row.model_dump()


def build_synthetic_dry_run_rows(count: int = DRY_RUN_NUM_ROWS) -> list[dict[str, Any]]:
    """Build PII-free DatasetExportRow-valid synthetic rows covering tables, math, lists, prose."""
    if count < 1:
        raise ValueError("count must be at least 1.")

    templates: list[dict[str, Any]] = [
        {
            "doc_id": "dry_01_pricing_table",
            "block_kind": "table",
            "reading_mode": "detailed",
            "document_title": "Cloud Pricing Tiers",
            "heading_path": ["Pricing"],
            "caption": "Monthly plan pricing in USD",
            "raw_html": (
                "<table><caption>Monthly plan pricing in USD</caption>"
                "<thead><tr><th>Plan</th><th>Price</th><th>Seats</th></tr></thead>"
                "<tbody><tr><td>Starter</td><td>$0/mo</td><td>2</td></tr>"
                "<tr><td>Team</td><td>$29/mo</td><td>10</td></tr></tbody></table>"
            ),
            "plain_text": "Monthly plan pricing in USD Plan Price Seats Starter $0/mo 2 Team $29/mo 10",
            "chosen_spoken_text": (
                "Monthly plan pricing in US dollars. The Starter plan is free at zero dollars "
                "per month and includes 2 seats. The Team plan costs 29 dollars per month and "
                "includes 10 seats."
            ),
        },
        {
            "doc_id": "dry_02_latency_table",
            "block_kind": "table",
            "reading_mode": "detailed",
            "document_title": "API Latency Report",
            "heading_path": ["Performance"],
            "caption": "Latency percentiles in milliseconds",
            "raw_html": (
                "<table><caption>Latency percentiles in ms</caption>"
                "<thead><tr><th>Region</th><th>p50 (ms)</th><th>p95 (ms)</th></tr></thead>"
                "<tbody><tr><td>East</td><td>14</td><td>38</td></tr>"
                "<tr><td>West</td><td>19</td><td>47</td></tr></tbody></table>"
            ),
            "plain_text": "Latency percentiles in ms Region p50 (ms) p95 (ms) East 14 38 West 19 47",
            "chosen_spoken_text": (
                "Latency percentiles in milliseconds. In the East region, p50 latency is "
                "14 milliseconds and p95 latency is 38 milliseconds. In the West region, "
                "p50 latency is 19 milliseconds and p95 latency is 47 milliseconds."
            ),
        },
        {
            "doc_id": "dry_03_colspan_matrix",
            "block_kind": "table",
            "reading_mode": "detailed",
            "document_title": "Storage Capacity Matrix",
            "heading_path": ["Hardware", "Storage"],
            "caption": "NVMe storage tiers in GB",
            "raw_html": (
                "<table><caption>NVMe storage tiers in GB</caption>"
                "<thead><tr><th rowspan='2'>Tier</th><th colspan='2'>Capacity</th></tr>"
                "<tr><th>Base (GB)</th><th>Burst (GB)</th></tr></thead>"
                "<tbody><tr><td>Alpha</td><td>250</td><td>500</td></tr>"
                "<tr><td>Beta</td><td>1000</td><td>2000</td></tr></tbody></table>"
            ),
            "plain_text": "NVMe storage tiers in GB Tier Capacity Base (GB) Burst (GB) Alpha 250 500 Beta 1000 2000",
            "chosen_spoken_text": (
                "NVMe storage tiers in gigabytes. For the Alpha tier, base capacity is "
                "250 gigabytes and burst capacity is 500 gigabytes. For the Beta tier, "
                "base capacity is 1,000 gigabytes and burst capacity is 2,000 gigabytes."
            ),
        },
        {
            "doc_id": "dry_04_katex_quadratic",
            "block_kind": "math",
            "reading_mode": "detailed",
            "document_title": "Algebra Notes",
            "heading_path": ["Quadratic Equations"],
            "caption": None,
            "raw_html": (
                '<span class="katex-display"><span class="katex">'
                '<span class="katex-mathml"><math xmlns="http://www.w3.org/1998/Math/MathML">'
                "<mrow><msup><mi>x</mi><mn>2</mn></msup><mo>+</mo><mn>5</mn><mi>x</mi>"
                "<mo>+</mo><mn>6</mn><mo>=</mo><mn>0</mn></mrow></math></span>"
                '<span class="katex-html" aria-hidden="true">x^2 + 5x + 6 = 0</span>'
                "</span></span>"
            ),
            "plain_text": "x^2 + 5x + 6 = 0",
            "chosen_spoken_text": "x squared plus 5 x plus 6 equals 0.",
        },
        {
            "doc_id": "dry_05_mathml_fraction",
            "block_kind": "math",
            "reading_mode": "detailed",
            "document_title": "Probability Reference",
            "heading_path": ["Expectation"],
            "caption": None,
            "raw_html": (
                '<math xmlns="http://www.w3.org/1998/Math/MathML" display="block">'
                "<mrow><mi>E</mi><mo>=</mo><mn>0.5</mn><mo>&#x22C5;</mo><mn>10</mn>"
                "<mo>+</mo><mn>0.5</mn><mo>&#x22C5;</mo><mn>20</mn><mo>=</mo><mn>15</mn></mrow>"
                "</math>"
            ),
            "plain_text": "E = 0.5 * 10 + 0.5 * 20 = 15",
            "chosen_spoken_text": (
                "The expected value E equals 0.5 times 10 plus 0.5 times 20, which equals 15."
            ),
        },
        {
            "doc_id": "dry_06_large_summary_table",
            "block_kind": "table",
            "reading_mode": "summary",
            "document_title": "Quarterly Throughput Summary",
            "heading_path": ["Benchmarks"],
            "caption": "Synthetic throughput in tok/s and uptime percentage",
            "raw_html": (
                "<table><caption>Synthetic throughput in tok/s and uptime %</caption>"
                "<thead><tr><th>Node</th><th>Throughput (tok/s)</th><th>Uptime %</th></tr></thead>"
                "<tbody>"
                + "".join(
                    f"<tr><td>Node-{i:02d}</td><td>{100 + i * 5}</td><td>{99.0 + (i % 9) * 0.1:.1f}%</td></tr>"
                    for i in range(1, 13)
                )
                + "</tbody></table>"
            ),
            "plain_text": "Synthetic throughput in tok/s and uptime % across 12 nodes from 105 to 160 tok/s.",
            "chosen_spoken_text": (
                "This summary covers 12 synthetic compute nodes, reporting throughput in tokens "
                "per second and uptime as a percentage. Throughput starts at 105 tokens per second "
                "on Node 1 and rises steadily to 160 tokens per second on Node 12. Uptime stays "
                "high across all 12 nodes, ranging from 99.0 percent up to 99.8 percent."
            ),
        },
        {
            "doc_id": "dry_07_margin_percent_table",
            "block_kind": "table",
            "reading_mode": "detailed",
            "document_title": "Annual Financial Highlights",
            "heading_path": ["Margins"],
            "caption": "Operating margin in percent (EUR millions)",
            "raw_html": (
                "<table><caption>Operating margin % (EUR)</caption>"
                "<thead><tr><th>Year</th><th>Revenue (EUR)</th><th>Margin %</th></tr></thead>"
                "<tbody><tr><td>2024</td><td>42</td><td>18.5%</td></tr>"
                "<tr><td>2025</td><td>51</td><td>21.0%</td></tr></tbody></table>"
            ),
            "plain_text": "Operating margin % (EUR) Year Revenue (EUR) Margin % 2024 42 18.5% 2025 51 21.0%",
            "chosen_spoken_text": (
                "Operating margin percentages with revenue in euros. In 2024, revenue was "
                "42 euros and the operating margin was 18.5 percent. In 2025, revenue rose to "
                "51 euros with an operating margin of 21.0 percent."
            ),
        },
        {
            "doc_id": "dry_08_checklist_list",
            "block_kind": "list",
            "reading_mode": "detailed",
            "document_title": "Release Checklist",
            "heading_path": ["Deployment", "Steps"],
            "caption": None,
            "raw_html": (
                "<ul><li>Run 3 smoke tests before batching.</li>"
                "<li>Keep ONNX bundle size under 850 MB.</li>"
                "<li>Verify 100% numeric parity on all detailed tables.</li></ul>"
            ),
            "plain_text": "Run 3 smoke tests before batching. Keep ONNX bundle size under 850 MB. Verify 100% numeric parity on all detailed tables.",
            "chosen_spoken_text": (
                "First, run 3 smoke tests before batching. Second, keep the ONNX bundle size "
                "under 850 megabytes. Third, verify 100 percent numeric parity on all detailed tables."
            ),
        },
        {
            "doc_id": "dry_09_prose_sla",
            "block_kind": "prose",
            "reading_mode": "detailed",
            "document_title": "Service Level Overview",
            "heading_path": ["Reliability"],
            "caption": None,
            "raw_html": (
                "<p>Standard support responds within 4 hours with a 99.5% uptime target, "
                "while dedicated support guarantees 15 minute responses at 99.95% availability.</p>"
            ),
            "plain_text": "Standard support responds within 4 hours with a 99.5% uptime target, while dedicated support guarantees 15 minute responses at 99.95% availability.",
            "chosen_spoken_text": (
                "Standard support responds within 4 hours with a 99.5 percent uptime target, "
                "while dedicated support guarantees 15 minute responses at 99.95 percent availability."
            ),
        },
        {
            "doc_id": "dry_10_energy_table",
            "block_kind": "table",
            "reading_mode": "detailed",
            "document_title": "Grid Output Report",
            "heading_path": ["Generation"],
            "caption": "Regional generation in GWh and power in W",
            "raw_html": (
                "<table><caption>Regional generation (GWh)</caption>"
                "<thead><tr><th>Source</th><th>Output (GWh)</th><th>Share %</th></tr></thead>"
                "<tbody><tr><td>Wind</td><td>320</td><td>64%</td></tr>"
                "<tr><td>Solar</td><td>180</td><td>36%</td></tr></tbody></table>"
            ),
            "plain_text": "Regional generation (GWh) Source Output (GWh) Share % Wind 320 64% Solar 180 36%",
            "chosen_spoken_text": (
                "Regional electricity generation in gigawatt hours. Wind generated 320 gigawatt "
                "hours, accounting for a 64 percent share. Solar generated 180 gigawatt hours, "
                "accounting for a 36 percent share."
            ),
        },
    ]

    rows: list[dict[str, Any]] = []
    for idx in range(count):
        base = templates[idx % len(templates)]
        rows.append(_make_dry_run_row(index=idx + 1, **base))
    return rows


def load_dataset_rows_from_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Load and strictly validate DatasetExportRow JSONL lines (rejects extra fields)."""
    src = Path(path)
    if not src.is_file():
        raise FileNotFoundError(f"Dataset JSONL not found: {src}")

    rows: list[dict[str, Any]] = []
    for line_no, raw_line in enumerate(src.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        parsed = json.loads(stripped)
        validated = DatasetExportRow.model_validate(parsed)
        rows.append(validated.model_dump())
    if not rows:
        raise ValueError(f"Dataset JSONL at {src} contained zero rows.")
    return rows


def _extract_completion_text(completion: Any) -> str:
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion:
        last = completion[-1]
        if isinstance(last, dict):
            return str(last.get("content", ""))
        return str(last)
    return str(completion or "")


def _broadcast_kwarg(values: Any, index: int, default: Any) -> Any:
    if isinstance(values, Sequence) and not isinstance(values, (str, bytes)):
        if index < len(values):
            return values[index]
        return default
    return default if values is None else values


def _coerce_reading_mode(value: Any) -> ReadingMode:
    return "summary" if str(value) == "summary" else "detailed"


def _coerce_block_kind(value: Any) -> BlockKind:
    raw = str(value or "table")
    valid = {"prose", "table", "math", "heading", "list", "code", "caption"}
    return raw if raw in valid else "table"  # type: ignore[return-value]


def grpo_numeric_parity_reward(completions: Sequence[Any], **kwargs: Any) -> list[float]:
    """TRL GRPO reward wrapper reusing verifiers.score_numeric_parity."""
    raw_htmls = kwargs.get("raw_html", [])
    reading_modes = kwargs.get("reading_mode", [])
    row_counts = kwargs.get("row_count", [])
    rewards: list[float] = []
    for idx, completion in enumerate(completions):
        text = _extract_completion_text(completion)
        raw_html = str(_broadcast_kwarg(raw_htmls, idx, ""))
        mode = _coerce_reading_mode(_broadcast_kwarg(reading_modes, idx, "detailed"))
        rc_val = _broadcast_kwarg(row_counts, idx, None)
        row_count = int(rc_val) if isinstance(rc_val, (int, float)) else None
        rewards.append(
            float(
                score_numeric_parity(
                    raw_html,
                    text,
                    reading_mode=mode,
                    row_count=row_count,
                ).score
            )
        )
    return rewards


def grpo_tts_hygiene_reward(completions: Sequence[Any], **kwargs: Any) -> list[float]:
    """TRL GRPO reward wrapper reusing verifiers.score_tts_hygiene."""
    del kwargs
    return [float(score_tts_hygiene(_extract_completion_text(c)).score) for c in completions]


def grpo_length_budget_reward(completions: Sequence[Any], **kwargs: Any) -> list[float]:
    """TRL GRPO reward wrapper reusing verifiers.score_length_budget."""
    raw_htmls = kwargs.get("raw_html", [])
    reading_modes = kwargs.get("reading_mode", [])
    kinds = kwargs.get("kind", [])
    row_counts = kwargs.get("row_count", [])
    rewards: list[float] = []
    for idx, completion in enumerate(completions):
        text = _extract_completion_text(completion)
        raw_html = str(_broadcast_kwarg(raw_htmls, idx, ""))
        mode = _coerce_reading_mode(_broadcast_kwarg(reading_modes, idx, "detailed"))
        kind = _coerce_block_kind(_broadcast_kwarg(kinds, idx, "table"))
        rc_val = _broadcast_kwarg(row_counts, idx, None)
        row_count = int(rc_val) if isinstance(rc_val, (int, float)) else None
        rewards.append(
            float(
                score_length_budget(
                    raw_html,
                    text,
                    reading_mode=mode,
                    kind=kind,
                    row_count=row_count,
                ).score
            )
        )
    return rewards


def grpo_composite_reward(completions: Sequence[Any], **kwargs: Any) -> list[float]:
    """TRL GRPO composite reward wrapper reusing verifiers.compute_grpo_reward."""
    raw_htmls = kwargs.get("raw_html", [])
    reading_modes = kwargs.get("reading_mode", [])
    kinds = kwargs.get("kind", [])
    row_counts = kwargs.get("row_count", [])
    rewards: list[float] = []
    for idx, completion in enumerate(completions):
        text = _extract_completion_text(completion)
        raw_html = str(_broadcast_kwarg(raw_htmls, idx, ""))
        mode = _coerce_reading_mode(_broadcast_kwarg(reading_modes, idx, "detailed"))
        kind = _coerce_block_kind(_broadcast_kwarg(kinds, idx, "table"))
        rc_val = _broadcast_kwarg(row_counts, idx, None)
        row_count = int(rc_val) if isinstance(rc_val, (int, float)) else None
        rewards.append(
            float(
                compute_grpo_reward(
                    raw_html,
                    text,
                    reading_mode=mode,
                    kind=kind,
                    row_count=row_count,
                    weights=GRPO_REWARD_WEIGHTS,
                )
            )
        )
    return rewards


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


def _filter_supported_kwargs(cls_or_fn: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    sig = inspect.signature(cls_or_fn)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return dict(kwargs)
    allowed = set(sig.parameters)
    return {k: v for k, v in kwargs.items() if k in allowed}


def _build_trackio_callback(trackio_mod: Any) -> Any:
    from transformers import TrainerCallback

    class TrackioMetricsCallback(TrainerCallback):
        def on_log(
            self,
            args: Any,
            state: Any,
            control: Any,
            logs: dict[str, Any] | None = None,
            **kwargs: Any,
        ) -> None:
            del args, control, kwargs
            if not logs:
                return
            clean_metrics: dict[str, float] = {}
            for key, value in logs.items():
                if isinstance(value, bool):
                    continue
                if isinstance(value, (int, float)):
                    clean_metrics[key] = float(value)
            if clean_metrics:
                trackio_mod.log(clean_metrics, step=int(state.global_step))

    return TrackioMetricsCallback()


def _run_lora_training_impl(
    *,
    rows: list[dict[str, Any]],
    base_model: str = DEFAULT_BASE_MODEL,
    run_name: str = "domvox-lora-run",
    mode: str = "sft",
    max_steps: int = -1,
    num_train_epochs: float = 2.0,
    max_length: int = 1024,
    learning_rate: float = 2e-4,
    per_device_train_batch_size: int = 2,
    gradient_accumulation_steps: int = 4,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    trackio_project: str = DEFAULT_TRACKIO_PROJECT,
    trackio_space_id: str | None = None,
    dry_run: bool = False,
    output_dir: str | None = None,
) -> dict[str, Any]:
    """Run TRL LoRA SFT (and optional verifier-rewarded GRPO) on Qwen3.5-0.8B."""
    import torch
    import trackio
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer, SFTConfig, SFTTrainer

    if mode not in VALID_MODES:
        raise ValueError(f"Unsupported training mode {mode!r}; expected one of {VALID_MODES}.")
    if not rows:
        raise ValueError("Training requires at least 1 validated DatasetExportRow.")

    validated_rows = [DatasetExportRow.model_validate(r).model_dump() for r in rows]
    hf_hub_token = _get_hf_hub_token(required=False)

    for directory in (HF_CACHE_DIR, CHECKPOINTS_DIR, EXPORTS_DIR, TRACKIO_DIR):
        Path(directory).mkdir(parents=True, exist_ok=True)

    adapter_dir = Path(output_dir or f"{CHECKPOINTS_DIR}/{run_name}/adapter")
    adapter_dir.mkdir(parents=True, exist_ok=True)

    tok_kwargs = {"token": hf_hub_token} if hf_hub_token else {}
    tokenizer = AutoTokenizer.from_pretrained(base_model, **tok_kwargs)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    load_dtype = torch.bfloat16 if use_bf16 else torch.float16
    model = _load_causal_lm_compat(
        AutoModelForCausalLM,
        base_model,
        dtype=load_dtype,
        device_map="auto",
        token=hf_hub_token,
    )
    model.config.use_cache = False

    resolved_targets = _resolve_lora_target_modules(model)
    peft_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=resolved_targets,
        bias="none",
        task_type="CAUSAL_LM",
    )

    first_row = validated_rows[0]
    lineage_meta = {
        "corpus_version": first_row["corpus_version"],
        "parser_version": first_row["parser_version"],
        "prompt_uri": first_row["prompt_uri"],
        "model_artifact_id": f"student:{run_name}",
    }

    steps_completed = 0
    final_train_loss: float | None = None
    active_model: Any = model

    trackio.init(
        project=trackio_project,
        name=run_name,
        space_id=trackio_space_id or None,
        config={
            "base_model": base_model,
            "mode": mode,
            "num_rows": len(validated_rows),
            "max_steps": max_steps,
            "max_length": max_length,
            "lora_r": lora_r,
            "lora_alpha": lora_alpha,
            "dry_run": dry_run,
            **lineage_meta,
        },
    )
    try:
        callback = _build_trackio_callback(trackio)

        if mode in {"sft", "sft+grpo"}:
            sft_texts = [
                render_chat_text(
                    tokenizer,
                    format_student_messages(row, include_target=True),
                    add_generation_prompt=False,
                )
                for row in validated_rows
            ]
            sft_ds = Dataset.from_dict({"text": sft_texts})
            sft_work_dir = str(adapter_dir.parent / "sft_work")
            sft_kwargs: dict[str, Any] = {
                "output_dir": sft_work_dir,
                "per_device_train_batch_size": per_device_train_batch_size,
                "gradient_accumulation_steps": gradient_accumulation_steps,
                "learning_rate": learning_rate,
                "num_train_epochs": num_train_epochs,
                "max_steps": max_steps,
                "logging_steps": 1,
                "save_strategy": "no" if dry_run else "epoch",
                "bf16": use_bf16,
                "fp16": not use_bf16,
                "report_to": "none",
                "dataset_text_field": "text",
                "optim": "adamw_torch",
            }
            sft_sig = inspect.signature(SFTConfig)
            if "max_length" in sft_sig.parameters:
                sft_kwargs["max_length"] = max_length
            elif "max_seq_length" in sft_sig.parameters:
                sft_kwargs["max_seq_length"] = max_length

            sft_config = SFTConfig(**_filter_supported_kwargs(SFTConfig, sft_kwargs))
            sft_trainer_kwargs = _filter_supported_kwargs(
                SFTTrainer,
                {
                    "model": active_model,
                    "args": sft_config,
                    "train_dataset": sft_ds,
                    "processing_class": tokenizer,
                    "peft_config": peft_config,
                    "callbacks": [callback],
                },
            )
            sft_trainer = SFTTrainer(**sft_trainer_kwargs)
            sft_output = sft_trainer.train()
            steps_completed += int(sft_trainer.state.global_step)
            final_train_loss = float(sft_output.training_loss)
            active_model = sft_trainer.model
            active_model.save_pretrained(str(adapter_dir))
            tokenizer.save_pretrained(str(adapter_dir))

        if mode in {"grpo", "sft+grpo"}:
            tokenizer.padding_side = "left"
            grpo_ds = Dataset.from_dict(
                {
                    "prompt": [
                        render_chat_text(
                            tokenizer,
                            format_student_messages(row, include_target=False),
                            add_generation_prompt=True,
                        )
                        for row in validated_rows
                    ],
                    "raw_html": [row["raw_html"] for row in validated_rows],
                    "reading_mode": [row["reading_mode"] for row in validated_rows],
                    "kind": [row["block_kind"] for row in validated_rows],
                    "row_count": [
                        _infer_row_count(row["raw_html"], row["block_kind"])
                        for row in validated_rows
                    ],
                }
            )
            grpo_sig = inspect.signature(GRPOConfig)
            if "reward_weights" in grpo_sig.parameters:
                reward_funcs: list[Any] = [
                    grpo_numeric_parity_reward,
                    grpo_tts_hygiene_reward,
                    grpo_length_budget_reward,
                ]
                reward_weights: list[float] | None = list(GRPO_REWARD_WEIGHTS)
            else:
                reward_funcs = [grpo_composite_reward]
                reward_weights = None

            grpo_kwargs: dict[str, Any] = {
                "output_dir": str(adapter_dir.parent / "grpo_work"),
                "per_device_train_batch_size": 1,
                "gradient_accumulation_steps": gradient_accumulation_steps,
                "learning_rate": learning_rate * 0.1 if mode == "sft+grpo" else learning_rate,
                "num_train_epochs": 1.0,
                "max_steps": max_steps,
                "max_prompt_length": min(max_length, 1024),
                "max_completion_length": 512,
                "num_generations": 2 if dry_run else 4,
                "logging_steps": 1,
                "save_strategy": "no" if dry_run else "epoch",
                "bf16": use_bf16,
                "fp16": not use_bf16,
                "report_to": "none",
            }
            if reward_weights is not None:
                grpo_kwargs["reward_weights"] = reward_weights

            grpo_config = GRPOConfig(**_filter_supported_kwargs(GRPOConfig, grpo_kwargs))
            grpo_trainer_kwargs: dict[str, Any] = {
                "model": active_model,
                "args": grpo_config,
                "reward_funcs": reward_funcs,
                "train_dataset": grpo_ds,
                "processing_class": tokenizer,
                "callbacks": [callback],
            }
            if mode == "grpo":
                grpo_trainer_kwargs["peft_config"] = peft_config

            grpo_trainer = GRPOTrainer(**_filter_supported_kwargs(GRPOTrainer, grpo_trainer_kwargs))
            grpo_output = grpo_trainer.train()
            steps_completed += int(grpo_trainer.state.global_step)
            final_train_loss = float(grpo_output.training_loss)
            active_model = grpo_trainer.model
            active_model.save_pretrained(str(adapter_dir))
            tokenizer.save_pretrained(str(adapter_dir))

        manifest = {
            "base_model": base_model,
            "run_name": run_name,
            "mode": mode,
            "dry_run": dry_run,
            "num_rows": len(validated_rows),
            "steps_completed": steps_completed,
            "train_loss": final_train_loss,
            "lora_target_modules": resolved_targets,
            "adapter_dir": str(adapter_dir),
            **lineage_meta,
        }
        (adapter_dir / "training_manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n",
            encoding="utf-8",
        )
        trackio.log({"training/steps_completed": float(steps_completed)})
    finally:
        trackio.finish()

    del active_model, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return manifest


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
    """Rewrite ORT-GenAI hybrid state names to Transformers.js conventions."""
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
    """Return a copy of config.json annotated for Transformers.js Qwen3.5 text loading."""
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
    """Collect a graph and all nested subgraphs inside node attributes."""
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
    """Return unique external data filenames referenced across all graphs and functions."""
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


def _repackage_genai_export_for_transformers_js(
    raw_onnx_dir: Path,
    merged_dir: Path,
    export_dir: Path,
    *,
    base_config: dict[str, Any],
    quantization: str,
) -> None:
    """Repackage onnxruntime-genai output into Transformers.js layout and tensor naming."""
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

    graphs = _iter_onnx_graphs(proto.graph)
    for graph in graphs:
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

    # Serialize protobuf directly to preserve exact external data offsets and avoid extra RAM.
    (out_onnx_dir / onnx_filename).write_bytes(proto.SerializeToString())
    del proto
    gc.collect()

    final_cfg = _build_transformers_js_config(base_config, quantization=quantization)
    (export_dir / "config.json").write_text(
        json.dumps(final_cfg, indent=2) + "\n",
        encoding="utf-8",
    )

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
    max_size_bytes: int = MAX_EXPORT_SIZE_BYTES,
    verify_ort_load: bool = True,
) -> dict[str, Any]:
    """Verify Transformers.js ONNX export files exist, fit size cap, and load cleanly."""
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
                raise RuntimeError(
                    f"Exported ONNX graph {onnx_file.name} missing required input 'input_ids'."
                )
            if "logits" not in output_names:
                raise RuntimeError(
                    f"Exported ONNX graph {onnx_file.name} missing required output 'logits'."
                )
            for ext_name in _iter_external_data_refs(proto):
                ext_path = onnx_file.parent / ext_name
                if not ext_path.is_file() or ext_path.stat().st_size == 0:
                    raise RuntimeError(
                        f"Missing or empty external data file '{ext_name}' referenced by {onnx_file.name}."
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
                        f"Skipped CPUExecutionProvider session check for WebGPU q4f16 graph "
                        f"({onnx_file.name}): CPU EP does not implement this kernel."
                    )
                else:
                    raise

    result: dict[str, Any] = {
        "export_dir": str(root),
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


def _run_merge_and_export_impl(
    *,
    adapter_dir: str,
    base_model: str = DEFAULT_BASE_MODEL,
    export_dir: str | None = None,
    quantization: str = DEFAULT_QUANTIZATION,
    block_size: int = DEFAULT_QUANT_BLOCK_SIZE,
    max_export_size_mb: int = MAX_EXPORT_SIZE_MB,
    verify_ort_load: bool = True,
    push_to_hub: bool = False,
    hub_repo_id: str | None = None,
) -> dict[str, Any]:
    """Merge LoRA adapter into base Qwen3.5-0.8B, export 4-bit ONNX, verify, and optionally push."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if quantization not in VALID_QUANTIZATIONS:
        raise ValueError(
            f"Unsupported quantization {quantization!r}; expected one of {VALID_QUANTIZATIONS}."
        )
    if push_to_hub and not (hub_repo_id and hub_repo_id.strip()):
        raise ValueError("hub_repo_id is required when push_to_hub=True.")

    adapter_path = Path(adapter_dir)
    if not adapter_path.is_dir():
        raise FileNotFoundError(f"Adapter directory does not exist: {adapter_path}")

    hf_hub_token = _get_hf_hub_token(required=push_to_hub)
    final_export_dir = Path(export_dir or f"{EXPORTS_DIR}/{adapter_path.parent.name}-{quantization}")
    if final_export_dir.exists():
        shutil.rmtree(final_export_dir)
    final_export_dir.mkdir(parents=True, exist_ok=True)
    (final_export_dir / "onnx").mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="domvox_export_") as tmp_root_str:
        tmp_root = Path(tmp_root_str)
        merged_dir = tmp_root / "merged_hf"
        raw_onnx_dir = tmp_root / "raw_onnx"
        ort_cache_dir = tmp_root / "ort_cache"
        raw_onnx_dir.mkdir(parents=True, exist_ok=True)
        ort_cache_dir.mkdir(parents=True, exist_ok=True)

        base = _load_causal_lm_compat(
            AutoModelForCausalLM,
            base_model,
            dtype=torch.float32,
            device_map="cpu",
            token=hf_hub_token,
        )
        peft_model = PeftModel.from_pretrained(base, str(adapter_path))
        merged = peft_model.merge_and_unload()
        merged.save_pretrained(str(merged_dir), safe_serialization=True)

        tok_kwargs = {"token": hf_hub_token} if hf_hub_token else {}
        tokenizer = AutoTokenizer.from_pretrained(str(adapter_path), **tok_kwargs)
        tokenizer.save_pretrained(str(merged_dir))

        del merged, peft_model, base
        gc.collect()

        merged_config_path = merged_dir / "config.json"
        merged_config = json.loads(merged_config_path.read_text(encoding="utf-8"))

        # Temporarily set Qwen3_5ForConditionalGeneration so onnxruntime-genai v0.20.0
        # dispatches Qwen35Model while Qwen35TextModel loads the text-only backbone.
        builder_config = dict(merged_config)
        builder_config["architectures"] = ["Qwen3_5ForConditionalGeneration"]
        builder_config["model_type"] = "qwen3_5_text"
        merged_config_path.write_text(
            json.dumps(builder_config, indent=2) + "\n",
            encoding="utf-8",
        )

        export_cmd = _build_genai_export_command(
            merged_dir,
            raw_onnx_dir,
            ort_cache_dir,
            quantization=quantization,
            block_size=block_size,
        )
        subprocess.run(
            export_cmd,
            check=True,
            env=_build_sanitized_subprocess_env(),
        )

        _repackage_genai_export_for_transformers_js(
            raw_onnx_dir,
            merged_dir,
            final_export_dir,
            base_config=merged_config,
            quantization=quantization,
        )

    verification = verify_onnx_export(
        final_export_dir,
        quantization=quantization,
        max_size_bytes=max_export_size_mb * 1_000_000,
        verify_ort_load=verify_ort_load,
    )

    hub_url: str | None = None
    if push_to_hub and hub_repo_id:
        from huggingface_hub import HfApi

        api = HfApi(token=_get_hf_hub_token(required=True))
        api.create_repo(repo_id=hub_repo_id, repo_type="model", exist_ok=True)
        api.upload_folder(
            folder_path=str(final_export_dir),
            repo_id=hub_repo_id,
            repo_type="model",
            commit_message=f"Upload domvox {quantization} ONNX export ({base_model})",
        )
        hub_url = f"https://huggingface.co/{hub_repo_id}"

    return {
        **verification,
        "base_model": base_model,
        "adapter_dir": str(adapter_path),
        "pushed_to_hub": bool(hub_url),
        "hub_repo_id": hub_repo_id if hub_url else None,
        "hub_url": hub_url,
    }


def _validate_cli_options(
    *,
    dry_run: bool,
    mode: str,
    quantization: str,
    dataset_path: str,
    export_only_adapter_dir: str,
    push_to_hub: bool,
    hub_repo_id: str,
) -> None:
    if mode not in VALID_MODES:
        raise ValueError(f"--mode must be one of {VALID_MODES}, got {mode!r}.")
    if quantization not in VALID_QUANTIZATIONS:
        raise ValueError(
            f"--quantization must be one of {VALID_QUANTIZATIONS}, got {quantization!r}."
        )
    if dry_run and push_to_hub:
        raise ValueError("--push-to-hub cannot be combined with --dry-run.")
    if push_to_hub and not hub_repo_id.strip():
        raise ValueError("--hub-repo-id is required when --push-to-hub is set.")
    if not dry_run and not dataset_path.strip() and not export_only_adapter_dir.strip():
        raise ValueError(
            "Provide --dry-run, --dataset-path <validated.jsonl>, or --export-only-adapter-dir <path>."
        )


@app.function(
    image=training_image,
    gpu=DEFAULT_TRAIN_GPU,
    memory=32768,
    timeout=DEFAULT_TIMEOUT_SECONDS,
    volumes={VOLUME_MOUNT_PATH: volume},
    secrets=[hf_hub_secret],
)
def train_lora(
    rows: list[dict[str, Any]],
    base_model: str = DEFAULT_BASE_MODEL,
    run_name: str = "domvox-lora-run",
    mode: str = "sft",
    max_steps: int = -1,
    num_train_epochs: float = 2.0,
    max_length: int = 1024,
    learning_rate: float = 2e-4,
    per_device_train_batch_size: int = 2,
    gradient_accumulation_steps: int = 4,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    trackio_project: str = DEFAULT_TRACKIO_PROJECT,
    trackio_space_id: str | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Modal entrypoint for TRL LoRA SFT (and optional GRPO) on Qwen3.5-0.8B."""
    volume.reload()
    result = _run_lora_training_impl(
        rows=rows,
        base_model=base_model,
        run_name=run_name,
        mode=mode,
        max_steps=max_steps,
        num_train_epochs=num_train_epochs,
        max_length=max_length,
        learning_rate=learning_rate,
        per_device_train_batch_size=per_device_train_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        trackio_project=trackio_project,
        trackio_space_id=trackio_space_id,
        dry_run=dry_run,
    )
    volume.commit()
    return result


@app.function(
    image=training_image,
    gpu=DEFAULT_TRAIN_GPU,
    memory=32768,
    timeout=DEFAULT_TIMEOUT_SECONDS,
    volumes={VOLUME_MOUNT_PATH: volume},
    secrets=[hf_hub_secret],
)
def merge_and_export_onnx(
    adapter_dir: str,
    base_model: str = DEFAULT_BASE_MODEL,
    export_dir: str | None = None,
    quantization: str = DEFAULT_QUANTIZATION,
    block_size: int = DEFAULT_QUANT_BLOCK_SIZE,
    max_export_size_mb: int = MAX_EXPORT_SIZE_MB,
    verify_ort_load: bool = True,
    push_to_hub: bool = False,
    hub_repo_id: str | None = None,
) -> dict[str, Any]:
    """Modal entrypoint to merge LoRA, export 4-bit ONNX (q4/q4f16), verify, and push to Hub."""
    volume.reload()
    result = _run_merge_and_export_impl(
        adapter_dir=adapter_dir,
        base_model=base_model,
        export_dir=export_dir,
        quantization=quantization,
        block_size=block_size,
        max_export_size_mb=max_export_size_mb,
        verify_ort_load=verify_ort_load,
        push_to_hub=push_to_hub,
        hub_repo_id=hub_repo_id,
    )
    volume.commit()
    return result


@app.function(
    image=training_image,
    gpu=DRY_RUN_GPU,
    memory=32768,
    timeout=DEFAULT_TIMEOUT_SECONDS,
    volumes={VOLUME_MOUNT_PATH: volume},
    secrets=[hf_hub_secret],
)
def run_dry_run_pipeline(
    base_model: str = DEFAULT_BASE_MODEL,
    quantization: str = DEFAULT_QUANTIZATION,
    max_steps: int = DRY_RUN_MAX_STEPS,
    num_rows: int = DRY_RUN_NUM_ROWS,
    max_export_size_mb: int = MAX_EXPORT_SIZE_MB,
    trackio_project: str = DEFAULT_TRACKIO_PROJECT,
    trackio_space_id: str | None = None,
) -> dict[str, Any]:
    """T-11 L4 dry-run: 2 SFT steps on 10 synthetic rows, merge, 4-bit ONNX export, <850 MB check."""
    import trackio

    volume.reload()
    rows = build_synthetic_dry_run_rows(count=num_rows)
    run_name = f"dry-run-{quantization}"

    train_result = _run_lora_training_impl(
        rows=rows,
        base_model=base_model,
        run_name=run_name,
        mode="sft",
        max_steps=max_steps,
        num_train_epochs=1.0,
        max_length=512,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=1,
        lora_r=8,
        lora_alpha=16,
        trackio_project=trackio_project,
        trackio_space_id=trackio_space_id,
        dry_run=True,
    )

    export_result = _run_merge_and_export_impl(
        adapter_dir=train_result["adapter_dir"],
        base_model=base_model,
        quantization=quantization,
        max_export_size_mb=max_export_size_mb,
        verify_ort_load=True,
        push_to_hub=False,
    )

    trackio.init(
        project=trackio_project,
        name=f"{run_name}-export",
        space_id=trackio_space_id or None,
        config={"base_model": base_model, "quantization": quantization, "dry_run": True},
    )
    try:
        trackio.log(
            {
                "export/total_mb": float(export_result["total_mb"]),
                "export/file_count": float(export_result["file_count"]),
                "export/under_size_limit": 1.0,
            }
        )
    finally:
        trackio.finish()

    volume.commit()
    return {"train": train_result, "export": export_result}


@app.local_entrypoint()
def main(
    dry_run: bool = False,
    base_model: str = DEFAULT_BASE_MODEL,
    mode: str = "sft",
    dataset_path: str = "",
    export_only_adapter_dir: str = "",
    run_name: str = "domvox-qwen35-0.8b-lora",
    quantization: str = DEFAULT_QUANTIZATION,
    max_steps: int = -1,
    num_train_epochs: float = 2.0,
    max_length: int = 1024,
    learning_rate: float = 2e-4,
    max_export_size_mb: int = MAX_EXPORT_SIZE_MB,
    push_to_hub: bool = False,
    hub_repo_id: str = "",
    trackio_project: str = DEFAULT_TRACKIO_PROJECT,
    trackio_space_id: str = "",
) -> None:
    """CLI entrypoint for `uv run modal run packages/training/modal_train.py ...`."""
    _validate_cli_options(
        dry_run=dry_run,
        mode=mode,
        quantization=quantization,
        dataset_path=dataset_path,
        export_only_adapter_dir=export_only_adapter_dir,
        push_to_hub=push_to_hub,
        hub_repo_id=hub_repo_id,
    )

    if dry_run:
        result = run_dry_run_pipeline.remote(
            base_model=base_model,
            quantization=quantization,
            max_steps=DRY_RUN_MAX_STEPS if max_steps <= 0 else max_steps,
            num_rows=DRY_RUN_NUM_ROWS,
            max_export_size_mb=max_export_size_mb,
            trackio_project=trackio_project,
            trackio_space_id=trackio_space_id or None,
        )
        print(json.dumps(result, indent=2))
        return

    if export_only_adapter_dir.strip():
        export_result = merge_and_export_onnx.remote(
            adapter_dir=export_only_adapter_dir.strip(),
            base_model=base_model,
            quantization=quantization,
            max_export_size_mb=max_export_size_mb,
            verify_ort_load=True,
            push_to_hub=push_to_hub,
            hub_repo_id=hub_repo_id.strip() or None,
        )
        print(json.dumps(export_result, indent=2))
        return

    rows = load_dataset_rows_from_jsonl(dataset_path.strip())
    train_result = train_lora.remote(
        rows=rows,
        base_model=base_model,
        run_name=run_name,
        mode=mode,
        max_steps=max_steps,
        num_train_epochs=num_train_epochs,
        max_length=max_length,
        learning_rate=learning_rate,
        trackio_project=trackio_project,
        trackio_space_id=trackio_space_id or None,
        dry_run=False,
    )
    export_result = merge_and_export_onnx.remote(
        adapter_dir=train_result["adapter_dir"],
        base_model=base_model,
        quantization=quantization,
        max_export_size_mb=max_export_size_mb,
        verify_ort_load=True,
        push_to_hub=push_to_hub,
        hub_repo_id=hub_repo_id.strip() or None,
    )
    print(json.dumps({"train": train_result, "export": export_result}, indent=2))
