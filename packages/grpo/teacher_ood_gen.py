"""Small multi-teacher OOD HTML generator for GRPO diversity (hard-capped <= $0.45).

Credential isolation:
- Uses packages/eval_pipeline/clients.py::get_teacher_client() exclusively
  (TEACHER_BASE_URL + TEACHER_API_KEY). Never reads HF_TOKEN or HF_HUB_TOKEN.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from packages.eval_pipeline.clients import REPO_ROOT, get_teacher_client, load_project_env
from packages.eval_pipeline.html_parser import parse_html_segments
from packages.eval_pipeline.privacy import assert_file_is_pii_safe
from packages.grpo import DEFAULT_ROUTER_HARD_CAP_USD, DEFAULT_TEACHER_OOD_CAP_USD

DEFAULT_OOD_OUT = REPO_ROOT / "artifacts" / "grpo" / "teacher_ood_html.jsonl"
DEFAULT_LEDGER_PATH = REPO_ROOT / "artifacts" / "grpo" / "router_spend_ledger.json"

DEFAULT_OOD_TEACHERS = (
    "google/gemma-4-31B-it",
    "Qwen/Qwen4-35B-A3B",
)

# Conservative USD per 1M tokens (input, output) for spend-ledger enforcement.
ROUTER_PRICE_PER_M: dict[str, tuple[float, float]] = {
    "google/gemma-4-31B-it": (0.20, 0.55),
    "zai-org/GLM-5.3-Flash": (0.25, 0.90),
    "Qwen/Qwen4-35B-A3B": (0.20, 0.65),
    "openai/gpt-oss-120b": (0.20, 0.70),
    "deepseek-ai/DeepSeek-V4.1-Flash": (0.20, 0.75),
}

_ALLOWED_XMLNS_RE = re.compile(r"""xmlns\s*=\s*["']http://www\.w3\.org/1998/Math/MathML["']""", re.IGNORECASE)
_EXTERNAL_URL_RE = re.compile(r"""(?:src|href|action|poster)\s*=\s*["']https?://|https?://""", re.IGNORECASE)
_SCRIPT_TAG_RE = re.compile(r"<\s*script\b|\bon[a-z]+\s*=", re.IGNORECASE)
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_HTML_FENCE_RE = re.compile(r"```(?:html)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")

_OOD_TOPICS: tuple[tuple[str, str, str], ...] = (
    ("wiki_infobox_city", "table", "Wikipedia-style infobox table with merged headers, population, density (/km2), area (km2), elevation (m), and footnotes <sup>1</sup> using fictional city names."),
    ("wiki_species_compare", "table", "Scientific species comparison table with Latin binomials, mass (kg / g), wingspan or length (cm), habitat codes, and em-dash cells explained in preceding_text."),
    ("ml_ablation_colspan", "table", "Machine learning paper ablation table with colspan groups (Accuracy %, Latency ms, Params (M)), bold best rows, and footnote superscript markers."),
    ("api_rate_limits", "table", "Developer API quota matrix with RPM, TPM (e.g. 40,000, 400,000, 2,500,000), burst limits, Retry-After (s), and em-dash for unlimited tiers explained in preceding_text."),
    ("transit_express_stops", "table", "Regional rail timetable with sparse em-dash cells (explained in preceding_text as 'express trains skip the station'), HH:MM times, platform numbers, and fare in EUR/GBP."),
    ("clinical_dosage_rowspan", "table", "Synthetic clinical dosing guideline table with rowspan age brackets, decimal mg/kg doses (0.25, 0.5, 1.25, 2.5, 5.5), mcg vitamin/mineral rows, and renal footnotes."),
    ("nutrition_mixed_units", "table", "Lab/nutrition breakdown table mixing g, mg, mcg, kcal, and % daily value across 2 serving columns with explicit caption units."),
    ("financial_earnings_scale", "table", "Condensed quarterly statement of operations with caption 'USD in millions, except per-share data', trailing .0 decimals (e.g. 170.0), parenthesized negatives (12.4), YoY %, and bps margins."),
    ("hardware_gpu_matrix", "table", "GPU specification table with colspan Memory (GB, TB/s), Compute (TFLOPS), TDP (W), and em-dash for unavailable precisions."),
    ("cloud_storage_tiers", "table", "Tiered cloud storage pricing table with $0.00/GB, $0.0125/GB, $0.023/GB, retrieval fees per 1,000 requests, and minimum storage duration days."),
    ("dense_benchmark_summary", "table", "Large 16-row synthetic model benchmark table (params in B, VRAM in GB, tok/s, ttft ms, $/1M tokens) ideal for summary reading mode."),
    ("katex_stats_colon", "math", "Article excerpt ending preceding <p> with 'is given by:' followed by a KaTeX <span class='katex-display'> probability/statistics formula (confidence interval, t-stat, or Bayes)."),
    ("mathml_ml_metric", "math", "Article excerpt NOT ending preceding <p> with a colon, followed by <div class='eq-box'><math display='block'> for Precision, Recall, F1, Softmax, or Attention(Q,K,V)."),
    ("katex_finance_physics", "math", "Article excerpt with a realistic KaTeX display formula from finance or physics (Black-Scholes d1, Sharpe, Carnot efficiency, Nernst, CAGR) with <span class='katex-html' aria-hidden='true'> fallback."),
    ("mathml_calculus_colon", "math", "Article excerpt ending preceding <p> with 'reads:' followed by a native MathML block equation involving fractions, square roots, sums, or exponents."),
)


def estimate_router_cost(model_id: str, in_tok: int, out_tok: int) -> float:
    bare = model_id.strip()
    for prefix in ("openai:/", "teacher:"):
        if bare.startswith(prefix):
            bare = bare[len(prefix) :]
    in_r, out_r = ROUTER_PRICE_PER_M.get(bare, (0.50, 1.50))
    return round((in_tok * in_r + out_tok * out_r) / 1_000_000.0, 6)


def load_spend_ledger(ledger_path: Path = DEFAULT_LEDGER_PATH) -> dict[str, Any]:
    if not ledger_path.is_file():
        return {"hard_cap_usd": DEFAULT_ROUTER_HARD_CAP_USD, "total_usd": 0.0, "entries": []}
    return json.loads(ledger_path.read_text(encoding="utf-8"))


def record_router_spend(
    *,
    category: str,
    model: str,
    input_tokens: int,
    output_tokens: int,
    estimated_cost_usd: float,
    note: str = "",
    ledger_path: Path = DEFAULT_LEDGER_PATH,
) -> dict[str, Any]:
    ledger = load_spend_ledger(ledger_path)
    entries = list(ledger.get("entries", []))
    entries.append(
        {
            "recorded_at_iso": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "category": category,
            "model": model,
            "input_tokens": int(input_tokens),
            "output_tokens": int(output_tokens),
            "estimated_cost_usd": round(float(estimated_cost_usd), 6),
            "note": note,
        }
    )
    total = round(sum(float(e["estimated_cost_usd"]) for e in entries), 6)
    ledger["entries"] = entries
    ledger["total_usd"] = total
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".ledger_", suffix=".json", dir=str(ledger_path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(ledger, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
        assert_file_is_pii_safe(tmp_path)
        os.replace(tmp_path, ledger_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return ledger


def _extract_html_doc(text: str) -> str:
    cleaned = _THINK_RE.sub("", (text or "")).strip()
    fence = _HTML_FENCE_RE.search(cleaned)
    if fence:
        cleaned = fence.group(1).strip()
    return cleaned


def _validate_generated_html(html_text: str, doc_id: str, expected_kind: str) -> list[dict[str, Any]]:
    if not html_text or "<body" not in html_text.lower() or "<article" not in html_text.lower():
        raise ValueError("Missing standalone <body>/<article> HTML structure.")
    if _SCRIPT_TAG_RE.search(html_text):
        raise ValueError("Forbidden <script> or inline event handler detected.")
    if _EXTERNAL_URL_RE.search(_ALLOWED_XMLNS_RE.sub("", html_text)):
        raise ValueError("Forbidden external URL detected.")
    if _EMAIL_RE.search(html_text):
        raise ValueError("Email pattern detected in generated HTML.")
    cleaned_for_check = re.sub(r"</p\s*>\s*", "</p>\n", html_text, flags=re.IGNORECASE)
    segs = parse_html_segments(cleaned_for_check, doc_id)
    matching = [s for s in segs if s.kind == expected_kind]
    if not matching:
        # Fallback: accept any table/math segment parsed, or auto-close unclosed <p> before <table>.
        repaired = re.sub(r"(?is)(<p\b[^>]*>[^<]*?)(<(?:table|div\s+class=['\"]eq-box|span\s+class=['\"]katex-display))", r"\1</p>\n\2", html_text)
        segs = parse_html_segments(repaired, doc_id)
        matching = [s for s in segs if s.kind == expected_kind]
    if not matching:
        found = sorted({s.kind for s in segs})
        raise ValueError(f"Parsed HTML contained zero {expected_kind!r} blocks (found={found}).")
    out: list[dict[str, Any]] = []
    for seg in matching:
        if expected_kind == "table":
            is_large = (seg.row_count or 0) >= 12
            mode = "summary" if is_large else "detailed"
            out.append({**seg.model_dump(), "reading_mode": mode})
        else:
            out.append({**seg.model_dump(), "reading_mode": "detailed"})
    return out


def _build_generation_prompt(doc_id: str, topic: str, kind: str, desc: str) -> str:
    return (
        "Generate ONE standalone, srcdoc-safe, PII-free HTML5 article using 100% fictional brand/entity names.\n"
        f"Topic family: {topic} (doc_id={doc_id}, required block kind: {kind})\n"
        f"Layout specification: {desc}\n\n"
        "Strict rules:\n"
        "- Output ONLY the raw HTML document (<!DOCTYPE html> ... </html>).\n"
        "- Include <title>, <article>, <h1>, a short preceding <p>...</p> paragraph providing realistic context, "
        f"the required {kind} block, and a short trailing <p>...</p> paragraph. Explicitly close every HTML tag (especially </p> before <table> or math blocks).\n"
        "- ZERO <script> tags, ZERO inline event handlers, ZERO external URLs (http/https), ZERO emails, "
        "ZERO real people or real company names.\n"
        "- For KaTeX math use <span class=\"katex-display\"><span class=\"katex\"><span class=\"katex-mathml\">"
        "<math xmlns=\"http://www.w3.org/1998/Math/MathML\" display=\"block\">...</math></span>"
        "<span class=\"katex-html\" aria-hidden=\"true\">...</span></span></span>.\n"
        "- For native MathML use <div class=\"eq-box\"><math display=\"block\">...</math></div>.\n"
        "- Use realistic synthetic numbers, units, captions, and headers. No markdown prose outside HTML."
    )


def generate_ood_batch(
    *,
    count: int = 75,
    smoke: bool = False,
    output_path: Path = DEFAULT_OOD_OUT,
    ledger_path: Path = DEFAULT_LEDGER_PATH,
    cap_usd: float = DEFAULT_TEACHER_OOD_CAP_USD,
    max_tokens: int = 2600,
    workers: int = 3,
    teachers: tuple[str, ...] = DEFAULT_OOD_TEACHERS,
) -> dict[str, Any]:
    load_project_env()
    target_count = 3 if smoke else count
    ledger = load_spend_ledger(ledger_path)
    spent_ood = sum(float(e["estimated_cost_usd"]) for e in ledger.get("entries", []) if e["category"] == "teacher_ood_gen")
    remaining = max(0.0, cap_usd - spent_ood)
    if remaining <= 0.01:
        raise RuntimeError(f"Teacher OOD cap already reached (spent=${spent_ood:.4f} >= cap=${cap_usd:.4f}).")

    # Pre-validate clients strictly via get_teacher_client().
    clients: dict[str, Any] = {}
    for model_id in teachers:
        client, resolved = get_teacher_client(model=model_id, timeout=120.0)
        clients[resolved] = client
    active_teachers = list(clients.keys())

    # Load existing items to support safe resuming.
    existing_docs: set[str] = set()
    rows: list[dict[str, Any]] = []
    if output_path.is_file() and not smoke:
        for line in output_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                rows.append(obj)
                existing_docs.add(obj["doc_id"])

    tasks: list[tuple[int, str, str, str, str, str]] = []
    for idx in range(target_count):
        topic, kind, desc = _OOD_TOPICS[idx % len(_OOD_TOPICS)]
        doc_id = f"grpo_teacher_ood_{idx + 1:03d}_{topic}"
        if doc_id in existing_docs:
            continue
        model_id = active_teachers[idx % len(active_teachers)]
        tasks.append((idx, doc_id, topic, kind, desc, model_id))

    total_in = 0
    total_out = 0
    total_cost = 0.0
    errors: list[dict[str, str]] = []
    new_rows: list[dict[str, Any]] = []

    def _run_one(item: tuple[int, str, str, str, str, str]) -> dict[str, Any]:
        _, doc_id, topic, kind, desc, model_id = item
        client = clients[model_id]
        prompt = _build_generation_prompt(doc_id, topic, kind, desc)
        resp = client.chat.completions.create(
            model=model_id,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            temperature=0.7,
        )
        raw_content = resp.choices[0].message.content or ""
        usage = getattr(resp, "usage", None)
        in_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
        out_tok = int(getattr(usage, "completion_tokens", 0) or 0)
        cost = estimate_router_cost(model_id, in_tok, out_tok)
        html_doc = _extract_html_doc(raw_content)
        if not html_doc:
            finish = getattr(resp.choices[0], "finish_reason", None)
            raise ValueError(f"Empty content after think-strip (finish_reason={finish}, tok={in_tok}/{out_tok})")
        segments = _validate_generated_html(html_doc, doc_id, kind)
        return {
            "doc_id": doc_id,
            "topic": topic,
            "expected_kind": kind,
            "teacher_model": model_id,
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "estimated_cost_usd": cost,
            "segments": segments,
        }

    # Process in small chunks so spend cap halts promptly.
    step = 3 if smoke else max(1, min(6, workers * 2))
    for start in range(0, len(tasks), step):
        if total_cost >= remaining:
            print(f"[teacher_ood_gen] Stopping at budget cap (${total_cost:.4f} >= ${remaining:.4f})", file=sys.stderr, flush=True)
            break
        chunk = tasks[start : start + step]
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(workers, len(chunk)))) as pool:
            futs = {pool.submit(_run_one, it): it for it in chunk}
            for fut in concurrent.futures.as_completed(futs):
                _, doc_id, _, _, _, model_id = futs[fut]
                try:
                    res = fut.result()
                    new_rows.append(res)
                    total_in += res["input_tokens"]
                    total_out += res["output_tokens"]
                    total_cost += res["estimated_cost_usd"]
                    print(
                        f"[teacher_ood_gen] OK {doc_id} ({model_id}) segs={len(res['segments'])} "
                        f"tok={res['input_tokens']}/{res['output_tokens']} cost=${res['estimated_cost_usd']:.5f} "
                        f"cum=${total_cost:.5f}",
                        file=sys.stderr,
                        flush=True,
                    )
                except Exception as exc:
                    errors.append({"doc_id": doc_id, "model": model_id, "error": str(exc)})
                    print(f"[teacher_ood_gen] ERR {doc_id} ({model_id}): {exc}", file=sys.stderr, flush=True)

        if not smoke and new_rows:
            merged = rows + new_rows
            output_path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(prefix=".ood_", suffix=".jsonl", dir=str(output_path.parent))
            tmp_path = Path(tmp_name)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as handle:
                    for item in merged:
                        handle.write(json.dumps(item, ensure_ascii=False) + "\n")
                assert_file_is_pii_safe(tmp_path)
                os.replace(tmp_path, output_path)
            except BaseException:
                tmp_path.unlink(missing_ok=True)
                raise

    if smoke and new_rows:
        smoke_path = output_path.with_name("teacher_ood_smoke.jsonl")
        smoke_path.parent.mkdir(parents=True, exist_ok=True)
        with smoke_path.open("w", encoding="utf-8") as handle:
            for item in new_rows:
                handle.write(json.dumps(item, ensure_ascii=False) + "\n")
        assert_file_is_pii_safe(smoke_path)

    if total_in or total_out:
        ledger = record_router_spend(
            category="teacher_ood_gen",
            model=",".join(active_teachers),
            input_tokens=total_in,
            output_tokens=total_out,
            estimated_cost_usd=total_cost,
            note="smoke" if smoke else f"batch_ok={len(new_rows)}",
            ledger_path=ledger_path,
        )

    projected_75 = round((total_cost / len(new_rows)) * 75.0, 4) if new_rows else 0.0
    summary = {
        "smoke": smoke,
        "requested": target_count,
        "succeeded_this_run": len(new_rows),
        "total_docs_saved": len(rows) + (0 if smoke else len(new_rows)),
        "total_segments_this_run": sum(len(r["segments"]) for r in new_rows),
        "error_count": len(errors),
        "errors": errors,
        "total_input_tokens": total_in,
        "total_output_tokens": total_out,
        "cost_this_run_usd": round(total_cost, 6),
        "projected_75_cost_usd": projected_75,
        "ledger_total_usd": ledger["total_usd"],
        "output_path": str(output_path),
    }
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate small multi-teacher OOD HTML batch for GRPO.")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--count", type=int, default=75)
    parser.add_argument("--cap-usd", type=float, default=DEFAULT_TEACHER_OOD_CAP_USD)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--output", type=Path, default=DEFAULT_OOD_OUT)
    parser.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER_PATH)
    args = parser.parse_args(argv)

    summary = generate_ood_batch(
        count=args.count,
        smoke=args.smoke,
        output_path=args.output,
        ledger_path=args.ledger,
        cap_usd=args.cap_usd,
        max_tokens=args.max_tokens,
        workers=args.workers,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
