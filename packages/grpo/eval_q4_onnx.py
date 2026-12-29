"""Held-out 185-row browser split-q4 ONNX evaluator with local deterministic + judge scoring.

Runs greedy decoding on the exact exported `embed_tokens_q4.onnx` + `decoder_model_merged_q4.onnx`
graph across parallel CPU workers so results reflect real browser q4 weights faithfully.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import shutil
import sys
import time
import types
from pathlib import Path
from typing import Any

import numpy as np

os.environ.pop("HF_TOKEN", None)
STOP_TOKEN_IDS = (248044, 248046)
STUDENT_PROMPT_URI = "prompts:/student-system-prompt/1"


def _ensure_pkg_importable(pkg_root: str) -> None:
    if pkg_root not in sys.path:
        sys.path.insert(0, pkg_root)
    if "packages.eval_pipeline.verifiers" in sys.modules:
        return
    try:
        import mlflow  # noqa: F401
        import packages.eval_pipeline.verifiers  # noqa: F401
        return
    except ImportError:
        pass
    stub_names = ("mlflow", "mlflow.entities", "mlflow.genai", "mlflow.genai.scorers")
    mlflow_mod = types.ModuleType("mlflow")
    entities_mod = types.ModuleType("mlflow.entities")
    genai_mod = types.ModuleType("mlflow.genai")
    scorers_mod = types.ModuleType("mlflow.genai.scorers")

    class _Feedback:
        def __init__(self, **kwargs: Any) -> None:
            self.__dict__.update(kwargs)

    entities_mod.Feedback = _Feedback  # type: ignore[attr-defined]
    scorers_mod.scorer = lambda fn: fn  # type: ignore[attr-defined]
    sys.modules["mlflow"] = mlflow_mod
    sys.modules["mlflow.entities"] = entities_mod
    sys.modules["mlflow.genai"] = genai_mod
    sys.modules["mlflow.genai.scorers"] = scorers_mod
    try:
        import packages.eval_pipeline.verifiers  # noqa: F401
    finally:
        for name in stub_names:
            sys.modules.pop(name, None)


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


def _format_user_prompt(row: dict[str, Any]) -> str:
    ctx = row.get("surrounding_context") or {}
    ctx_json = json.dumps(
        {
            "document_title": ctx.get("document_title"),
            "heading_path": ctx.get("heading_path", []),
            "caption": ctx.get("caption"),
            "preceding_text": ctx.get("preceding_text"),
            "following_text": ctx.get("following_text"),
        },
        ensure_ascii=False,
    )
    return (
        f"Reading mode: {row.get('reading_mode', 'detailed')}\n"
        f"Block kind: {row.get('block_kind', 'table')}\n"
        f"Surrounding context: {ctx_json}\n\n"
        f"Source HTML:\n{row.get('raw_html', '')}"
    )


_WORKER_STATE: dict[str, Any] = {}


def _init_worker(model_dir: str, system_prompt: str, intra_threads: int) -> None:
    import onnxruntime as ort
    from transformers import AutoTokenizer

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = intra_threads
    embed_sess = ort.InferenceSession(f"{model_dir}/onnx/embed_tokens_q4.onnx", sess_options=opts, providers=["CPUExecutionProvider"])
    decoder_sess = ort.InferenceSession(f"{model_dir}/onnx/decoder_model_merged_q4.onnx", sess_options=opts, providers=["CPUExecutionProvider"])
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    _WORKER_STATE.update(
        {
            "embed_sess": embed_sess,
            "decoder_sess": decoder_sess,
            "tokenizer": tokenizer,
            "system_prompt": system_prompt,
            "in_meta": decoder_sess.get_inputs(),
            "out_names": [o.name for o in decoder_sess.get_outputs()],
        }
    )


def _eval_chunk(args: tuple[list[dict[str, Any]], int, str]) -> list[dict[str, Any]]:
    rows, max_new_tokens, artifact_id = args
    embed_sess = _WORKER_STATE["embed_sess"]
    decoder_sess = _WORKER_STATE["decoder_sess"]
    tokenizer = _WORKER_STATE["tokenizer"]
    system_prompt = _WORKER_STATE["system_prompt"]
    in_meta = _WORKER_STATE["in_meta"]
    out_names = _WORKER_STATE["out_names"]

    def _empty_state() -> dict[str, np.ndarray]:
        state: dict[str, np.ndarray] = {}
        for meta in in_meta:
            name = meta.name
            if name.startswith("past_conv."):
                state[name] = np.zeros((1, 6144, 3), dtype=np.float32)
            elif name.startswith("past_recurrent."):
                state[name] = np.zeros((1, 16, 128, 128), dtype=np.float32)
            elif name.startswith("past_key_values."):
                state[name] = np.zeros((1, 2, 0, 256), dtype=np.float32)
        return state

    def _next_state(out_map: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        nxt: dict[str, np.ndarray] = {}
        for k, v in out_map.items():
            if k.startswith("present_conv."):
                nxt[k.replace("present_conv.", "past_conv.", 1)] = v
            elif k.startswith("present_recurrent."):
                nxt[k.replace("present_recurrent.", "past_recurrent.", 1)] = v
            elif k.startswith("present."):
                nxt[k.replace("present.", "past_key_values.", 1)] = v
        return nxt

    preds: list[dict[str, Any]] = []
    for row in rows:
        t0 = time.perf_counter()
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": _format_user_prompt(row)},
        ]
        prompt_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        input_ids = np.array([tokenizer(prompt_text, add_special_tokens=False)["input_ids"]], dtype=np.int64)
        prompt_len = int(input_ids.shape[1])

        embeds = embed_sess.run(None, {"input_ids": input_ids})[0]
        feed: dict[str, np.ndarray] = {
            "inputs_embeds": embeds,
            "attention_mask": np.ones((1, prompt_len), dtype=np.int64),
            "position_ids": np.broadcast_to(np.arange(prompt_len, dtype=np.int64)[None, None, :], (3, 1, prompt_len)).copy(),
            "num_logits_to_keep": np.array(1, dtype=np.int64),
            **_empty_state(),
        }
        out_map = dict(zip(out_names, decoder_sess.run(out_names, feed)))
        logits = np.asarray(out_map["logits"], dtype=np.float32)[:, -1, :].ravel()
        next_tok = int(np.argmax(logits))
        cur_state = _next_state(out_map)

        generated: list[int] = []
        for step in range(1, max_new_tokens + 1):
            if next_tok in STOP_TOKEN_IDS:
                break
            generated.append(next_tok)
            if step == max_new_tokens:
                break
            step_emb = embed_sess.run(None, {"input_ids": np.array([[next_tok]], dtype=np.int64)})[0]
            total_len = prompt_len + step
            feed = {
                "inputs_embeds": step_emb,
                "attention_mask": np.ones((1, total_len), dtype=np.int64),
                "position_ids": np.full((3, 1, 1), total_len - 1, dtype=np.int64),
                "num_logits_to_keep": np.array(1, dtype=np.int64),
                **cur_state,
            }
            out_map = dict(zip(out_names, decoder_sess.run(out_names, feed)))
            logits = np.asarray(out_map["logits"], dtype=np.float32)[:, -1, :].ravel()
            next_tok = int(np.argmax(logits))
            cur_state = _next_state(out_map)

        spoken = _clean_output(tokenizer.decode(generated, skip_special_tokens=True))
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        preds.append(
            {
                "row_id": row["row_id"],
                "doc_id": row["doc_id"],
                "segment_id": row["segment_id"],
                "block_kind": row["block_kind"],
                "reading_mode": row["reading_mode"],
                "backend": "finetuned_onnx",
                "spoken_text": spoken,
                "latency_ms": latency_ms,
                "input_tokens": prompt_len,
                "output_tokens": len(generated),
                "estimated_cost_usd": 0.0,
                "corpus_version": row["corpus_version"],
                "parser_version": "py-html-v1.0",
                "prompt_uri": STUDENT_PROMPT_URI,
                "model_artifact_id": artifact_id,
                "provider_base_url": None,
            }
        )
    return preds


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo = int(idx)
    hi = min(lo + 1, len(ordered) - 1)
    return round(ordered[lo] + (ordered[hi] - ordered[lo]) * (idx - lo), 2)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate split q4 ONNX model on 185 test rows.")
    parser.add_argument("--pkg-root", type=str, default="/work/domvox_pkg")
    parser.add_argument("--model-dir", type=Path, default=None)
    parser.add_argument("--hf-repo", type=str, default=None)
    parser.add_argument("--hf-revision", type=str, default="main")
    parser.add_argument("--arm-id", type=str, required=True)
    parser.add_argument("--test-path", type=Path, default=Path("/work/data/test.jsonl"))
    parser.add_argument("--out-dir", type=Path, default=Path("/work/eval_out"))
    parser.add_argument("--cache-dir", type=Path, default=Path("/work/eval_cache"))
    parser.add_argument("--cleanup-cache", action="store_true")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--max-items", type=int, default=None)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--intra-threads", type=int, default=4)
    parser.add_argument("--judge-url", type=str, default=None)
    parser.add_argument("--judge-model", type=str, default="Qwen/Qwen2.5-14B-Instruct")
    args = parser.parse_args(argv)

    _ensure_pkg_importable(args.pkg_root)
    from packages.eval_pipeline.html_parser import inspect_html_structure
    from packages.eval_pipeline.verifiers import run_deterministic_verifiers
    from packages.grpo.export_bundle import STUDENT_SYSTEM_PROMPT
    from packages.grpo.rewards import (
        score_local_semantic_judge_batch,
        score_narration_craft,
        score_numeric_parity_strict,
    )

    if args.model_dir is None:
        if not args.hf_repo:
            raise ValueError("Provide either --model-dir or --hf-repo.")
        from huggingface_hub import snapshot_download

        if not os.environ.get("HF_HUB_TOKEN", "").strip():
            try:
                from packages.eval_pipeline.clients import load_project_env

                load_project_env()
            except Exception:
                pass
            os.environ.pop("HF_TOKEN", None)

        token = os.environ.get("HF_HUB_TOKEN", "").strip() or None
        local_dl = args.cache_dir / args.arm_id
        snapshot_download(
            repo_id=args.hf_repo,
            revision=args.hf_revision,
            local_dir=str(local_dl),
            token=token,
            allow_patterns=[
                "config.json",
                "generation_config.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "chat_template.jinja",
                "onnx/embed_tokens_q4.onnx",
                "onnx/embed_tokens_q4.onnx_data",
                "onnx/decoder_model_merged_q4.onnx",
                "onnx/decoder_model_merged_q4.onnx_data",
            ],
        )
        model_dir = local_dl
        artifact_id = f"onnx:{args.hf_repo}@{args.hf_revision}:q4"
    else:
        model_dir = args.model_dir
        artifact_id = f"onnx:{args.arm_id}@q4"

    rows = [json.loads(line) for line in args.test_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.max_items is not None:
        rows = rows[: args.max_items]

    t0 = time.time()
    n_workers = max(1, min(args.workers, len(rows)))
    chunks = [rows[i::n_workers] for i in range(n_workers)]
    all_preds: list[dict[str, Any]] = []
    if n_workers == 1:
        _init_worker(str(model_dir), STUDENT_SYSTEM_PROMPT, args.intra_threads)
        all_preds = _eval_chunk((rows, args.max_new_tokens, artifact_id))
    else:
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=n_workers,
            initializer=_init_worker,
            initargs=(str(model_dir), STUDENT_SYSTEM_PROMPT, args.intra_threads),
        ) as pool:
            for part in pool.map(_eval_chunk, [(c, args.max_new_tokens, artifact_id) for c in chunks]):
                all_preds.extend(part)

    if args.cleanup_cache and args.model_dir is None:
        shutil.rmtree(model_dir, ignore_errors=True)

    pred_by_id = {p["row_id"]: p for p in all_preds}
    ordered_preds = [pred_by_id[r["row_id"]] for r in rows]

    # Deterministic + craft scoring.
    np_ok = hyg_ok = len_ok = det_ok = np_strict_ok = craft_ok = 0
    judge_items: list[dict[str, Any]] = []
    for row, pred in zip(rows, ordered_preds):
        rc = None
        if row["block_kind"] == "table":
            meta = inspect_html_structure(row["raw_html"], kind="table", reading_mode=row["reading_mode"])
            rc = meta.get("row_count")
        checks = run_deterministic_verifiers(
            row["raw_html"],
            pred["spoken_text"],
            reading_mode=row["reading_mode"],
            kind=row["block_kind"],
            row_count=rc,
        )
        cmap = {c.name: c.passed for c in checks.checks}
        np_ok += int(bool(cmap.get("numeric_parity")))
        hyg_ok += int(bool(cmap.get("tts_hygiene")))
        len_ok += int(bool(cmap.get("length_budget")))
        det_ok += int(bool(checks.all_passed))
        nps = score_numeric_parity_strict(
            row["raw_html"],
            pred["spoken_text"],
            reading_mode=row["reading_mode"],
            row_count=rc,
            surrounding_context=row.get("surrounding_context"),
        )
        nc = score_narration_craft(
            row["raw_html"],
            pred["spoken_text"],
            reading_mode=row["reading_mode"],
            kind=row["block_kind"],
            surrounding_context=row.get("surrounding_context"),
        )
        np_strict_ok += int(nps.passed)
        craft_ok += int(nc.passed)
        judge_items.append(
            {
                "raw_html": row["raw_html"],
                "reading_mode": row["reading_mode"],
                "kind": row["block_kind"],
                "surrounding_context": row.get("surrounding_context") or {},
                "spoken_text": pred["spoken_text"],
            }
        )

    local_judge_pass: int | None = None
    local_judge_mean: float | None = None
    if args.judge_url:
        jres = score_local_semantic_judge_batch(
            judge_items,
            judge_url=args.judge_url,
            judge_model=args.judge_model,
            max_workers=16,
        )
        local_judge_pass = sum(1 for x in jres if x["passed"])
        local_judge_mean = round(sum(x["reward"] for x in jres) / len(jres), 4) if jres else 0.0

    n = len(rows)
    lats = [float(p["latency_ms"]) for p in ordered_preds]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = args.out_dir / f"{args.arm_id}_preds.jsonl"
    with pred_path.open("w", encoding="utf-8") as fh:
        for pred in ordered_preds:
            fh.write(json.dumps(pred, ensure_ascii=False) + "\n")

    summary = {
        "arm_id": args.arm_id,
        "artifact_id": artifact_id,
        "item_count": n,
        "elapsed_s": round(time.time() - t0, 1),
        "numeric_parity_rate": round(np_ok / n, 4),
        "numeric_parity_strict_rate": round(np_strict_ok / n, 4),
        "tts_hygiene_rate": round(hyg_ok / n, 4),
        "length_budget_rate": round(len_ok / n, 4),
        "det_all_passed_rate": round(det_ok / n, 4),
        "narration_craft_rate": round(craft_ok / n, 4),
        "local_judge_pass_rate": round(local_judge_pass / n, 4) if local_judge_pass is not None else None,
        "local_judge_mean_reward": local_judge_mean,
        "empty_count": sum(1 for p in ordered_preds if not p["spoken_text"].strip()),
        "avg_word_count": round(sum(len(p["spoken_text"].split()) for p in ordered_preds) / n, 1),
        "p50_latency_ms": _percentile(lats, 50.0),
        "p95_latency_ms": _percentile(lats, 95.0),
        "preds_path": str(pred_path),
    }
    (args.out_dir / f"{args.arm_id}_local_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print("DOMVOX_Q4_EVAL_JSON=" + json.dumps(summary, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
