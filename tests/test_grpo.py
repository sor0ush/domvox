"""Offline unit tests for packages/grpo/ (seeds, rewards, prompt pool, dual export, isolation)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from packages.grpo.export_bundle import (
    EXPECTED_LINEAR_MATRIX_COUNT,
    assert_repo_not_protected,
    build_dual_format_config,
    build_generation_config,
    map_linear_key_to_base_and_onnx,
)
from packages.grpo.prompt_pool import build_grpo_prompt_pool
from packages.grpo.publish_hub import parse_arm_repo_and_branch
from packages.grpo.rewards import (
    compute_composite_reward,
    score_length_budget_tight,
    score_narration_craft,
    score_numeric_parity_strict,
    score_tts_hygiene_strict,
)
from packages.grpo.seeds import assign_or_get_seed, load_seed_registry


def test_creative_seed_registry_persists_and_is_random(tmp_path: Path) -> None:
    reg = tmp_path / "seeds.json"
    a = assign_or_get_seed("r1", "domvox-qwen3.5-0.8b-grpo-r1", "cfg1", registry_path=reg)
    a_again = assign_or_get_seed("r1", "domvox-qwen3.5-0.8b-grpo-r1", "cfg1", registry_path=reg)
    b = assign_or_get_seed("r2", "domvox-qwen3.5-0.8b-grpo-r2", "cfg2", registry_path=reg)

    assert a["seed"] == a_again["seed"]
    assert a["codename"] == a_again["codename"]
    assert a["seed"] != b["seed"]
    assert 100_000 <= a["seed"] < 100_000_000
    assert a["seed"] != 42
    loaded = load_seed_registry(reg)
    assert set(loaded) == {"r1", "r2"}


def test_strict_numeric_parity_catches_hallucination_and_mcg() -> None:
    html = (
        "<table><caption>API Limits & Vitamin</caption>"
        "<thead><tr><th>Tier</th><th>Tokens (TPM)</th><th>Vitamin D (mcg)</th></tr></thead>"
        "<tbody><tr><td>Sandbox</td><td>40,000</td><td>20</td></tr></tbody></table>"
    )
    bad_spoken = (
        "Here we have a table. Sandbox allows four hundred thousand tokens per minute "
        "and 20 units of vitamin D."
    )
    res_bad = score_numeric_parity_strict(html, bad_spoken, reading_mode="detailed")
    assert not res_bad.passed
    assert "400000" in res_bad.details
    assert "unit:mcg" in res_bad.details

    good_spoken = (
        "Here we have a table of API limits and Vitamin D. Sandbox allows 40,000 tokens per minute "
        "and 20 micrograms of vitamin D."
    )
    res_good = score_numeric_parity_strict(html, good_spoken, reading_mode="detailed")
    assert res_good.passed
    assert res_good.score == 1.0


def test_strict_tts_hygiene_blocks_think_and_short_output() -> None:
    assert score_tts_hygiene_strict("<think>hmm</think> Here is the table.").score == 0.0
    assert score_tts_hygiene_strict("Too short.").score == 0.0
    assert score_tts_hygiene_strict("Here is a clean spoken summary with zero markup.").score == 1.0


def test_summary_length_budget_tight_penalizes_overflow() -> None:
    html = "<table><tr><th>Node</th><th>Value</th></tr>" + "".join(
        f"<tr><td>N{i}</td><td>{i * 10}</td></tr>" for i in range(1, 20)
    ) + "</table>"
    sweet = " ".join(["word"] * 100)
    long_mid = " ".join(["word"] * 180)
    overflow = " ".join(["word"] * 220)

    assert score_length_budget_tight(html, sweet, reading_mode="summary", kind="table").score == 1.0
    mid_s = score_length_budget_tight(html, long_mid, reading_mode="summary", kind="table").score
    ov_s = score_length_budget_tight(html, overflow, reading_mode="summary", kind="table").score
    assert 0.5 <= mid_s < 0.85
    assert ov_s <= 0.40


def test_narration_craft_colon_rule_and_anti_naive_js() -> None:
    math_html = "<div class='eq-box'><math display='block'><mrow><mi>Recall</mi><mo>=</mo><mfrac><mi>TP</mi><mrow><mi>TP</mi><mo>+</mo><mi>FN</mi></mrow></mfrac></mrow></math></div>"
    colon_ctx = {"preceding_text": "The recall metric is given by:"}

    redundant = score_narration_craft(
        math_html,
        "Here is the formula for recall: true positives over true positives plus false negatives.",
        kind="math",
        surrounding_context=colon_ctx,
    )
    direct = score_narration_craft(
        math_html,
        "recall equals true positives over true positives plus false negatives.",
        kind="math",
        surrounding_context=colon_ctx,
    )
    assert direct.score > redundant.score + 0.30

    table_html = "<table><thead><tr><th>Plan</th><th>Price (USD)</th></tr></thead><tbody><tr><td>Starter</td><td>$0</td></tr></tbody></table>"
    naive_dump = "Table: Columns are Plan, Price. Row 1: Starter not applicable. Row 2: Growth not applicable. For Starter: $0. For Growth: $29."
    naive_res = score_narration_craft(table_html, naive_dump, kind="table", surrounding_context={})
    assert not naive_res.passed
    assert naive_res.score < 0.35


def test_composite_reward_anti_hack_gate() -> None:
    dirty = compute_composite_reward(
        numeric_parity=1.0,
        tts_hygiene=0.0,
        length_budget=1.0,
        narration_craft=1.0,
        semantic_judge=1.0,
    )
    assert dirty <= 0.15

    naive_hack = compute_composite_reward(
        numeric_parity=1.0,
        tts_hygiene=1.0,
        length_budget=1.0,
        narration_craft=0.1,
        semantic_judge=0.0,
    )
    clean_good = compute_composite_reward(
        numeric_parity=1.0,
        tts_hygiene=1.0,
        length_budget=1.0,
        narration_craft=0.95,
        semantic_judge=0.90,
    )
    assert clean_good > naive_hack + 0.35


def test_export_key_mapping_and_protected_repos() -> None:
    with pytest.raises(RuntimeError):
        assert_repo_not_protected("Sor0ush/domvox-qwen3.5-0.8b-onnx")
    with pytest.raises(RuntimeError):
        assert_repo_not_protected("domvox-traces")
    assert_repo_not_protected("domvox-qwen3.5-0.8b-grpo-sft-r1")

    base_k, onnx_p = map_linear_key_to_base_and_onnx(
        "base_model.model.model.layers.0.linear_attn.in_proj_qkv.lora_A.weight"
    )
    assert base_k == "model.language_model.layers.0.linear_attn.in_proj_qkv.weight"
    assert onnx_p == "model_layers_0_gdn_in_proj_qkv_MatMul_weight"

    base_k2, onnx_p2 = map_linear_key_to_base_and_onnx("model.layers.3.self_attn.q_proj.weight")
    assert base_k2 == "model.language_model.layers.3.self_attn.q_proj.weight"
    assert onnx_p2 == "model_layers_3_attn_q_proj_MatMul_weight"

    cfg = build_dual_format_config({"architectures": ["Qwen3_5ForConditionalGeneration"], "model_type": "qwen3_5"})
    assert cfg["model_type"] == "qwen3_5"
    assert cfg["transformers.js_config"]["use_external_data_format"]["decoder_model_merged"] == 1
    assert build_generation_config({})["eos_token_id"] == [248044, 248046]
    assert EXPECTED_LINEAR_MATRIX_COUNT == 150


def test_prompt_pool_zero_leakage(tmp_path: Path) -> None:
    dataset_dir = Path("artifacts/dataset_export/data")
    if not (dataset_dir / "test.jsonl").is_file():
        pytest.skip("dataset_export not present locally")

    summary = build_grpo_prompt_pool(
        dataset_dir=dataset_dir,
        samples_dir=Path("corpus/samples"),
        teacher_ood_path=tmp_path / "none.jsonl",
        pool_out=tmp_path / "pool.jsonl",
        full_out=tmp_path / "full.jsonl",
        calib_out=tmp_path / "calib.jsonl",
    )
    assert summary["zero_leakage_verified"] is True
    assert summary["pool_count"] >= 700
    assert summary["calibration_items"] == 20
    pool_rows = [json.loads(line) for line in (tmp_path / "pool.jsonl").read_text().splitlines() if line.strip()]
    assert any(r["source"] == "rejected_clean" for r in pool_rows)
    assert any(r["source"] == "python_ood" for r in pool_rows)


def test_parse_arm_repo_and_branch_handles_stopped_and_suffix() -> None:
    seeds = {
        "grpo-sft-r1": {"repo_name": "domvox-qwen3.5-0.8b-grpo-sft-r1"},
        "grpo-sel-r3": {"repo_name": "domvox-qwen3.5-0.8b-grpo-sel-r3"},
    }
    assert parse_arm_repo_and_branch(
        "grpo-sft-r1-ep2",
        "onnx:Sor0ush/domvox-qwen3.5-0.8b-grpo-sft-r1@epoch-2:q4",
        seeds,
    ) == ("grpo-sft-r1", "domvox-qwen3.5-0.8b-grpo-sft-r1", "epoch-2")
    assert parse_arm_repo_and_branch(
        "grpo-sel-r3-stopped-s184",
        "onnx:Sor0ush/domvox-qwen3.5-0.8b-grpo-sel-r3@stopped-s184:q4",
        seeds,
    ) == ("grpo-sel-r3", "domvox-qwen3.5-0.8b-grpo-sel-r3", "stopped-s184")
    assert parse_arm_repo_and_branch("grpo-sft-r1-ep1", None, seeds) == (
        "grpo-sft-r1",
        "domvox-qwen3.5-0.8b-grpo-sft-r1",
        "epoch-1",
    )
    assert parse_arm_repo_and_branch("grpo-sel-r3-stopped-s99", None, seeds) == (
        "grpo-sel-r3",
        "domvox-qwen3.5-0.8b-grpo-sel-r3",
        "stopped-s99",
    )


def test_eval_q4_onnx_cache_dir_args(tmp_path: Path) -> None:
    from packages.grpo import eval_q4_onnx

    calls: dict[str, object] = {}
    src = Path(eval_q4_onnx.__file__).read_text(encoding="utf-8")
    assert '"--cache-dir"' in src
    assert '"--cleanup-cache"' in src
    assert "load_project_env" in src
    assert "shutil.rmtree(model_dir, ignore_errors=True)" in src
    assert calls == {}


def test_v2_rewards_catch_repetition_malformed_and_cell_dump() -> None:
    math_html = "<math display='block'><mrow><mi>L</mi><mo>=</mo><mfrac><mrow><mn>11</mn><msup><mi>n</mi><mn>4</mn></msup></mrow><mn>7</mn></mfrac></mrow></math>"
    ctx = {"preceding_text": "Auditors should verify three-dimensional Euclidean distance using the baseline published here:"}
    rep = score_narration_craft(
        math_html,
        "Auditors should verify three-dimensional Euclidean distance: L equals eleven n to the fourth over seven.",
        kind="math",
        surrounding_context=ctx,
        reward_version="v2",
    )
    assert not rep.passed
    assert "preceding_text" in rep.details

    intro_ctx = {"preceding_text": "The latency comparison reads directly below."}
    redundant = score_narration_craft(
        "<table><tr><th>Tier</th><th>RPM</th></tr><tr><td>Build</td><td>600</td></tr></table>",
        "Now for the latency comparison across tiers. Build allows sixty hundred requests per minute.",
        kind="table",
        surrounding_context=intro_ctx,
        reward_version="v2",
    )
    assert not redundant.passed
    assert "malformed hundred" in redundant.details

    zero_bad = score_narration_craft(
        "<table><tr><th>Quarter</th><th>EPS</th></tr><tr><td>Q2</td><td>0.0</td></tr></table>",
        "Q2 diluted earnings per share is positive 0.0 pounds per share.",
        kind="table",
        surrounding_context={},
        reward_version="v2",
    )
    assert not zero_bad.passed
    assert "signed zero" in zero_bad.details

    # Summary v2 sweet spot & anti-cell-dump check on large table (>=6 rows, >=18 numbers).
    rows = "".join(f"<tr><td>M{i}</td><td>{10+i}</td><td>{20+i}</td><td>{30+i}</td></tr>" for i in range(1, 8))
    big_tbl = f"<table><thead><tr><th>M</th><th>A</th><th>B</th><th>C</th></tr></thead><tbody>{rows}</tbody></table>"
    recite_all = " ".join(str(x) for x in list(range(11, 18)) + list(range(21, 28)) + list(range(31, 38))) + " " + " ".join(["words"] * 40)
    dump_res = score_length_budget_tight(big_tbl, recite_all, reading_mode="summary", kind="table", row_count=7, reward_version="v2")
    assert not dump_res.passed
    assert "Cell-dump" in dump_res.details

    concise_ok = " ".join(["summary"] * 75)
    ok_res = score_length_budget_tight(big_tbl, concise_ok, reading_mode="summary", kind="table", row_count=7, reward_version="v2")
    assert ok_res.passed
    assert ok_res.score == 1.0

    # New v2 presets compute cleanly.
    for preset in ("v2_balanced", "v2_clarity"):
        val = compute_composite_reward(
            numeric_parity=0.95,
            tts_hygiene=1.0,
            length_budget=1.0,
            narration_craft=0.95,
            semantic_judge=0.9,
            preset=preset,
        )
        assert 0.85 < val <= 1.0


def test_stage2_prompt_pool_zero_leakage(tmp_path: Path) -> None:
    dataset_dir = Path("artifacts/dataset_export/data")
    if not (dataset_dir / "test.jsonl").is_file():
        pytest.skip("dataset_export not present locally")
    from packages.grpo.stage2_pool import build_stage2_prompt_pool

    summary = build_stage2_prompt_pool(
        dataset_dir=dataset_dir,
        samples_dir=Path("corpus/samples"),
        teacher_ood_path=Path("artifacts/grpo/teacher_ood_html.jsonl"),
        pool_out=tmp_path / "stage2_pool.jsonl",
        calib_out=tmp_path / "calib.jsonl",
    )
    assert summary["zero_leakage_verified"] is True
    assert summary["pool_count"] >= 680
    assert summary["table_summary_share"] >= 0.35


def test_modal_grpo_no_pipe_deadlock_and_judge_failfast() -> None:
    modal_src = Path("packages/grpo/modal_grpo.py").read_text(encoding="utf-8")
    fn_block = modal_src.split("def _start_local_vllm_judge", 1)[1].split("\ndef _stop_proc", 1)[0]
    assert "stdout=subprocess.PIPE" not in fn_block
    assert "/tmp/vllm_judge.log" in fn_block
    trainer_src = Path("packages/grpo/train_grpo_lor.py").read_text(encoding="utf-8")
    assert "zero_judge_streak" in trainer_src


def test_privacy_guards_block_spend_and_router_host(tmp_path: Path) -> None:
    from packages.grpo.benchmark_compare import render_markdown_report
    from packages.grpo.export_bundle import scan_export_dir_for_secrets
    from packages.grpo.teacher_ood_gen import DEFAULT_LEDGER_PATH

    assert "tmp" in DEFAULT_LEDGER_PATH.parts

    leak_file = tmp_path / "manifest.json"
    bad_host = "router" + ".huggingface.co"
    bad_key = "router_spend" + "_total_usd"
    leak_file.write_text(json.dumps({"url": f"https://{bad_host}/v1", bad_key: 1.23}), encoding="utf-8")
    assert scan_export_dir_for_secrets(tmp_path) == ["manifest.json"]

    rep = {
        "test_row_count": 185,
        "judge_model": "openai:/mock",
        "judge_rubric_uri": "prompts:/judge-rubric/1@aligned-v1",
        "ranked_grpo_arms": [],
        "arms": {},
        "paired_vs_sft": {},
        "recommendations": [],
        "seeds_registry": {},
    }
    md = render_markdown_report(rep)
    assert "Router API spend" not in md
    assert "hard cap" not in md
