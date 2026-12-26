from __future__ import annotations

import ast
import json
import re
from pathlib import Path

import pytest
from pydantic import ValidationError

from contracts.schema import DatasetExportRow
from packages.eval_pipeline.privacy import assert_file_is_pii_safe
from packages.eval_pipeline.verifiers import run_deterministic_verifiers
from packages.training import modal_train as mt

MODAL_TRAIN_PATH = Path(__file__).resolve().parents[1] / "packages" / "training" / "modal_train.py"


def test_default_model_and_no_qwen3_or_hf_token_reads() -> None:
    assert mt.DEFAULT_BASE_MODEL == "Qwen/Qwen3.5-0.8B"
    source = MODAL_TRAIN_PATH.read_text(encoding="utf-8")
    assert "Qwen3-0.6B" not in source
    assert "base_qwen3_0.6b" not in source
    assert "optimum-onnx" not in source
    assert "onnxruntime-genai>=0.20.0" in source
    assert "transformers>=5.2.0" in source
    assert "onnxruntime>=1.32.0" in source
    assert not re.search(r"""os\.environ(?:\.get)?\s*\[\s*["']HF_TOKEN["']""", source)
    assert not re.search(r"""os\.environ\.get\s*\(\s*["']HF_TOKEN["']""", source)
    assert not re.search(r"""os\.getenv\s*\(\s*["']HF_TOKEN["']""", source)
    assert "from_dotenv" not in source


def test_all_modal_functions_have_timeout_volume_l4_and_hf_hub_secret() -> None:
    source = MODAL_TRAIN_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source)

    decorated_funcs: dict[str, ast.Call] = {}
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef):
            continue
        for dec in node.decorator_list:
            if (
                isinstance(dec, ast.Call)
                and isinstance(dec.func, ast.Attribute)
                and isinstance(dec.func.value, ast.Name)
                and dec.func.value.id == "app"
                and dec.func.attr == "function"
            ):
                decorated_funcs[node.name] = dec

    assert set(decorated_funcs) == {
        "train_lora",
        "merge_and_export_onnx",
        "run_dry_run_pipeline",
    }

    for fn_name, call in decorated_funcs.items():
        kw = {k.arg: k.value for k in call.keywords if k.arg is not None}
        assert "timeout" in kw, f"{fn_name} missing explicit timeout"
        timeout_node = kw["timeout"]
        if isinstance(timeout_node, ast.Constant):
            assert timeout_node.value == 1800
        elif isinstance(timeout_node, ast.Name):
            assert getattr(mt, timeout_node.id) == 1800
        else:
            raise AssertionError(f"{fn_name} unexpected timeout AST: {ast.dump(timeout_node)}")

        assert "volumes" in kw, f"{fn_name} missing volume mount"
        assert isinstance(kw["volumes"], ast.Dict)
        assert any(
            isinstance(v, ast.Name) and v.id == "volume" for v in kw["volumes"].values
        ), f"{fn_name} must mount domvox-vol"

        assert "secrets" in kw, f"{fn_name} missing hf_hub_secret"
        assert isinstance(kw["secrets"], ast.List)
        assert any(
            isinstance(el, ast.Name) and el.id == "hf_hub_secret" for el in kw["secrets"].elts
        ), f"{fn_name} must attach hf_hub_secret"

        assert "gpu" in kw, f"{fn_name} missing gpu"
        gpu_node = kw["gpu"]
        gpu_val = (
            gpu_node.value
            if isinstance(gpu_node, ast.Constant)
            else getattr(mt, gpu_node.id)
        )
        assert gpu_val == "L4"

    assert mt.VOLUME_NAME == "domvox-vol"
    assert mt.DEFAULT_TIMEOUT_SECONDS == 1800
    assert mt.DRY_RUN_GPU == "L4"


def test_credential_isolation_helpers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HF_HUB_TOKEN", raising=False)
    monkeypatch.setenv("HF_TOKEN", "hf_must_never_be_read")
    monkeypatch.setenv("TEACHER_API_KEY", "teacher_synthetic_key")
    monkeypatch.setenv("OPENAI_API_KEY", "openai_synthetic_key")
    monkeypatch.setenv("JUDGE_API_KEY", "judge_synthetic_key")

    assert mt._get_hf_hub_token(required=False) is None
    with pytest.raises(ValueError, match="HF_HUB_TOKEN"):
        mt._get_hf_hub_token(required=True)

    monkeypatch.setenv("HF_HUB_TOKEN", "hub_synthetic_token")
    assert mt._get_hf_hub_token(required=True) == "hub_synthetic_token"

    env = mt._build_sanitized_subprocess_env()
    assert env["HF_HUB_TOKEN"] == "hub_synthetic_token"
    for blocked in ("HF_TOKEN", "TEACHER_API_KEY", "OPENAI_API_KEY", "JUDGE_API_KEY"):
        assert blocked not in env
    assert env["HF_HOME"] == mt.HF_CACHE_DIR
    assert env["LOGNAME"] == "domvox"


def test_synthetic_dry_run_rows_validate_and_pass_verifiers() -> None:
    rows = mt.build_synthetic_dry_run_rows(10)
    assert len(rows) == 10
    seen_kinds = set()
    seen_modes = set()
    for raw in rows:
        validated = DatasetExportRow.model_validate(raw)
        seen_kinds.add(validated.block_kind)
        seen_modes.add(validated.reading_mode)
        checks = run_deterministic_verifiers(
            validated.raw_html,
            validated.chosen_spoken_text,
            reading_mode=validated.reading_mode,
            kind=validated.block_kind,
            row_count=mt._infer_row_count(validated.raw_html, validated.block_kind),
        )
        assert checks.all_passed, f"{validated.row_id} failed: {checks.model_dump()}"
    assert {"table", "math", "list", "prose"}.issubset(seen_kinds)
    assert seen_modes == {"detailed", "summary"}


def test_load_dataset_rows_from_jsonl_validates_and_rejects_extras(tmp_path: Path) -> None:
    rows = mt.build_synthetic_dry_run_rows(2)
    good_file = tmp_path / "good.jsonl"
    good_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    loaded = mt.load_dataset_rows_from_jsonl(good_file)
    assert len(loaded) == 2

    bad_row = dict(rows[0])
    bad_row["mlflow.user"] = "leaked-user"
    bad_file = tmp_path / "bad.jsonl"
    bad_file.write_text(json.dumps(bad_row) + "\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        mt.load_dataset_rows_from_jsonl(bad_file)


def test_grpo_reward_wrappers_plain_and_conversational() -> None:
    raw_html = (
        "<table><thead><tr><th>Plan</th><th>Price</th></tr></thead>"
        "<tbody><tr><td>Pro</td><td>$29/mo</td></tr></tbody></table>"
    )
    good_text = "The Pro plan costs 29 dollars per month."
    bad_text = "Sure, here is the summary: **Pro** is \\frac{1}{2} free."

    completions = [
        good_text,
        [{"role": "assistant", "content": bad_text}],
    ]
    kwargs = {
        "raw_html": [raw_html, raw_html],
        "reading_mode": ["detailed", "detailed"],
        "kind": ["table", "table"],
        "row_count": [1, 1],
    }

    parity = mt.grpo_numeric_parity_reward(completions, **kwargs)
    hygiene = mt.grpo_tts_hygiene_reward(completions, **kwargs)
    length = mt.grpo_length_budget_reward(completions, **kwargs)
    composite = mt.grpo_composite_reward(completions, **kwargs)

    assert parity[0] == 1.0
    assert parity[1] < parity[0]
    assert hygiene[0] == 1.0
    assert hygiene[1] < hygiene[0]
    assert length[0] == 1.0
    assert composite[0] == 1.0
    assert composite[1] < composite[0]


def test_verify_onnx_export_checks_files_and_size_cap(tmp_path: Path) -> None:
    export_dir = tmp_path / "export_ok"
    onnx_dir = export_dir / "onnx"
    onnx_dir.mkdir(parents=True)
    (export_dir / "config.json").write_text('{"model_type": "qwen3_5_text"}\n', encoding="utf-8")
    (export_dir / "tokenizer.json").write_text("{}\n", encoding="utf-8")
    (onnx_dir / "decoder_model_merged_q4f16.onnx").write_bytes(b"onnx-graph")
    (onnx_dir / "decoder_model_merged_q4f16.onnx_data").write_bytes(b"x" * 1024)

    result = mt.verify_onnx_export(
        export_dir,
        quantization="q4f16",
        max_size_bytes=10_000,
        verify_ort_load=False,
    )
    assert result["onnx_files"] == ["onnx/decoder_model_merged_q4f16.onnx"]
    assert result["total_bytes"] < 10_000

    # Exceeds size limit
    with pytest.raises(RuntimeError, match="exceeding limit"):
        mt.verify_onnx_export(
            export_dir,
            quantization="q4f16",
            max_size_bytes=100,
            verify_ort_load=False,
        )

    # Missing quantized onnx graph
    missing_onnx = tmp_path / "missing_onnx"
    missing_onnx.mkdir()
    (missing_onnx / "config.json").write_text("{}\n", encoding="utf-8")
    (missing_onnx / "tokenizer.json").write_text("{}\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="No quantized ONNX graph"):
        mt.verify_onnx_export(missing_onnx, quantization="q4f16", verify_ort_load=False)

    # Missing config.json
    missing_cfg = tmp_path / "missing_cfg"
    (missing_cfg / "onnx").mkdir(parents=True)
    (missing_cfg / "tokenizer.json").write_text("{}\n", encoding="utf-8")
    (missing_cfg / "onnx" / "model_q4f16.onnx").write_bytes(b"abc")
    with pytest.raises(RuntimeError, match="config.json"):
        mt.verify_onnx_export(missing_cfg, quantization="q4f16", verify_ort_load=False)


def test_validate_cli_options() -> None:
    # Valid dry-run
    mt._validate_cli_options(
        dry_run=True,
        mode="sft",
        quantization="q4f16",
        dataset_path="",
        export_only_adapter_dir="",
        push_to_hub=False,
        hub_repo_id="",
    )

    with pytest.raises(ValueError, match="push-to-hub"):
        mt._validate_cli_options(
            dry_run=True,
            mode="sft",
            quantization="q4f16",
            dataset_path="",
            export_only_adapter_dir="",
            push_to_hub=True,
            hub_repo_id="org/repo",
        )

    with pytest.raises(ValueError, match="dataset-path"):
        mt._validate_cli_options(
            dry_run=False,
            mode="sft",
            quantization="q4f16",
            dataset_path="",
            export_only_adapter_dir="",
            push_to_hub=False,
            hub_repo_id="",
        )

    with pytest.raises(ValueError, match="--mode"):
        mt._validate_cli_options(
            dry_run=True,
            mode="dpo",
            quantization="q4f16",
            dataset_path="",
            export_only_adapter_dir="",
            push_to_hub=False,
            hub_repo_id="",
        )

    with pytest.raises(ValueError, match="--quantization"):
        mt._validate_cli_options(
            dry_run=True,
            mode="sft",
            quantization="fp32",
            dataset_path="",
            export_only_adapter_dir="",
            push_to_hub=False,
            hub_repo_id="",
        )


def test_genai_export_helpers_for_transformers_js() -> None:
    cmd_q4f16 = mt._build_genai_export_command(
        "/tmp/merged", "/tmp/raw", "/tmp/cache", quantization="q4f16", block_size=32
    )
    assert cmd_q4f16[1:3] == ["-m", "onnxruntime_genai.models.builder"]
    assert cmd_q4f16[cmd_q4f16.index("-p") + 1] == "int4"
    assert cmd_q4f16[cmd_q4f16.index("-e") + 1] == "webgpu"
    assert "filename=model_q4f16.onnx" in cmd_q4f16
    assert "exclude_mtp=true" in cmd_q4f16
    assert "op_types_to_quantize=MatMul/Gather" in cmd_q4f16
    assert "block_size=32" in cmd_q4f16
    assert "hf_token=false" in cmd_q4f16

    cmd_q4 = mt._build_genai_export_command(
        "/tmp/merged", "/tmp/raw", "/tmp/cache", quantization="q4", block_size=64
    )
    assert cmd_q4[cmd_q4.index("-e") + 1] == "cpu"
    assert "filename=model_q4.onnx" in cmd_q4
    assert "block_size=64" in cmd_q4

    assert mt._rewrite_cache_name_for_transformers_js("past.0.conv") == "past_conv.0"
    assert mt._rewrite_cache_name_for_transformers_js("present.12.conv") == "present_conv.12"
    assert mt._rewrite_cache_name_for_transformers_js("past.4.recurrent") == "past_recurrent.4"
    assert mt._rewrite_cache_name_for_transformers_js("present.4.recurrent") == "present_recurrent.4"
    assert mt._rewrite_cache_name_for_transformers_js("past_key_values.3.key") == "past_key_values.3.key"
    assert mt._rewrite_cache_name_for_transformers_js("input_ids") == "input_ids"
    assert mt._rewrite_cache_name_for_transformers_js("logits") == "logits"

    cfg_q4f16 = mt._build_transformers_js_config({"hidden_size": 1024}, quantization="q4f16")
    assert cfg_q4f16["architectures"] == ["Qwen3_5ForCausalLM"]
    assert cfg_q4f16["model_type"] == "qwen3_5_text"
    assert cfg_q4f16["transformers.js_config"]["use_external_data_format"] == {"model": 1}
    assert cfg_q4f16["transformers.js_config"]["kv_cache_dtype"] == {"q4f16": "float16"}

    cfg_q4 = mt._build_transformers_js_config({"hidden_size": 1024}, quantization="q4")
    assert "kv_cache_dtype" not in cfg_q4["transformers.js_config"]


def test_modal_train_is_pii_safe(monkeypatch: pytest.MonkeyPatch) -> None:
    # Earlier tests invoke configure_safe_mlflow_env(), which sets LOGNAME="domvox"
    # process-wide and would make getpass.getuser() treat "domvox" as the OS user.
    monkeypatch.delenv("LOGNAME", raising=False)
    assert_file_is_pii_safe(MODAL_TRAIN_PATH)
