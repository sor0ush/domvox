from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from packages.eval_pipeline.privacy import assert_file_is_pii_safe
from packages.training import hf_jobs, hf_train_worker as hw, modal_train as mt

WORKER_PATH = Path(hf_jobs.HF_TRAIN_WORKER_PATH)
LAUNCHER_PATH = Path(hf_jobs.__file__)


def test_worker_pep723_prompt_sync_and_no_legacy_token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LOGNAME", raising=False)
    text = WORKER_PATH.read_text(encoding="utf-8")
    assert text.startswith("# /// script\n")
    assert "# ///\n" in text
    assert 'os.environ.get("HF_TOKEN"' not in text
    assert "from contracts" not in text
    assert "from packages" not in text
    assert hw.STUDENT_SYSTEM_PROMPT == mt.STUDENT_SYSTEM_PROMPT
    assert hw.QWEN35_LORA_TARGET_MODULES == mt.QWEN35_LORA_TARGET_MODULES
    assert_file_is_pii_safe(WORKER_PATH)
    assert_file_is_pii_safe(LAUNCHER_PATH)


def test_prompt_completion_example_and_dry_run_rows() -> None:
    class _FakeTokenizer:
        eos_token = "<|im_end|>"

        def apply_chat_template(
            self,
            messages: list[dict[str, str]],
            *,
            tokenize: bool = False,
            add_generation_prompt: bool = False,
            enable_thinking: bool = True,
        ) -> str:
            assert tokenize is False
            assert enable_thinking is False
            parts = [f"<{m['role']}>{m['content']}</{m['role']}>" for m in messages]
            if add_generation_prompt:
                parts.append("<assistant>")
            return "".join(parts)

    rows = hw.build_synthetic_dry_run_rows(count=10)
    assert len(rows) == 10
    tok = _FakeTokenizer()
    ex = hw.build_prompt_completion_example(tok, rows[0])
    assert ex["prompt"].endswith("<assistant>")
    assert rows[0]["chosen_spoken_text"] in ex["completion"]
    assert ex["completion"].endswith("</assistant>")


def test_export_helpers_and_verify_onnx_export(tmp_path: Path) -> None:
    cmd = hw._build_genai_export_command("/m", "/o", "/c", quantization="q4f16", block_size=32)
    assert "onnxruntime_genai.models.builder" in cmd
    assert "hf_token=false" in cmd
    assert "webgpu" in cmd

    assert hw._rewrite_cache_name_for_transformers_js("past.3.conv") == "past_conv.3"
    assert hw._rewrite_cache_name_for_transformers_js("present.7.recurrent") == "present_recurrent.7"
    assert hw._rewrite_cache_name_for_transformers_js("logits") == "logits"

    cfg = hw._build_transformers_js_config({"hidden_size": 1024}, quantization="q4f16")
    assert cfg["model_type"] == "qwen3_5_text"
    assert cfg["transformers.js_config"]["kv_cache_dtype"]["q4f16"] == "float16"

    export_dir = tmp_path / "export"
    (export_dir / "onnx").mkdir(parents=True)
    (export_dir / "config.json").write_text("{}", encoding="utf-8")
    (export_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    (export_dir / "onnx" / "model_q4f16.onnx").write_bytes(b"onnx-placeholder")
    (export_dir / "onnx" / "model_q4f16.onnx_data").write_bytes(b"weights")

    res = hw.verify_onnx_export(export_dir, quantization="q4f16", max_size_bytes=10_000, verify_ort_load=False)
    assert res["total_bytes"] > 0
    assert res["onnx_files"] == ["onnx/model_q4f16.onnx"]

    with pytest.raises(RuntimeError, match="exceeding limit"):
        hw.verify_onnx_export(export_dir, quantization="q4f16", max_size_bytes=10, verify_ort_load=False)


def test_hf_jobs_validation_log_parsing_and_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("LOGNAME", raising=False)
    monkeypatch.setenv("HF_HUB_TOKEN", "hub_synthetic_tok_123")

    with pytest.raises(ValueError, match="cannot be combined"):
        hf_jobs.validate_job_options(
            dry_run=True,
            flavor="l4x1",
            quantization="q4f16",
            timeout_minutes=30,
            max_length=2048,
            push_to_hub=True,
        )
    with pytest.raises(ValueError, match="Unsupported flavor"):
        hf_jobs.validate_job_options(
            dry_run=True,
            flavor="bad-gpu",
            quantization="q4f16",
            timeout_minutes=30,
            max_length=2048,
            push_to_hub=False,
        )

    parsed, lines = hf_jobs.parse_job_result_from_logs(
        ["hello\nDOMVOX_JOB_RESULT_", 'JSON={"train":{"steps_completed":2},"export":{"total_mb":512.0}}\n']
    )
    assert parsed is not None
    assert parsed["train"]["steps_completed"] == 2
    assert len(lines) == 2

    class _FakeHubApi:
        def __init__(self) -> None:
            self.run_kwargs: dict[str, Any] = {}

        def whoami(self) -> dict[str, Any]:
            return {"name": "synthhandle99"}

        def run_uv_job(self, **kwargs: Any) -> SimpleNamespace:
            self.run_kwargs = kwargs
            return SimpleNamespace(id="job-synth-001")

        def wait_for_job(self, **kwargs: Any) -> SimpleNamespace:
            return SimpleNamespace(status=SimpleNamespace(stage="COMPLETED", message=None))

        def fetch_job_logs(self, **kwargs: Any) -> list[str]:
            payload = {
                "train": {"steps_completed": 2, "train_loss": 1.23, "eval_loss": 1.11},
                "export": {"total_mb": 512.4, "quantization": "q4f16"},
                "pushed_to_hub": True,
            }
            return ["training done\n", f"{hf_jobs.RESULT_PREFIX}{json.dumps(payload)}\n"]

        def list_repo_files(self, **kwargs: Any) -> list[str]:
            return [
                "README.md",
                "config.json",
                "tokenizer.json",
                "training_manifest.json",
                "onnx/model_q4f16.onnx",
                "onnx/model_q4f16.onnx_data",
            ]

    fake_api = _FakeHubApi()
    result_path = tmp_path / "artifacts" / "res.json"
    summary = hf_jobs.launch_hf_training_job(
        dry_run=False,
        flavor="a100-large",
        timeout_minutes=60,
        push_to_hub=True,
        result_out=result_path,
        hub_api_override=fake_api,
    )
    assert fake_api.run_kwargs["secrets"] == {"HF_HUB_TOKEN": "hub_synthetic_tok_123"}
    assert "synthhandle99" not in " ".join(fake_api.run_kwargs["script_args"])
    assert summary["stage"] == "COMPLETED"
    assert summary["pushed_to_hub"] is True
    assert "synthhandle99" not in result_path.read_text(encoding="utf-8")
    assert_file_is_pii_safe(result_path)


def test_update_model_card_render_and_patch_configs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from packages.training.update_model_card import (
        STOP_TOKEN_IDS,
        patch_transformers_js_configs,
        render_model_card,
        update_and_publish_model_card,
    )

    monkeypatch.delenv("LOGNAME", raising=False)
    gen_cfg, tok_cfg = patch_transformers_js_configs(
        {"eos_token_id": 248044, "use_cache": True},
        {"eos_token": "<|im_end|>"},
        "{{ messages }}",
    )
    assert gen_cfg["eos_token_id"] == STOP_TOKEN_IDS
    assert tok_cfg["chat_template"] == "{{ messages }}"

    train_path = Path("artifacts/t17_hf_job_result.json")
    bench_path = Path("artifacts/t19_benchmark_report.json")
    md = render_model_card(
        json.loads(train_path.read_text(encoding="utf-8")),
        json.loads(bench_path.read_text(encoding="utf-8")),
    )
    assert "68.65%" in md
    assert "enable_thinking: false" in md
    assert "eos_token_id: [248044, 248046]" in md
    assert "Sor0ush/domvox-qwen3.5-0.8b-onnx" in md
    assert "Sor0ush/domvox-traces" in md
    assert "<hf-user>" not in md
    assert "Gen Cost" not in md
    assert "API cost" not in md

    out_path = tmp_path / "model_card.md"
    res = update_and_publish_model_card(
        train_result_path=train_path,
        benchmark_report_path=bench_path,
        output_path=out_path,
        push_to_hub=False,
    )
    assert res["pushed_to_hub"] is False
    assert res["model_repo_id"] == "Sor0ush/domvox-qwen3.5-0.8b-onnx"
    assert res["patched_onnx_kv_dims"] == 0
    assert out_path.is_file()
    assert_file_is_pii_safe(out_path)


def test_patch_onnx_kv_cache_dim_helpers() -> None:
    from packages.training.update_model_card import patch_onnx_kv_cache_dim_proto

    class _FakeDim:
        def __init__(self, dim_param: str = "", dim_value: int = 0) -> None:
            self.dim_param = dim_param
            self.dim_value = dim_value

        def ClearField(self, name: str) -> None:
            if name == "dim_param":
                self.dim_param = ""

    class _FakeType:
        def __init__(self, dims: list[_FakeDim], is_tensor: bool = True) -> None:
            self._is_tensor = is_tensor
            self.tensor_type = SimpleNamespace(shape=SimpleNamespace(dim=dims))

        def HasField(self, name: str) -> bool:
            return name == "tensor_type" and self._is_tensor

    def _make_proto() -> SimpleNamespace:
        return SimpleNamespace(
            graph=SimpleNamespace(
                input=[
                    SimpleNamespace(
                        name="past_key_values.3.key",
                        type=_FakeType([_FakeDim("batch_size"), _FakeDim(dim_value=2), _FakeDim("past_seq"), _FakeDim("kv_cache_dim")]),
                    ),
                    SimpleNamespace(
                        name="past_conv.0",
                        type=_FakeType([_FakeDim("batch_size"), _FakeDim(dim_value=6144), _FakeDim(dim_value=3)]),
                    ),
                ],
                output=[
                    SimpleNamespace(
                        name="present.3.key",
                        type=_FakeType([_FakeDim("batch_size"), _FakeDim(dim_value=2), _FakeDim("total_seq"), _FakeDim("head_dim")]),
                    ),
                ],
                value_info=[],
                node=[],
            )
        )

    proto_a = _make_proto()
    assert patch_onnx_kv_cache_dim_proto(proto_a, head_dim=256) == 2
    assert proto_a.graph.input[0].type.tensor_type.shape.dim[3].dim_param == ""
    assert proto_a.graph.input[0].type.tensor_type.shape.dim[3].dim_value == 256
    assert proto_a.graph.input[1].type.tensor_type.shape.dim[1].dim_value == 6144
    assert proto_a.graph.output[0].type.tensor_type.shape.dim[3].dim_param == ""
    assert proto_a.graph.output[0].type.tensor_type.shape.dim[3].dim_value == 256

    proto_b = _make_proto()
    assert hw._resolve_kv_cache_dim_in_graph(proto_b, head_dim=256) == 2
    assert proto_b.graph.input[0].type.tensor_type.shape.dim[3].dim_value == 256
    assert proto_b.graph.output[0].type.tensor_type.shape.dim[3].dim_value == 256


def test_webgpu_export_worker_mapping_quant_and_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import numpy as np

    from packages.training import hf_export_webgpu, hf_export_webgpu_worker as exp_w

    monkeypatch.delenv("LOGNAME", raising=False)
    worker_path = Path(hf_export_webgpu.HF_EXPORT_WEBGPU_WORKER_PATH)
    launcher_path = Path(hf_export_webgpu.__file__)
    text = worker_path.read_text(encoding="utf-8")
    assert text.startswith("# /// script\n")
    assert "# ///\n" in text
    assert 'os.environ.get("HF_TOKEN"' not in text
    assert "from packages" not in text
    assert "from contracts" not in text
    assert exp_w.STUDENT_SYSTEM_PROMPT == hw.STUDENT_SYSTEM_PROMPT
    assert_file_is_pii_safe(worker_path)
    assert_file_is_pii_safe(launcher_path)

    assert exp_w.map_lora_base_key_to_onnx_prefix(
        "base_model.model.model.layers.0.linear_attn.in_proj_qkv.lora_A.weight"
    ) == (
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
        "model_layers_0_gdn_in_proj_qkv_MatMul_weight",
    )
    assert exp_w.map_lora_base_key_to_onnx_prefix(
        "base_model.model.model.layers.3.self_attn.q_proj.lora_A.weight"
    ) == (
        "model.language_model.layers.3.self_attn.q_proj.weight",
        "model_layers_3_attn_q_proj_MatMul_weight",
    )
    assert exp_w.map_lora_base_key_to_onnx_prefix(
        "base_model.model.model.layers.23.mlp.down_proj.lora_A.weight"
    ) == (
        "model.language_model.layers.23.mlp.down_proj.weight",
        "model_layers_23_mlp_down_proj_MatMul_weight",
    )

    # Round-trip quantize/dequantize via ORT C++ kernel when onnxruntime is installed.
    pytest.importorskip("onnxruntime")
    rng = np.random.default_rng(7)
    w = rng.normal(0.0, 0.04, size=(64, 128)).astype(np.float32)
    packed, scales, zp = exp_w.quantize_weight_ort_q4(w, block_size=32)
    assert packed.shape == (64, 4, 16)
    assert scales.shape == (64, 4)
    assert zp.shape == (64, 2)
    deq = exp_w.dequantize_weight_ort_q4(packed, scales, zp, k=128, block_size=32)
    assert deq.shape == (64, 128)
    assert exp_w.cosine_similarity(deq, w) > 0.99

    # Test launcher dry-validation & mock HF Jobs submission.
    monkeypatch.setenv("HF_HUB_TOKEN", "hub_synthetic_tok_456")
    with pytest.raises(ValueError, match="Unsupported flavor"):
        hf_export_webgpu.launch_webgpu_export_job(flavor="bad-cpu")

    class _FakeExportApi:
        def __init__(self) -> None:
            self.run_kwargs: dict[str, Any] = {}

        def whoami(self) -> dict[str, Any]:
            return {"name": "Sor0ush"}

        def run_uv_job(self, **kwargs: Any) -> SimpleNamespace:
            self.run_kwargs = kwargs
            return SimpleNamespace(id="job-exp-001")

        def wait_for_job(self, **kwargs: Any) -> SimpleNamespace:
            return SimpleNamespace(status=SimpleNamespace(stage="COMPLETED", message=None))

        def fetch_job_logs(self, **kwargs: Any) -> list[str]:
            payload = {"quantization": "q4", "transplanted_matrices": 150, "total_mb": 647.1, "pushed_to_hub": True}
            return [f"{hf_export_webgpu.RESULT_PREFIX}{json.dumps(payload)}\n"]

        def list_repo_files(self, **kwargs: Any) -> list[str]:
            return list(hf_export_webgpu.EXPECTED_REMOTE_Q4_FILES)

    fake_api = _FakeExportApi()
    out_json = tmp_path / "exp_res.json"
    summary = hf_export_webgpu.launch_webgpu_export_job(
        flavor="cpu-xl",
        push_to_hub=True,
        result_out=out_json,
        hub_api_override=fake_api,
    )
    assert fake_api.run_kwargs["secrets"] == {"HF_HUB_TOKEN": "hub_synthetic_tok_456"}
    assert summary["stage"] == "COMPLETED"
    assert summary["transplanted_matrices"] == 150
    assert_file_is_pii_safe(out_json)
