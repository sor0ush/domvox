"""DomVox GRPO multi-config, multi-seed training, dual-format export, and evaluation package."""

PROTECTED_REPO_NAMES = frozenset(
    {
        "domvox-qwen3.5-0.8b-onnx",
        "domvox-traces",
    }
)
DEFAULT_BASE_MODEL = "Qwen/Qwen3.5-0.8B"
DEFAULT_OPT_TEMPLATE_REPO = "onnx-community/Qwen3.5-0.8B-ONNX-OPT"
DEFAULT_SFT_REPO_NAME = "domvox-qwen3.5-0.8b-onnx"
DEFAULT_DATASET_REPO_NAME = "domvox-traces"
DEFAULT_GRPO_BENCHMARK_DATASET_NAME = "domvox-grpo-benchmark"
DEFAULT_COLLECTION_TITLE = "DomVox — Browser-Runnable Layout-Aware Read-Aloud"
DEFAULT_ROUTER_HARD_CAP_USD = 3.85
DEFAULT_TEACHER_OOD_CAP_USD = 0.45
DEFAULT_LOR_MIN_BALANCE_USD = 3.50
