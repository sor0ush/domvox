"""Credential-isolated client factory for domvox.

Isolation contract:
- HF_HUB_TOKEN: Hugging Face Hub jobs & datasets only (explicit token=).
  MUST NEVER be used for Teacher or Judge LLM inference.
- TEACHER_API_KEY + TEACHER_BASE_URL + TEACHER_MODEL: Teacher Agent calls only
  (passed explicitly so OPENAI_BASE_URL / OPENAI_API_KEY / HF_TOKEN cannot leak in).
- JUDGE_MODEL (+ OPENAI_API_KEY / OPENAI_BASE_URL or JUDGE_API_KEY / JUDGE_BASE_URL):
  MLflow 3 judge calls only; must not reuse HF_HUB_TOKEN.
- HF_TOKEN: never read anywhere.
"""

import os
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import load_dotenv
from huggingface_hub import HfApi
from openai import OpenAI

REPO_ROOT = Path(__file__).resolve().parents[2]


def load_project_env() -> None:
    """Load repo-local .env without printing values or overriding explicit env vars."""
    env_path = REPO_ROOT / ".env"
    if env_path.is_file():
        load_dotenv(env_path, override=False)


def _require_env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise ValueError(f"Required environment variable {name!r} is missing or empty.")
    return value


def _sanitize_base_url(value: str) -> str:
    stripped = value.strip()
    parsed = urlsplit(stripped)
    if not parsed.scheme or not parsed.netloc:
        raise ValueError("Provider base URL must be a valid URL with scheme and host.")
    if "@" in parsed.netloc:
        raise ValueError("Provider base URL must not contain embedded credentials.")
    if parsed.query or parsed.fragment:
        raise ValueError("Provider base URL must not contain query parameters or fragments.")
    return stripped


def _assert_not_hub_token(secret: str, env_name: str) -> None:
    hub_token = os.environ.get("HF_HUB_TOKEN", "").strip()
    if hub_token and secret == hub_token:
        raise RuntimeError(
            f"Credential isolation violation: {env_name} must not match HF_HUB_TOKEN. "
            "HF_HUB_TOKEN is reserved for Hugging Face Hub jobs and datasets only."
        )


def get_teacher_base_url() -> str:
    """Return the sanitized TEACHER_BASE_URL for trace lineage metadata."""
    return _sanitize_base_url(_require_env("TEACHER_BASE_URL"))


def get_judge_base_url() -> str | None:
    """Return the sanitized judge base URL (never TEACHER_BASE_URL or HF_TOKEN)."""
    for env_name in ("JUDGE_BASE_URL", "OPENAI_BASE_URL"):
        value = os.environ.get(env_name, "").strip()
        if value:
            return _sanitize_base_url(value)
    return None


def _model_family(model_id: str) -> str:
    s = model_id.strip()
    for prefix in ("openai:/", "teacher:"):
        if s.lower().startswith(prefix):
            s = s[len(prefix) :]
    low = s.lower()
    if "deepseek" in low:
        return "deepseek"
    if "qwen" in low:
        return "qwen"
    if "gemma" in low or "gemini" in low:
        return "google"
    if "gpt-oss" in low or low.startswith("openai/"):
        return "openai"
    if "kimi" in low or "moonshot" in low:
        return "moonshot"
    if "nemotron" in low or "nvidia" in low:
        return "nvidia"
    if "glm" in low or "zai-org" in low:
        return "zai"
    if "mistral" in low or "nemochonk" in low:
        return "mistral"
    if "minimax" in low:
        return "minimax"
    return low.split("/", 1)[0]


def _assert_cross_family_teacher(teacher_model: str) -> None:
    judge_model = os.environ.get("JUDGE_MODEL", "").strip()
    if judge_model and _model_family(teacher_model) == _model_family(judge_model):
        raise RuntimeError(
            f"Cross-family isolation violation: teacher model {teacher_model!r} "
            f"shares family with JUDGE_MODEL {judge_model!r}."
        )


def get_teacher_models() -> list[str]:
    """Return deduplicated teacher model IDs from TEACHER_MODELS (or [TEACHER_MODEL])."""
    raw = os.environ.get("TEACHER_MODELS", "").strip()
    if raw:
        models: list[str] = []
        seen: set[str] = set()
        for part in raw.split(","):
            name = part.strip()
            if name and name not in seen:
                seen.add(name)
                models.append(name)
        if not models:
            raise ValueError("Environment variable 'TEACHER_MODELS' contains no valid model IDs.")
    else:
        models = [_require_env("TEACHER_MODEL")]
    for model_name in models:
        _assert_cross_family_teacher(model_name)
    return models


def get_teacher_client(
    *, model: str | None = None, timeout: float = 120.0
) -> tuple[OpenAI, str]:
    api_key = _require_env("TEACHER_API_KEY")
    base_url = _sanitize_base_url(_require_env("TEACHER_BASE_URL"))
    if model is not None:
        resolved_model = model.strip()
        if not resolved_model:
            raise ValueError("Teacher model override must be a non-empty string.")
    else:
        resolved_model = _require_env("TEACHER_MODEL")
    _assert_not_hub_token(api_key, "TEACHER_API_KEY")
    _assert_cross_family_teacher(resolved_model)
    client = OpenAI(
        api_key=api_key,
        base_url=base_url,
        timeout=timeout,
    )
    return client, resolved_model


def get_judge_model() -> str:
    judge_model = _require_env("JUDGE_MODEL")
    for env_name in ("OPENAI_API_KEY", "JUDGE_API_KEY"):
        value = os.environ.get(env_name, "").strip()
        if value:
            _assert_not_hub_token(value, env_name)
    return judge_model


def get_hub_api() -> HfApi:
    """Return an HfApi client strictly for HF Hub jobs and datasets (never inference)."""
    hub_token = _require_env("HF_HUB_TOKEN")
    # Explicit token= overrides any cached CLI login or global HF_TOKEN.
    return HfApi(token=hub_token)
