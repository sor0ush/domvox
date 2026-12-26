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
from huggingface_hub import HfApi
from openai import OpenAI


def _require_env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise ValueError(f"Required environment variable {name!r} is missing or empty.")
    return value


def _assert_not_hub_token(secret: str, env_name: str) -> None:
    hub_token = os.environ.get("HF_HUB_TOKEN", "").strip()
    if hub_token and secret == hub_token:
        raise RuntimeError(
            f"Credential isolation violation: {env_name} must not match HF_HUB_TOKEN. "
            "HF_HUB_TOKEN is reserved for Hugging Face Hub jobs and datasets only."
        )


def get_teacher_client() -> tuple[OpenAI, str]:
    api_key = _require_env("TEACHER_API_KEY")
    base_url = _require_env("TEACHER_BASE_URL")
    model = _require_env("TEACHER_MODEL")
    _assert_not_hub_token(api_key, "TEACHER_API_KEY")
    client = OpenAI(
        api_key=api_key,
        base_url=base_url,
    )
    return client, model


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
