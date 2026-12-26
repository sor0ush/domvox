"""Local SQLite MLflow 3 tracking setup helpers for domvox."""

from __future__ import annotations

import os
import sqlite3
import subprocess
from pathlib import Path

import mlflow

from packages.eval_pipeline.privacy import configure_safe_mlflow_env

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EXPERIMENT_NAME = "domvox-eval"


def get_default_sqlite_uri() -> str:
    """Return the local repo SQLite tracking URI without hardcoded usernames or paths."""
    return f"sqlite:///{(REPO_ROOT / 'mlruns.db').as_posix()}"


def resolve_tracking_uri(tracking_uri: str | None = None) -> str:
    """Prefer explicit URI, then sqlite: env URI, else local sqlite:///mlruns.db."""
    if tracking_uri and tracking_uri.strip():
        return tracking_uri.strip()
    env_uri = os.environ.get("MLFLOW_TRACKING_URI", "").strip()
    if env_uri.startswith("sqlite:"):
        return env_uri
    return get_default_sqlite_uri()


def configure_mlflow(
    tracking_uri: str | None = None,
    experiment_name: str = DEFAULT_EXPERIMENT_NAME,
    *,
    sync_traces: bool = True,
) -> str:
    """Configure privacy-safe MLflow 3 tracking against local SQLite."""
    configure_safe_mlflow_env()
    if sync_traces:
        # Avoid MLflow 3.19 async trace export queue races with immediate reads/temp DB teardown.
        os.environ["MLFLOW_ENABLE_ASYNC_TRACE_LOGGING"] = "false"

    uri = resolve_tracking_uri(tracking_uri)
    if uri.startswith("sqlite:///"):
        db_path = Path(uri[len("sqlite:///"):])
        db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(str(db_path), timeout=30.0) as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA busy_timeout=30000;")
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(experiment_name)
    return uri


def get_corpus_version() -> str:
    """Return short git HEAD commit SHA representing the current corpus revision."""
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        sha = res.stdout.strip()
        return sha or "corpus-v1"
    except (OSError, subprocess.CalledProcessError):
        return "corpus-v1"
