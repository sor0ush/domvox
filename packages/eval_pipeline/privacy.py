"""Privacy and safe-export helpers for domvox.

Ensures MLflow trace metadata and public dataset exports never leak local OS
usernames, filesystem paths, shell listings, personal emails, or secrets.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from contracts.schema import DatasetExportRow

_REPO_ROOT = Path(__file__).resolve().parents[2]
_PII_GUARD_SCRIPT = _REPO_ROOT / "scripts" / "pii_guard.py"


def configure_safe_mlflow_env(user_label: str = "domvox") -> None:
    """Override LOGNAME so MLflow's default context does not record the OS username."""
    os.environ["LOGNAME"] = user_label
    os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"


def assert_file_is_pii_safe(path: str | Path) -> None:
    """Run scripts/pii_guard.py against a generated artifact; raise RuntimeError on failure."""
    target = Path(path).resolve()
    if not _PII_GUARD_SCRIPT.is_file():
        raise FileNotFoundError("scripts/pii_guard.py not found; cannot verify export privacy.")

    env = dict(os.environ)
    if env.get("LOGNAME") == "domvox":
        env.pop("LOGNAME", None)
    res = subprocess.run(
        [sys.executable, str(_PII_GUARD_SCRIPT), "--skip-author-check", "--files", str(target)],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    if res.returncode != 0:
        detail = res.stderr.strip() or "pii-guard check failed."
        raise RuntimeError(f"Export blocked by PII guard:\n{detail}")


def export_dataset_rows_jsonl(
    rows: Iterable[DatasetExportRow | dict[str, Any]],
    output_path: str | Path,
) -> Path:
    """Validate rows via DatasetExportRow (extra='forbid'), PII-scan, and write atomically."""
    validated = [
        row if isinstance(row, DatasetExportRow) else DatasetExportRow.model_validate(row)
        for row in rows
    ]

    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    fd, tmp_name = tempfile.mkstemp(prefix=".export_", suffix=".jsonl", dir=str(dest.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            for item in validated:
                handle.write(item.model_dump_json() + "\n")
        assert_file_is_pii_safe(tmp_path)
        os.replace(tmp_path, dest)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise

    return dest
