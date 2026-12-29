"""Cryptographically random creative seed generator and persistent registry for GRPO runs."""

from __future__ import annotations

import argparse
import json
import os
import secrets
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from packages.eval_pipeline.clients import REPO_ROOT
from packages.eval_pipeline.privacy import assert_file_is_pii_safe

DEFAULT_REGISTRY_PATH = REPO_ROOT / "artifacts" / "grpo" / "seeds_registry.json"
MIN_SEED = 100_000
MAX_SEED_EXCLUSIVE = 100_000_000

_ADJECTIVES = (
    "amber",
    "cobalt",
    "velvet",
    "prism",
    "quartz",
    "saffron",
    "silver",
    "indigo",
    "copper",
    "cedar",
    "lunar",
    "coral",
    "garnet",
    "breeze",
    "marble",
    "moss",
)
_NOUNS = (
    "cadence",
    "sonnet",
    "matrix",
    "chorus",
    "aria",
    "vector",
    "prelude",
    "octave",
    "rhythm",
    "canvas",
    "compass",
    "lantern",
    "lattice",
    "harbor",
    "signal",
    "motif",
)


def _save_json_atomic(payload: dict[str, Any], output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".seeds_", suffix=".json", dir=str(output_path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
        assert_file_is_pii_safe(tmp_path)
        os.replace(tmp_path, output_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return output_path


def load_seed_registry(registry_path: Path = DEFAULT_REGISTRY_PATH) -> dict[str, dict[str, Any]]:
    """Load persisted run_id -> seed entry mapping."""
    if not registry_path.is_file():
        return {}
    raw = json.loads(registry_path.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "runs" in raw and isinstance(raw["runs"], dict):
        return {str(k): dict(v) for k, v in raw["runs"].items()}
    return {}


def draw_creative_seed(*, used_seeds: set[int] | None = None, used_codenames: set[str] | None = None) -> tuple[int, str]:
    """Draw a cryptographically random 32-bit seed in [100_000, 99_999_999] with a unique codename."""
    seen_seeds = used_seeds or set()
    seen_names = used_codenames or set()

    span = MAX_SEED_EXCLUSIVE - MIN_SEED
    seed = MIN_SEED + secrets.randbelow(span)
    for _ in range(64):
        if seed not in seen_seeds:
            break
        seed = MIN_SEED + secrets.randbelow(span)

    codename = ""
    for _ in range(128):
        adj = _ADJECTIVES[secrets.randbelow(len(_ADJECTIVES))]
        noun = _NOUNS[secrets.randbelow(len(_NOUNS))]
        candidate = f"{adj}-{noun}"
        if candidate not in seen_names:
            codename = candidate
            break
    if not codename:
        codename = f"spark-{secrets.token_hex(3)}"

    return int(seed), codename


def assign_or_get_seed(
    run_id: str,
    repo_name: str,
    config_summary: str,
    *,
    registry_path: Path = DEFAULT_REGISTRY_PATH,
    force_new_seed: bool = False,
) -> dict[str, Any]:
    """Return existing seed record for run_id, or cryptographically draw and persist a new one."""
    runs = load_seed_registry(registry_path)
    if run_id in runs and not force_new_seed:
        return runs[run_id]

    used_seeds = {int(v["seed"]) for v in runs.values() if "seed" in v}
    used_codenames = {str(v["codename"]) for v in runs.values() if "codename" in v}
    seed, codename = draw_creative_seed(used_seeds=used_seeds, used_codenames=used_codenames)
    entry: dict[str, Any] = {
        "run_id": run_id,
        "repo_name": repo_name,
        "codename": codename,
        "seed": seed,
        "config_summary": config_summary,
        "created_at_iso": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    }
    runs[run_id] = entry
    payload = {
        "schema_version": 1,
        "generator": "secrets.randbelow",
        "range": [MIN_SEED, MAX_SEED_EXCLUSIVE - 1],
        "updated_at_iso": entry["created_at_iso"],
        "runs": dict(sorted(runs.items())),
    }
    _save_json_atomic(payload, registry_path)
    return entry


def ensure_default_run_seeds(registry_path: Path = DEFAULT_REGISTRY_PATH) -> dict[str, dict[str, Any]]:
    """Assign and persist seeds for all 5 planned GRPO runs (4 primary + 1 reserve replicate)."""
    planned = [
        (
            "grpo-sft-r1",
            "domvox-qwen3.5-0.8b-grpo-sft-r1",
            "init=sft train=lora(r=16,a=32) lr=1.5e-5 beta=0.04 G=8 ep=2 reward=balanced",
        ),
        (
            "grpo-sft-r2",
            "domvox-qwen3.5-0.8b-grpo-sft-r2",
            "init=sft train=lora(r=32,a=64) lr=2.0e-5 beta=0.015 temp=0.9 G=8 ep=2 reward=bold",
        ),
        (
            "grpo-sel-r3",
            "domvox-qwen3.5-0.8b-grpo-sel-r3",
            "init=sft train=selective-linear(150) lr=1.5e-6 beta=0.03 G=8 ep=2 reward=balanced",
        ),
        (
            "grpo-base-r4",
            "domvox-qwen3.5-0.8b-grpo-base-r4",
            "init=base train=lora(r=32,a=64) lr=3.0e-5 beta=0.01 G=8 ep=2 reward=balanced",
        ),
        (
            "grpo-champ-r5",
            "domvox-qwen3.5-0.8b-grpo-champ-r5",
            "reserve replicate seed of winning configuration (multi-seed reproducibility)",
        ),
    ]
    out: dict[str, dict[str, Any]] = {}
    for run_id, repo_name, summary in planned:
        out[run_id] = assign_or_get_seed(
            run_id,
            repo_name,
            summary,
            registry_path=registry_path,
        )
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Manage creative random GRPO seeds registry.")
    parser.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY_PATH)
    parser.add_argument("--init-defaults", action="store_true", help="Assign seeds for S1..S5 if missing.")
    parser.add_argument("--show", action="store_true", help="Print persisted registry JSON.")
    args = parser.parse_args(argv)

    if args.init_defaults or not args.registry.is_file():
        runs = ensure_default_run_seeds(args.registry)
    else:
        runs = load_seed_registry(args.registry)
    print(json.dumps(runs, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
