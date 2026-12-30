#!/usr/bin/env python3
"""Blocking pre-commit guard for secrets, PII, local paths, and shell dumps.

Reads dynamic machine identifiers (home dir, repo root, OS username, hostname,
and optional gitignored `.pii-blocklist.local`) strictly at runtime so nothing
personal is ever committed inside this script. Never prints matched values.
"""

from __future__ import annotations

import argparse
import getpass
import os
import re
import socket
import subprocess
import sys
from pathlib import Path

ALLOW_MARKER = "pii-guard:" + " allow"

LOCKFILE_NAMES = {
    "uv.lock",
    "package-lock.json",
    "bun.lock",
    "yarn.lock",
    "pnpm-lock.yaml",
}

ALLOWED_ENV_NAMES = {
    ".env.example",
    ".env.sample",
    ".env.template",
}

BLOCKED_BASENAMES = {
    ".pii-blocklist.local",
    "id_rsa",
    "id_ed25519",
}

BLOCKED_SUFFIXES = {
    ".xlsx",
    ".xls",
    ".log",
    ".out",
    ".pem",
    ".key",
    ".sqlite",
    ".sqlite3",
}

ALLOWED_EMAIL_DOMAINS = {
    "example.com",
    "example.org",
    "example.net",
    "users.noreply.github.com",
    "localhost.localdomain",
}

GENERIC_HOSTNAMES = {
    "localhost",
    "ubuntu",
    "linux",
    "debian",
    "arch",
    "fedora",
    "desktop",
    "laptop",
    "macbook",
    "workstation",
    "runner",
    "codespaces",
}

STRUCTURAL_RULES: list[tuple[str, str, re.Pattern[str]]] = [
    (
        "unix-home-path",
        "Unix user home directory path",
        re.compile(r"(?<![A-Za-z0-9_])/" + r"(?:home|Users)/[A-Za-z0-9._-]+(?:/|\b)"),
    ),
    (
        "local-workspace-path",
        "Local workspace/code absolute path",
        re.compile(
            r"(?<![A-Za-z0-9_])/"
            + r"(?:code|workspace|workspaces|mnt/[a-z]/Users)/[A-Za-z0-9._-]+(?:/|\b)"
        ),
    ),
    (
        "windows-user-path",
        "Windows user directory path",
        re.compile(r"[A-Za-z]:\\\\?" + r"Users\\\\?[A-Za-z0-9._-]+"),
    ),
    (
        "local-file-uri",
        "Local file URI",
        re.compile(r"file:" + r"///[^\s)\"'>]+"),
    ),
    (
        "ls-listing",
        "Shell ls long-format listing line",
        re.compile(
            r"(?:^|(?<=[\s\"'])|(?<=\\n))"
            r"[dlcbps-][rwxstST-]{9}[+@.]?\s+\d+\s+[A-Za-z0-9._-]+\s+[A-Za-z0-9._-]+\s+\d+"
        ),
    ),
]

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@([A-Za-z0-9.-]+\.[A-Za-z]{2,})")

PLACEHOLDER_SUBSTRINGS = ("example", "your_", "dummy", "placeholder", "token", "test")

SECRET_RULES: list[tuple[str, str, re.Pattern[str], bool]] = [
    (
        "hf-token",
        "Potential Hugging Face token",
        re.compile(r"\bhf" + r"_[A-Za-z0-9]{20,}\b"),
        True,
    ),
    (
        "api-key-sk",
        "Potential API key",
        re.compile(r"\bsk" + r"-(?:proj-|ant-)?[A-Za-z0-9_-]{20,}\b"),
        True,
    ),
    (
        "github-token",
        "Potential GitHub token",
        re.compile(
            r"\b(?:gh" + r"[pousr]_[A-Za-z0-9]{20,}|github_" + r"pat_[A-Za-z0-9_]{20,})\b"
        ),
        False,
    ),
    (
        "aws-access-key",
        "Potential AWS access key ID",
        re.compile(r"\bAK" + r"IA[0-9A-Z]{16}\b"),
        False,
    ),
    (
        "provider-router-host",
        "Real inference router hostname (never publish in exports or docs)",
        re.compile(r"router" + r"\.huggingface\.co", re.IGNORECASE),
        False,
    ),
    (
        "billing-account-leak",
        "Account billing/credit/spend metadata leak",
        re.compile(
            r'"(?:'
            + r"router_spend" + r"_total_usd|"
            + r"router_hard" + r"_cap_usd|"
            + r"estimated_judge" + r"_cost_usd"
            + r')"\s*:\s*[0-9]|'
            + r"\b(?:"
            + r"Billed" + r"\s+Cost|"
            + r"Ephemeral" + r"\s+Apps|"
            + r"Lor" + r"\s+(?:spend|compute)|"
            + r"Modal" + r"\s+(?:billing|Credits)|"
            + r"HF" + r"\s+Credits"
            + r")\b|"
            + r"remaining" + r"\s+of\s+\$\d",
            re.IGNORECASE,
        ),
        False,
    ),
    (
        "cloud-job-app-id",
        "Cloud app/job/container ID",
        re.compile(
            r"\b(?:"
            + r"ap" + r"-[A-Za-z0-9]{15,}|"
            + r"6b" + r"30[a-f0-9]{20}|"
            + r"60041d" + r"673083"
            + r")\b"
        ),
        False,
    ),
]


def _get_git_root() -> Path:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            check=True,
            capture_output=True,
            text=True,
        )
        return Path(res.stdout.strip()).resolve()
    except (OSError, subprocess.CalledProcessError):
        return Path.cwd().resolve()


def _load_dynamic_rules() -> list[tuple[str, str, re.Pattern[str] | str, bool]]:
    """Build runtime PII rules: (rule_id, desc, pattern_or_literal, case_insensitive)."""
    rules: list[tuple[str, str, re.Pattern[str] | str, bool]] = []
    seen_literals: set[str] = set()

    def add_literal(rule_id: str, desc: str, value: str, ci: bool = False) -> None:
        key = value.lower() if ci else value
        if value and len(value) >= 4 and key not in seen_literals:
            seen_literals.add(key)
            rules.append((rule_id, desc, value, ci))

    repo_root = _get_git_root()
    add_literal("runtime-home-dir", "Local home directory path", str(Path.home().resolve()))
    add_literal("runtime-repo-path", "Local repo root path", str(repo_root))
    parent_dir = str(repo_root.parent)
    if parent_dir not in {"/", "\\"}:
        add_literal("runtime-parent-dir", "Local parent directory path", parent_dir)

    username = ""
    try:
        username = getpass.getuser()
    except Exception:
        username = os.environ.get("USER") or os.environ.get("USERNAME") or ""
    username = username.strip()

    hostname_raw = socket.gethostname().split(".")[0].strip()
    if username:
        rules.append(
            (
                "runtime-tilde-user",
                "Local user home shorthand",
                re.compile(r"~" + re.escape(username) + r"/"),
                False,
            )
        )
        if hostname_raw:
            rules.append(
                (
                    "runtime-user-host",
                    "Local user@host prompt string",
                    re.compile(re.escape(username) + r"@" + re.escape(hostname_raw), re.IGNORECASE),
                    False,
                )
            )
        if len(username) >= 4:
            rules.append(
                (
                    "runtime-username",
                    "Current OS username",
                    re.compile(r"\b" + re.escape(username) + r"\b", re.IGNORECASE),
                    False,
                )
            )

    if len(hostname_raw) >= 4 and hostname_raw.lower() not in GENERIC_HOSTNAMES:
        rules.append(
            (
                "runtime-hostname",
                "Current machine hostname",
                re.compile(r"\b" + re.escape(hostname_raw) + r"\b", re.IGNORECASE),
                False,
            )
        )

    blocklist_path = repo_root / ".pii-blocklist.local"
    if blocklist_path.is_file():
        for raw_line in blocklist_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            entry = raw_line.strip()
            if entry and not entry.startswith("#"):
                add_literal("local-blocklist", "Entry from .pii-blocklist.local", entry, ci=True)

    return rules


def _check_blocked_filename(path_str: str) -> str | None:
    name = Path(path_str).name
    lower_name = name.lower()
    if lower_name == ".env" or (lower_name.startswith(".env.") and lower_name not in ALLOWED_ENV_NAMES):
        return "Secret environment file is blocked from commits"
    if lower_name in BLOCKED_BASENAMES:
        return "Sensitive/local-only filename is blocked from commits"
    if lower_name.startswith("mlruns.db"):
        return "Local MLflow SQLite file is blocked from commits"
    if Path(lower_name).suffix in BLOCKED_SUFFIXES:
        return f"Blocked file extension ({Path(lower_name).suffix})"
    return None


def _is_binary(data: bytes) -> bool:
    return b"\x00" in data[:8192]


def _scan_text(
    label: str,
    text: str,
    dynamic_rules: list[tuple[str, str, re.Pattern[str] | str, bool]],
    *,
    skip_emails: bool = False,
    ignore_comments: bool = False,
) -> list[tuple[str, int, str, str]]:
    findings: list[tuple[str, int, str, str]] = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        if ignore_comments and line.lstrip().startswith("#"):
            continue
        if ALLOW_MARKER in line:
            continue

        for rule_id, desc, pattern in STRUCTURAL_RULES:
            if pattern.search(line):
                findings.append((label, line_no, rule_id, desc))

        for rule_id, desc, matcher, ci in dynamic_rules:
            if isinstance(matcher, str):
                haystack = line.lower() if ci else line
                needle = matcher.lower() if ci else matcher
                if needle in haystack:
                    findings.append((label, line_no, rule_id, desc))
            elif matcher.search(line):
                findings.append((label, line_no, rule_id, desc))

        if not skip_emails:
            for match in EMAIL_RE.finditer(line):
                domain = match.group(1).lower()
                if domain not in ALLOWED_EMAIL_DOMAINS:
                    findings.append((label, line_no, "email-address", "Non-placeholder email address"))
                    break

        for rule_id, desc, pattern, check_placeholders in SECRET_RULES:
            for match in pattern.finditer(line):
                token_lower = match.group(0).lower()
                if check_placeholders and any(p in token_lower for p in PLACEHOLDER_SUBSTRINGS):
                    continue
                findings.append((label, line_no, rule_id, desc))
                break

    return findings


def _check_author_email() -> str | None:
    email = os.environ.get("GIT_AUTHOR_EMAIL", "").strip()
    if not email:
        try:
            res = subprocess.run(
                ["git", "config", "--get", "user.email"],
                capture_output=True,
                text=True,
                check=False,
            )
            email = res.stdout.strip()
        except OSError:
            email = ""

    if not email or not email.lower().endswith("@users.noreply.github.com"):
        return (
            "git-author-email: Author email must end with '@users.noreply.github.com'. "
            "Set it with: git config --local user.email \"<id>+<handle>@users.noreply.github.com\""
        )
    return None


def _get_staged_files() -> list[str]:
    res = subprocess.run(
        ["git", "diff", "--cached", "--name-only", "--diff-filter=ACMR"],
        capture_output=True,
        text=True,
        check=True,
    )
    return [line.strip() for line in res.stdout.splitlines() if line.strip()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Block secrets, PII, local paths, and shell dumps.")
    parser.add_argument("--files", nargs="*", help="Explicit file paths to check.")
    parser.add_argument("--staged", action="store_true", help="Check currently staged git files.")
    parser.add_argument("--commit-msg", help="Path to git commit message file to scan.")
    parser.add_argument(
        "--skip-author-check",
        action="store_true",
        help="Skip git author noreply email verification.",
    )
    args = parser.parse_args(argv)

    violations: list[tuple[str, int, str, str]] = []
    if not args.skip_author_check and os.environ.get("CI", "").lower() != "true":
        author_err = _check_author_email()
        if author_err:
            violations.append(("<git-config>", 0, "git-author-email", author_err))

    dynamic_rules = _load_dynamic_rules()

    if args.commit_msg:
        msg_path = Path(args.commit_msg)
        if msg_path.is_file():
            text = msg_path.read_text(encoding="utf-8", errors="replace")
            violations.extend(
                _scan_text(args.commit_msg, text, dynamic_rules, ignore_comments=True)
            )
    else:
        targets: list[str] = []
        if args.staged:
            targets.extend(_get_staged_files())
        if args.files:
            targets.extend(args.files)

        seen: set[str] = set()
        for path_str in targets:
            if path_str in seen:
                continue
            seen.add(path_str)

            blocked_reason = _check_blocked_filename(path_str)
            if blocked_reason:
                violations.append((path_str, 0, "blocked-file", blocked_reason))
                continue

            path = Path(path_str)
            if not path.is_file():
                continue
            raw = path.read_bytes()
            if _is_binary(raw):
                continue
            text = raw.decode("utf-8", errors="replace")
            violations.extend(
                _scan_text(
                    path_str,
                    text,
                    dynamic_rules,
                    skip_emails=path.name in LOCKFILE_NAMES,
                )
            )

    if violations:
        print("pii-guard blocked commit (matched values redacted):", file=sys.stderr)
        for label, line_no, rule_id, desc in violations:
            loc = f"{label}:{line_no}" if line_no > 0 else label
            print(f"  {loc} [{rule_id}] {desc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
