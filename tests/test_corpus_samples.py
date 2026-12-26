from __future__ import annotations

import re
from pathlib import Path

from packages.eval_pipeline.privacy import assert_file_is_pii_safe

SAMPLES_DIR = Path(__file__).resolve().parents[1] / "corpus" / "samples"


def _sample_files() -> list[Path]:
    return sorted(SAMPLES_DIR.glob("*.html"))


def test_twenty_starter_html_samples_exist() -> None:
    files = _sample_files()
    assert len(files) == 20, f"Expected 20 starter samples, found {len(files)}"


def test_all_samples_are_standalone_srcdoc_safe_and_pii_free() -> None:
    external_attr_re = re.compile(
        r"""\b(?:src|href|poster|action)\s*=\s*["']https?://""",
        re.IGNORECASE,
    )
    for path in _sample_files():
        text = path.read_text(encoding="utf-8")
        assert text.lstrip().startswith("<!DOCTYPE html>"), f"{path.name} missing DOCTYPE"
        assert "<body" in text.lower(), f"{path.name} missing <body>"
        assert "<script" not in text.lower(), f"{path.name} must not contain <script>"
        assert not external_attr_re.search(text), f"{path.name} has external asset attribute URL"
        assert_file_is_pii_safe(path)


def test_corpus_covers_required_layout_edge_cases() -> None:
    texts = {p.name: p.read_text(encoding="utf-8") for p in _sample_files()}
    combined = "\n".join(texts.values())

    assert "colspan=" in combined
    assert "rowspan=" in combined
    assert 'class="katex"' in combined
    assert "<math" in combined
    assert "<pre><code" in combined
    assert "USD in millions" in combined
    assert "(ms)" in combined
    assert "$29" in combined

    large_table_text = texts["06_large_28row_benchmark_table.html"]
    tbody_match = re.search(r"<tbody>(.*?)</tbody>", large_table_text, re.DOTALL | re.IGNORECASE)
    assert tbody_match is not None
    row_count = len(re.findall(r"<tr\b", tbody_match.group(1), re.IGNORECASE))
    assert row_count >= 25, f"Expected >=25 tbody rows in large table, got {row_count}"
