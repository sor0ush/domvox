from __future__ import annotations

import re
from pathlib import Path

from packages.eval_pipeline.corpus_generator import _FAMILIES, generate_corpus
from packages.eval_pipeline.teacher_agent import select_batch_segments


def test_corpus_generator_deterministic_diverse_and_pii_safe(tmp_path: Path) -> None:
    out1 = tmp_path / "run1"
    out2 = tmp_path / "run2"

    summary1 = generate_corpus(out1, seed=123, run_pii_guard=True)
    summary2 = generate_corpus(out2, seed=123, run_pii_guard=False)

    assert summary1["doc_count"] == 310
    assert summary2["doc_count"] == 310
    assert len(summary1["families"]) == len(_FAMILIES) == 12
    assert summary1["selectable_500_count"] == 500
    modes = summary1["selectable_500_modes"]
    assert modes["table_detailed"] > 100
    assert modes["table_summary"] > 50
    assert modes["math_detailed"] > 100

    files1 = sorted(out1.glob("*.html"))
    files2 = sorted(out2.glob("*.html"))
    assert [p.name for p in files1] == [p.name for p in files2]
    assert files1[0].read_text(encoding="utf-8") == files2[0].read_text(encoding="utf-8")
    assert files1[-1].read_text(encoding="utf-8") == files2[-1].read_text(encoding="utf-8")

    external_re = re.compile(r"""\b(?:src|href|poster|action)\s*=\s*["']https?://""", re.IGNORECASE)
    for sample_file in files1[::15]:
        text = sample_file.read_text(encoding="utf-8")
        assert text.lstrip().startswith("<!DOCTYPE html>")
        assert "<script" not in text.lower()
        assert not external_re.search(text)

    selected = select_batch_segments(out1, max_samples=500)
    assert len(selected) == 500
