"""Anti-reward-hacking 5-signal GRPO reward suite for domvox.

Reuses packages/eval_pipeline/verifiers.py and packages/eval_pipeline/html_parser.py
as the single source of truth for numeric extraction, unit matching, hygiene, and
length bounds, then layers on strict anti-hallucination, summary sweet-spot,
narration-craft, and local vLLM semantic-judge scoring.
"""

from __future__ import annotations

import concurrent.futures
import json
import re
from decimal import Decimal
from html.parser import HTMLParser
from typing import Any

from contracts.schema import BlockKind, ReadingMode, VerifierCheckResult
from packages.eval_pipeline.html_parser import extract_visible_text
from packages.eval_pipeline.verifiers import (
    _extract_spoken_numbers,
    _fmt_decimal,
    _is_grounded_in_source,
    _to_decimal,
    extract_numeric_and_unit_inventory,
    score_length_budget,
    score_numeric_parity,
    score_tts_hygiene,
)

# Extra units frequently missed in SFT T-19 failures (e.g. Vitamin D mcg, hardware specs).
_EXTRA_UNIT_SPECS: tuple[tuple[str, re.Pattern[str], re.Pattern[str]], ...] = (
    (
        "unit:mcg",
        re.compile(r"(?:µg|μg|\bmcg\b|\bug\b|micrograms?)", re.IGNORECASE),
        re.compile(r"(?:µg|μg|\bmcg\b|\bug\b|micrograms?)", re.IGNORECASE),
    ),
    (
        "unit:TFLOPS",
        re.compile(r"\bTFLOPS\b", re.IGNORECASE),
        re.compile(r"\btflops\b|teraflops?|tera\s*flops?", re.IGNORECASE),
    ),
    (
        "unit:TB/s",
        re.compile(r"TB/s", re.IGNORECASE),
        re.compile(r"tb/s|terabytes?\s+(?:per|a)\s+second", re.IGNORECASE),
    ),
)

_NUMBER_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?![A-Za-z0-9_])"
)
_PERCENTILE_TOKEN_RE = re.compile(r"\bp(\d{1,2})\b", re.IGNORECASE)
_THINK_TAG_RE = re.compile(r"</?think\b", re.IGNORECASE)

_REDUNDANT_LEAD_IN_RE = re.compile(
    r"^\s*(?:"
    r"here\s+(?:is|are|'s)\s+(?:the|a|an)\s+(?:formula|equation|table|pricing|breakdown|summary|comparison|schedule|matrix)\b|"
    r"here\s+we\s+have\s+(?:a|an|the)\b|"
    r"next\s+(?:up\s+)?is\s+(?:a|an|the)\b|"
    r"the\s+(?:formula|equation|table)\s+(?:is|reads|shows)\b|"
    r"let\s+us\s+look\s+at\b|"
    r"now\s+we\s+have\b"
    r")",
    re.IGNORECASE,
)
_SMOOTH_LEAD_IN_RE = re.compile(
    r"^\s*(?:"
    r"here\s+(?:we\s+have|is|are|'s)\b|"
    r"next(?:\s+up)?(?:\s+is|,)|"
    r"looking\s+at\b|"
    r"moving\s+(?:on\s+)?to\b|"
    r"turning\s+to\b|"
    r"now\s+(?:comparing|looking|we\s+turn|for)\b|"
    r"to\s+compare\b|"
    r"for\s+this\s+section\b|"
    r"starting\s+with\b|"
    r"in\s+this\s+(?:section|comparison|overview|breakdown)\b|"
    r"across\s+the\b|"
    r"comparing\b|"
    r"the\s+formula\s+for\b|"
    r"the\s+equation\s+for\b"
    r"([A-Z][a-z]+(?:\s+[A-Za-z0-9-]+){0,4}\s+(?:compares|covers|reports|tracks|lists|summarizes|details|sets\s+out))"
    r")",
    re.IGNORECASE,
)
_STIFF_CAPTION_RE = re.compile(
    r"^\s*(?:"
    r"this\s+table\s+(?:shows|lists|summarizes|presents|displays|contains)\b|"
    r"this\s+is\s+a\s+table\s+of\b|"
    r"table\s*[:.]|"
    r"columns?\s+(?:are|include)\b|"
    r"rows?\s+(?:are|include)\b|"
    r"figure\s+\d+\s*[:.]"
    r")",
    re.IGNORECASE,
)
_NOT_APPLICABLE_RE = re.compile(r"\bnot\s+applicable\b", re.IGNORECASE)
_FOR_X_COLON_RE = re.compile(r"\bfor\s+[A-Za-z0-9][A-Za-z0-9\s/-]{0,28}:", re.IGNORECASE)
_ROW_N_COLON_RE = re.compile(r"\brow\s+\d+\s*:", re.IGNORECASE)
_OPEN_CLOSE_PAREN_RE = re.compile(r"\b(?:open|close)\s+parenthes[ie]s\b", re.IGNORECASE)
_IN_OTHER_WORDS_RE = re.compile(r"\bin\s+other\s+words\b", re.IGNORECASE)

_STOP_WORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "from",
        "that",
        "this",
        "per",
        "all",
        "are",
        "was",
        "not",
        "has",
        "have",
        "into",
        "over",
        "under",
        "total",
        "value",
        "values",
        "item",
        "name",
        "row",
        "col",
        "column",
        "table",
        "data",
    }
)

_REDUNDANT_LEAD_IN_V2_RE = re.compile(
    r"^\s*(?:"
    r"here\s+(?:is|are|'s)\s+(?:the|a|an)\s+(?:formula|equation|table|pricing|breakdown|summary|comparison|schedule|matrix)\b|"
    r"here\s+we\s+have\s+(?:a|an|the)\b|"
    r"next\s+(?:up\s+)?is\s+(?:a|an|the)\b|"
    r"the\s+(?:formula|equation|table|following)\s+(?:is|reads|shows|lists|summarizes|compares)\b|"
    r"let\s+us\s+look\s+at\b|"
    r"now\s+(?:we\s+have|for)\b|"
    r"looking\s+at\b|"
    r"to\s+test\b"
    r")",
    re.IGNORECASE,
)
_INTRO_COMPLETE_RE = re.compile(
    r"(?:below|follows|following|given\s+by|reads|defined\s+as|shown\s+in|summarized\s+in|compute\b[^.]{0,60})\s*[.:]?$",
    re.IGNORECASE,
)
_MALFORMED_HUNDRED_RE = re.compile(
    r"\b(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)\s+hundred\b",
    re.IGNORECASE,
)
_SIGNED_ZERO_RE = re.compile(
    r"\b(?:positive|negative)\s+(?:0(?:\.0+)?|zero)\b",
    re.IGNORECASE,
)
_TRIVIAL_NGRAM_WORDS = frozenset(
    {
        "the", "and", "for", "with", "from", "that", "this", "are", "was", "were",
        "is", "in", "on", "of", "to", "a", "an", "by", "as", "at", "or", "be", "it",
    }
)

REWARD_PRESETS: dict[str, dict[str, float]] = {
    "balanced": {
        "numeric_parity": 0.30,
        "tts_hygiene": 0.15,
        "length_budget": 0.10,
        "narration_craft": 0.15,
        "semantic_judge": 0.30,
    },
    "bold": {
        "numeric_parity": 0.25,
        "tts_hygiene": 0.10,
        "length_budget": 0.10,
        "narration_craft": 0.15,
        "semantic_judge": 0.40,
    },
    "v2_balanced": {
        "numeric_parity": 0.25,
        "tts_hygiene": 0.12,
        "length_budget": 0.10,
        "narration_craft": 0.20,
        "semantic_judge": 0.33,
    },
    "v2_clarity": {
        "numeric_parity": 0.22,
        "tts_hygiene": 0.10,
        "length_budget": 0.10,
        "narration_craft": 0.20,
        "semantic_judge": 0.38,
    },
}

LOCAL_JUDGE_SYSTEM_PROMPT_V2 = (
    "You are a calibrated audio-narration evaluator for a screen-free Read-Aloud assistant. "
    "Judge the candidate spoken prose against the source HTML, reading mode, and surrounding context.\n"
    "Rules:\n"
    "1. Natural hands-free narrator flow. If surrounding_context.preceding_text ends with ':' or already "
    "introduces the table/formula (e.g. 'is given by', 'reads:', 'directly below'), continuing directly "
    "without repeating preceding_text verbatim or adding a redundant lead-in is preferred. Penalize stiff "
    "captions ('This table shows...', 'Table:', 'Columns are') and robotic cell-by-cell dumps.\n"
    "2. Accurate binding of units, currencies, percentages, column headers, row labels, span groups, "
    "and caption context. Never invent unsupported category labels, never claim a plan has a feature "
    "whose cell is an em-dash ('—'/'-') instead of a checkmark ('✓'), and never contradict an em-dash "
    "legend stated in preceding_text. Ignore silent HTML footnote superscripts and .katex-html nodes.\n"
    "3. Detailed mode: preserve EVERY source number accurately (no dropped digits, no 40,000->400,000 "
    "errors, no malformed verbalizations like 'sixty hundred' or 'positive 0.0') and read math formulas "
    "ONCE accurately (preserve negative exponents, fractional coefficients, symbol names like L(w), "
    "FP/FN, sqrt/transpose; avoid 'open/close parenthesis').\n"
    "4. Summary mode: concise overview (roughly 45-130 words) naming every header unit/currency family "
    "and accurate key figures, zone counts, or min/max ranges; omitting intermediate rows is expected and good.\n"
    "5. Zero markdown, zero LaTeX, zero HTML tags/entities, zero unpronounced glyphs, zero chatbot filler.\n"
    "Set score=4 or 5 and pass=true when the prose is natural, accurate, and satisfies these rules; "
    "set score<=3 and pass=false if it has a clear accuracy, repetition, binding, or formatting defect.\n"
    'Respond ONLY with a single compact JSON object: {"score": <int 1..5>, "pass": <true|false>}.'
)

LOCAL_JUDGE_SYSTEM_PROMPT = (
    "You are a strict audio-narration evaluator for a screen-free Read-Aloud assistant. "
    "Judge the candidate spoken prose against the source HTML, reading mode, and surrounding context.\n"
    "Rules:\n"
    "1. Natural hands-free narrator flow. If surrounding_context.preceding_text ends with ':', "
    "continuing directly without repeating a lead-in is good; penalize stiff screen captions "
    "('This table shows...', 'Table:', 'Columns are') and robotic cell-by-cell dumps.\n"
    "2. Accurate binding of units, currencies, percentages, column headers, row labels, span groups, "
    "and caption context. Never invent unsupported category labels or contradict an em-dash legend "
    "stated in preceding_text. Ignore silent HTML footnote superscripts and .katex-html nodes.\n"
    "3. Detailed mode: preserve EVERY source number accurately (no dropped digits, no 40,000->400,000 "
    "errors, no trailing decimal corruption when meaningful) and read math formulas ONCE accurately "
    "(no dropped leading 'one', no swapped FP/FN or missing sqrt/transpose, no 'open/close parenthesis').\n"
    "4. Summary mode: concise overview (roughly 50-150 words) naming every header unit/currency family "
    "and grounded key figures/ranges; omitting intermediate rows is expected and good.\n"
    "5. Zero markdown, zero LaTeX, zero HTML tags/entities, zero unpronounced glyphs, zero chatbot filler.\n"
    'Respond ONLY with a single compact JSON object: {"score": <int 1..5>, "pass": <true|false>}.'
)


class _HeaderAndMathExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.headers: list[str] = []
        self.math_ids: list[str] = []
        self._in_th = False
        self._in_mi = False
        self._in_skip = 0
        self._buf: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        classes = set(attr_map.get("class", "").lower().split())
        if t in {"script", "style"} or "katex-html" in classes or attr_map.get("aria-hidden", "").lower() == "true":
            self._in_skip += 1
            return
        if self._in_skip > 0:
            return
        if t == "th":
            self._in_th = True
            self._buf = []
        elif t == "mi":
            self._in_mi = True
            self._buf = []

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if self._in_skip > 0 and t in {"script", "style", "span"}:
            self._in_skip -= 1
            return
        if self._in_skip > 0:
            return
        if t == "th" and self._in_th:
            self._in_th = False
            txt = " ".join("".join(self._buf).split()).strip()
            if txt:
                self.headers.append(txt)
        elif t == "mi" and self._in_mi:
            self._in_mi = False
            txt = "".join(self._buf).strip()
            if txt:
                self.math_ids.append(txt)

    def handle_data(self, data: str) -> None:
        if self._in_skip == 0 and (self._in_th or self._in_mi):
            self._buf.append(data)


def _extract_context_text(surrounding_context: dict[str, Any] | None) -> str:
    if not surrounding_context:
        return ""
    parts: list[str] = []
    for key in ("document_title", "caption", "preceding_text", "following_text"):
        val = surrounding_context.get(key)
        if isinstance(val, str) and val.strip():
            parts.append(val)
    hp = surrounding_context.get("heading_path")
    if isinstance(hp, list):
        parts.extend(str(item) for item in hp if isinstance(item, str) and item.strip())
    return " ".join(parts)


def _extract_context_numbers(surrounding_context: dict[str, Any] | None) -> set[Decimal]:
    text = _extract_context_text(surrounding_context)
    vals: set[Decimal] = set()
    if not text:
        return vals
    for m in _NUMBER_TOKEN_RE.finditer(text):
        v = _to_decimal(m.group(0))
        if v is not None:
            vals.add(v)
    for m in _PERCENTILE_TOKEN_RE.finditer(text):
        v = _to_decimal(m.group(1))
        if v is not None:
            vals.add(v)
    return vals


def score_numeric_parity_strict(
    raw_html: str,
    spoken_text: str,
    *,
    reading_mode: ReadingMode = "detailed",
    row_count: int | None = None,
    surrounding_context: dict[str, Any] | None = None,
) -> VerifierCheckResult:
    """Strict numeric parity adding extra unit checks and detailed-mode hallucination penalty."""
    base = score_numeric_parity(
        raw_html,
        spoken_text,
        reading_mode=reading_mode,
        row_count=row_count,
    )
    if not spoken_text or not spoken_text.strip():
        return base

    inventory = extract_numeric_and_unit_inventory(raw_html)
    visible = inventory["visible_text"]
    issues: list[str] = []
    if not base.passed and base.details:
        issues.append(base.details)

    penalty = 0.0
    extra_missing_units: list[str] = []
    for name, src_re, spk_re in _EXTRA_UNIT_SPECS:
        if src_re.search(visible) and not spk_re.search(spoken_text):
            extra_missing_units.append(name)
            penalty += 0.15
    if extra_missing_units:
        issues.append(f"missing extra units: {', '.join(extra_missing_units)}")

    if reading_mode == "detailed":
        source_set = set(inventory["numbers"]) | _extract_context_numbers(surrounding_context)
        allowed_meta: set[Decimal] = set()
        if row_count is not None:
            allowed_meta.add(Decimal(int(row_count)))
        spoken_nums = _extract_spoken_numbers(spoken_text)
        checked_spoken = sorted(
            num for num in spoken_nums if num > Decimal(10) or num != num.to_integral_value()
        )
        ungrounded = [
            num
            for num in checked_spoken
            if not _is_grounded_in_source(
                num,
                source_set,
                allowed_meta_counts=allowed_meta,
                spoken_text=spoken_text,
                source_scales=inventory["source_scales"],
            )
        ]
        if ungrounded:
            penalty += 0.15 * len(ungrounded)
            issues.append(
                f"ungrounded detailed numbers: {', '.join(_fmt_decimal(n) for n in ungrounded[:8])}"
            )

    score = round(max(0.0, min(1.0, base.score - penalty)), 4)
    passed = base.passed and not extra_missing_units and penalty == 0.0
    details = base.details if not issues else "; ".join(issues)
    return VerifierCheckResult(name="numeric_parity_strict", passed=passed, score=score, details=details)


def score_tts_hygiene_strict(spoken_text: str) -> VerifierCheckResult:
    """Binary-sharp TTS hygiene: 1.0 if completely clean (>=4 words, no <think>), else 0.0."""
    if not spoken_text or not spoken_text.strip():
        return VerifierCheckResult(
            name="tts_hygiene_strict",
            passed=False,
            score=0.0,
            details="Empty spoken text.",
        )
    if _THINK_TAG_RE.search(spoken_text):
        return VerifierCheckResult(
            name="tts_hygiene_strict",
            passed=False,
            score=0.0,
            details="Contains forbidden <think> tag.",
        )
    if len(spoken_text.split()) < 4:
        return VerifierCheckResult(
            name="tts_hygiene_strict",
            passed=False,
            score=0.0,
            details=f"Too few words ({len(spoken_text.split())} < 4).",
        )
    base = score_tts_hygiene(spoken_text)
    if not base.passed:
        return VerifierCheckResult(
            name="tts_hygiene_strict",
            passed=False,
            score=0.0,
            details=base.details,
        )
    return VerifierCheckResult(
        name="tts_hygiene_strict",
        passed=True,
        score=1.0,
        details=base.details,
    )


def score_length_budget_tight(
    raw_html: str,
    spoken_text: str,
    *,
    reading_mode: ReadingMode = "detailed",
    kind: BlockKind = "table",
    row_count: int | None = None,
    reward_version: str = "v1",
) -> VerifierCheckResult:
    """Length budget with tight summary-mode sweet spot ([55, 145] v1; [45, 120] + anti-dump v2)."""
    base = score_length_budget(
        raw_html,
        spoken_text,
        reading_mode=reading_mode,
        kind=kind,
        row_count=row_count,
    )
    out_words = len(spoken_text.split())
    if reading_mode != "summary" or out_words == 0:
        return VerifierCheckResult(
            name="length_budget_tight",
            passed=base.passed,
            score=base.score,
            details=base.details,
        )

    if reward_version == "v2":
        if 45 <= out_words <= 120:
            shaped = 1.0
            note = f"Summary v2 sweet spot ({out_words} words in [45, 120])."
        elif 121 <= out_words <= 160:
            shaped = 1.0 - 0.5 * ((out_words - 120) / 40.0)
            note = f"Summary v2 slightly long ({out_words} words in [121, 160])."
        elif out_words > 160:
            shaped = max(0.0, min(0.4, 0.4 * (160.0 / out_words)))
            note = f"Summary v2 overflow ({out_words} words > 160)."
        else:
            shaped = max(0.2, min(1.0, out_words / 45.0))
            note = f"Summary v2 short ({out_words} words < 45)."

        dump_penalty = False
        if kind == "table" and (row_count or 0) >= 6:
            inventory = extract_numeric_and_unit_inventory(raw_html)
            source_nums = set(inventory["numbers"])
            if len(source_nums) >= 18:
                spoken_nums = set(_extract_spoken_numbers(spoken_text))
                recited = sum(1 for n in source_nums if n in spoken_nums)
                ratio = recited / len(source_nums)
                if ratio > 0.75:
                    shaped = min(shaped, max(0.1, 0.55 - (ratio - 0.75) * 1.8))
                    dump_penalty = True
                    note += f" Cell-dump penalty ({recited}/{len(source_nums)} numbers recited)."

        score = round(min(base.score, shaped), 4)
        passed = base.passed and out_words <= 160 and not dump_penalty
        return VerifierCheckResult(
            name="length_budget_tight",
            passed=passed,
            score=score,
            details=f"{note} (base={base.score})",
        )

    if 55 <= out_words <= 145:
        shaped = 1.0
        note = f"Summary sweet spot ({out_words} words in [55, 145])."
    elif 146 <= out_words <= 200:
        # Linear decay from 1.0 at 145 down to 0.5 at 200.
        shaped = 1.0 - 0.5 * ((out_words - 145) / 55.0)
        note = f"Summary slightly long ({out_words} words in [146, 200])."
    elif out_words > 200:
        shaped = max(0.0, min(0.4, 0.4 * (200.0 / out_words)))
        note = f"Summary overflow ({out_words} words > 200)."
    else:
        # Gently reward concise summaries approaching 55 words while respecting base floor.
        shaped = max(0.2, min(1.0, out_words / 55.0))
        note = f"Summary short ({out_words} words < 55)."

    score = round(min(base.score, shaped), 4)
    passed = base.passed and out_words <= 200
    return VerifierCheckResult(
        name="length_budget_tight",
        passed=passed,
        score=score,
        details=f"{note} (base={base.score})",
    )


def _compute_grounding_ratio(
    raw_html: str,
    spoken_text: str,
    *,
    kind: BlockKind,
) -> tuple[float, str]:
    parser = _HeaderAndMathExtractor()
    parser.feed(raw_html)
    parser.close()
    lower_spoken = spoken_text.lower()

    if kind == "table":
        tokens: list[str] = []
        seen: set[str] = set()
        for hdr in parser.headers:
            for tok in re.findall(r"[A-Za-z]{2,}", hdr.lower()):
                if tok not in _STOP_WORDS and tok not in seen:
                    seen.add(tok)
                    tokens.append(tok)
        if not tokens:
            return 1.0, "no_headers"
        # Match whole word or 4-char prefix (e.g. "percent" <-> "percentage", "millisecond" <-> "ms").
        hits = 0
        for tok in tokens:
            if tok in lower_spoken or (len(tok) >= 5 and tok[:5] in lower_spoken):
                hits += 1
            elif tok == "usd" and ("dollar" in lower_spoken or "u.s. dollar" in lower_spoken):
                hits += 1
            elif tok == "eur" and "euro" in lower_spoken:
                hits += 1
            elif tok == "gbp" and "pound" in lower_spoken:
                hits += 1
            elif tok == "ms" and "millisecond" in lower_spoken:
                hits += 1
            elif tok == "gb" and "gigabyte" in lower_spoken:
                hits += 1
            elif tok == "mg" and "milligram" in lower_spoken:
                hits += 1
            elif tok in {"mcg", "ug"} and "microgram" in lower_spoken:
                hits += 1
            elif tok == "rpm" and "requests per minute" in lower_spoken:
                hits += 1
            elif tok == "tpm" and "tokens per minute" in lower_spoken:
                hits += 1
        ratio = hits / len(tokens)
        return ratio, f"headers {hits}/{len(tokens)}"

    if kind == "math":
        lower_html = raw_html.lower()
        cues: list[tuple[str, re.Pattern[str]]] = []
        if "<msqrt" in lower_html or "√" in lower_html:
            cues.append(("sqrt", re.compile(r"\b(?:square\s+root|root)\b", re.IGNORECASE)))
        if "<mfrac" in lower_html:
            cues.append(("frac", re.compile(r"\b(?:over|divided\s+by|fraction|per)\b", re.IGNORECASE)))
        if "∑" in lower_html or "&sum;" in lower_html:
            cues.append(("sum", re.compile(r"\b(?:sum|summation|total)\b", re.IGNORECASE)))
        if "log" in lower_html:
            cues.append(("log", re.compile(r"\b(?:log|logarithm)\b", re.IGNORECASE)))
        if "softmax" in lower_html:
            cues.append(("softmax", re.compile(r"\bsoftmax\b", re.IGNORECASE)))
        if "sin" in lower_html:
            cues.append(("sin", re.compile(r"\bsine?\b", re.IGNORECASE)))
        if "cos" in lower_html:
            cues.append(("cos", re.compile(r"\bcos(?:ine)?\b", re.IGNORECASE)))
        if "exp" in lower_html or "<msup><mi>e</mi>" in lower_html.replace(" ", ""):
            cues.append(("exp", re.compile(r"\b(?:e\s+to\s+the|exponential|exp)\b", re.IGNORECASE)))
        if "<msup" in lower_html and re.search(r"<mn>\s*2\s*</mn>", lower_html):
            cues.append(("sq", re.compile(r"\b(?:squared|to\s+the\s+(?:power\s+of\s+)?(?:2|two)|second\s+power)\b", re.IGNORECASE)))
        # Add short uppercase acronyms inside math (e.g. TP, FN, FP, TN, MSE, RMSE).
        seen_ids: set[str] = set()
        for mid in parser.math_ids:
            if len(mid) in {1, 2, 3, 4} and mid.isalpha() and mid.isupper() and mid not in seen_ids:
                seen_ids.add(mid)
                if len(mid) == 1:
                    cues.append((mid, re.compile(rf"\b{re.escape(mid.lower())}\b", re.IGNORECASE)))
                else:
                    # Accept acronym or spelled phrase prefix for TP/FN/FP/TN.
                    if mid == "TP":
                        cues.append((mid, re.compile(r"\b(?:tp|true\s+positives?)\b", re.IGNORECASE)))
                    elif mid == "FP":
                        cues.append((mid, re.compile(r"\b(?:fp|false\s+positives?)\b", re.IGNORECASE)))
                    elif mid == "FN":
                        cues.append((mid, re.compile(r"\b(?:fn|false\s+negatives?)\b", re.IGNORECASE)))
                    elif mid == "TN":
                        cues.append((mid, re.compile(r"\b(?:tn|true\s+negatives?)\b", re.IGNORECASE)))
                    else:
                        cues.append((mid, re.compile(rf"\b{re.escape(mid.lower())}\b", re.IGNORECASE)))
        if not cues:
            return 1.0, "no_math_cues"
        hits = sum(1 for _, pat in cues if pat.search(spoken_text))
        return hits / len(cues), f"math_cues {hits}/{len(cues)}"

    return 1.0, "non_structured"


def _has_preceding_repetition(preceding_text: str, spoken_text: str) -> bool:
    prec_tokens = re.findall(r"[a-z0-9]+", preceding_text.lower())
    open_tokens = re.findall(r"[a-z0-9]+", spoken_text.lower())[:30]
    if len(prec_tokens) < 4 or len(open_tokens) < 4:
        return False
    open_grams = {tuple(open_tokens[i : i + 4]) for i in range(len(open_tokens) - 3)}
    for i in range(len(prec_tokens) - 3):
        gram = tuple(prec_tokens[i : i + 4])
        if all(tok in _TRIVIAL_NGRAM_WORDS for tok in gram):
            continue
        if gram in open_grams:
            return True
    return False


def score_narration_craft(
    raw_html: str,
    spoken_text: str,
    *,
    reading_mode: ReadingMode = "detailed",
    kind: BlockKind = "table",
    surrounding_context: dict[str, Any] | None = None,
    reward_version: str = "v1",
) -> VerifierCheckResult:
    """Evaluate natural narrator craft, colon-continuation, anti-robotic style, and grounding."""
    del reading_mode
    cleaned = (spoken_text or "").strip()
    if not cleaned:
        return VerifierCheckResult(
            name="narration_craft",
            passed=False,
            score=0.0,
            details="Empty spoken text.",
        )

    preceding = str((surrounding_context or {}).get("preceding_text") or "").strip()
    ends_with_colon = preceding.endswith(":")
    is_v2 = reward_version == "v2"
    intro_done = ends_with_colon or (is_v2 and bool(_INTRO_COMPLETE_RE.search(preceding)))

    style_score = 0.70
    notes: list[str] = []
    v2_hard_fail = False

    if is_v2 and preceding and _has_preceding_repetition(preceding, cleaned):
        style_score -= 0.50
        v2_hard_fail = True
        notes.append("repeats preceding_text verbatim")

    if intro_done:
        lead_pat = _REDUNDANT_LEAD_IN_V2_RE if is_v2 else _REDUNDANT_LEAD_IN_RE
        if lead_pat.search(cleaned):
            style_score -= 0.45 if is_v2 else 0.40
            notes.append("redundant lead-in after colon-terminated preceding_text")
        else:
            # Continuing directly cleanly after colon/intro gets the full lead-in bonus.
            notes.append("clean colon continuation")
    else:
        if _STIFF_CAPTION_RE.search(cleaned):
            style_score -= 0.35
            notes.append("stiff screen caption opening")
        elif not _SMOOTH_LEAD_IN_RE.search(cleaned) and kind == "table":
            style_score -= 0.10
            notes.append("cold table start without orientation")

    if _STIFF_CAPTION_RE.search(cleaned) and intro_done:
        style_score -= 0.35
        notes.append("stiff screen caption opening")

    if is_v2 and _MALFORMED_HUNDRED_RE.search(cleaned):
        style_score -= 0.45
        v2_hard_fail = True
        notes.append("malformed hundred verbalization")
    if is_v2 and _SIGNED_ZERO_RE.search(cleaned):
        style_score -= 0.45
        v2_hard_fail = True
        notes.append("signed zero verbalization")

    if len(_NOT_APPLICABLE_RE.findall(cleaned)) >= 2:
        style_score -= 0.35
        notes.append("repeated 'not applicable' dump")
    if len(_FOR_X_COLON_RE.findall(cleaned)) >= 2:
        style_score -= 0.35
        notes.append("repeated 'For X:' colon pattern")
    if _ROW_N_COLON_RE.search(cleaned):
        style_score -= 0.35
        notes.append("robotic 'Row N:' pattern")
    if _OPEN_CLOSE_PAREN_RE.search(cleaned):
        style_score -= 0.40
        notes.append("used 'open/close parenthesis'")
    if _IN_OTHER_WORDS_RE.search(cleaned):
        style_score -= 0.35
        notes.append("duplicate 'in other words' reading")

    style_score = max(0.0, min(0.70, style_score))
    grounding_ratio, grounding_note = _compute_grounding_ratio(raw_html, cleaned, kind=kind)
    total = round(max(0.0, min(1.0, style_score + 0.30 * grounding_ratio)), 4)
    notes.append(grounding_note)
    passed = (
        not v2_hard_fail
        and total >= 0.70
        and not any(
            bad in "; ".join(notes)
            for bad in ("redundant lead-in", "stiff screen caption", "open/close parenthesis", "robotic")
        )
    )
    return VerifierCheckResult(
        name="narration_craft",
        passed=passed,
        score=total,
        details="; ".join(notes),
    )


def _parse_judge_json(raw_text: str) -> tuple[int, bool]:
    text = (raw_text or "").strip()
    match = re.search(r"\{[^{}]*\}", text)
    if match:
        try:
            obj = json.loads(match.group(0))
            raw_score = obj.get("score", 3)
            score_int = max(1, min(5, int(round(float(raw_score)))))
            raw_pass = obj.get("pass", score_int >= 4)
            if isinstance(raw_pass, bool):
                passed = raw_pass
            else:
                passed = str(raw_pass).strip().lower() in {"true", "yes", "pass", "1"}
            return score_int, passed
        except (ValueError, TypeError, json.JSONDecodeError):
            pass
    # Fallback regex extraction if formatting drifted slightly.
    sm = re.search(r'"?score"?\s*[:=]\s*([1-5])', text, re.IGNORECASE)
    pm = re.search(r'"?pass"?\s*[:=]\s*(true|false|yes|no)', text, re.IGNORECASE)
    score_int = int(sm.group(1)) if sm else 3
    passed = pm.group(1).lower() in {"true", "yes"} if pm else (score_int >= 4)
    return score_int, passed


def _build_local_judge_user_prompt(item: dict[str, Any]) -> str:
    ctx_json = json.dumps(item.get("surrounding_context") or {}, ensure_ascii=False)
    return (
        f"Reading mode: {item.get('reading_mode', 'detailed')}\n"
        f"Block kind: {item.get('kind', 'table')}\n"
        f"Surrounding context: {ctx_json}\n\n"
        f"Source HTML:\n{item.get('raw_html', '')}\n\n"
        f"Candidate spoken prose:\n{item.get('spoken_text', '')}"
    )


def score_local_semantic_judge_batch(
    items: list[dict[str, Any]],
    *,
    judge_url: str,
    judge_model: str,
    max_workers: int = 16,
    timeout: float = 30.0,
    reward_version: str = "v1",
) -> list[dict[str, Any]]:
    """Score a batch of candidate outputs via a co-resident local OpenAI-compatible vLLM judge."""
    from openai import OpenAI

    client = OpenAI(api_key="local", base_url=judge_url, timeout=timeout)
    sys_prompt = LOCAL_JUDGE_SYSTEM_PROMPT_V2 if reward_version == "v2" else LOCAL_JUDGE_SYSTEM_PROMPT

    def _score_one(item: dict[str, Any]) -> dict[str, Any]:
        spoken = str(item.get("spoken_text") or "").strip()
        if not spoken:
            return {"score_int": 1, "passed": False, "reward": 0.0, "raw": ""}
        try:
            resp = client.chat.completions.create(
                model=judge_model,
                messages=[
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": _build_local_judge_user_prompt(item)},
                ],
                temperature=0.0,
                max_tokens=24,
            )
            content = resp.choices[0].message.content or ""
            score_int, passed = _parse_judge_json(content)
            reward = 0.5 * ((score_int - 1) / 4.0) + 0.5 * float(passed)
            return {
                "score_int": score_int,
                "passed": passed,
                "reward": round(max(0.0, min(1.0, reward)), 4),
                "raw": content.strip(),
            }
        except Exception as exc:
            return {
                "score_int": 1,
                "passed": False,
                "reward": 0.0,
                "raw": f"ERROR:{type(exc).__name__}",
            }

    if len(items) <= 1 or max_workers <= 1:
        return [_score_one(item) for item in items]
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(max_workers, len(items))) as pool:
        return list(pool.map(_score_one, items))


def compute_composite_reward(
    *,
    numeric_parity: float,
    tts_hygiene: float,
    length_budget: float,
    narration_craft: float,
    semantic_judge: float,
    preset: str = "balanced",
) -> float:
    """Multiplicative anti-reward-hacking composite score in [0.0, 1.0]."""
    if preset not in REWARD_PRESETS:
        raise ValueError(f"Unknown reward preset {preset!r}; expected one of {tuple(REWARD_PRESETS)}.")
    w = REWARD_PRESETS[preset]
    np_s = max(0.0, min(1.0, float(numeric_parity)))
    hyg_s = max(0.0, min(1.0, float(tts_hygiene)))
    len_s = max(0.0, min(1.0, float(length_budget)))
    craft_s = max(0.0, min(1.0, float(narration_craft)))
    sem_s = max(0.0, min(1.0, float(semantic_judge)))

    sem_eff = sem_s * (0.25 + 0.75 * np_s) * hyg_s
    craft_eff = craft_s * hyg_s

    total = (
        w["numeric_parity"] * np_s
        + w["tts_hygiene"] * hyg_s
        + w["length_budget"] * len_s
        + w["narration_craft"] * craft_eff
        + w["semantic_judge"] * sem_eff
    )
    if hyg_s == 0.0:
        total = min(total, 0.15)
    return round(max(0.0, min(1.0, total)), 4)


def score_deterministic_bundle(
    raw_html: str,
    spoken_text: str,
    *,
    reading_mode: ReadingMode = "detailed",
    kind: BlockKind = "table",
    row_count: int | None = None,
    surrounding_context: dict[str, Any] | None = None,
    reward_version: str = "v1",
) -> dict[str, VerifierCheckResult]:
    """Run all 4 deterministic GRPO checks on one candidate completion."""
    return {
        "numeric_parity_strict": score_numeric_parity_strict(
            raw_html,
            spoken_text,
            reading_mode=reading_mode,
            row_count=row_count,
            surrounding_context=surrounding_context,
        ),
        "tts_hygiene_strict": score_tts_hygiene_strict(spoken_text),
        "length_budget_tight": score_length_budget_tight(
            raw_html,
            spoken_text,
            reading_mode=reading_mode,
            kind=kind,
            row_count=row_count,
            reward_version=reward_version,
        ),
        "narration_craft": score_narration_craft(
            raw_html,
            spoken_text,
            reading_mode=reading_mode,
            kind=kind,
            surrounding_context=surrounding_context,
            reward_version=reward_version,
        ),
    }


def extract_visible_html_digest(raw_html: str) -> str:
    """Normalize visible HTML text for deduplication and leakage checks."""
    return " ".join(extract_visible_text(raw_html, skip_footnote_sups=True).lower().split())
