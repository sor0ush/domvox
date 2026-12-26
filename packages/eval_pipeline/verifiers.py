"""Deterministic Python verifiers and MLflow 3 @scorer wrappers (GRPO-reusable)."""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation
from typing import Any

from mlflow.entities import Feedback
from mlflow.genai.scorers import scorer

from contracts.schema import BlockKind, DeterministicChecks, ReadingMode, VerifierCheckResult
from packages.eval_pipeline.html_parser import extract_visible_text, inspect_html_structure

_NUMBER_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?![A-Za-z0-9_])"
)
_PERCENTILE_RE = re.compile(r"\bp(\d{1,2})\b", re.IGNORECASE)
_FY_YEAR_RE = re.compile(r"\bFY\s*(\d{2})\b", re.IGNORECASE)
_FREE_ZERO_SOURCE_RE = re.compile(r"\$\s*0(?:\.00?)?\b")
_FREE_SPOKEN_RE = re.compile(r"\b(?:free|no\s+cost|zero\s+dollars?)\b", re.IGNORECASE)
_SCALED_DIGIT_RE = re.compile(
    r"(?<![A-Za-z0-9_])(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)\s*(k|thousand|million|billion)\b",
    re.IGNORECASE,
)
_SHORT_SCALED_RE = re.compile(r"(?<![A-Za-z0-9_])(\d+(?:\.\d+)?)([kKmMbB])\b")
_ORDINAL_DIGIT_RE = re.compile(r"(?<![A-Za-z0-9_])(\d+)(?:st|nd|rd|th)\b", re.IGNORECASE)
_CENTS_DIGIT_RE = re.compile(r"(?<![A-Za-z0-9_])(\d+(?:\.\d+)?)\s*cents?\b", re.IGNORECASE)
_HYPHEN_NUMBER_RE = re.compile(r"\b([a-z]+)-([a-z]+)\b", re.IGNORECASE)

_UNIT_SPECS: tuple[tuple[str, re.Pattern[str], re.Pattern[str]], ...] = (
    (
        "currency:USD",
        re.compile(r"\$|\bUSD\b"),
        re.compile(r"\$|dollars?|usd|u\.s\.\s+dollars?|cents?", re.IGNORECASE),
    ),
    (
        "currency:EUR",
        re.compile(r"€|\bEUR\b"),
        re.compile(r"€|euros?|eur", re.IGNORECASE),
    ),
    (
        "currency:GBP",
        re.compile(r"£|\bGBP\b"),
        re.compile(r"£|pounds?|gbp|sterling", re.IGNORECASE),
    ),
    (
        "currency:JPY",
        re.compile(r"¥|\bJPY\b"),
        re.compile(r"¥|yen|jpy", re.IGNORECASE),
    ),
    (
        "percent",
        re.compile(r"%|\bpercent(?:age)?\b", re.IGNORECASE),
        re.compile(r"%|percent|percentage|per\s+cent", re.IGNORECASE),
    ),
    (
        "unit:ms",
        re.compile(r"\(\s*ms\s*\)|(?<=\d)\s*ms\b|\bms\b"),
        re.compile(r"\b(?:ms|milliseconds?)\b", re.IGNORECASE),
    ),
    (
        "unit:bps",
        re.compile(r"\bbps\b", re.IGNORECASE),
        re.compile(r"\b(?:bps|basis\s+points?)\b", re.IGNORECASE),
    ),
    (
        "unit:GB",
        re.compile(r"\(\s*GB\s*\)|(?<=\d)\s*GB\b|\bGB\b"),
        re.compile(r"\b(?:gb|gigabytes?)\b", re.IGNORECASE),
    ),
    (
        "unit:TB/s",
        re.compile(r"TB/s", re.IGNORECASE),
        re.compile(r"tb/s|terabytes?\s+(?:per|a)\s+second", re.IGNORECASE),
    ),
    (
        "unit:TFLOPS",
        re.compile(r"\bTFLOPS\b", re.IGNORECASE),
        re.compile(r"\btflops\b|teraflops?", re.IGNORECASE),
    ),
    (
        "unit:W",
        re.compile(r"\(\s*W\s*\)|(?<=\d)\s*W\b"),
        re.compile(r"\bwatts?\b|(?<=\d)\s*w\b", re.IGNORECASE),
    ),
    (
        "unit:mg",
        re.compile(r"\(\s*mg\s*\)|(?<=\d)\s*mg\b|\bmg\b"),
        re.compile(r"\b(?:mg|milligrams?)\b", re.IGNORECASE),
    ),
    (
        "unit:mL",
        re.compile(r"\(\s*mL\s*\)|(?<=\d)\s*mL\b|\bmL\b"),
        re.compile(r"\b(?:ml|milliliters?|millilitres?)\b", re.IGNORECASE),
    ),
    (
        "unit:kg",
        re.compile(r"\(\s*kg\s*\)|(?<=\d)\s*kg\b|\bkg\b"),
        re.compile(r"\b(?:kg|kilograms?)\b", re.IGNORECASE),
    ),
    (
        "unit:tok/s",
        re.compile(r"tok/s", re.IGNORECASE),
        re.compile(r"tok/s|tokens?\s+(?:per|a)\s+second", re.IGNORECASE),
    ),
    (
        "unit:RPM",
        re.compile(r"\bRPM\b"),
        re.compile(r"\brpm\b|requests?\s+(?:per|a)\s+minute", re.IGNORECASE),
    ),
    (
        "unit:TPM",
        re.compile(r"\bTPM\b"),
        re.compile(r"\btpm\b|tokens?\s+(?:per|a)\s+minute", re.IGNORECASE),
    ),
    (
        "unit:GWh",
        re.compile(r"\bGWh\b"),
        re.compile(r"\bgwh\b|gigawatt[\s-]+hours?", re.IGNORECASE),
    ),
    (
        "unit:kWh",
        re.compile(r"\bkWh\b"),
        re.compile(r"\bkwh\b|kilowatt[\s-]+hours?", re.IGNORECASE),
    ),
    (
        "unit:gCO2e/kWh",
        re.compile(r"gCO2e/kWh", re.IGNORECASE),
        re.compile(
            r"gco2e/kwh|grams?\s+of\s+(?:co2|carbon\s+dioxide)\s+equivalent\s+per\s+kilowatt[\s-]+hour",
            re.IGNORECASE,
        ),
    ),
    (
        "unit:per_month",
        re.compile(r"/mo\b", re.IGNORECASE),
        re.compile(r"/mo\b|(?:per|a)\s+month\b|\bmonthly\b", re.IGNORECASE),
    ),
    (
        "unit:per_week",
        re.compile(r"/wk\b", re.IGNORECASE),
        re.compile(r"/wk\b|(?:per|a)\s+week\b|\bweekly\b", re.IGNORECASE),
    ),
    (
        "unit:per_hour",
        re.compile(r"/hr\b", re.IGNORECASE),
        re.compile(r"/hr\b|(?:per|an)\s+hour\b|\bhourly\b", re.IGNORECASE),
    ),
    (
        "unit:per_day",
        re.compile(r"/day\b", re.IGNORECASE),
        re.compile(r"/day\b|(?:per|a)\s+day\b|\bdaily\b", re.IGNORECASE),
    ),
    (
        "unit:per_share",
        re.compile(r"/share\b", re.IGNORECASE),
        re.compile(r"/share\b|(?:per|a)\s+share\b", re.IGNORECASE),
    ),
)

_UNIT_SPECS_BY_NAME = {name: spoken_re for name, _, spoken_re in _UNIT_SPECS}

_WORD_ONES: dict[str, int] = {
    "zero": 0,
    "oh": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
}
_WORD_TENS: dict[str, int] = {
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}
_WORD_SCALES: dict[str, int] = {
    "thousand": 1_000,
    "million": 1_000_000,
    "billion": 1_000_000_000,
}
_WORD_ORDINALS: dict[str, int] = {
    "first": 1,
    "second": 2,
    "third": 3,
    "fourth": 4,
    "fifth": 5,
    "sixth": 6,
    "seventh": 7,
    "eighth": 8,
    "ninth": 9,
    "tenth": 10,
    "eleventh": 11,
    "twelfth": 12,
    "thirteenth": 13,
    "fourteenth": 14,
    "fifteenth": 15,
    "sixteenth": 16,
    "seventeenth": 17,
    "eighteenth": 18,
    "nineteenth": 19,
    "twentieth": 20,
    "thirtieth": 30,
    "fortieth": 40,
    "fiftieth": 50,
    "sixtieth": 60,
    "seventieth": 70,
    "eightieth": 80,
    "ninetieth": 90,
}
_SCALE_SUFFIXES: dict[str, Decimal] = {
    "k": Decimal("1000"),
    "thousand": Decimal("1000"),
    "million": Decimal("1000000"),
    "billion": Decimal("1000000000"),
}
_SHORT_SCALE_SUFFIXES: dict[str, Decimal] = {
    "k": Decimal("1000"),
    "m": Decimal("1000000"),
    "b": Decimal("1000000000"),
}
_SOURCE_SCALE_SPECS: tuple[tuple[Decimal, re.Pattern[str]], ...] = (
    (Decimal("1000"), re.compile(r"\(\s*[kK]\s*\)|\bthousands?\b", re.IGNORECASE)),
    (Decimal("1000000"), re.compile(r"\(\s*[mM]\s*\)|\bmillions?\b|/\s*1?[mM]\b", re.IGNORECASE)),
    (Decimal("1000000000"), re.compile(r"\(\s*[bB]\s*\)|\bbillions?\b", re.IGNORECASE)),
)
_NUMBER_WORD_TOKENS = (
    set(_WORD_ONES)
    | set(_WORD_TENS)
    | set(_WORD_SCALES)
    | set(_WORD_ORDINALS)
    | {"hundred", "and", "point"}
)

_HYGIENE_CHECKS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("markdown_emphasis", re.compile(r"\*\*|__|~~")),
    ("markdown_code", re.compile(r"`")),
    ("markdown_heading", re.compile(r"(?m)^\s*#{1,6}\s+")),
    ("markdown_pipe", re.compile(r"\|")),
    ("markdown_link", re.compile(r"\[[^\]]+\]\([^)]+\)")),
    ("markdown_bullet", re.compile(r"(?m)^\s*[-*•]\s+")),
    ("latex_backslash", re.compile(r"\\")),
    ("latex_delimiter", re.compile(r"\$\$|\\[\[\]()]|\^\{|_\{")),
    ("raw_html_tag", re.compile(r"<[a-zA-Z/][^>]*>")),
    (
        "raw_html_entity",
        re.compile(r"&(?:nbsp|amp|lt|gt|euro|plusmn|ge|le|times|uarr|darr|#\d+|#x[0-9a-fA-F]+);"),
    ),
    ("unpronounced_glyph", re.compile(r"[✓✗↑↓±≥≤∑∞√∈×→]")),
    (
        "conversational_filler",
        re.compile(
            r"(?i)\b(?:"
            r"sure[,!]?\s+here\s+(?:is|are)|"
            r"(?:here\s+is|here's)\s+the\s+(?:spoken|read-aloud|transcript|converted|revised|corrected|audio|output|prose|text|narration)\b|"
            r"certainly,|"
            r"of\s+course,|"
            r"below\s+is\b|"
            r"as\s+requested\b|"
            r"i\s+have\s+converted\b|"
            r"i've\s+converted\b|"
            r"let\s+me\s+read\b|"
            r"hope\s+this\s+helps\b|"
            r"let\s+me\s+know\s+if\b|"
            r"feel\s+free\s+to\s+ask\b|"
            r"would\s+you\s+like\s+me\s+to\b"
            r")"
        ),
    ),
    (
        "leading_meta_label",
        re.compile(
            r"(?im)^\s*(?:spoken\s+(?:version|prose|text)|transcript|read-aloud|output|summary)\s*:"
        ),
    ),
)


def _to_decimal(token: str) -> Decimal | None:
    cleaned = token.replace(",", "").strip()
    if not cleaned:
        return None
    try:
        return Decimal(cleaned)
    except InvalidOperation:
        return None


def _fmt_decimal(value: Decimal) -> str:
    normalized = value.normalize()
    text = format(normalized, "f")
    return "0" if text == "-0" else text


def extract_numeric_and_unit_inventory(raw_html: str) -> dict[str, Any]:
    """Extract canonical numbers and unit/currency/percentage families from visible HTML."""
    visible = extract_visible_text(raw_html, skip_footnote_sups=True)
    numbers: set[Decimal] = set()
    for match in _NUMBER_RE.finditer(visible):
        val = _to_decimal(match.group(0))
        if val is not None:
            numbers.add(val)

    for match in _SHORT_SCALED_RE.finditer(visible):
        base = _to_decimal(match.group(1))
        scale = _SHORT_SCALE_SUFFIXES.get(match.group(2).lower())
        if base is not None and scale is not None:
            numbers.add(base * scale)

    for match in _PERCENTILE_RE.finditer(visible):
        val = _to_decimal(match.group(1))
        if val is not None:
            numbers.add(val)

    fy_years: set[Decimal] = set()
    for match in _FY_YEAR_RE.finditer(visible):
        yy = _to_decimal(match.group(1))
        if yy is not None:
            fy_years.add(yy)

    unit_families: list[str] = []
    for name, source_re, _ in _UNIT_SPECS:
        if source_re.search(visible):
            unit_families.append(name)

    source_scales: set[Decimal] = {
        scale for scale, scale_re in _SOURCE_SCALE_SPECS if scale_re.search(visible)
    }

    return {
        "visible_text": visible,
        "numbers": sorted(numbers),
        "unit_families": unit_families,
        "has_zero_dollar": bool(_FREE_ZERO_SOURCE_RE.search(visible)),
        "fy_short_years": fy_years,
        "source_scales": source_scales,
    }


def _parse_word_numbers(text: str) -> set[Decimal]:
    """Parse English number words (including compounds, ordinals, decimals via 'point', and cents)."""
    values: set[Decimal] = set()
    normalized = _HYPHEN_NUMBER_RE.sub(
        lambda m: (
            f"{m.group(1)} {m.group(2)}"
            if m.group(1).lower() in _WORD_TENS
            and (
                m.group(2).lower() in _WORD_ONES
                or (
                    m.group(2).lower() in _WORD_ORDINALS
                    and _WORD_ORDINALS[m.group(2).lower()] < 10
                )
            )
            else m.group(0)
        ),
        text.lower(),
    )
    tokens = re.findall(r"[a-z]+|\d+(?:\.\d+)?|[.,;!?()]", normalized)

    def flush(total: Decimal, current: Decimal, dec_digits: list[str] | None, next_tok: str) -> None:
        combined = total + current
        if dec_digits:
            try:
                combined = Decimal(f"{int(combined)}.{''.join(dec_digits)}")
            except (InvalidOperation, ValueError):
                pass
        values.add(combined)
        if next_tok in {"cent", "cents"}:
            values.add(combined / Decimal("100"))

    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        if tok in _WORD_ORDINALS:
            if tok == "second" and idx > 0 and tokens[idx - 1] in {"per", "a", "every", "each"}:
                idx += 1
                continue
            current = Decimal(_WORD_ORDINALS[tok])
            next_tok = tokens[idx + 1] if idx + 1 < len(tokens) else ""
            flush(Decimal(0), current, None, next_tok)
            idx += 1
            continue

        if tok in _WORD_ONES or tok in _WORD_TENS or tok == "hundred":
            total = Decimal(0)
            current = Decimal(0)
            saw_number = False
            dec_digits: list[str] | None = None
            j = idx
            while j < len(tokens):
                t = tokens[j]
                if dec_digits is not None:
                    if t in _WORD_ONES and _WORD_ONES[t] < 10:
                        dec_digits.append(str(_WORD_ONES[t]))
                        j += 1
                        continue
                    if t.isdigit():
                        dec_digits.append(t)
                        j += 1
                        continue
                    break

                if t in _WORD_ORDINALS:
                    val = _WORD_ORDINALS[t]
                    if (
                        (current % 10 == 0 and current >= 20 and val < 10)
                        or (current > 0 and current % 100 == 0)
                        or (total > 0 and current == 0)
                    ):
                        current += val
                        j += 1
                    break
                if t in _WORD_ONES:
                    val = _WORD_ONES[t]
                    if t == "oh":
                        break
                    if (
                        not saw_number
                        or (total > 0 and current == 0)
                        or (current > 0 and current % 100 == 0)
                        or (1 <= val <= 9 and current % 100 >= 20 and current % 10 == 0)
                    ):
                        current += val
                        saw_number = True
                    else:
                        break
                elif t in _WORD_TENS:
                    if (
                        not saw_number
                        or (total > 0 and current == 0)
                        or (current > 0 and current % 100 == 0)
                    ):
                        current += _WORD_TENS[t]
                        saw_number = True
                    elif total == 0 and current in {Decimal(19), Decimal(20)}:
                        current = current * Decimal(100) + Decimal(_WORD_TENS[t])
                        saw_number = True
                    else:
                        break
                elif t == "hundred":
                    if current < 100:
                        current = (current if current > 0 else Decimal(1)) * Decimal(100)
                        saw_number = True
                    else:
                        break
                elif t in _WORD_SCALES:
                    total += (current if current > 0 else Decimal(1)) * Decimal(_WORD_SCALES[t])
                    current = Decimal(0)
                    saw_number = True
                elif t == "point" and saw_number:
                    dec_digits = []
                elif t == "and" and saw_number and j + 1 < len(tokens):
                    nxt = tokens[j + 1]
                    after_nxt = tokens[j + 2] if j + 2 < len(tokens) else ""
                    valid_after_hundred = (current > 0 and current % 100 == 0) or (
                        total > 0 and current == 0
                    )
                    if (
                        valid_after_hundred
                        and (nxt in _WORD_ONES or nxt in _WORD_TENS)
                        and after_nxt not in {"hundred", "thousand", "million", "billion"}
                    ):
                        j += 1
                        continue
                    break
                else:
                    break
                j += 1

            next_tok = tokens[j] if j < len(tokens) else ""
            if saw_number:
                flush(total, current, dec_digits, next_tok)
            idx = max(j, idx + 1)
            continue
        idx += 1

    return values


def _extract_spoken_numbers(spoken_text: str) -> set[Decimal]:
    values: set[Decimal] = set()
    for match in _NUMBER_RE.finditer(spoken_text):
        val = _to_decimal(match.group(0))
        if val is not None:
            values.add(val)

    for match in _ORDINAL_DIGIT_RE.finditer(spoken_text):
        val = _to_decimal(match.group(1))
        if val is not None:
            values.add(val)

    for match in _PERCENTILE_RE.finditer(spoken_text):
        val = _to_decimal(match.group(1))
        if val is not None:
            values.add(val)

    for match in _SCALED_DIGIT_RE.finditer(spoken_text):
        base = _to_decimal(match.group(1))
        scale = _SCALE_SUFFIXES.get(match.group(2).lower())
        if base is not None and scale is not None:
            values.add(base)
            values.add(base * scale)

    for match in _SHORT_SCALED_RE.finditer(spoken_text):
        base = _to_decimal(match.group(1))
        scale = _SHORT_SCALE_SUFFIXES.get(match.group(2).lower())
        if base is not None and scale is not None:
            values.add(base)
            values.add(base * scale)

    for match in _CENTS_DIGIT_RE.finditer(spoken_text):
        val = _to_decimal(match.group(1))
        if val is not None:
            values.add(val)
            values.add(val / Decimal("100"))

    values.update(_parse_word_numbers(spoken_text))

    lower = spoken_text.lower()
    if re.search(r"\b(?:one\s+half|a\s+half|half)\b", lower):
        values.update({Decimal("0.5"), Decimal("1"), Decimal("2")})
    if re.search(r"\bsquared\b", lower):
        values.add(Decimal("2"))
    if re.search(r"\bcubed\b", lower):
        values.add(Decimal("3"))

    return values


def _number_matches_source(
    target: Decimal,
    spoken_nums: set[Decimal],
    *,
    has_zero_dollar: bool,
    spoken_text: str,
    fy_short_years: set[Decimal],
) -> bool:
    if target in spoken_nums:
        return True
    if target == Decimal(0) and has_zero_dollar and _FREE_SPOKEN_RE.search(spoken_text):
        return True
    if target in fy_short_years and (target + Decimal(2000)) in spoken_nums:
        return True
    # Allow cents <-> dollar conversion in either direction (e.g., 0.02 <-> 2 cents).
    if target > 0 and target < 1 and (target * Decimal(100)) in spoken_nums:
        if re.search(r"\bcents?\b", spoken_text, re.IGNORECASE):
            return True
    return False


def _is_grounded_in_source(
    candidate: Decimal,
    source_set: set[Decimal],
    *,
    allowed_meta_counts: set[Decimal],
    spoken_text: str,
    source_scales: set[Decimal] | None = None,
) -> bool:
    if candidate in source_set or candidate in allowed_meta_counts:
        return True
    if candidate > 0 and candidate < 1 and (candidate * Decimal(100)) in source_set:
        return True
    if candidate in {Decimal(2000) + y for y in source_set if 0 <= y <= 99}:
        return True
    if re.search(r"\bcents?\b", spoken_text, re.IGNORECASE) and (candidate / Decimal(100)) in source_set:
        return True
    if source_scales and candidate > 0:
        for scale in source_scales:
            if (candidate / scale) in source_set:
                return True
    return False


def score_numeric_parity(
    raw_html: str,
    spoken_text: str,
    *,
    reading_mode: ReadingMode = "detailed",
    row_count: int | None = None,
) -> VerifierCheckResult:
    """Verify source numbers, units, currencies, and percentages survive into spoken prose."""
    if not spoken_text or not spoken_text.strip():
        return VerifierCheckResult(
            name="numeric_parity",
            passed=False,
            score=0.0,
            details="Empty spoken text.",
        )

    inventory = extract_numeric_and_unit_inventory(raw_html)
    source_nums: list[Decimal] = inventory["numbers"]
    source_num_set = set(source_nums)
    source_units: list[str] = inventory["unit_families"]
    spoken_nums = _extract_spoken_numbers(spoken_text)

    missing_units = [
        unit for unit in source_units if not _UNIT_SPECS_BY_NAME[unit].search(spoken_text)
    ]

    if reading_mode == "summary":
        struct = inspect_html_structure(raw_html, kind="table", reading_mode=reading_mode, row_count=row_count)
        allowed_meta: set[Decimal] = set()
        if struct.get("row_count") is not None:
            allowed_meta.add(Decimal(int(struct["row_count"])))
        if struct.get("col_count"):
            allowed_meta.add(Decimal(int(struct["col_count"])))

        grounded_source = [
            num
            for num in source_nums
            if _number_matches_source(
                num,
                spoken_nums,
                has_zero_dollar=inventory["has_zero_dollar"],
                spoken_text=spoken_text,
                fy_short_years=inventory["fy_short_years"],
            )
        ]
        min_anchors = (
            min(4, len(source_nums)) if len(source_nums) >= 12 else min(3, len(source_nums))
        )
        anchor_ratio = (
            min(1.0, len(grounded_source) / min_anchors) if min_anchors > 0 else 1.0
        )
        unit_ratio = (
            (len(source_units) - len(missing_units)) / len(source_units)
            if source_units
            else 1.0
        )
        checked_spoken = sorted(
            num for num in spoken_nums if num > Decimal(10) or num != num.to_integral_value()
        )
        ungrounded = [
            num
            for num in checked_spoken
            if not _is_grounded_in_source(
                num,
                source_num_set,
                allowed_meta_counts=allowed_meta,
                spoken_text=spoken_text,
                source_scales=inventory["source_scales"],
            )
        ]
        grounding_ratio = (
            (len(checked_spoken) - len(ungrounded)) / len(checked_spoken)
            if checked_spoken
            else 1.0
        )
        score = round(0.45 * unit_ratio + 0.30 * anchor_ratio + 0.25 * grounding_ratio, 4)
        passed = not missing_units and len(grounded_source) >= min_anchors and not ungrounded

        issues: list[str] = []
        if missing_units:
            issues.append(f"missing units: {', '.join(missing_units)}")
        if len(grounded_source) < min_anchors:
            issues.append(f"only {len(grounded_source)}/{min_anchors} source anchor numbers cited")
        if ungrounded:
            issues.append(f"ungrounded numbers: {', '.join(_fmt_decimal(n) for n in ungrounded[:10])}")
        details = (
            f"Summary mode parity OK ({len(grounded_source)} anchored numbers, {len(source_units)} unit families)."
            if passed
            else "; ".join(issues)
        )
        return VerifierCheckResult(name="numeric_parity", passed=passed, score=score, details=details)

    missing_nums = [
        num
        for num in source_nums
        if not _number_matches_source(
            num,
            spoken_nums,
            has_zero_dollar=inventory["has_zero_dollar"],
            spoken_text=spoken_text,
            fy_short_years=inventory["fy_short_years"],
        )
    ]
    total_items = len(source_nums) + len(source_units)
    if total_items == 0:
        return VerifierCheckResult(
            name="numeric_parity",
            passed=True,
            score=1.0,
            details="No numeric values or units required from source.",
        )

    matched = total_items - len(missing_nums) - len(missing_units)
    score = round(max(0.0, matched / total_items), 4)
    passed = not missing_nums and not missing_units

    if passed:
        details = f"All {len(source_nums)} numbers and {len(source_units)} unit families preserved."
    else:
        parts: list[str] = []
        if missing_nums:
            parts.append(
                f"missing numbers: {', '.join(_fmt_decimal(n) for n in missing_nums[:12])}"
            )
        if missing_units:
            parts.append(f"missing units: {', '.join(missing_units)}")
        details = "; ".join(parts)

    return VerifierCheckResult(name="numeric_parity", passed=passed, score=score, details=details)


def score_tts_hygiene(spoken_text: str) -> VerifierCheckResult:
    """Reject markdown, LaTeX backslashes, raw HTML/glyphs, and conversational filler."""
    if not spoken_text or not spoken_text.strip():
        return VerifierCheckResult(
            name="tts_hygiene",
            passed=False,
            score=0.0,
            details="Empty spoken text.",
        )

    violations: list[str] = []
    for name, pattern in _HYGIENE_CHECKS:
        if pattern.search(spoken_text):
            violations.append(name)

    score = round(max(0.0, 1.0 - 0.25 * len(violations)), 4)
    passed = not violations
    details = (
        "Clean TTS prose (no markdown, LaTeX, raw markup, glyphs, or filler)."
        if passed
        else f"TTS hygiene violations: {', '.join(violations)}"
    )
    return VerifierCheckResult(name="tts_hygiene", passed=passed, score=score, details=details)


def score_length_budget(
    raw_html: str,
    spoken_text: str,
    *,
    reading_mode: ReadingMode = "detailed",
    kind: BlockKind = "table",
    row_count: int | None = None,
) -> VerifierCheckResult:
    """Check spoken word count against block-kind and reading-mode length bounds."""
    out_words = len(spoken_text.split())
    if out_words == 0:
        return VerifierCheckResult(
            name="length_budget",
            passed=False,
            score=0.0,
            details="Empty spoken text (0 words).",
        )

    src_words = len(extract_visible_text(raw_html, skip_footnote_sups=True).split())

    if reading_mode == "summary":
        min_words = max(12, min(30, max(1, src_words // 2)))
        max_words = min(200, max(160, int(src_words * 0.9) + 40))
    elif kind == "math":
        min_words = max(5, int(src_words * 0.8))
        max_words = max(120, int(src_words * 6.0) + 40)
    elif kind == "table":
        min_words = max(3, src_words) if src_words <= 6 else max(3, min(src_words, int(src_words * 0.5)))
        max_words = min(1200, max(180, int(src_words * 4.2) + 75))
    elif kind in {"heading", "caption"}:
        min_words = max(2, int(src_words * 0.6))
        max_words = max(40, int(src_words * 2.5) + 15)
    else:
        min_words = max(4, int(src_words * 0.55))
        max_words = max(80, int(src_words * 2.5) + 40)

    if min_words <= out_words <= max_words:
        return VerifierCheckResult(
            name="length_budget",
            passed=True,
            score=1.0,
            details=f"Word count {out_words} within [{min_words}, {max_words}] (source={src_words}).",
        )
    if out_words < min_words:
        score = round(max(0.0, out_words / min_words), 4)
        return VerifierCheckResult(
            name="length_budget",
            passed=False,
            score=score,
            details=f"Too short: {out_words} words < min {min_words} (source={src_words}).",
        )
    score = round(max(0.0, max_words / out_words), 4)
    return VerifierCheckResult(
        name="length_budget",
        passed=False,
        score=score,
        details=f"Too long: {out_words} words > max {max_words} (source={src_words}).",
    )


def run_deterministic_verifiers(
    raw_html: str,
    spoken_text: str,
    *,
    reading_mode: ReadingMode = "detailed",
    kind: BlockKind = "table",
    row_count: int | None = None,
) -> DeterministicChecks:
    """Execute all three deterministic verifiers and return a validated DeterministicChecks."""
    parity = score_numeric_parity(raw_html, spoken_text, reading_mode=reading_mode, row_count=row_count)
    hygiene = score_tts_hygiene(spoken_text)
    length = score_length_budget(
        raw_html,
        spoken_text,
        reading_mode=reading_mode,
        kind=kind,
        row_count=row_count,
    )
    return DeterministicChecks(
        all_passed=parity.passed and hygiene.passed and length.passed,
        numeric_parity=parity.score,
        tts_hygiene=hygiene.score,
        length_budget=length.score,
        checks=[parity, hygiene, length],
    )


def compute_grpo_reward(
    raw_html: str,
    spoken_text: str,
    *,
    reading_mode: ReadingMode = "detailed",
    kind: BlockKind = "table",
    row_count: int | None = None,
    weights: tuple[float, float, float] = (0.55, 0.30, 0.15),
) -> float:
    """Weighted deterministic reward in [0.0, 1.0] reusable during GRPO training."""
    checks = run_deterministic_verifiers(
        raw_html,
        spoken_text,
        reading_mode=reading_mode,
        kind=kind,
        row_count=row_count,
    )
    w_num, w_hyg, w_len = weights
    total_w = w_num + w_hyg + w_len
    if total_w <= 0:
        raise ValueError("Reward weights must sum to a positive number.")
    reward = (
        w_num * checks.numeric_parity
        + w_hyg * checks.tts_hygiene
        + w_len * checks.length_budget
    ) / total_w
    return round(max(0.0, min(1.0, reward)), 4)


def _unpack_scorer_io(
    inputs: dict[str, Any] | None,
    outputs: Any,
) -> tuple[str, str, ReadingMode, BlockKind, int | None]:
    inp = inputs or {}
    segment = inp.get("segment") if isinstance(inp.get("segment"), dict) else {}
    raw_html = str(inp.get("raw_html") or segment.get("raw_html") or "")
    reading_mode_raw = str(inp.get("reading_mode") or segment.get("reading_mode") or "detailed")
    reading_mode: ReadingMode = "summary" if reading_mode_raw == "summary" else "detailed"
    kind_raw = str(inp.get("kind") or segment.get("kind") or "table")
    valid_kinds = {"prose", "table", "math", "heading", "list", "code", "caption"}
    kind: BlockKind = kind_raw if kind_raw in valid_kinds else "table"  # type: ignore[assignment]
    row_count_raw = inp.get("row_count", segment.get("row_count"))
    row_count = int(row_count_raw) if isinstance(row_count_raw, (int, float)) else None

    if isinstance(outputs, dict):
        spoken_text = str(outputs.get("spoken_text") or outputs.get("response") or "")
    elif outputs is None:
        spoken_text = ""
    else:
        spoken_text = str(outputs)
    return raw_html, spoken_text, reading_mode, kind, row_count


@scorer
def numeric_parity(inputs: dict[str, Any], outputs: Any) -> Feedback:
    """MLflow 3 @scorer verifying numeric, unit, currency, and percentage parity."""
    raw_html, spoken_text, reading_mode, _, row_count = _unpack_scorer_io(inputs, outputs)
    res = score_numeric_parity(raw_html, spoken_text, reading_mode=reading_mode, row_count=row_count)
    return Feedback(
        name="numeric_parity",
        value=res.score,
        rationale=res.details,
        metadata={"passed": res.passed},
    )


@scorer
def tts_hygiene(inputs: dict[str, Any], outputs: Any) -> Feedback:
    """MLflow 3 @scorer checking output prose is free of markdown, LaTeX, and filler."""
    _, spoken_text, _, _, _ = _unpack_scorer_io(inputs, outputs)
    res = score_tts_hygiene(spoken_text)
    return Feedback(
        name="tts_hygiene",
        value=res.score,
        rationale=res.details,
        metadata={"passed": res.passed},
    )


@scorer
def length_budget(inputs: dict[str, Any], outputs: Any) -> Feedback:
    """MLflow 3 @scorer checking spoken word count fits reading mode and block kind."""
    raw_html, spoken_text, reading_mode, kind, row_count = _unpack_scorer_io(inputs, outputs)
    res = score_length_budget(
        raw_html,
        spoken_text,
        reading_mode=reading_mode,
        kind=kind,
        row_count=row_count,
    )
    return Feedback(
        name="length_budget",
        value=res.score,
        rationale=res.details,
        metadata={"passed": res.passed},
    )
