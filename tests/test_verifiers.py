from __future__ import annotations

from pathlib import Path

import mlflow
import mlflow.genai

from packages.eval_pipeline.html_parser import extract_visible_text, parse_html_segments
from packages.eval_pipeline.mlflow_tracking import configure_mlflow
from packages.eval_pipeline.verifiers import (
    compute_grpo_reward,
    length_budget,
    numeric_parity,
    run_deterministic_verifiers,
    score_length_budget,
    score_numeric_parity,
    score_tts_hygiene,
    tts_hygiene,
)

SAMPLES_DIR = Path(__file__).resolve().parents[1] / "corpus" / "samples"


def test_extract_visible_text_handles_katex_entities_and_footnotes() -> None:
    html = (
        '<table><tr><td>99.95% uptime&#10003;<sup>1</sup></td>'
        '<td>&euro;18.50&nbsp;&plusmn;&nbsp;&euro;1.20</td></tr></table>'
    )
    text = extract_visible_text(html)
    assert "99.95%" in text
    assert "10003" not in text
    assert "✓" in text
    assert "€18.50" in text
    assert "±" in text
    assert "1 " not in text

    katex_doc = (SAMPLES_DIR / "04_katex_calculus_and_algebra.html").read_text(encoding="utf-8")
    katex_text = extract_visible_text(katex_doc)
    assert "exp(-0.5" not in katex_text
    assert "sum_{k=0}" not in katex_text


def test_numeric_parity_detailed_table_words_cents_free_and_units() -> None:
    html = (
        "<table>"
        "<caption>Monthly rates (USD)</caption>"
        "<tr><th>Tier</th><th>Price</th><th>Calls</th><th>Latency (ms)</th></tr>"
        "<tr><td>Starter</td><td>$0</td><td>50,000</td><td>18</td></tr>"
        "<tr><td>Growth</td><td>$29/mo</td><td>1,000,000</td><td>11</td></tr>"
        "<tr><td>Overage</td><td>$0.45</td><td>100,000</td><td>99.95%</td></tr>"
        "</table>"
    )
    spoken = (
        "Monthly rates in US dollars. The Starter tier is free, includes fifty thousand calls, "
        "and has eighteen milliseconds latency. The Growth tier costs twenty-nine dollars per month, "
        "includes one million calls, and has eleven milliseconds latency. Overage is forty-five cents "
        "per one hundred thousand calls at ninety-nine point nine five percent uptime."
    )
    res = score_numeric_parity(html, spoken, reading_mode="detailed")
    assert res.passed, res.details
    assert res.score == 1.0


def test_numeric_parity_detects_missing_number_and_missing_unit() -> None:
    html = (
        "<table><tr><th>Region</th><th>Delta</th><th>Latency (ms)</th></tr>"
        "<tr><td>US</td><td>+110 bps</td><td>46</td></tr></table>"
    )
    dropped_num = "The US region shows a delta of 110 basis points."
    res_num = score_numeric_parity(html, dropped_num)
    assert not res_num.passed
    assert "46" in res_num.details
    assert "unit:ms" in res_num.details

    dropped_unit = "The US region shows 110 and 46."
    res_unit = score_numeric_parity(html, dropped_unit)
    assert not res_unit.passed
    assert "unit:bps" in res_unit.details
    assert "unit:ms" in res_unit.details


def test_numeric_parity_ignores_footnote_sup_and_html_attrs() -> None:
    html = (
        '<table><tr><th colspan="3">SLA</th></tr>'
        '<tr><td>Enterprise</td><td>99.95%&#10003;<sup>1</sup></td><td>€15.00</td></tr></table>'
    )
    spoken = "For the enterprise SLA, availability is 99.95 percent and the fee is 15 euros."
    res = score_numeric_parity(html, spoken)
    assert res.passed, res.details


def test_numeric_parity_katex_gaussian_and_large_summary() -> None:
    katex_html = (SAMPLES_DIR / "04_katex_calculus_and_algebra.html").read_text(encoding="utf-8")
    katex_segs = parse_html_segments(katex_html, "04_katex")
    gaussian = next(s for s in katex_segs if s.kind == "math" and "sigma" in s.raw_html.lower())
    spoken_math = (
        "f of x equals one over sigma times the square root of two pi, times e raised to "
        "negative one half times the quantity x minus mu over sigma squared."
    )
    math_res = score_numeric_parity(gaussian.raw_html, spoken_math, reading_mode="detailed")
    assert math_res.passed, math_res.details

    large_html = (SAMPLES_DIR / "06_large_28row_benchmark_table.html").read_text(encoding="utf-8")
    large_segs = parse_html_segments(large_html, "06_large")
    large_table = next(s for s in large_segs if s.kind == "table")
    assert large_table.row_count == 28
    assert large_table.reading_mode == "summary"

    good_summary = (
        "This benchmark table covers 28 model configurations across 7 columns, reporting VRAM in "
        "gigabytes, throughput in tokens per second, time to first token in milliseconds, and cost "
        "in dollars per one million tokens. Memory footprint ranges from 0.6 gigabytes up to "
        "20.5 gigabytes, throughput spans 31 to 290 tokens per second, latency runs from 11 to 98 "
        "milliseconds, and cost goes from 2 cents to 34 cents per million tokens."
    )
    sum_res = score_numeric_parity(
        large_table.raw_html,
        good_summary,
        reading_mode="summary",
        row_count=large_table.row_count,
    )
    assert sum_res.passed, sum_res.details

    hallucinated = good_summary + " One experimental run hit 999.9 milliseconds."
    bad_sum = score_numeric_parity(
        large_table.raw_html,
        hallucinated,
        reading_mode="summary",
        row_count=large_table.row_count,
    )
    assert not bad_sum.passed
    assert "999.9" in bad_sum.details

    # Regression: "eleven and ninety-eight" must parse as {11, 98}, never 109.
    range_summary = (
        "This table covers 28 rows and 7 columns in gigabytes, tokens per second, milliseconds, "
        "and US dollars per one million tokens. Throughput runs from thirty-one up to two hundred "
        "and ninety tokens per second, while latency falls between eleven and ninety-eight "
        "milliseconds, and memory ranges from zero point six to twenty point five gigabytes."
    )
    range_res = score_numeric_parity(
        large_table.raw_html,
        range_summary,
        reading_mode="summary",
        row_count=large_table.row_count,
    )
    assert range_res.passed, range_res.details

    # Regression: "0.5 billion parameters" combines cell "0.5" with column header "Params (B)".
    scaled_header_summary = (
        "Here we have a benchmark table of 28 model configurations starting at 0.5 billion "
        "parameters. Memory spans 0.6 gigabytes to 20.5 gigabytes, throughput runs from 31 "
        "to 290 tokens per second, latency falls between 11 and 98 milliseconds, and pricing "
        "ranges from 0.02 to 0.34 dollars per million tokens."
    )
    scaled_res = score_numeric_parity(
        large_table.raw_html,
        scaled_header_summary,
        reading_mode="summary",
        row_count=large_table.row_count,
    )
    assert scaled_res.passed, scaled_res.details

    bad_scaled = scaled_header_summary + " One unlisted model has 999.9 billion parameters."
    bad_scaled_res = score_numeric_parity(
        large_table.raw_html,
        bad_scaled,
        reading_mode="summary",
        row_count=large_table.row_count,
    )
    assert not bad_scaled_res.passed

    dropped_units = (
        "This table lists 28 configurations with values from 0.6 to 20.5 and 31 to 290 and "
        "cost from 0.02 to 0.34."
    )
    bad_units = score_numeric_parity(
        large_table.raw_html,
        dropped_units,
        reading_mode="summary",
        row_count=large_table.row_count,
    )
    assert not bad_units.passed
    assert "missing units" in bad_units.details


def test_tts_hygiene_passes_clean_and_catches_bad_tokens() -> None:
    clean = "The Growth plan costs twenty-nine dollars per month with ten included seats."
    assert score_tts_hygiene(clean).passed
    assert score_tts_hygiene(clean).score == 1.0

    assert not score_tts_hygiene("").passed
    assert not score_tts_hygiene("**Bold** text").passed
    assert not score_tts_hygiene("# Heading").passed
    assert not score_tts_hygiene("Use `code` here").passed
    assert not score_tts_hygiene("Col A | Col B").passed
    assert not score_tts_hygiene("- bullet item").passed
    assert not score_tts_hygiene(r"\frac{1}{2}").passed
    assert not score_tts_hygiene("$$x^2$$").passed
    assert not score_tts_hygiene("<b>raw</b>").passed
    assert not score_tts_hygiene("cost &euro;10").passed
    assert not score_tts_hygiene("SLA met ✓").passed
    assert score_tts_hygiene("Here we have a pricing table comparing four annual plans in US dollars.").passed
    assert score_tts_hygiene("Here is the formula for the normal probability density function: f of x equals one over sigma.").passed
    assert not score_tts_hygiene("Sure, here is the spoken version: two dollars.").passed
    assert not score_tts_hygiene("Here is the spoken prose for this table.").passed
    assert not score_tts_hygiene("Here's the table summary. Hope this helps!").passed
    assert not score_tts_hygiene("Spoken version: two dollars.").passed


def test_length_budget_modes_and_grpo_reward() -> None:
    short_table = "<table><tr><th>Item</th><th>Qty</th></tr><tr><td>A</td><td>12</td></tr></table>"
    ok = score_length_budget(short_table, "Item A has a quantity of twelve.", kind="table")
    assert ok.passed and ok.score == 1.0

    too_short = score_length_budget(short_table, "Twelve.", kind="table")
    assert not too_short.passed and 0.0 < too_short.score < 1.0

    large_html = (SAMPLES_DIR / "06_large_28row_benchmark_table.html").read_text(encoding="utf-8")
    large_table = next(s for s in parse_html_segments(large_html, "06_large") if s.kind == "table")
    summary_ok = " ".join(["word"] * 60)
    assert score_length_budget(large_table.raw_html, summary_ok, reading_mode="summary", kind="table").passed

    summary_too_long = " ".join(["word"] * 260)
    res_long = score_length_budget(
        large_table.raw_html, summary_too_long, reading_mode="summary", kind="table"
    )
    assert not res_long.passed and res_long.score < 1.0

    checks = run_deterministic_verifiers(short_table, "Item A has a quantity of 12.")
    assert checks.all_passed
    reward = compute_grpo_reward(short_table, "Item A has a quantity of 12.")
    assert 0.0 <= reward <= 1.0
    assert reward == 1.0


def test_mlflow3_scorers_direct_and_evaluate(tmp_path: Path) -> None:
    configure_mlflow(
        tracking_uri=f"sqlite:///{(tmp_path / 'mlruns.db').as_posix()}",
        experiment_name="test-verifiers",
    )
    sample_input = {
        "raw_html": "<table><tr><th>GPU</th><th>Price</th></tr><tr><td>L4</td><td>$0.80/hr</td></tr></table>",
        "kind": "table",
        "reading_mode": "detailed",
    }
    sample_output = "The L4 GPU costs eighty cents per hour."

    fb_num = numeric_parity(inputs=sample_input, outputs=sample_output)
    fb_hyg = tts_hygiene(inputs=sample_input, outputs=sample_output)
    fb_len = length_budget(inputs=sample_input, outputs=sample_output)
    assert fb_num.name == "numeric_parity" and fb_num.value == 1.0
    assert fb_hyg.name == "tts_hygiene" and fb_hyg.value == 1.0
    assert fb_len.name == "length_budget" and fb_len.value == 1.0

    eval_result = mlflow.genai.evaluate(
        data=[{"inputs": sample_input, "outputs": sample_output}],
        scorers=[numeric_parity, tts_hygiene, length_budget],
    )
    assert eval_result.metrics["numeric_parity/mean"] == 1.0
    assert eval_result.metrics["tts_hygiene/mean"] == 1.0
    assert eval_result.metrics["length_budget/mean"] == 1.0


def test_small_summary_mode_uses_summary_parity() -> None:
    html = (
        "<table>"
        "<caption>Quarterly latency (ms)</caption>"
        "<tr><th>Region</th><th>Median</th><th>Upper</th><th>Peak</th></tr>"
        "<tr><td>US</td><td>12</td><td>28</td><td>45</td></tr>"
        "<tr><td>EU</td><td>15</td><td>34</td><td>52</td></tr>"
        "<tr><td>AP</td><td>21</td><td>49</td><td>78</td></tr>"
        "</table>"
    )
    spoken = (
        "Here we have a regional latency summary in milliseconds across three regions. "
        "Median latency starts at 12 milliseconds in the US, rises to 15 in Europe, and "
        "peak latency reaches 78 milliseconds in Asia Pacific."
    )
    res = score_numeric_parity(html, spoken, reading_mode="summary", row_count=3)
    assert res.passed, res.details


def test_word_ordinals_and_second_unit_disambiguation() -> None:
    from packages.eval_pipeline.verifiers import _extract_spoken_numbers
    from decimal import Decimal

    nums_date = _extract_spoken_numbers("Balances as of December thirty-first, twenty twenty-three.")
    assert Decimal("31") in nums_date
    assert Decimal("30") not in nums_date
    assert Decimal("2023") in nums_date

    nums_unit = _extract_spoken_numbers("Throughput is 290 tokens per second.")
    assert Decimal("290") in nums_unit
    assert Decimal("2") not in nums_unit


def test_spoken_clock_times_do_not_mis_sum() -> None:
    from packages.eval_pipeline.verifiers import _extract_spoken_numbers
    from decimal import Decimal

    nums = _extract_spoken_numbers(
        "Trains run between eight thirty and nine ten, with express departures at six fifteen and six forty-five."
    )
    for expected in ("6", "8", "9", "10", "15", "30", "45"):
        assert Decimal(expected) in nums, f"Missing {expected} in {nums}"
    for bad in ("19", "21", "38", "51"):
        assert Decimal(bad) not in nums, f"Unexpected mis-sum {bad} in {nums}"

    html = (
        "<table>"
        "<caption>Weekday departures and duration (min)</caption>"
        "<tr><th>Train</th><th>Central</th><th>Airport</th><th>Duration (min)</th></tr>"
        "<tr><td>BL-102</td><td>06:15</td><td>06:42</td><td>27</td></tr>"
        "<tr><td>BL-104</td><td>06:45</td><td>07:18</td><td>33</td></tr>"
        "<tr><td>BL-202</td><td>08:30</td><td>09:10</td><td>40</td></tr>"
        "</table>"
    )
    spoken = (
        "Here is the Blue Line weekday schedule in minutes. Express trains depart at six fifteen "
        "and six forty-five, taking twenty-seven and thirty-three minutes. An off-peak run leaves "
        "at eight thirty and arrives at nine ten."
    )
    res = score_numeric_parity(html, spoken, reading_mode="summary", row_count=3)
    assert res.passed, res.details


def test_summary_length_budget_allows_145_words_and_rejects_260() -> None:
    medium_html = (
        "<table><tr><th>Drug</th><th>Weight</th><th>Dose (mg)</th></tr>"
        + "".join(
            f"<tr><td>Compound {i}</td><td>10-20 kg</td><td>{i * 5}.0</td></tr>"
            for i in range(1, 6)
        )
        + "</table>"
    )
    ok_145 = " ".join(["word"] * 145)
    assert score_length_budget(medium_html, ok_145, reading_mode="summary", kind="table").passed

    bad_260 = " ".join(["word"] * 260)
    assert not score_length_budget(medium_html, bad_260, reading_mode="summary", kind="table").passed
