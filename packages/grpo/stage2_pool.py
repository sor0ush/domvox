"""Zero-leakage Stage-2 GRPO prompt pool targeting Round-1 T-19 failure modes.

Targets:
- ~40% `table_summary`: large 12-28 row benchmark tables, multi-zone rowspan/colspan
  schedules, API rate-limit & energy ablation summaries with preceding_text lead-ins.
- ~35% `math_detailed`: KaTeX/MathML equations with preceding_text intro phrases,
  negative exponents, fractional coefficients, and named loss/utility functions.
- ~25% `table_detailed`: SaaS checkmark/dash matrices, 600/700/800/0.0/$0.01/mcg/mL
  traps, and rowspan dosage/schedule tables.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

from packages.eval_pipeline.clients import REPO_ROOT
from packages.eval_pipeline.html_parser import parse_html_segments
from packages.grpo.prompt_pool import (
    DEFAULT_CALIB_OUT,
    DEFAULT_DATASET_DIR,
    DEFAULT_SAMPLES_DIR,
    DEFAULT_TEACHER_OOD_PATH,
    _html_hash,
    _read_jsonl,
    _save_jsonl_atomic,
    _visible_hash,
    _wrap_doc,
    build_forbidden_sets,
    export_t14_calibration_items,
)

DEFAULT_STAGE2_POOL_OUT = REPO_ROOT / "artifacts" / "grpo" / "grpo_stage2_pool.jsonl"


def generate_stage2_targeted_prompts(*, seed: int = 20261230) -> list[dict[str, Any]]:
    """Generate ~380 brand-new deterministic zero-leakage prompts targeting r1-s195 failures."""
    rng = random.Random(seed)
    brands = (
        "Acorn", "Birchline", "Cinder", "Driftwood", "Elmstack", "Fernway",
        "Glacier", "Harbor", "Ironleaf", "Juniper", "Kelpgrid", "Larkspur",
        "Mossbyte", "Northwick", "Oakridge", "Pinecore", "Redstone", "Seabrook",
        "Thistle", "Umber", "Willow", "Yarrow",
    )
    prompts: list[dict[str, Any]] = []

    def _add_doc(
        doc_id: str,
        title: str,
        body: str,
        *,
        forced_mode: str,
        only_kind: str,
    ) -> None:
        segs = parse_html_segments(_wrap_doc(title, body), doc_id)
        for seg in segs:
            if seg.kind != only_kind:
                continue
            prompts.append(
                {
                    "prompt_id": f"s2:{doc_id}:{seg.segment_id}:{forced_mode}",
                    "doc_id": seg.doc_id,
                    "segment_id": seg.segment_id,
                    "block_kind": seg.kind,
                    "reading_mode": forced_mode,
                    "row_count": seg.row_count,
                    "surrounding_context": seg.surrounding_context.model_dump(),
                    "raw_html": seg.raw_html,
                    "source": "stage2_python_ood",
                }
            )

    # 1. Large 12-28 row benchmark & cloud tables (summary mode, ~65 prompts).
    for i in range(65):
        brand = brands[i % len(brands)]
        n_rows = rng.randint(12, 28)
        lead = rng.choice(
            [
                f"The {brand} evaluation matrix summarizes inference speed and cost across {n_rows} checkpoints:",
                f"Latency, memory footprint, and API pricing for {brand} are summarized in the benchmark table below.",
                f"Comparing our {n_rows} quantized releases, the headline throughput and error figures are:",
            ]
        )
        rows_html = []
        for r in range(n_rows):
            params = round(rng.uniform(0.4, 34.0), 1)
            vram = round(params * rng.uniform(0.55, 1.3), 1)
            tps = round(rng.uniform(18.0, 290.0), 1)
            p95 = rng.randint(42, 1850)
            cost = round(rng.uniform(0.02, 2.45), 2)
            rows_html.append(
                f"<tr><td>{brand}M-{i:02d}-{r+1:02d}</td><td>{params}</td><td>{vram}</td>"
                f"<td>{tps}</td><td>{p95}</td><td>${cost:.2f}</td></tr>"
            )
        body = (
            f"<h2>{brand} Quantized Release Benchmarks</h2><p>{lead}</p>"
            f"<table><caption>{brand} Release Grid ({n_rows} Models)</caption>"
            "<thead><tr><th>Model</th><th>Params (B)</th><th>VRAM (GB)</th>"
            "<th>Throughput (tok/s)</th><th>p95 (ms)</th><th>Cost ($/1M tok)</th></tr></thead>"
            f"<tbody>{''.join(rows_html)}</tbody></table>"
        )
        _add_doc(f"s2_bench_sum_{i:03d}", f"{brand} Benchmarks", body, forced_mode="summary", only_kind="table")

    # 2. Multi-zone rowspan/colspan schedules (summary mode, ~45 prompts).
    zone_sets = [
        ["Zone Alpha", "Zone Beta"],
        ["Zone North", "Zone Central", "Zone South"],
        ["Corridor A", "Corridor B", "Corridor C", "Corridor D"],
        ["East Wing", "West Wing"],
        ["Sector 1", "Sector 2", "Sector 3"],
    ]
    for i in range(45):
        brand = brands[(i + 3) % len(brands)]
        zones = zone_sets[i % len(zone_sets)]
        n_zones = len(zones)
        lead = rng.choice(
            [
                f"Dispatch windows across {brand}'s active service zones are listed below:",
                f"The {brand} regional schedule tracks route headways and capacities.",
                f"Service frequencies and standby buffers for {brand} are summarized in the table below:",
            ]
        )
        rows_html = []
        for z_idx, z in enumerate(zones):
            head_peak = rng.choice([6, 8, 10, 12, 15])
            head_off = rng.choice([20, 25, 30, 40])
            cap = rng.choice([120, 180, 240, 320])
            night = "—" if (i + z_idx) % 2 == 0 else f"{rng.choice([45, 60])} min"
            rows_html.append(
                f"<tr><td rowspan='2'>{z}</td><td>Express</td><td>{head_peak} min</td>"
                f"<td>{head_off} min</td><td>{cap} seats</td><td>{night}</td></tr>"
                f"<tr><td>Local</td><td>{head_peak + 6} min</td><td>{head_off + 15} min</td>"
                f"<td>{cap - 40} seats</td><td>—</td></tr>"
            )
        body = (
            f"<h2>{brand} Transit Zones</h2><p>{lead} Dashes denote no overnight run.</p>"
            f"<table><caption>{brand} {n_zones}-Zone Timetable</caption>"
            "<thead><tr><th>Zone</th><th>Service</th><th>Peak Headway</th><th>Off-Peak</th>"
            "<th>Capacity</th><th>Overnight</th></tr></thead>"
            f"<tbody>{''.join(rows_html)}</tbody></table>"
        )
        _add_doc(f"s2_zone_sum_{i:03d}", f"{brand} Transit Schedule", body, forced_mode="summary", only_kind="table")

    # 3. API rate-limit & energy ablation tables (summary mode, ~45 prompts).
    for i in range(45):
        brand = brands[(i + 7) % len(brands)]
        if i % 2 == 0:
            rpm_vals = [rng.choice([60, 120]), rng.choice([600, 700, 800]), rng.choice([3000, 4500]), rng.choice([10000, 12000])]
            tpm_vals = [40000, 250000, 1200000, 5000000]
            rows_html = "".join(
                f"<tr><td>{tier}</td><td>{rpm:,}</td><td>{tpm:,}</td><td>${price:.2f}</td></tr>"
                for tier, rpm, tpm, price in zip(("Free", "Starter", "Scale", "Dedicated"), rpm_vals, tpm_vals, (0.0, 19.0, 99.0, 490.0))
            )
            body = (
                f"<h2>{brand} API Limits</h2><p>Summary of throughput quotas and monthly fees:</p>"
                f"<table><caption>{brand} Quota Tiers</caption>"
                "<thead><tr><th>Tier</th><th>Requests (RPM)</th><th>Tokens (TPM)</th><th>Monthly (USD)</th></tr></thead>"
                f"<tbody>{rows_html}</tbody></table>"
            )
        else:
            rows_html = "".join(
                f"<tr><td>{cfg}</td><td>{round(rng.uniform(71.0, 94.5), 1)}%</td>"
                f"<td>±{round(rng.uniform(0.2, 1.8), 1)}%</td><td>{round(rng.uniform(0.4, 3.9), 2)}</td>"
                f"<td>{rng.randint(14, 180)}</td></tr>"
                for cfg in ("Baseline", "Pruned", "Distilled", "Quant-4", "Quant-8", "Hybrid")
            )
            body = (
                f"<h2>{brand} Energy Ablation</h2><p>Accuracy, variance, kWh energy, and latency read as follows:</p>"
                f"<table><caption>{brand} Ablation Study</caption>"
                "<thead><tr><th>Variant</th><th>Accuracy (%)</th><th>Variance</th>"
                "<th>Energy (kWh)</th><th>Latency (ms)</th></tr></thead>"
                f"<tbody>{rows_html}</tbody></table>"
            )
        _add_doc(f"s2_misc_sum_{i:03d}", f"{brand} Summary", body, forced_mode="summary", only_kind="table")

    # 4. Math detailed equations with intro-complete preceding_text, negative exponents,
    #    fractional coefficients, and named loss/utility functions (~135 prompts).
    intro_templates = [
        "The calibrated {label} is given by:",
        "For quarterly audits, compute {label} using the formula directly below:",
        "To evaluate {label}, the governing relation reads:",
        "Analysts define {label} as follows:",
        "The textbook expression for {label} is:",
        "Below is the closed-form equation for {label}:",
    ]
    for i in range(135):
        brand = brands[(i + 5) % len(brands)]
        family = i % 5
        if family == 0:
            # Annuity / discount with negative exponent (1+r)^(-n)
            coeff = rng.randint(1, 9)
            label = f"{brand} present-value factor"
            math_html = (
                f'<math display="block"><mrow><mi>PV</mi><mo>=</mo>'
                f'<mfrac><mrow><mi>C</mi><mo>·</mo><mi>r</mi></mrow>'
                f'<mrow><mn>{coeff}</mn><mo>−</mo><msup><mrow><mo>(</mo><mn>1</mn><mo>+</mo><mi>r</mi><mo>)</mo></mrow>'
                f'<mrow><mo>−</mo><mi>n</mi></mrow></msup></mrow></mfrac></mrow></math>'
            )
        elif family == 1:
            # Fractional coefficient like 11 n^4 / 7
            num_c = rng.choice([3, 5, 7, 11, 13, 17, 19])
            den_c = rng.choice([2, 3, 5, 7, 9, 12])
            exp_n = rng.choice([2, 3, 4, 5])
            fn = rng.choice(["T", "S", "C", "W"])
            label = f"{brand} asymptotic cost bound"
            math_html = (
                f'<math display="block"><mrow><mi>{fn}</mi><mo>(</mo><mi>n</mi><mo>)</mo><mo>=</mo>'
                f'<mfrac><mrow><mn>{num_c}</mn><msup><mi>n</mi><mn>{exp_n}</mn></msup></mrow>'
                f'<mn>{den_c}</mn></mfrac></mrow></math>'
            )
        elif family == 2:
            # Named loss L(w) or J(theta) (prevent "L2 norm" misidentification!)
            fn = rng.choice(["L", "J", "R"])
            arg = rng.choice(["w", "θ", "β"])
            lam = round(rng.uniform(0.01, 0.50), 2)
            label = f"{brand} regularized objective"
            math_html = (
                f'<span class="katex-display"><span class="katex"><span class="katex-mathml">'
                f'<math><mrow><mi>{fn}</mi><mo>(</mo><mi>{arg}</mi><mo>)</mo><mo>=</mo>'
                f'<mfrac><mn>1</mn><mi>n</mi></mfrac><mo>∑</mo>'
                f'<msup><mrow><mo>(</mo><msub><mi>y</mi><mi>i</mi></msub><mo>−</mo>'
                f'<msub><mover><mi>y</mi><mo>^</mo></mover><mi>i</mi></msub><mo>)</mo></mrow><mn>2</mn></msup>'
                f'<mo>+</mo><mn>{lam}</mn><mo>‖</mo><mi>{arg}</mi><msubsup><mo>‖</mo><mn>2</mn><mn>2</mn></msubsup>'
                f'</mrow></math></span><span class="katex-html" aria-hidden="true">DUPLICATE_HTML</span></span></span>'
            )
        elif family == 3:
            # Exponential decay e^(-lambda t)
            k = round(rng.uniform(0.05, 1.50), 2)
            a0 = rng.choice([10, 25, 50, 100, 250])
            label = f"{brand} decay law"
            math_html = (
                f'<math display="block"><mrow><mi>N</mi><mo>(</mo><mi>t</mi><mo>)</mo><mo>=</mo>'
                f'<mn>{a0}</mn><msup><mi>e</mi><mrow><mo>−</mo><mn>{k}</mn><mi>t</mi></mrow></msup></mrow></math>'
            )
        else:
            # Confidence interval / chi-square / precision-recall with stats notation
            z_val = rng.choice(["1.645", "1.96", "2.576"])
            conf = {"1.645": 90, "1.96": 95, "2.576": 99}[z_val]
            label = f"{conf}% confidence interval for {brand}"
            math_html = (
                f'<math display="block"><mrow><mi>CI</mi><mo>=</mo><mover><mi>x</mi><mo>¯</mo></mover>'
                f'<mo>±</mo><mn>{z_val}</mn><mo>·</mo>'
                f'<mfrac><mi>s</mi><msqrt><mi>n</mi></msqrt></mfrac></mrow></math>'
            )
        intro = intro_templates[i % len(intro_templates)].format(label=label)
        body = f"<h2>{brand} Derivation {i+1}</h2><p>{intro}</p>{math_html}<p>Here all variables are real-valued.</p>"
        _add_doc(f"s2_math_det_{i:03d}", f"{brand} Equation {i+1}", body, forced_mode="detailed", only_kind="math")

    # 5. Detailed tables: checkmark/dash SaaS SLA matrices, 600/700/800/0.0/$0.01/mcg/mL traps (~105 prompts).
    for i in range(105):
        brand = brands[(i + 9) % len(brands)]
        tkind = i % 3
        if tkind == 0:
            # Checkmark vs dash SLA / compliance matrix
            sla_choice = rng.choice(["99.9%", "99.95%", "99.99%"])
            sso_pattern = [("✓" if j >= 2 else "—") for j in range(4)]
            sla_pattern = [("✓" if j == 3 else "—") for j in range(4)]
            hipaa_pattern = [("✓" if j >= (1 if i % 2 == 0 else 2) else "—") for j in range(4)]
            prices = [0, rng.choice([29, 39, 49]), rng.choice([119, 149, 199]), rng.choice([499, 699, 899])]
            body = (
                f"<h2>{brand} Platform Plans</h2>"
                f"<p>Monthly plans billed annually are compared below; a checkmark means included and a dash means excluded:</p>"
                f"<table><caption>{brand} Plan Matrix</caption>"
                "<thead><tr><th>Feature</th><th>Starter</th><th>Growth</th><th>Scale</th><th>Enterprise</th></tr></thead>"
                "<tbody>"
                f"<tr><td>Monthly (USD)</td><td>${prices[0]}</td><td>${prices[1]}</td><td>${prices[2]}</td><td>${prices[3]}</td></tr>"
                f"<tr><td>SSO / SAML</td>{''.join(f'<td>{c}</td>' for c in sso_pattern)}</tr>"
                f"<tr><td>{sla_choice} uptime SLA</td>{''.join(f'<td>{c}</td>' for c in sla_pattern)}</tr>"
                f"<tr><td>Audit Logs</td>{''.join(f'<td>{c}</td>' for c in hipaa_pattern)}</tr>"
                "</tbody></table>"
            )
        elif tkind == 1:
            # 600 / 700 / 800 / 0.0 / $0.01 verbalization traps
            rpm_mid = rng.choice([600, 700, 800, 900])
            eps_val = rng.choice(["0.0", "0.00", "-0.12", "0.05"])
            ret_cost = rng.choice(["$0.01", "$0.02", "$0.005"])
            cur = rng.choice(["USD", "GBP", "EUR"])
            sym = {"USD": "$", "GBP": "£", "EUR": "€"}[cur]
            body = (
                f"<h2>{brand} Tiered Quotas</h2>"
                "<p>Detailed rate limits and unit charges for the current release:</p>"
                f"<table><caption>{brand} Quotas & EPS</caption>"
                f"<thead><tr><th>Tier</th><th>Requests (RPM)</th><th>Retrieval ({cur}/GB)</th><th>EPS ({cur})</th></tr></thead>"
                "<tbody>"
                f"<tr><td>Basic</td><td>{rng.choice([100, 200])}</td><td>{ret_cost}</td><td>0.0</td></tr>"
                f"<tr><td>Build</td><td>{rpm_mid}</td><td>{sym}{rng.choice(['0.01', '0.03'])}</td><td>{eps_val}</td></tr>"
                f"<tr><td>Pro</td><td>{rpm_mid * 5:,}</td><td>{sym}0.00</td><td>{round(rng.uniform(0.4, 2.5), 2)}</td></tr>"
                "</tbody></table>"
            )
        else:
            # Rowspan clinical dosage table with mcg / mL / mg
            w1 = round(rng.uniform(5.0, 9.9), 1)
            w2 = round(w1 + 5.0, 1)
            d1 = round(rng.uniform(0.5, 2.5), 2)
            d2 = round(d1 * 2.0, 2)
            mcg1 = rng.choice([10, 15, 20, 25, 40])
            body = (
                f"<h2>{brand} Pediatric Dosing</h2>"
                "<p>Weight-bracket dosing for standard and low-sodium formulations:</p>"
                f"<table><caption>{brand} Dosing Chart</caption>"
                "<thead><tr><th>Formulation</th><th>Weight (kg)</th><th>Volume (mL)</th><th>Vitamin D (mcg)</th></tr></thead>"
                "<tbody>"
                f"<tr><td rowspan='2'>Standard</td><td>{w1}–{w1+2.0:.1f}</td><td>{d1}</td><td>{mcg1}</td></tr>"
                f"<tr><td>{w2}–{w2+2.0:.1f}</td><td>{d2}</td><td>{mcg1+5}</td></tr>"
                f"<tr><td rowspan='2'>Low-Sodium</td><td>{w1}–{w1+2.0:.1f}</td><td>{round(d1+0.25, 2)}</td><td>{mcg1}</td></tr>"
                f"<tr><td>{w2}–{w2+2.0:.1f}</td><td>{round(d2+0.5, 2)}</td><td>{mcg1+10}</td></tr>"
                "</tbody></table>"
            )
        _add_doc(f"s2_tbl_det_{i:03d}", f"{brand} Detail Table {i+1}", body, forced_mode="detailed", only_kind="table")

    return prompts


def build_stage2_prompt_pool(
    *,
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    samples_dir: Path = DEFAULT_SAMPLES_DIR,
    teacher_ood_path: Path = DEFAULT_TEACHER_OOD_PATH,
    pool_out: Path = DEFAULT_STAGE2_POOL_OUT,
    calib_out: Path = DEFAULT_CALIB_OUT,
    seed: int = 20261230,
) -> dict[str, Any]:
    """Assemble ~720 leak-free Stage-2 prompts (~40% table_summary, ~35% math_detailed, ~25% table_detailed)."""
    train_rows = _read_jsonl(dataset_dir / "train.jsonl")
    val_rows = _read_jsonl(dataset_dir / "val.jsonl")
    test_rows = _read_jsonl(dataset_dir / "test.jsonl")
    rejected_rows = _read_jsonl(dataset_dir / "rejected_traces.jsonl")
    teacher_ood_docs = _read_jsonl(teacher_ood_path)

    forbidden_docs, forbidden_html, forbidden_vis = build_forbidden_sets(
        val_rows=val_rows,
        test_rows=test_rows,
        samples_dir=samples_dir,
    )

    seen_keys: set[tuple[str, str]] = set()
    skipped_leak = 0
    skipped_dup = 0
    by_bucket: dict[str, list[dict[str, Any]]] = {
        "table_summary": [],
        "math_detailed": [],
        "table_detailed": [],
    }

    def _try_add(row: dict[str, Any]) -> bool:
        nonlocal skipped_leak, skipped_dup
        doc_id = str(row["doc_id"])
        raw_html = str(row["raw_html"])
        mode = str(row["reading_mode"])
        kind = str(row["block_kind"])
        bucket = f"{kind}_{mode}"
        if bucket not in by_bucket:
            return False
        if (
            doc_id in forbidden_docs
            or _html_hash(raw_html) in forbidden_html
            or _visible_hash(raw_html) in forbidden_vis
        ):
            skipped_leak += 1
            return False
        key = (_html_hash(raw_html), mode)
        if key in seen_keys:
            skipped_dup += 1
            return False
        seen_keys.add(key)
        by_bucket[bucket].append(row)
        return True

    # 1. All targeted Stage-2 Python OOD prompts first (highest priority).
    for row in generate_stage2_targeted_prompts(seed=seed):
        _try_add(row)

    # 2. Hard rejected clean traces (non-leaking).
    rej_rows_formatted: list[dict[str, Any]] = []
    for tr in rejected_rows:
        seg = tr["segment"]
        rej_rows_formatted.append(
            {
                "prompt_id": f"rej:{tr['lineage']['trace_id']}",
                "doc_id": seg["doc_id"],
                "segment_id": seg["segment_id"],
                "block_kind": seg["kind"],
                "reading_mode": tr["reading_mode"],
                "row_count": seg.get("row_count"),
                "surrounding_context": seg.get("surrounding_context", {}),
                "raw_html": seg["raw_html"],
                "source": "rejected_clean",
            }
        )
    rng = random.Random(seed)
    rng.shuffle(rej_rows_formatted)
    for row in rej_rows_formatted:
        _try_add(row)

    # 3. Teacher OOD HTML docs.
    for doc in teacher_ood_docs:
        for seg in doc.get("segments", []):
            _try_add(
                {
                    "prompt_id": f"tood:{seg['segment_id']}:{seg['reading_mode']}",
                    "doc_id": seg["doc_id"],
                    "segment_id": seg["segment_id"],
                    "block_kind": seg["kind"],
                    "reading_mode": seg["reading_mode"],
                    "row_count": seg.get("row_count"),
                    "surrounding_context": seg.get("surrounding_context", {}),
                    "raw_html": seg["raw_html"],
                    "source": "teacher_ood",
                }
            )

    # 4. Top up with clean train_hard rows preferring summary tables and math.
    target_caps = {"table_summary": 290, "math_detailed": 255, "table_detailed": 180}
    train_shuffled = list(train_rows)
    rng.shuffle(train_shuffled)
    for tr in train_shuffled:
        bucket = f"{tr['block_kind']}_{tr['reading_mode']}"
        if bucket not in target_caps or len(by_bucket[bucket]) >= target_caps[bucket]:
            continue
        _try_add(
            {
                "prompt_id": f"train:{tr['row_id']}",
                "doc_id": tr["doc_id"],
                "segment_id": tr["segment_id"],
                "block_kind": tr["block_kind"],
                "reading_mode": tr["reading_mode"],
                "row_count": tr.get("row_count"),
                "surrounding_context": tr.get("surrounding_context", {}),
                "raw_html": tr["raw_html"],
                "source": "train_hard",
            }
        )

    final_pool: list[dict[str, Any]] = []
    for bucket, cap in target_caps.items():
        items = by_bucket[bucket]
        if len(items) > cap:
            # Always keep all stage2_python_ood prompts first, then sample remaining.
            s2_first = [r for r in items if r["source"] == "stage2_python_ood"]
            others = [r for r in items if r["source"] != "stage2_python_ood"]
            rng.shuffle(others)
            items = (s2_first + others)[:cap]
        final_pool.extend(items)
    rng.shuffle(final_pool)

    # Strict final zero-leakage assertion.
    for row in final_pool:
        assert row["doc_id"] not in forbidden_docs, f"doc_id leak: {row['doc_id']}"
        assert _html_hash(row["raw_html"]) not in forbidden_html, f"html leak: {row['doc_id']}"
        assert _visible_hash(row["raw_html"]) not in forbidden_vis, f"visible leak: {row['doc_id']}"

    _save_jsonl_atomic(final_pool, pool_out)
    if not calib_out.is_file():
        export_t14_calibration_items(calib_out)

    by_source = Counter(r["source"] for r in final_pool)
    by_cat = Counter(f"{r['block_kind']}_{r['reading_mode']}" for r in final_pool)
    return {
        "pool_count": len(final_pool),
        "unique_docs": len({r["doc_id"] for r in final_pool}),
        "skipped_leak": skipped_leak,
        "skipped_dup": skipped_dup,
        "zero_leakage_verified": True,
        "by_source": dict(sorted(by_source.items())),
        "by_category": dict(sorted(by_cat.items())),
        "table_summary_share": round(by_cat["table_summary"] / max(1, len(final_pool)), 4),
        "pool_path": str(pool_out),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build leak-free Stage-2 targeted GRPO prompt pool.")
    parser.add_argument("--pool-out", type=Path, default=DEFAULT_STAGE2_POOL_OUT)
    parser.add_argument("--seed", type=int, default=20261230)
    args = parser.parse_args(argv)
    summary = build_stage2_prompt_pool(pool_out=args.pool_out, seed=args.seed)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
