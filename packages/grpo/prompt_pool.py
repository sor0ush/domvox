"""Leak-free OOD + hard GRPO prompt pool builder and T-14 calibration exporter."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

from packages.eval_pipeline.clients import REPO_ROOT
from packages.eval_pipeline.html_parser import parse_html_segments
from packages.eval_pipeline.privacy import assert_file_is_pii_safe
from packages.grpo.rewards import extract_visible_html_digest

DEFAULT_DATASET_DIR = REPO_ROOT / "artifacts" / "dataset_export" / "data"
DEFAULT_SAMPLES_DIR = REPO_ROOT / "corpus" / "samples"
DEFAULT_TEACHER_OOD_PATH = REPO_ROOT / "artifacts" / "grpo" / "teacher_ood_html.jsonl"
DEFAULT_POOL_OUT = REPO_ROOT / "artifacts" / "grpo" / "grpo_train_pool.jsonl"
DEFAULT_FULL_OUT = REPO_ROOT / "artifacts" / "grpo" / "grpo_prompts_all.jsonl"
DEFAULT_CALIB_OUT = REPO_ROOT / "artifacts" / "grpo" / "t14_calibration_items.jsonl"


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _html_hash(raw_html: str) -> str:
    norm = " ".join(raw_html.split()).lower()
    return _sha256_text(norm)


def _visible_hash(raw_html: str) -> str:
    return _sha256_text(extract_visible_html_digest(raw_html))


def _save_jsonl_atomic(rows: list[dict[str, Any]], output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".pool_", suffix=".jsonl", dir=str(output_path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        assert_file_is_pii_safe(tmp_path)
        os.replace(tmp_path, output_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return output_path


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_forbidden_sets(
    *,
    val_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
    samples_dir: Path,
) -> tuple[set[str], set[str], set[str]]:
    """Build forbidden (doc_ids, raw_html_hashes, visible_text_hashes) from val/test/starter samples."""
    forbidden_docs: set[str] = set()
    forbidden_html: set[str] = set()
    forbidden_vis: set[str] = set()

    for row in list(val_rows) + list(test_rows):
        forbidden_docs.add(str(row["doc_id"]))
        raw_html = str(row["raw_html"])
        forbidden_html.add(_html_hash(raw_html))
        forbidden_vis.add(_visible_hash(raw_html))

    if samples_dir.is_dir():
        for html_file in sorted(samples_dir.glob("*.html")):
            doc_id = html_file.stem
            forbidden_docs.add(doc_id)
            segs = parse_html_segments(html_file.read_text(encoding="utf-8"), doc_id)
            for seg in segs:
                if seg.kind in {"table", "math"}:
                    forbidden_html.add(_html_hash(seg.raw_html))
                    forbidden_vis.add(_visible_hash(seg.raw_html))

    return forbidden_docs, forbidden_html, forbidden_vis


def _wrap_doc(title: str, body: str) -> str:
    return (
        f"<!DOCTYPE html><html lang='en'><head><meta charset='UTF-8'><title>{title}</title></head>"
        f"<body><article>{body}</article></body></html>"
    )


def generate_python_ood_prompts(*, seed: int = 20261229, target_count: int = 300) -> list[dict[str, Any]]:
    """Generate ~300 deterministic hard OOD prompts targeting SFT T-19 failure modes."""
    rng = random.Random(seed)
    orgs = (
        "Alder", "Boreal", "Cobalt", "Caldera", "Fjord", "Granite", "Kestrel", "Lumen",
        "Meridian", "Opaline", "Quartz", "Saffron", "Tamarack", "Upland", "Veridian", "Zephyr",
    )
    prompts: list[dict[str, Any]] = []

    def _add_doc(doc_id: str, title: str, body: str, forced_mode: str | None = None, only_kind: str | None = None) -> None:
        segs = parse_html_segments(_wrap_doc(title, body), doc_id)
        for seg in segs:
            if seg.kind not in {"table", "math"}:
                continue
            if only_kind and seg.kind != only_kind:
                continue
            mode = forced_mode or seg.reading_mode
            prompts.append(
                {
                    "prompt_id": f"{doc_id}:{seg.segment_id}:{mode}",
                    "doc_id": seg.doc_id,
                    "segment_id": seg.segment_id,
                    "block_kind": seg.kind,
                    "reading_mode": mode,
                    "row_count": seg.row_count,
                    "surrounding_context": seg.surrounding_context.model_dump(),
                    "raw_html": seg.raw_html,
                    "source": "python_ood",
                }
            )

    # 1. Clinical dosage tables with rowspan/colspan & decimals (50 docs).
    drugs = ("Cefalyn", "Norvastatin", "Bexoprol", "Tolvexin", "Maridopa", "Solvaren", "Pexalol", "Kardium")
    for i in range(50):
        org = rng.choice(orgs)
        drug = rng.choice(drugs)
        d1 = rng.choice(("0.0125", "0.25", "0.5", "1.25", "1.5"))
        d2 = rng.choice(("2.5", "3.0", "3.75", "5.5", "7.5"))
        d3 = rng.choice(("10.0", "12.5", "15.0", "25.0"))
        vit = rng.choice(("10", "15", "20", "25", "40"))
        ca = rng.choice(("200", "350", "500", "600"))
        doc_id = f"grpo_ood_clinical_{i + 1:03d}"
        body = (
            f"<h1>{org} Clinical Dosing Reference</h1>"
            f"<p>Synthetic guideline dosing values for {drug} across pediatric and adult weight brackets.</p>"
            f"<table><caption>{drug} daily dosing and supplemental intake (mg, mcg)<sup>1</sup></caption>"
            f"<thead><tr><th rowspan='2'>Cohort</th><th colspan='2'>Dose (mg)</th><th rowspan='2'>Max (mg/day)</th></tr>"
            f"<tr><th>Initial</th><th>Maintenance</th></tr></thead>"
            f"<tbody>"
            f"<tr><td rowspan='2'>Pediatric</td><td>{d1}</td><td>{d2}</td><td>{d3}</td></tr>"
            f"<tr><td>{round(float(d1) * 2, 3)}</td><td>{round(float(d2) * 1.5, 2)}</td><td>{round(float(d3) * 1.2, 1)}</td></tr>"
            f"<tr><td>Adult</td><td>{d2}</td><td>{d3}</td><td>{round(float(d3) * 2, 1)}</td></tr>"
            f"<tr><td>Vitamin D support (mcg)</td><td>{vit}</td><td>{int(vit) + 5}</td><td>{int(vit) * 2}</td></tr>"
            f"<tr><td>Calcium intake (mg)</td><td>{ca}</td><td>{int(ca) + 150}</td><td>{int(ca) + 400}</td></tr>"
            f"</tbody></table>"
            f"<p>All clinical values are synthetic test data for layout verification only.</p>"
        )
        _add_doc(doc_id, f"{org} Clinical Dosing", body, forced_mode="detailed", only_kind="table")

    # 2. Hardware / API mixed-unit matrices with em-dash semantics & TFLOPS/TB/s (45 docs).
    for i in range(45):
        org = rng.choice(orgs)
        doc_id = f"grpo_ood_hwapi_{i + 1:03d}"
        if i % 2 == 0:
            vram = rng.choice((24, 48, 80, 96, 141))
            bw = rng.choice(("0.86", "1.6", "2.0", "3.35", "4.8"))
            fp8 = rng.choice((121, 312, 362, 989, 1979))
            tdp = rng.choice((72, 250, 350, 400, 700))
            body = (
                f"<h1>{org} Accelerator Specifications</h1>"
                f"<p>In the matrix below, an em-dash indicates the precision mode is unavailable on that SKU.</p>"
                f"<table><caption>Compute and memory specs (GB, TB/s, TFLOPS, W)</caption>"
                f"<thead><tr><th rowspan='2'>SKU</th><th colspan='2'>Memory</th><th colspan='2'>Compute (TFLOPS)</th><th rowspan='2'>TDP (W)</th></tr>"
                f"<tr><th>VRAM (GB)</th><th>Bandwidth (TB/s)</th><th>FP16</th><th>FP8 Tensor</th></tr></thead>"
                f"<tbody>"
                f"<tr><td>{org}-S{i+1}</td><td>{vram}</td><td>{bw}</td><td>{fp8 // 2}</td><td>—</td><td>{tdp // 2}</td></tr>"
                f"<tr><td>{org}-M{i+1}</td><td>{vram + 32}</td><td>{round(float(bw) + 0.8, 2)}</td><td>{fp8}</td><td>{fp8 * 2}</td><td>{tdp}</td></tr>"
                f"<tr><td>{org}-X{i+1}</td><td>{vram * 2}</td><td>{round(float(bw) * 1.4, 2)}</td><td>{fp8 * 2}</td><td>{fp8 * 4}</td><td>{tdp + 150}</td></tr>"
                f"</tbody></table>"
                f"<p>Specs are synthetic reference benchmarks.</p>"
            )
        else:
            rpm = rng.choice((60, 120, 600, 1200, 3000))
            tpm1 = rng.choice((40000, 50000, 80000, 100000))
            tpm2 = tpm1 * 10
            tpm3 = tpm2 * 5
            body = (
                f"<h1>{org} API Rate Quotas</h1>"
                f"<p>Note that an em-dash denotes a feature excluded from that tier.</p>"
                f"<table><caption>API limits (RPM, TPM, burst, seconds)<sup>1</sup></caption>"
                f"<thead><tr><th>Tier</th><th>Requests (RPM)</th><th>Tokens (TPM)</th><th>Burst</th><th>SSO</th><th>Retry-After (s)</th></tr></thead>"
                f"<tbody>"
                f"<tr><td>Sandbox</td><td>{rpm}</td><td>{tpm1:,}</td><td>10</td><td>—</td><td>5</td></tr>"
                f"<tr><td>Growth</td><td>{rpm * 5}</td><td>{tpm2:,}</td><td>50</td><td>—</td><td>2</td></tr>"
                f"<tr><td>Production</td><td>{rpm * 20}</td><td>{tpm3:,}</td><td>200</td><td>&#10003;</td><td>1</td></tr>"
                f"</tbody></table>"
                f"<p>Quotas apply per workspace.</p>"
            )
        _add_doc(doc_id, f"{org} Matrix", body, forced_mode="detailed", only_kind="table")

    # 3. Sparse transit timetables with em-dash bypass legend (30 docs).
    stations = ("Central", "Harbor", "Oakridge", "Westgate", "Airport", "Civic", "Midtown")
    for i in range(30):
        org = rng.choice(orgs)
        doc_id = f"grpo_ood_transit_{i + 1:03d}"
        st = rng.sample(stations, 4)
        cur_sym, cur_code = rng.choice((("€", "EUR"), ("£", "GBP"), ("$", "USD")))
        fare1 = round(rng.uniform(2.5, 6.5), 2)
        fare2 = round(fare1 + rng.uniform(2.0, 5.5), 2)
        h = rng.randint(6, 11)
        body = (
            f"<h1>{org} Rail Timetable</h1>"
            f"<p>Morning departures are shown below; an em-dash indicates the express service bypasses that station.</p>"
            f"<table><caption>Weekday departures and fares ({cur_code})</caption>"
            f"<thead><tr><th>Train</th><th>{st[0]}</th><th>{st[1]}</th><th>{st[2]}</th><th>{st[3]}</th><th>Fare</th></tr></thead>"
            f"<tbody>"
            f"<tr><td>EX-{100 + i}</td><td>{h:02d}:05</td><td>—</td><td>{h:02d}:28</td><td>{h:02d}:44</td><td>{cur_sym}{fare1:.2f}</td></tr>"
            f"<tr><td>EX-{200 + i}</td><td>{h:02d}:20</td><td>{h:02d}:36</td><td>—</td><td>{h + 1:02d}:02</td><td>{cur_sym}{fare2:.2f}</td></tr>"
            f"<tr><td>LC-{300 + i}</td><td>{h:02d}:35</td><td>{h:02d}:49</td><td>{h + 1:02d}:04</td><td>{h + 1:02d}:19</td><td>{cur_sym}{fare1:.2f}</td></tr>"
            f"</tbody></table>"
            f"<p>Weekend schedules run at half frequency.</p>"
        )
        _add_doc(doc_id, f"{org} Timetable", body, forced_mode="detailed", only_kind="table")

    # 4. Financial balance sheets with header scale ($M / thousands) and trailing .0 (25 docs).
    for i in range(25):
        org = rng.choice(orgs)
        doc_id = f"grpo_ood_fin_{i + 1:03d}"
        q1 = float(rng.randint(80, 220))
        q2 = round(q1 + rng.randint(5, 30), 1)
        q3 = float(rng.randint(150, 320))
        q4 = round(q3 + rng.randint(8, 40) + 0.0, 1)
        gm = round(rng.uniform(55.0, 79.5), 1)
        bps = rng.choice((80, 110, 145, 210, 260))
        eps1 = round(rng.uniform(0.05, 0.85), 2)
        body = (
            f"<h1>{org} Quarterly Operations</h1>"
            f"<p>Operating figures use synthetic placeholder reporting data for Q1 through Q4 FY26.</p>"
            f"<table><caption>Condensed statement (USD in millions, except per-share and %)<sup>1</sup></caption>"
            f"<thead><tr><th>Line Item</th><th>Q1 FY26</th><th>Q2 FY26</th><th>Q3 FY26</th><th>Q4 FY26</th><th>YoY</th></tr></thead>"
            f"<tbody>"
            f"<tr><td>Total revenue</td><td>{q1:.1f}</td><td>{q2:.1f}</td><td>{q3:.1f}</td><td>{q4:.1f}</td><td>+{round(rng.uniform(8.2, 32.4), 1)}%</td></tr>"
            f"<tr><td>Gross margin (%)</td><td>{gm:.1f}%</td><td>{gm + 0.5:.1f}%</td><td>{gm + 0.9:.1f}%</td><td>{gm + 1.2:.1f}%</td><td>+{bps} bps</td></tr>"
            f"<tr><td>Operating income</td><td>({round(rng.uniform(2.1, 14.5), 1)})</td><td>({round(rng.uniform(0.5, 4.9), 1)})</td><td>{round(rng.uniform(2.0, 11.2), 1)}</td><td>{round(rng.uniform(12.0, 28.4), 1)}</td><td>N/M</td></tr>"
            f"<tr><td>EPS ($/share)</td><td>({eps1:.2f})</td><td>0.04</td><td>{round(eps1 * 0.4, 2):.2f}</td><td>{round(eps1 * 0.8, 2):.2f}</td><td>N/M</td></tr>"
            f"</tbody></table>"
            f"<p>Prepared under synthetic reference rules.</p>"
        )
        _add_doc(doc_id, f"{org} Earnings", body, forced_mode="detailed", only_kind="table")

    # 5. Dense 14-24 row tables specifically for summary mode (60 docs).
    for i in range(60):
        org = rng.choice(orgs)
        n_rows = rng.randint(14, 24)
        doc_id = f"grpo_ood_summary_{i + 1:03d}"
        unit_kind = i % 3
        if unit_kind == 0:
            cap = "Model inference benchmark (params B, VRAM GB, tok/s, latency ms, $/1M tokens)"
            hdr = "<tr><th>Model</th><th>Params (B)</th><th>VRAM (GB)</th><th>Throughput (tok/s)</th><th>TTFT (ms)</th><th>Cost ($/1M)</th></tr>"
            rows_html = "".join(
                f"<tr><td>{org}-M{r:02d}</td><td>{round(0.5 + r * 0.8, 1)}</td><td>{round(0.8 + r * 0.7, 1)}</td>"
                f"<td>{max(28, 310 - r * 11)}</td><td>{9 + r * 3}</td><td>${round(0.02 + r * 0.015, 3):.3f}</td></tr>"
                for r in range(1, n_rows + 1)
            )
        elif unit_kind == 1:
            cap = "Regional grid emissions summary (GWh, %, gCO2e/kWh)"
            hdr = "<tr><th>Zone</th><th>Output (GWh)</th><th>Clean Share %</th><th>Intensity (gCO2e/kWh)</th></tr>"
            rows_html = "".join(
                f"<tr><td>Zone-{r:02d}</td><td>{120 + r * 35}</td><td>{round(32.0 + r * 2.1, 1)}%</td><td>{max(45, 420 - r * 14)}</td></tr>"
                for r in range(1, n_rows + 1)
            )
        else:
            cap = "Nutrient and lab reference sheet (g, mg, mcg, %)"
            hdr = "<tr><th>Analyte</th><th>Amount (g)</th><th>Sodium (mg)</th><th>Vitamin (mcg)</th><th>Daily %</th></tr>"
            rows_html = "".join(
                f"<tr><td>Sample-{r:02d}</td><td>{round(1.2 + r * 0.6, 1)}</td><td>{80 + r * 18}</td><td>{5 + r * 2}</td><td>{4 + r * 3}%</td></tr>"
                for r in range(1, n_rows + 1)
            )
        body = (
            f"<h1>{org} Dataset Summary</h1>"
            f"<p>Overview metrics across {n_rows} synthetic records are summarized below.</p>"
            f"<table><caption>{cap}</caption><thead>{hdr}</thead><tbody>{rows_html}</tbody></table>"
            f"<p>Generated for concise hands-free summary narration.</p>"
        )
        _add_doc(doc_id, f"{org} Summary", body, forced_mode="summary", only_kind="table")

    # 6. Complex parameterized KaTeX & native MathML formulas: 50% colon-terminated preceding_text, 50% non-colon (110 unique docs).
    math_kinds = (
        "scaled_attention",
        "recall_variant",
        "precision_variant",
        "f1_variant",
        "ci_variant",
        "bayes_variant",
        "kl_variant",
        "churn_variant",
        "gaussian_variant",
        "weighted_avg",
        "loss_sum",
    )
    for i in range(110):
        org = rng.choice(orgs)
        mk = math_kinds[i % len(math_kinds)]
        k1 = rng.randint(2, 19)
        k2 = rng.randint(1, 15)
        k3 = round(rng.uniform(0.1, 9.9), 2)
        sym = rng.choice(("x", "y", "z", "u", "v", "w", "s", "r", "p", "q"))
        alt = rng.choice(("a", "b", "c", "m", "n", "k", "t", "h"))
        if mk == "scaled_attention":
            sub = rng.choice(("k", "h", "v", "m"))
            label = f"scaled attention head {k1}"
            inner = f"<mrow><mi>Attn</mi><mo>(</mo><mi>Q</mi><mo>,</mo><mi>K</mi><mo>,</mo><mi>V</mi><mo>)</mo><mo>=</mo><mi>softmax</mi><mo>(</mo><mfrac><mrow><mi>Q</mi><msup><mi>K</mi><mi>T</mi></msup></mrow><msqrt><mrow><mn>{k1}</mn><msub><mi>d</mi><mi>{sub}</mi></msub></mrow></msqrt></mfrac><mo>)</mo><mi>V</mi></mrow>"
            fallback = f"Attn(Q,K,V)=softmax(QK^T/sqrt({k1}d_{sub}))V"
        elif mk == "recall_variant":
            label = f"weighted recall cohort {k1}"
            inner = f"<mrow><msub><mi>R</mi><mn>{k1}</mn></msub><mo>=</mo><mfrac><mi>TP</mi><mrow><mi>TP</mi><mo>+</mo><mn>{k2}</mn><mi>FN</mi></mrow></mfrac></mrow>"
            fallback = f"R_{k1}=TP/(TP+{k2}FN)"
        elif mk == "precision_variant":
            label = f"adjusted precision tier {k1}"
            inner = f"<mrow><msub><mi>P</mi><mn>{k1}</mn></msub><mo>=</mo><mfrac><mi>TP</mi><mrow><mi>TP</mi><mo>+</mo><mn>{k3}</mn><mi>FP</mi></mrow></mfrac></mrow>"
            fallback = f"P_{k1}=TP/(TP+{k3}FP)"
        elif mk == "f1_variant":
            beta = round(rng.uniform(0.5, 2.5), 1)
            label = f"F-beta score {k1}"
            inner = f"<mrow><msub><mi>F</mi><mn>{beta}</mn></msub><mo>=</mo><mfrac><mrow><mo>(</mo><mn>1</mn><mo>+</mo><msup><mn>{beta}</mn><mn>2</mn></msup><mo>)</mo><mi>P</mi><mi>R</mi></mrow><mrow><mn>{k2}</mn><mi>P</mi><mo>+</mo><mi>R</mi></mrow></mfrac></mrow>"
            fallback = f"F_{beta}=(1+{beta}^2)PR/({k2}P+R)"
        elif mk == "ci_variant":
            z_val = rng.choice(("1.645", "1.96", "2.326", "2.576"))
            label = f"confidence interval {k1}"
            inner = f"<mrow><mover><mi>{sym}</mi><mo>&#xAF;</mo></mover><mo>&plusmn;</mo><mn>{z_val}</mn><mfrac><msub><mi>s</mi><mn>{k1}</mn></msub><msqrt><mn>{k2 * 10}</mn></msqrt></mfrac></mrow>"
            fallback = f"{sym}bar +- {z_val} * s_{k1}/sqrt({k2 * 10})"
        elif mk == "bayes_variant":
            label = f"posterior probability {k1}"
            inner = f"<mrow><mi>P</mi><mo>(</mo><msub><mi>A</mi><mn>{k1}</mn></msub><mo>|</mo><msub><mi>B</mi><mn>{k2}</mn></msub><mo>)</mo><mo>=</mo><mfrac><mrow><mi>P</mi><mo>(</mo><msub><mi>B</mi><mn>{k2}</mn></msub><mo>|</mo><msub><mi>A</mi><mn>{k1}</mn></msub><mo>)</mo><mi>P</mi><mo>(</mo><msub><mi>A</mi><mn>{k1}</mn></msub><mo>)</mo></mrow><mrow><mn>{k3}</mn><mo>+</mo><mi>P</mi><mo>(</mo><msub><mi>B</mi><mn>{k2}</mn></msub><mo>)</mo></mrow></mfrac></mrow>"
            fallback = f"P(A_{k1}|B_{k2})=P(B_{k2}|A_{k1})P(A_{k1})/({k3}+P(B_{k2}))"
        elif mk == "kl_variant":
            label = f"KL divergence bound {k1}"
            inner = f"<mrow><msub><mi>D</mi><mi>KL</mi></msub><mo>(</mo><msub><mi>P</mi><mn>{k1}</mn></msub><mo>&#x2225;</mo><msub><mi>Q</mi><mn>{k2}</mn></msub><mo>)</mo><mo>=</mo><munderover><mo>&sum;</mo><mrow><mi>i</mi><mo>=</mo><mn>1</mn></mrow><mn>{k1 + 5}</mn></munderover><msub><mi>P</mi><mi>i</mi></msub><mi>log</mi><mfrac><msub><mi>P</mi><mi>i</mi></msub><msub><mi>Q</mi><mi>i</mi></msub></mfrac></mrow>"
            fallback = f"D_KL(P_{k1}||Q_{k2})=sum_1^{k1+5} P_i log(P_i/Q_i)"
        elif mk == "churn_variant":
            label = f"retention lifetime {k1}"
            inner = f"<mrow><msub><mi>L</mi><mn>{k1}</mn></msub><mo>=</mo><mfrac><mn>1</mn><mrow><msub><mi>c</mi><mi>{alt}</mi></msub><mo>+</mo><mn>{k3}</mn></mrow></mfrac></mrow>"
            fallback = f"L_{k1}=1/(c_{alt}+{k3})"
        elif mk == "gaussian_variant":
            label = f"scaled density {k1}"
            inner = f"<mrow><msub><mi>f</mi><mn>{k1}</mn></msub><mo>(</mo><mi>{sym}</mi><mo>)</mo><mo>=</mo><mfrac><mn>1</mn><mrow><mn>{k2}</mn><mi>&sigma;</mi><msqrt><mrow><mn>2</mn><mi>&pi;</mi></mrow></msqrt></mrow></mfrac><msup><mi>e</mi><mrow><mo>-</mo><mfrac><mn>1</mn><mn>2</mn></mfrac><msup><mrow><mo>(</mo><mfrac><mrow><mi>{sym}</mi><mo>-</mo><mn>{k3}</mn></mrow><mi>&sigma;</mi></mfrac><mo>)</mo></mrow><mn>2</mn></msup></mrow></msup></mrow>"
            fallback = f"f_{k1}({sym})=1/({k2}*sigma*sqrt(2pi))exp(-0.5*(({sym}-{k3})/sigma)^2)"
        elif mk == "weighted_avg":
            label = f"weighted average {k1}"
            inner = f"<mrow><msub><mi>W</mi><mn>{k1}</mn></msub><mo>=</mo><mfrac><mrow><mn>{k1}</mn><mi>{sym}</mi><mo>+</mo><mn>{k2}</mn><mi>{alt}</mi></mrow><mrow><mn>{k1 + k2}</mn></mrow></mfrac></mrow>"
            fallback = f"W_{k1}=({k1}{sym}+{k2}{alt})/{k1 + k2}"
        else:
            label = f"regularized MSE {k1}"
            inner = f"<mrow><mi>J</mi><mo>(</mo><mi>{sym}</mi><mo>)</mo><mo>=</mo><mfrac><mn>1</mn><mn>{k1 * 4}</mn></mfrac><munderover><mo>&sum;</mo><mrow><mi>i</mi><mo>=</mo><mn>1</mn></mrow><mn>{k1 * 4}</mn></munderover><msup><mrow><mo>(</mo><msub><mi>{sym}</mi><mi>i</mi></msub><mo>-</mo><msub><mi>{alt}</mi><mi>i</mi></msub><mo>)</mo></mrow><mn>2</mn></msup><mo>+</mo><mn>{k3}</mn><msup><mi>{sym}</mi><mn>2</mn></msup></mrow>"
            fallback = f"J({sym})=1/{k1*4}*sum({sym}_i-{alt}_i)^2+{k3}{sym}^2"
        colon = (i % 2 == 0)
        if colon:
            intro = rng.choice(
                (
                    f"The {label} formula used by {org} is given by:",
                    f"In this section, {label} relates the inputs as:",
                    f"Formally, the {label} expression reads:",
                )
            )
        else:
            intro = rng.choice(
                (
                    f"{org} tracks {label} across weekly validation snapshots.",
                    f"Analysts review {label} alongside latency and reliability benchmarks.",
                    f"The derivation below supports hands-free technical reading.",
                )
            )
        if i % 3 == 0:
            eq_html = f"<div class='eq-box'><math display='block'>{inner}</math></div>"
        else:
            eq_html = (
                "<span class='katex-display'><span class='katex'><span class='katex-mathml'>"
                f"<math xmlns='http://www.w3.org/1998/Math/MathML' display='block'>{inner}</math>"
                f"</span><span class='katex-html' aria-hidden='true'>{fallback}</span></span></span>"
            )
        doc_id = f"grpo_ood_math_{i + 1:03d}"
        body = f"<h1>{org} {label.title()}</h1><p>{intro}</p>{eq_html}<p>Keep units consistent across variables.</p>"
        _add_doc(doc_id, f"{org} {label.title()}", body, forced_mode="detailed", only_kind="math")

    return prompts[:target_count] if len(prompts) > target_count else prompts


def _select_hard_train_rows(train_rows: list[dict[str, Any]], *, limit: int = 360, seed: int = 20261229) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    summaries = [r for r in train_rows if r["block_kind"] == "table" and r["reading_mode"] == "summary"]
    maths = [r for r in train_rows if r["block_kind"] == "math"]
    detailed = [r for r in train_rows if r["block_kind"] == "table" and r["reading_mode"] == "detailed"]

    def _complexity(row: dict[str, Any]) -> int:
        html = str(row["raw_html"]).lower()
        return (
            (3 if "colspan" in html else 0)
            + (3 if "rowspan" in html else 0)
            + (2 if "<sup" in html else 0)
            + (2 if "—" in row["raw_html"] or "&mdash;" in html else 0)
            + (1 if "%" in row["raw_html"] else 0)
            + min(4, len(row["raw_html"]) // 400)
        )

    detailed.sort(key=_complexity, reverse=True)
    rng.shuffle(summaries)
    rng.shuffle(maths)

    picked = summaries[:120] + maths[:120] + detailed[: max(0, limit - 240)]
    out: list[dict[str, Any]] = []
    for row in picked:
        out.append(
            {
                "prompt_id": f"train:{row['row_id']}",
                "doc_id": row["doc_id"],
                "segment_id": row["segment_id"],
                "block_kind": row["block_kind"],
                "reading_mode": row["reading_mode"],
                "row_count": None,
                "surrounding_context": row["surrounding_context"],
                "raw_html": row["raw_html"],
                "source": "train_hard",
            }
        )
    return out


def export_t14_calibration_items(output_path: Path = DEFAULT_CALIB_OUT) -> list[dict[str, Any]]:
    """Build 20-item T-14 calibration JSONL with raw_html + context for local vLLM judge check."""
    from packages.eval_pipeline.eval_suite import build_calibration_dataset

    items = build_calibration_dataset(
        REPO_ROOT / "artifacts" / "traces.jsonl",
        REPO_ROOT / "artifacts" / "labels.jsonl",
        DEFAULT_SAMPLES_DIR,
        n_positive=12,
        n_negative=8,
    )
    rows = [
        {
            "item_id": it.item_id,
            "doc_id": it.doc_id,
            "kind": it.kind,
            "reading_mode": it.reading_mode,
            "row_count": it.row_count,
            "surrounding_context": it.surrounding_context,
            "raw_html": it.raw_html,
            "spoken_text": it.spoken_text,
            "expected_pass": it.expected_pass,
            "category": it.category,
        }
        for it in items
    ]
    _save_jsonl_atomic(rows, output_path)
    return rows


def build_grpo_prompt_pool(
    *,
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    samples_dir: Path = DEFAULT_SAMPLES_DIR,
    teacher_ood_path: Path = DEFAULT_TEACHER_OOD_PATH,
    pool_out: Path = DEFAULT_POOL_OUT,
    full_out: Path = DEFAULT_FULL_OUT,
    calib_out: Path = DEFAULT_CALIB_OUT,
    train_hard_limit: int = 360,
    seed: int = 20261229,
) -> dict[str, Any]:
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

    def _is_clean(doc_id: str, raw_html: str) -> bool:
        return (
            doc_id not in forbidden_docs
            and _html_hash(raw_html) not in forbidden_html
            and _visible_hash(raw_html) not in forbidden_vis
        )

    all_clean: list[dict[str, Any]] = []
    seen_prompt_keys: set[tuple[str, str]] = set()
    skipped_leak = 0
    skipped_dup = 0

    def _append_if_clean(row: dict[str, Any]) -> bool:
        nonlocal skipped_leak, skipped_dup
        doc_id = str(row["doc_id"])
        raw_html = str(row["raw_html"])
        mode = str(row["reading_mode"])
        if not _is_clean(doc_id, raw_html):
            skipped_leak += 1
            return False
        key = (_html_hash(raw_html), mode)
        if key in seen_prompt_keys:
            skipped_dup += 1
            return False
        seen_prompt_keys.add(key)
        all_clean.append(row)
        return True

    # 1. Leak-free rejected traces (all hard prompts not in val/test/starter).
    rej_count = 0
    for tr in rejected_rows:
        seg = tr["segment"]
        row = {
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
        if _append_if_clean(row):
            rej_count += 1

    # 2. Python OOD hard-layout prompts (~300).
    py_ood_count = 0
    for row in generate_python_ood_prompts(seed=seed, target_count=320):
        if _append_if_clean(row):
            py_ood_count += 1

    # 3. Teacher OOD HTML snippets (if generated).
    t_ood_count = 0
    for doc in teacher_ood_docs:
        for seg in doc.get("segments", []):
            row = {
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
            if _append_if_clean(row):
                t_ood_count += 1

    # 4. Stratified hard subset from train.jsonl (plus save remaining clean train into full_out).
    train_hard_rows = _select_hard_train_rows(train_rows, limit=train_hard_limit, seed=seed)
    train_hard_count = 0
    for row in train_hard_rows:
        if _append_if_clean(row):
            train_hard_count += 1

    high_signal_pool = list(all_clean)
    rng = random.Random(seed)
    rng.shuffle(high_signal_pool)

    # Strict final zero-leakage assertion.
    for row in high_signal_pool:
        assert row["doc_id"] not in forbidden_docs, f"doc_id leak: {row['doc_id']}"
        assert _html_hash(row["raw_html"]) not in forbidden_html, f"html leak: {row['doc_id']}"
        assert _visible_hash(row["raw_html"]) not in forbidden_vis, f"visible text leak: {row['doc_id']}"

    _save_jsonl_atomic(high_signal_pool, pool_out)
    _save_jsonl_atomic(all_clean, full_out)
    calib_rows = export_t14_calibration_items(calib_out)

    by_source = Counter(r["source"] for r in high_signal_pool)
    by_cat = Counter(f"{r['block_kind']}_{r['reading_mode']}" for r in high_signal_pool)
    summary = {
        "pool_count": len(high_signal_pool),
        "unique_docs": len({r["doc_id"] for r in high_signal_pool}),
        "skipped_leak": skipped_leak,
        "skipped_dup": skipped_dup,
        "zero_leakage_verified": True,
        "by_source": dict(sorted(by_source.items())),
        "by_category": dict(sorted(by_cat.items())),
        "calibration_items": len(calib_rows),
        "pool_path": str(pool_out),
        "calib_path": str(calib_out),
    }
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build leak-free OOD GRPO prompt pool and T-14 calibration file.")
    parser.add_argument("--train-hard-limit", type=int, default=360)
    parser.add_argument("--pool-out", type=Path, default=DEFAULT_POOL_OUT)
    parser.add_argument("--full-out", type=Path, default=DEFAULT_FULL_OUT)
    parser.add_argument("--calib-out", type=Path, default=DEFAULT_CALIB_OUT)
    parser.add_argument("--teacher-ood", type=Path, default=DEFAULT_TEACHER_OOD_PATH)
    args = parser.parse_args(argv)

    summary = build_grpo_prompt_pool(
        teacher_ood_path=args.teacher_ood,
        pool_out=args.pool_out,
        full_out=args.full_out,
        calib_out=args.calib_out,
        train_hard_limit=args.train_hard_limit,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
