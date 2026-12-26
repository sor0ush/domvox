"""Deterministic synthetic HTML corpus generator for domvox T-15 scaling.

Generates 310 standalone, srcdoc-safe, zero-script, zero-external-URL, PII-free
HTML articles across 12 diverse layout and domain families into corpus/generated/.
"""

from __future__ import annotations

import argparse
import html
import json
import random
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Callable

from packages.eval_pipeline.clients import REPO_ROOT
from packages.eval_pipeline.html_parser import parse_html_segments
from packages.eval_pipeline.teacher_agent import MAX_BATCH_SIZE, select_batch_segments

_ORGS = (
    "Northstar",
    "Helios",
    "Kestrel",
    "Boreal",
    "Meridian",
    "Quasar",
    "Cinder",
    "Solstice",
    "Cobalt",
    "Verve",
    "Loomworks",
    "Stratos",
    "Alder",
    "Caldera",
    "Driftwood",
    "Fathom",
    "Granite",
    "Harborview",
    "Juniper",
    "Krypton",
    "Lattice",
    "Monolith",
    "Nimbus",
    "Opaline",
    "Pinnacle",
    "Quartz",
    "Redwood",
    "Saffron",
    "Tamarack",
    "Upland",
)
_PRODUCTS = (
    "Cloud",
    "Compute",
    "Telemetry",
    "DataHub",
    "EdgeMesh",
    "Relay",
    "Foundry",
    "VectorDB",
    "Observability",
    "GridOps",
    "Archive",
    "Pipeline",
    "Gateway",
    "Ledger",
    "Analytics",
)
_DOMAINS = ("example.com", "example.org", "example.net")
_CURRENCIES = (("USD", "$", "dollars"), ("EUR", "€", "euros"), ("GBP", "£", "pounds"))
_REGIONS = ("US-East", "US-West", "EU-Central", "EU-North", "AP-East", "AP-South")
_EXTERNAL_URL_RE = re.compile(r"""\b(?:src|href|poster|action)\s*=\s*["']https?://""", re.IGNORECASE)

_BASE_STYLE = (
    "body { font-family: system-ui, sans-serif; max-width: 820px; margin: 24px auto; "
    "padding: 0 16px; color: #1e293b; line-height: 1.55; } "
    "table { border-collapse: collapse; width: 100%; margin: 14px 0; font-size: 0.94em; } "
    "th, td { border: 1px solid #cbd5e1; padding: 6px 8px; text-align: left; } "
    "thead th { background: #f1f5f9; } caption { font-weight: 600; text-align: left; margin-bottom: 6px; } "
    ".katex-display, .eq-box { display: block; margin: 14px 0; padding: 10px; background: #f8fafc; "
    "border-left: 3px solid #64748b; text-align: center; } .katex-html { display: none; } "
    ".banner td { background: #e2e8f0; font-weight: 600; }"
)


def _wrap_doc(title: str, body_html: str) -> str:
    esc_title = html.escape(title)
    return (
        f"<!DOCTYPE html>\n"
        f'<html lang="en">\n'
        f"<head>\n"
        f'  <meta charset="UTF-8">\n'
        f"  <title>{esc_title}</title>\n"
        f"  <style>{_BASE_STYLE}</style>\n"
        f"</head>\n"
        f"<body>\n"
        f"  <article>\n"
        f"{body_html}\n"
        f"  </article>\n"
        f"</body>\n"
        f"</html>\n"
    )


def _pick_intro(rng: random.Random, topic: str, *, colon_prob: float = 0.35) -> str:
    if rng.random() < colon_prob:
        return rng.choice(
            [
                f"The summary below captures {topic} as follows:",
                f"For reference, the {topic} figure is given by:",
                f"In this section, the {topic} expression is:",
                f"The quarterly appendix records {topic} directly below:",
                f"From the lab notebook, the governing {topic} relation reads:",
                f"Auditors should verify {topic} using the baseline published here:",
            ]
        )
    return rng.choice(
        [
            f"Engineering teams track {topic} closely across quarterly planning cycles.",
            f"Operations reviewers requested a concise breakdown of {topic} before rollout.",
            f"The memo compares recent measurements for {topic} using synthetic reference data.",
            f"Read this section alongside the baseline assumptions noted earlier in the briefing.",
            f"Stakeholders across finance and reliability reviewed {topic} during Monday's briefing.",
            f"Independent lab analysts reproduced {topic} under controlled synthetic workloads.",
            f"This runbook subsection documents {topic} so on-call responders share one reference.",
            f"In the latest newsroom digest, reporters highlighted shifts in {topic} over the past cycle.",
        ]
    )


def _pick_outro(rng: random.Random, org: str) -> str:
    return rng.choice(
        [
            f"All figures shown above are synthetic reference values published by {org}.",
            f"Teams can request updated exports via docs.{rng.choice(_DOMAINS)} after quarterly close.",
            f"Historical revisions are archived in the internal release ledger for comparison.",
            f"Threshold alerts trigger whenever metrics deviate by more than one standard band.",
            f"Further methodology notes remain available on status.{rng.choice(_DOMAINS)} for internal audit.",
            f"Re-running the automated verification job reproduces the exact {org} snapshot above.",
            f"Analysts flagged outliers for follow-up prior to next month's capacity freeze.",
            f"No live customer records were used; every entry is synthetic placeholder data.",
        ]
    )


def _katex_block(mathml_inner: str, fallback: str) -> str:
    return (
        '    <span class="katex-display"><span class="katex"><span class="katex-mathml">'
        f'<math xmlns="http://www.w3.org/1998/Math/MathML" display="block">{mathml_inner}</math>'
        f'</span><span class="katex-html" aria-hidden="true">{html.escape(fallback)}</span>'
        "</span></span>"
    )


def _mathml_block(mathml_inner: str) -> str:
    return f'    <div class="eq-box"><math display="block">{mathml_inner}</math></div>'


# (label, mathml_inner, plain_fallback)
_KATEX_EQUATIONS: tuple[tuple[str, str, str], ...] = (
    (
        "Bayes posterior probability",
        "<mrow><mi>P</mi><mo>(</mo><mi>A</mi><mo>|</mo><mi>B</mi><mo>)</mo><mo>=</mo>"
        "<mfrac><mrow><mi>P</mi><mo>(</mo><mi>B</mi><mo>|</mo><mi>A</mi><mo>)</mo><mi>P</mi><mo>(</mo><mi>A</mi><mo>)</mo></mrow>"
        "<mrow><mi>P</mi><mo>(</mo><mi>B</mi><mo>)</mo></mrow></mfrac></mrow>",
        "P(A|B) = P(B|A)P(A)/P(B)",
    ),
    (
        "Gaussian probability density function",
        "<mrow><mi>f</mi><mo>(</mo><mi>x</mi><mo>)</mo><mo>=</mo>"
        "<mfrac><mn>1</mn><mrow><mi>&sigma;</mi><msqrt><mrow><mn>2</mn><mi>&pi;</mi></mrow></msqrt></mrow></mfrac>"
        "<msup><mi>e</mi><mrow><mo>-</mo><mfrac><mn>1</mn><mn>2</mn></mfrac>"
        "<msup><mrow><mo>(</mo><mfrac><mrow><mi>x</mi><mo>-</mo><mi>&mu;</mi></mrow><mi>&sigma;</mi></mfrac><mo>)</mo></mrow><mn>2</mn></msup></mrow></msup></mrow>",
        "f(x) = 1/(sigma*sqrt(2*pi))*exp(-0.5*((x-mu)/sigma)^2)",
    ),
    (
        "infinite geometric series",
        "<mrow><munderover><mo>&sum;</mo><mrow><mi>k</mi><mo>=</mo><mn>0</mn></mrow><mi>&infin;</mi></munderover>"
        "<mi>a</mi><msup><mi>r</mi><mi>k</mi></msup><mo>=</mo><mfrac><mi>a</mi><mrow><mn>1</mn><mo>-</mo><mi>r</mi></mrow></mfrac></mrow>",
        "sum_{k=0}^{inf} a r^k = a/(1-r)",
    ),
    (
        "binary cross-entropy loss",
        "<mrow><mi>L</mi><mo>=</mo><mo>-</mo><mo>(</mo><mi>y</mi><mi>log</mi><mover><mi>y</mi><mo>^</mo></mover>"
        "<mo>+</mo><mo>(</mo><mn>1</mn><mo>-</mo><mi>y</mi><mo>)</mo><mi>log</mi><mo>(</mo><mn>1</mn><mo>-</mo><mover><mi>y</mi><mo>^</mo></mover><mo>)</mo><mo>)</mo></mrow>",
        "L = -(y log(yhat) + (1-y) log(1-yhat))",
    ),
    (
        "Kullback-Leibler divergence",
        "<mrow><msub><mi>D</mi><mi>KL</mi></msub><mo>(</mo><mi>P</mi><mo>&#x2225;</mo><mi>Q</mi><mo>)</mo><mo>=</mo>"
        "<munderover><mo>&sum;</mo><mrow><mi>i</mi><mo>=</mo><mn>1</mn></mrow><mi>n</mi></munderover>"
        "<msub><mi>P</mi><mi>i</mi></msub><mi>log</mi><mfrac><msub><mi>P</mi><mi>i</mi></msub><msub><mi>Q</mi><mi>i</mi></msub></mfrac></mrow>",
        "D_KL(P||Q) = sum_i P_i log(P_i/Q_i)",
    ),
    (
        "softmax probability",
        "<mrow><msub><mi>p</mi><mi>i</mi></msub><mo>=</mo>"
        "<mfrac><msup><mi>e</mi><msub><mi>z</mi><mi>i</mi></msub></msup>"
        "<mrow><munderover><mo>&sum;</mo><mrow><mi>j</mi><mo>=</mo><mn>1</mn></mrow><mi>K</mi></munderover><msup><mi>e</mi><msub><mi>z</mi><mi>j</mi></msub></msup></mrow></mfrac></mrow>",
        "p_i = exp(z_i) / sum_j exp(z_j)",
    ),
    (
        "sample variance",
        "<mrow><msup><mi>s</mi><mn>2</mn></msup><mo>=</mo><mfrac><mn>1</mn><mrow><mi>n</mi><mo>-</mo><mn>1</mn></mrow></mfrac>"
        "<munderover><mo>&sum;</mo><mrow><mi>i</mi><mo>=</mo><mn>1</mn></mrow><mi>n</mi></munderover>"
        "<msup><mrow><mo>(</mo><msub><mi>x</mi><mi>i</mi></msub><mo>-</mo><mover><mi>x</mi><mo>&#xAF;</mo></mover><mo>)</mo></mrow><mn>2</mn></msup></mrow>",
        "s^2 = 1/(n-1) sum (x_i - xbar)^2",
    ),
    (
        "sample covariance",
        "<mrow><mi>Cov</mi><mo>(</mo><mi>X</mi><mo>,</mo><mi>Y</mi><mo>)</mo><mo>=</mo>"
        "<mfrac><mn>1</mn><mrow><mi>n</mi><mo>-</mo><mn>1</mn></mrow></mfrac>"
        "<munderover><mo>&sum;</mo><mrow><mi>i</mi><mo>=</mo><mn>1</mn></mrow><mi>n</mi></munderover>"
        "<mo>(</mo><msub><mi>x</mi><mi>i</mi></msub><mo>-</mo><mover><mi>x</mi><mo>&#xAF;</mo></mover><mo>)</mo>"
        "<mo>(</mo><msub><mi>y</mi><mi>i</mi></msub><mo>-</mo><mover><mi>y</mi><mo>&#xAF;</mo></mover><mo>)</mo></mrow>",
        "Cov(X,Y) = 1/(n-1) sum (x_i-xbar)(y_i-ybar)",
    ),
    (
        "cosine similarity",
        "<mrow><mi>cos</mi><mo>(</mo><mi>&theta;</mi><mo>)</mo><mo>=</mo>"
        "<mfrac><mrow><mi>a</mi><mo>&middot;</mo><mi>b</mi></mrow>"
        "<mrow><mo>&#x2016;</mo><mi>a</mi><mo>&#x2016;</mo><mo>&#x2016;</mo><mi>b</mi><mo>&#x2016;</mo></mrow></mfrac></mrow>",
        "cos(theta) = (a.b)/(||a|| ||b||)",
    ),
    (
        "Poisson probability mass function",
        "<mrow><mi>P</mi><mo>(</mo><mi>X</mi><mo>=</mo><mi>k</mi><mo>)</mo><mo>=</mo>"
        "<mfrac><mrow><msup><mi>&lambda;</mi><mi>k</mi></msup><msup><mi>e</mi><mrow><mo>-</mo><mi>&lambda;</mi></mrow></msup></mrow>"
        "<mrow><mi>k</mi><mo>!</mo></mrow></mfrac></mrow>",
        "P(X=k) = lambda^k e^-lambda / k!",
    ),
    (
        "exponential probability density",
        "<mrow><mi>f</mi><mo>(</mo><mi>x</mi><mo>)</mo><mo>=</mo><mi>&lambda;</mi><msup><mi>e</mi><mrow><mo>-</mo><mi>&lambda;</mi><mi>x</mi></mrow></msup></mrow>",
        "f(x) = lambda exp(-lambda x)",
    ),
    (
        "logistic sigmoid function",
        "<mrow><mi>&sigma;</mi><mo>(</mo><mi>z</mi><mo>)</mo><mo>=</mo>"
        "<mfrac><mn>1</mn><mrow><mn>1</mn><mo>+</mo><msup><mi>e</mi><mrow><mo>-</mo><mi>z</mi></mrow></msup></mrow></mfrac></mrow>",
        "sigma(z) = 1/(1+e^-z)",
    ),
    (
        "standard score normalization",
        "<mrow><mi>z</mi><mo>=</mo><mfrac><mrow><mi>x</mi><mo>-</mo><mi>&mu;</mi></mrow><mi>&sigma;</mi></mfrac></mrow>",
        "z = (x - mu)/sigma",
    ),
    (
        "one-sample t statistic",
        "<mrow><mi>t</mi><mo>=</mo><mfrac><mrow><mover><mi>x</mi><mo>&#xAF;</mo></mover><mo>-</mo><msub><mi>&mu;</mi><mn>0</mn></msub></mrow>"
        "<mrow><mi>s</mi><mo>/</mo><msqrt><mi>n</mi></msqrt></mrow></mfrac></mrow>",
        "t = (xbar - mu_0)/(s/sqrt(n))",
    ),
    (
        "gradient descent update",
        "<mrow><msub><mi>&theta;</mi><mrow><mi>t</mi><mo>+</mo><mn>1</mn></mrow></msub><mo>=</mo>"
        "<msub><mi>&theta;</mi><mi>t</mi></msub><mo>-</mo><mi>&eta;</mi><mo>&nabla;</mo><mi>L</mi><mo>(</mo><msub><mi>&theta;</mi><mi>t</mi></msub><mo>)</mo></mrow>",
        "theta_{t+1} = theta_t - eta grad L(theta_t)",
    ),
    (
        "mean squared error",
        "<mrow><mi>MSE</mi><mo>=</mo><mfrac><mn>1</mn><mi>n</mi></mfrac>"
        "<munderover><mo>&sum;</mo><mrow><mi>i</mi><mo>=</mo><mn>1</mn></mrow><mi>n</mi></munderover>"
        "<msup><mrow><mo>(</mo><msub><mi>y</mi><mi>i</mi></msub><mo>-</mo><msub><mover><mi>y</mi><mo>^</mo></mover><mi>i</mi></msub><mo>)</mo></mrow><mn>2</mn></msup></mrow>",
        "MSE = (1/n) sum (y_i - yhat_i)^2",
    ),
    (
        "root mean squared error",
        "<mrow><mi>RMSE</mi><mo>=</mo><msqrt><mrow><mfrac><mn>1</mn><mi>n</mi></mfrac>"
        "<munderover><mo>&sum;</mo><mrow><mi>i</mi><mo>=</mo><mn>1</mn></mrow><mi>n</mi></munderover>"
        "<msup><mrow><mo>(</mo><msub><mi>y</mi><mi>i</mi></msub><mo>-</mo><msub><mover><mi>y</mi><mo>^</mo></mover><mi>i</mi></msub><mo>)</mo></mrow><mn>2</mn></msup></mrow></msqrt></mrow>",
        "RMSE = sqrt((1/n) sum (y_i - yhat_i)^2)",
    ),
    (
        "coefficient of determination",
        "<mrow><msup><mi>R</mi><mn>2</mn></msup><mo>=</mo><mn>1</mn><mo>-</mo>"
        "<mfrac><msub><mi>SS</mi><mi>res</mi></msub><msub><mi>SS</mi><mi>tot</mi></msub></mfrac></mrow>",
        "R^2 = 1 - SS_res/SS_tot",
    ),
    (
        "second-order Taylor expansion",
        "<mrow><mi>f</mi><mo>(</mo><mi>x</mi><mo>)</mo><mo>&approx;</mo><mi>f</mi><mo>(</mo><mi>a</mi><mo>)</mo><mo>+</mo>"
        "<mi>f</mi><mo>&#x2032;</mo><mo>(</mo><mi>a</mi><mo>)</mo><mo>(</mo><mi>x</mi><mo>-</mo><mi>a</mi><mo>)</mo><mo>+</mo>"
        "<mfrac><mn>1</mn><mn>2</mn></mfrac><mi>f</mi><mo>&#x2033;</mo><mo>(</mo><mi>a</mi><mo>)</mo><msup><mrow><mo>(</mo><mi>x</mi><mo>-</mo><mi>a</mi><mo>)</mo></mrow><mn>2</mn></msup></mrow>",
        "f(x) ~ f(a) + f'(a)(x-a) + 0.5 f''(a)(x-a)^2",
    ),
    (
        "quadratic formula",
        "<mrow><mi>x</mi><mo>=</mo><mfrac><mrow><mo>-</mo><mi>b</mi><mo>&plusmn;</mo><msqrt><mrow><msup><mi>b</mi><mn>2</mn></msup><mo>-</mo><mn>4</mn><mi>a</mi><mi>c</mi></mrow></msqrt></mrow><mrow><mn>2</mn><mi>a</mi></mrow></mfrac></mrow>",
        "x = (-b +- sqrt(b^2 - 4ac))/(2a)",
    ),
    (
        "harmonic mean",
        "<mrow><mi>H</mi><mo>=</mo><mfrac><mi>n</mi><mrow><munderover><mo>&sum;</mo><mrow><mi>i</mi><mo>=</mo><mn>1</mn></mrow><mi>n</mi></munderover><mfrac><mn>1</mn><msub><mi>x</mi><mi>i</mi></msub></mfrac></mrow></mfrac></mrow>",
        "H = n / sum(1/x_i)",
    ),
    (
        "conditional expectation identity",
        "<mrow><mi>E</mi><mo>[</mo><mi>X</mi><mo>]</mo><mo>=</mo><mi>E</mi><mo>[</mo><mi>E</mi><mo>[</mo><mi>X</mi><mo>|</mo><mi>Y</mi><mo>]</mo><mo>]</mo></mrow>",
        "E[X] = E[E[X|Y]]",
    ),
    (
        "temperature-scaled softmax",
        "<mrow><msub><mi>p</mi><mi>i</mi></msub><mo>=</mo>"
        "<mfrac><msup><mi>e</mi><mrow><msub><mi>z</mi><mi>i</mi></msub><mo>/</mo><mi>T</mi></mrow></msup>"
        "<mrow><munderover><mo>&sum;</mo><mrow><mi>j</mi><mo>=</mo><mn>1</mn></mrow><mi>K</mi></munderover>"
        "<msup><mi>e</mi><mrow><msub><mi>z</mi><mi>j</mi></msub><mo>/</mo><mi>T</mi></mrow></msup></mrow></mfrac></mrow>",
        "p_i = exp(z_i/T) / sum_j exp(z_j/T)",
    ),
    (
        "Adam first-moment update",
        "<mrow><msub><mi>m</mi><mi>t</mi></msub><mo>=</mo><msub><mi>&beta;</mi><mn>1</mn></msub><msub><mi>m</mi><mrow><mi>t</mi><mo>-</mo><mn>1</mn></mrow></msub>"
        "<mo>+</mo><mo>(</mo><mn>1</mn><mo>-</mo><msub><mi>&beta;</mi><mn>1</mn></msub><mo>)</mo><msub><mi>g</mi><mi>t</mi></msub></mrow>",
        "m_t = beta_1 m_{t-1} + (1-beta_1) g_t",
    ),
    (
        "Adam second-moment update",
        "<mrow><msub><mi>v</mi><mi>t</mi></msub><mo>=</mo><msub><mi>&beta;</mi><mn>2</mn></msub><msub><mi>v</mi><mrow><mi>t</mi><mo>-</mo><mn>1</mn></mrow></msub>"
        "<mo>+</mo><mo>(</mo><mn>1</mn><mo>-</mo><msub><mi>&beta;</mi><mn>2</mn></msub><mo>)</mo><msubsup><mi>g</mi><mi>t</mi><mn>2</mn></msubsup></mrow>",
        "v_t = beta_2 v_{t-1} + (1-beta_2) g_t^2",
    ),
    (
        "Huber loss quadratic branch",
        "<mrow><msub><mi>L</mi><mi>&delta;</mi></msub><mo>(</mo><mi>e</mi><mo>)</mo><mo>=</mo>"
        "<mfrac><mn>1</mn><mn>2</mn></mfrac><msup><mi>e</mi><mn>2</mn></msup></mrow>",
        "L_delta(e) = 0.5 e^2",
    ),
    (
        "Chebyshev inequality bound",
        "<mrow><mi>P</mi><mo>(</mo><mo>|</mo><mi>X</mi><mo>-</mo><mi>&mu;</mi><mo>|</mo><mo>&ge;</mo><mi>k</mi><mi>&sigma;</mi><mo>)</mo>"
        "<mo>&le;</mo><mfrac><mn>1</mn><msup><mi>k</mi><mn>2</mn></msup></mfrac></mrow>",
        "P(|X-mu| >= k*sigma) <= 1/k^2",
    ),
    (
        "Bayes odds update",
        "<mrow><mfrac><mrow><mi>P</mi><mo>(</mo><mi>H</mi><mo>|</mo><mi>E</mi><mo>)</mo></mrow><mrow><mi>P</mi><mo>(</mo><mo>&not;</mo><mi>H</mi><mo>|</mo><mi>E</mi><mo>)</mo></mrow></mfrac>"
        "<mo>=</mo><mfrac><mrow><mi>P</mi><mo>(</mo><mi>E</mi><mo>|</mo><mi>H</mi><mo>)</mo></mrow><mrow><mi>P</mi><mo>(</mo><mi>E</mi><mo>|</mo><mo>&not;</mo><mi>H</mi><mo>)</mo></mrow></mfrac>"
        "<mo>&middot;</mo><mfrac><mrow><mi>P</mi><mo>(</mo><mi>H</mi><mo>)</mo></mrow><mrow><mi>P</mi><mo>(</mo><mo>&not;</mo><mi>H</mi><mo>)</mo></mrow></mfrac></mrow>",
        "O(H|E) = LR * O(H)",
    ),
    (
        "Stirling factorial approximation",
        "<mrow><mi>n</mi><mo>!</mo><mo>&approx;</mo><msqrt><mrow><mn>2</mn><mi>&pi;</mi><mi>n</mi></mrow></msqrt>"
        "<msup><mrow><mo>(</mo><mfrac><mi>n</mi><mi>e</mi></mfrac><mo>)</mo></mrow><mi>n</mi></msup></mrow>",
        "n! ~ sqrt(2*pi*n) * (n/e)^n",
    ),
    (
        "geometric mean",
        "<mrow><mi>G</mi><mo>=</mo><msup><mrow><mo>(</mo><munderover><mo>&prod;</mo><mrow><mi>i</mi><mo>=</mo><mn>1</mn></mrow><mi>n</mi></munderover><msub><mi>x</mi><mi>i</mi></msub><mo>)</mo></mrow><mrow><mfrac><mn>1</mn><mi>n</mi></mfrac></mrow></msup></mrow>",
        "G = (prod x_i)^(1/n)",
    ),
    (
        "weighted arithmetic mean",
        "<mrow><msub><mover><mi>x</mi><mo>&#xAF;</mo></mover><mi>w</mi></msub><mo>=</mo>"
        "<mfrac><mrow><munderover><mo>&sum;</mo><mrow><mi>i</mi><mo>=</mo><mn>1</mn></mrow><mi>n</mi></munderover><msub><mi>w</mi><mi>i</mi></msub><msub><mi>x</mi><mi>i</mi></msub></mrow>"
        "<mrow><munderover><mo>&sum;</mo><mrow><mi>i</mi><mo>=</mo><mn>1</mn></mrow><mi>n</mi></munderover><msub><mi>w</mi><mi>i</mi></msub></mrow></mfrac></mrow>",
        "xbar_w = sum(w_i x_i) / sum(w_i)",
    ),
    (
        "Cauchy-Schwarz inequality",
        "<mrow><mo>|</mo><mi>u</mi><mo>&middot;</mo><mi>v</mi><msup><mo>|</mo><mn>2</mn></msup><mo>&le;</mo>"
        "<mo>(</mo><mi>u</mi><mo>&middot;</mo><mi>u</mi><mo>)</mo><mo>(</mo><mi>v</mi><mo>&middot;</mo><mi>v</mi><mo>)</mo></mrow>",
        "|u.v|^2 <= (u.u)(v.v)",
    ),
    (
        "Euclidean dot product",
        "<mrow><mi>u</mi><mo>&middot;</mo><mi>v</mi><mo>=</mo><munderover><mo>&sum;</mo><mrow><mi>i</mi><mo>=</mo><mn>1</mn></mrow><mi>n</mi></munderover><msub><mi>u</mi><mi>i</mi></msub><msub><mi>v</mi><mi>i</mi></msub></mrow>",
        "u.v = sum u_i v_i",
    ),
    (
        "Pearson correlation coefficient",
        "<mrow><mi>r</mi><mo>=</mo><mfrac><mrow><mi>Cov</mi><mo>(</mo><mi>X</mi><mo>,</mo><mi>Y</mi><mo>)</mo></mrow>"
        "<mrow><msub><mi>&sigma;</mi><mi>X</mi></msub><msub><mi>&sigma;</mi><mi>Y</mi></msub></mrow></mfrac></mrow>",
        "r = Cov(X,Y)/(sigma_X * sigma_Y)",
    ),
    (
        "Spearman rank correlation",
        "<mrow><mi>&rho;</mi><mo>=</mo><mn>1</mn><mo>-</mo><mfrac><mrow><mn>6</mn><munderover><mo>&sum;</mo><mrow><mi>i</mi><mo>=</mo><mn>1</mn></mrow><mi>n</mi></munderover><msubsup><mi>d</mi><mi>i</mi><mn>2</mn></msubsup></mrow>"
        "<mrow><mi>n</mi><mo>(</mo><msup><mi>n</mi><mn>2</mn></msup><mo>-</mo><mn>1</mn><mo>)</mo></mrow></mfrac></mrow>",
        "rho = 1 - 6*sum(d_i^2)/(n*(n^2-1))",
    ),
    (
        "chi-squared goodness of fit",
        "<mrow><msup><mi>&chi;</mi><mn>2</mn></msup><mo>=</mo><munderover><mo>&sum;</mo><mrow><mi>i</mi><mo>=</mo><mn>1</mn></mrow><mi>k</mi></munderover>"
        "<mfrac><msup><mrow><mo>(</mo><msub><mi>O</mi><mi>i</mi></msub><mo>-</mo><msub><mi>E</mi><mi>i</mi></msub><mo>)</mo></mrow><mn>2</mn></msup><msub><mi>E</mi><mi>i</mi></msub></mfrac></mrow>",
        "chi^2 = sum (O_i - E_i)^2 / E_i",
    ),
    (
        "logistic regression gradient",
        "<mrow><mo>&nabla;</mo><mi>L</mi><mo>=</mo><mfrac><mn>1</mn><mi>n</mi></mfrac><munderover><mo>&sum;</mo><mrow><mi>i</mi><mo>=</mo><mn>1</mn></mrow><mi>n</mi></munderover>"
        "<mo>(</mo><msub><mi>p</mi><mi>i</mi></msub><mo>-</mo><msub><mi>y</mi><mi>i</mi></msub><mo>)</mo><msub><mi>x</mi><mi>i</mi></msub></mrow>",
        "grad L = (1/n) sum (p_i - y_i) x_i",
    ),
    (
        "L2 Euclidean vector norm",
        "<mrow><msub><mrow><mo>&Vert;</mo><mi>x</mi><mo>&Vert;</mo></mrow><mn>2</mn></msub><mo>=</mo>"
        "<msqrt><mrow><munderover><mo>&sum;</mo><mrow><mi>i</mi><mo>=</mo><mn>1</mn></mrow><mi>n</mi></munderover><msubsup><mi>x</mi><mi>i</mi><mn>2</mn></msubsup></mrow></msqrt></mrow>",
        "||x||_2 = sqrt(sum x_i^2)",
    ),
    (
        "L1 Manhattan vector norm",
        "<mrow><msub><mrow><mo>&Vert;</mo><mi>x</mi><mo>&Vert;</mo></mrow><mn>1</mn></msub><mo>=</mo>"
        "<munderover><mo>&sum;</mo><mrow><mi>i</mi><mo>=</mo><mn>1</mn></mrow><mi>n</mi></munderover><mo>|</mo><msub><mi>x</mi><mi>i</mi></msub><mo>|</mo></mrow>",
        "||x||_1 = sum |x_i|",
    ),
    (
        "Mahalanobis distance",
        "<mrow><msub><mi>D</mi><mi>M</mi></msub><mo>(</mo><mi>x</mi><mo>)</mo><mo>=</mo>"
        "<msqrt><mrow><msup><mrow><mo>(</mo><mi>x</mi><mo>-</mo><mi>&mu;</mi><mo>)</mo></mrow><mi>T</mi></msup>"
        "<msup><mi>&Sigma;</mi><mrow><mo>-</mo><mn>1</mn></mrow></msup><mo>(</mo><mi>x</mi><mo>-</mo><mi>&mu;</mi><mo>)</mo></mrow></msqrt></mrow>",
        "D_M(x) = sqrt((x-mu)^T Sigma^-1 (x-mu))",
    ),
    (
        "Black-Scholes d1 parameter",
        "<mrow><msub><mi>d</mi><mn>1</mn></msub><mo>=</mo>"
        "<mfrac><mrow><mi>log</mi><mo>(</mo><mi>S</mi><mo>/</mo><mi>K</mi><mo>)</mo><mo>+</mo><mo>(</mo><mi>r</mi><mo>+</mo><mfrac><mn>1</mn><mn>2</mn></mfrac><msup><mi>&sigma;</mi><mn>2</mn></msup><mo>)</mo><mi>T</mi></mrow>"
        "<mrow><mi>&sigma;</mi><msqrt><mi>T</mi></msqrt></mrow></mfrac></mrow>",
        "d_1 = (log(S/K) + (r + 0.5*sigma^2)*T)/(sigma*sqrt(T))",
    ),
    (
        "Gordon dividend growth model",
        "<mrow><msub><mi>P</mi><mn>0</mn></msub><mo>=</mo><mfrac><msub><mi>D</mi><mn>1</mn></msub><mrow><mi>r</mi><mo>-</mo><mi>g</mi></mrow></mfrac></mrow>",
        "P_0 = D_1 / (r - g)",
    ),
    (
        "compound annual growth rate",
        "<mrow><mi>CAGR</mi><mo>=</mo><msup><mrow><mo>(</mo><mfrac><msub><mi>V</mi><mi>end</mi></msub><msub><mi>V</mi><mi>start</mi></msub></mfrac><mo>)</mo></mrow><mrow><mfrac><mn>1</mn><mi>n</mi></mfrac></mrow></msup><mo>-</mo><mn>1</mn></mrow>",
        "CAGR = (V_end / V_start)^(1/n) - 1",
    ),
    (
        "net present value",
        "<mrow><mi>NPV</mi><mo>=</mo><munderover><mo>&sum;</mo><mrow><mi>t</mi><mo>=</mo><mn>0</mn></mrow><mi>T</mi></munderover>"
        "<mfrac><msub><mi>C</mi><mi>t</mi></msub><msup><mrow><mo>(</mo><mn>1</mn><mo>+</mo><mi>r</mi><mo>)</mo></mrow><mi>t</mi></msup></mfrac></mrow>",
        "NPV = sum_{t=0}^T C_t / (1+r)^t",
    ),
    (
        "beta-binomial expected count",
        "<mrow><mi>E</mi><mo>[</mo><mi>X</mi><mo>]</mo><mo>=</mo><mfrac><mrow><mi>n</mi><mi>&alpha;</mi></mrow><mrow><mi>&alpha;</mi><mo>+</mo><mi>&beta;</mi></mrow></mfrac></mrow>",
        "E[X] = n*alpha / (alpha + beta)",
    ),
    (
        "log-normal expected value",
        "<mrow><mi>E</mi><mo>[</mo><mi>X</mi><mo>]</mo><mo>=</mo><msup><mi>e</mi><mrow><mi>&mu;</mi><mo>+</mo><mfrac><mn>1</mn><mn>2</mn></mfrac><msup><mi>&sigma;</mi><mn>2</mn></msup></mrow></msup></mrow>",
        "E[X] = exp(mu + 0.5*sigma^2)",
    ),
    (
        "Arrhenius reaction rate",
        "<mrow><mi>k</mi><mo>=</mo><mi>A</mi><msup><mi>e</mi><mrow><mo>-</mo><mfrac><msub><mi>E</mi><mi>a</mi></msub><mrow><mi>R</mi><mi>T</mi></mrow></mfrac></mrow></msup></mrow>",
        "k = A * exp(-E_a / (R*T))",
    ),
    (
        "Beer-Lambert absorbance law",
        "<mrow><mi>A</mi><mo>=</mo><mi>&epsilon;</mi><mi>b</mi><mi>c</mi></mrow>",
        "A = epsilon * b * c",
    ),
    (
        "Nernst electrochemical potential",
        "<mrow><mi>E</mi><mo>=</mo><msub><mi>E</mi><mn>0</mn></msub><mo>-</mo><mfrac><mrow><mi>R</mi><mi>T</mi></mrow><mrow><mi>n</mi><mi>F</mi></mrow></mfrac><mi>log</mi><mi>Q</mi></mrow>",
        "E = E_0 - (R*T)/(n*F) * log(Q)",
    ),
    (
        "Snell refraction law",
        "<mrow><msub><mi>n</mi><mn>1</mn></msub><mi>sin</mi><msub><mi>&theta;</mi><mn>1</mn></msub><mo>=</mo><msub><mi>n</mi><mn>2</mn></msub><mi>sin</mi><msub><mi>&theta;</mi><mn>2</mn></msub></mrow>",
        "n_1 sin(theta_1) = n_2 sin(theta_2)",
    ),
    (
        "relativistic Lorentz factor",
        "<mrow><mi>&gamma;</mi><mo>=</mo><mfrac><mn>1</mn><msqrt><mrow><mn>1</mn><mo>-</mo><mfrac><msup><mi>v</mi><mn>2</mn></msup><msup><mi>c</mi><mn>2</mn></msup></mfrac></mrow></msqrt></mfrac></mrow>",
        "gamma = 1 / sqrt(1 - v^2/c^2)",
    ),
    (
        "Planck photon energy",
        "<mrow><mi>E</mi><mo>=</mo><mfrac><mrow><mi>h</mi><mi>c</mi></mrow><mi>&lambda;</mi></mfrac></mrow>",
        "E = h*c / lambda",
    ),
)

_MATHML_EQUATIONS: tuple[tuple[str, str], ...] = (
    (
        "scaled dot-product attention",
        "<mrow><mi>Attention</mi><mo>(</mo><mi>Q</mi><mo>,</mo><mi>K</mi><mo>,</mo><mi>V</mi><mo>)</mo><mo>=</mo>"
        "<mi>softmax</mi><mo>(</mo><mfrac><mrow><mi>Q</mi><msup><mi>K</mi><mi>T</mi></msup></mrow>"
        "<msqrt><msub><mi>d</mi><mi>k</mi></msub></msqrt></mfrac><mo>)</mo><mi>V</mi></mrow>",
    ),
    (
        "matrix trace",
        "<mrow><mi>tr</mi><mo>(</mo><mi>A</mi><mo>)</mo><mo>=</mo><munderover><mo>&sum;</mo><mrow><mi>i</mi><mo>=</mo><mn>1</mn></mrow><mi>n</mi></munderover><msub><mi>a</mi><mrow><mi>i</mi><mi>i</mi></mrow></msub></mrow>",
    ),
    (
        "ridge regression loss",
        "<mrow><mi>L</mi><mo>(</mo><mi>w</mi><mo>)</mo><mo>=</mo><mfrac><mn>1</mn><mi>n</mi></mfrac>"
        "<munderover><mo>&sum;</mo><mrow><mi>i</mi><mo>=</mo><mn>1</mn></mrow><mi>n</mi></munderover>"
        "<msup><mrow><mo>(</mo><msub><mi>y</mi><mi>i</mi></msub><mo>-</mo><msup><mi>w</mi><mi>T</mi></msup><msub><mi>x</mi><mi>i</mi></msub><mo>)</mo></mrow><mn>2</mn></msup>"
        "<mo>+</mo><mi>&lambda;</mi><msup><mrow><mo>&Vert;</mo><mi>w</mi><mo>&Vert;</mo></mrow><mn>2</mn></msup></mrow>",
    ),
    (
        "kinetic energy",
        "<mrow><msub><mi>E</mi><mi>k</mi></msub><mo>=</mo><mfrac><mn>1</mn><mn>2</mn></mfrac><mi>m</mi><msup><mi>v</mi><mn>2</mn></msup></mrow>",
    ),
    (
        "ideal gas law",
        "<mrow><mi>P</mi><mi>V</mi><mo>=</mo><mi>n</mi><mi>R</mi><mi>T</mi></mrow>",
    ),
    (
        "Newton's second law of motion",
        "<mrow><mi>F</mi><mo>=</mo><mi>m</mi><mi>a</mi></mrow>",
    ),
    (
        "Ohm's law",
        "<mrow><mi>V</mi><mo>=</mo><mi>I</mi><mi>R</mi></mrow>",
    ),
    (
        "compound interest balance",
        "<mrow><mi>A</mi><mo>=</mo><mi>P</mi><msup><mrow><mo>(</mo><mn>1</mn><mo>+</mo><mfrac><mi>r</mi><mi>n</mi></mfrac><mo>)</mo></mrow><mrow><mi>n</mi><mi>t</mi></mrow></msup></mrow>",
    ),
    (
        "Sharpe ratio",
        "<mrow><mi>S</mi><mo>=</mo><mfrac><mrow><msub><mi>R</mi><mi>p</mi></msub><mo>-</mo><msub><mi>R</mi><mi>f</mi></msub></mrow><msub><mi>&sigma;</mi><mi>p</mi></msub></mfrac></mrow>",
    ),
    (
        "capital asset pricing model",
        "<mrow><mi>E</mi><mo>(</mo><msub><mi>R</mi><mi>i</mi></msub><mo>)</mo><mo>=</mo><msub><mi>R</mi><mi>f</mi></msub><mo>+</mo><msub><mi>&beta;</mi><mi>i</mi></msub><mo>(</mo><mi>E</mi><mo>(</mo><msub><mi>R</mi><mi>m</mi></msub><mo>)</mo><mo>-</mo><msub><mi>R</mi><mi>f</mi></msub><mo>)</mo></mrow>",
    ),
    (
        "discounted present value",
        "<mrow><mi>PV</mi><mo>=</mo><mfrac><mi>C</mi><msup><mrow><mo>(</mo><mn>1</mn><mo>+</mo><mi>r</mi><mo>)</mo></mrow><mi>t</mi></msup></mfrac></mrow>",
    ),
    (
        "F1 harmonic score",
        "<mrow><msub><mi>F</mi><mn>1</mn></msub><mo>=</mo><mfrac><mrow><mn>2</mn><mi>P</mi><mi>R</mi></mrow><mrow><mi>P</mi><mo>+</mo><mi>R</mi></mrow></mfrac></mrow>",
    ),
    (
        "classification precision",
        "<mrow><mi>Precision</mi><mo>=</mo><mfrac><mi>TP</mi><mrow><mi>TP</mi><mo>+</mo><mi>FP</mi></mrow></mfrac></mrow>",
    ),
    (
        "classification recall",
        "<mrow><mi>Recall</mi><mo>=</mo><mfrac><mi>TP</mi><mrow><mi>TP</mi><mo>+</mo><mi>FN</mi></mrow></mfrac></mrow>",
    ),
    (
        "Shannon entropy",
        "<mrow><mi>H</mi><mo>(</mo><mi>X</mi><mo>)</mo><mo>=</mo><mo>-</mo><munderover><mo>&sum;</mo><mrow><mi>i</mi><mo>=</mo><mn>1</mn></mrow><mi>n</mi></munderover><msub><mi>p</mi><mi>i</mi></msub><msub><mi>log</mi><mn>2</mn></msub><msub><mi>p</mi><mi>i</mi></msub></mrow>",
    ),
    (
        "Gini impurity",
        "<mrow><mi>G</mi><mo>=</mo><mn>1</mn><mo>-</mo><munderover><mo>&sum;</mo><mrow><mi>i</mi><mo>=</mo><mn>1</mn></mrow><mi>k</mi></munderover><msubsup><mi>p</mi><mi>i</mi><mn>2</mn></msubsup></mrow>",
    ),
    (
        "Coulomb electrostatic force",
        "<mrow><mi>F</mi><mo>=</mo><msub><mi>k</mi><mi>e</mi></msub><mfrac><mrow><msub><mi>q</mi><mn>1</mn></msub><msub><mi>q</mi><mn>2</mn></msub></mrow><msup><mi>r</mi><mn>2</mn></msup></mfrac></mrow>",
    ),
    (
        "two-by-two matrix determinant",
        "<mrow><mi>det</mi><mo>(</mo><mi>A</mi><mo>)</mo><mo>=</mo><mi>a</mi><mi>d</mi><mo>-</mo><mi>b</mi><mi>c</mi></mrow>",
    ),
    (
        "euclidean distance",
        "<mrow><mi>d</mi><mo>=</mo><msqrt><mrow><msup><mrow><mo>(</mo><msub><mi>x</mi><mn>2</mn></msub><mo>-</mo><msub><mi>x</mi><mn>1</mn></msub><mo>)</mo></mrow><mn>2</mn></msup><mo>+</mo><msup><mrow><mo>(</mo><msub><mi>y</mi><mn>2</mn></msub><mo>-</mo><msub><mi>y</mi><mn>1</mn></msub><mo>)</mo></mrow><mn>2</mn></msup></mrow></msqrt></mrow>",
    ),
    (
        "Stefan-Boltzmann radiation law",
        "<mrow><mi>P</mi><mo>=</mo><mi>&sigma;</mi><mi>A</mi><msup><mi>T</mi><mn>4</mn></msup></mrow>",
    ),
    (
        "logistic log-odds",
        "<mrow><mi>log</mi><mfrac><mi>p</mi><mrow><mn>1</mn><mo>-</mo><mi>p</mi></mrow></mfrac><mo>=</mo><msub><mi>&beta;</mi><mn>0</mn></msub><mo>+</mo><msub><mi>&beta;</mi><mn>1</mn></msub><mi>x</mi></mrow>",
    ),
    (
        "thin lens focal length",
        "<mrow><mfrac><mn>1</mn><mi>f</mi></mfrac><mo>=</mo><mfrac><mn>1</mn><msub><mi>d</mi><mi>o</mi></msub></mfrac><mo>+</mo><mfrac><mn>1</mn><msub><mi>d</mi><mi>i</mi></msub></mfrac></mrow>",
    ),
    (
        "universal gravitational force",
        "<mrow><mi>F</mi><mo>=</mo><mi>G</mi><mfrac><mrow><msub><mi>m</mi><mn>1</mn></msub><msub><mi>m</mi><mn>2</mn></msub></mrow><msup><mi>r</mi><mn>2</mn></msup></mfrac></mrow>",
    ),
    (
        "centripetal acceleration",
        "<mrow><msub><mi>a</mi><mi>c</mi></msub><mo>=</mo><mfrac><msup><mi>v</mi><mn>2</mn></msup><mi>r</mi></mfrac></mrow>",
    ),
    (
        "Hooke's spring force law",
        "<mrow><mi>F</mi><mo>=</mo><mo>-</mo><mi>k</mi><mi>x</mi></mrow>",
    ),
    (
        "harmonic wave speed",
        "<mrow><mi>v</mi><mo>=</mo><mi>f</mi><mi>&lambda;</mi></mrow>",
    ),
    (
        "RC circuit time constant",
        "<mrow><mi>&tau;</mi><mo>=</mo><mi>R</mi><mi>C</mi></mrow>",
    ),
    (
        "electrical power dissipation",
        "<mrow><mi>P</mi><mo>=</mo><msup><mi>I</mi><mn>2</mn></msup><mi>R</mi></mrow>",
    ),
    (
        "Bernoulli fluid pressure sum",
        "<mrow><mi>P</mi><mo>+</mo><mfrac><mn>1</mn><mn>2</mn></mfrac><mi>&rho;</mi><msup><mi>v</mi><mn>2</mn></msup><mo>+</mo><mi>&rho;</mi><mi>g</mi><mi>h</mi><mo>=</mo><mi>C</mi></mrow>",
    ),
    (
        "ideal Carnot efficiency",
        "<mrow><mi>&eta;</mi><mo>=</mo><mn>1</mn><mo>-</mo><mfrac><msub><mi>T</mi><mi>c</mi></msub><msub><mi>T</mi><mi>h</mi></msub></mfrac></mrow>",
    ),
    (
        "exponential half-life decay",
        "<mrow><mi>N</mi><mo>(</mo><mi>t</mi><mo>)</mo><mo>=</mo><msub><mi>N</mi><mn>0</mn></msub><msup><mrow><mo>(</mo><mfrac><mn>1</mn><mn>2</mn></mfrac><mo>)</mo></mrow><mrow><mi>t</mi><mo>/</mo><msub><mi>t</mi><mrow><mn>1</mn><mo>/</mo><mn>2</mn></mrow></msub></mrow></msup></mrow>",
    ),
    (
        "solution pH definition",
        "<mrow><mi>pH</mi><mo>=</mo><mo>-</mo><msub><mi>log</mi><mn>10</mn></msub><mo>[</mo><msup><mi>H</mi><mo>+</mo></msup><mo>]</mo></mrow>",
    ),
    (
        "Henderson-Hasselbalch buffer equation",
        "<mrow><mi>pH</mi><mo>=</mo><mi>p</mi><msub><mi>K</mi><mi>a</mi></msub><mo>+</mo><msub><mi>log</mi><mn>10</mn></msub><mfrac><mrow><mo>[</mo><msup><mi>A</mi><mo>-</mo></msup><mo>]</mo></mrow><mrow><mo>[</mo><mi>HA</mi><mo>]</mo></mrow></mfrac></mrow>",
    ),
    (
        "Michaelis-Menten enzyme velocity",
        "<mrow><mi>v</mi><mo>=</mo><mfrac><mrow><msub><mi>V</mi><mi>max</mi></msub><mo>[</mo><mi>S</mi><mo>]</mo></mrow><mrow><msub><mi>K</mi><mi>m</mi></msub><mo>+</mo><mo>[</mo><mi>S</mi><mo>]</mo></mrow></mfrac></mrow>",
    ),
    (
        "logistic population growth rate",
        "<mrow><mfrac><mrow><mi>d</mi><mi>P</mi></mrow><mrow><mi>d</mi><mi>t</mi></mrow></mfrac><mo>=</mo><mi>r</mi><mi>P</mi><mo>(</mo><mn>1</mn><mo>-</mo><mfrac><mi>P</mi><mi>K</mi></mfrac><mo>)</mo></mrow>",
    ),
    (
        "Euler's complex exponential",
        "<mrow><msup><mi>e</mi><mrow><mi>i</mi><mi>&theta;</mi></mrow></msup><mo>=</mo><mi>cos</mi><mi>&theta;</mi><mo>+</mo><mi>i</mi><mi>sin</mi><mi>&theta;</mi></mrow>",
    ),
    (
        "law of cosines",
        "<mrow><msup><mi>c</mi><mn>2</mn></msup><mo>=</mo><msup><mi>a</mi><mn>2</mn></msup><mo>+</mo><msup><mi>b</mi><mn>2</mn></msup><mo>-</mo><mn>2</mn><mi>a</mi><mi>b</mi><mi>cos</mi><mi>&gamma;</mi></mrow>",
    ),
    (
        "binomial coefficient",
        "<mrow><mi>C</mi><mo>(</mo><mi>n</mi><mo>,</mo><mi>k</mi><mo>)</mo><mo>=</mo><mfrac><mrow><mi>n</mi><mo>!</mo></mrow><mrow><mi>k</mi><mo>!</mo><mo>(</mo><mi>n</mi><mo>-</mo><mi>k</mi><mo>)</mo><mo>!</mo></mrow></mfrac></mrow>",
    ),
    (
        "arithmetic series sum",
        "<mrow><msub><mi>S</mi><mi>n</mi></msub><mo>=</mo><mfrac><mi>n</mi><mn>2</mn></mfrac><mo>(</mo><msub><mi>a</mi><mn>1</mn></msub><mo>+</mo><msub><mi>a</mi><mi>n</mi></msub><mo>)</mo></mrow>",
    ),
    (
        "three-dimensional Euclidean distance",
        "<mrow><mi>d</mi><mo>=</mo><msqrt><mrow><msup><mrow><mo>(</mo><msub><mi>x</mi><mn>2</mn></msub><mo>-</mo><msub><mi>x</mi><mn>1</mn></msub><mo>)</mo></mrow><mn>2</mn></msup><mo>+</mo><msup><mrow><mo>(</mo><msub><mi>y</mi><mn>2</mn></msub><mo>-</mo><msub><mi>y</mi><mn>1</mn></msub><mo>)</mo></mrow><mn>2</mn></msup><mo>+</mo><msup><mrow><mo>(</mo><msub><mi>z</mi><mn>2</mn></msub><mo>-</mo><msub><mi>z</mi><mn>1</mn></msub><mo>)</mo></mrow><mn>2</mn></msup></mrow></msqrt></mrow>",
    ),
    (
        "triangle area formula",
        "<mrow><mi>A</mi><mo>=</mo><mfrac><mn>1</mn><mn>2</mn></mfrac><mi>b</mi><mi>h</mi></mrow>",
    ),
    (
        "sphere volume formula",
        "<mrow><mi>V</mi><mo>=</mo><mfrac><mn>4</mn><mn>3</mn></mfrac><mi>&pi;</mi><msup><mi>r</mi><mn>3</mn></msup></mrow>",
    ),
    (
        "cylinder total surface area",
        "<mrow><mi>A</mi><mo>=</mo><mn>2</mn><mi>&pi;</mi><mi>r</mi><mi>h</mi><mo>+</mo><mn>2</mn><mi>&pi;</mi><msup><mi>r</mi><mn>2</mn></msup></mrow>",
    ),
    (
        "level annuity payment",
        "<mrow><mi>PMT</mi><mo>=</mo><mfrac><mrow><mi>P</mi><mi>r</mi></mrow><mrow><mn>1</mn><mo>-</mo><msup><mrow><mo>(</mo><mn>1</mn><mo>+</mo><mi>r</mi><mo>)</mo></mrow><mrow><mo>-</mo><mi>n</mi></mrow></msup></mrow></mfrac></mrow>",
    ),
    (
        "Doppler observed frequency",
        "<mrow><msub><mi>f</mi><mi>o</mi></msub><mo>=</mo><msub><mi>f</mi><mi>s</mi></msub><mfrac><mrow><mi>v</mi><mo>+</mo><msub><mi>v</mi><mi>o</mi></msub></mrow><mrow><mi>v</mi><mo>-</mo><msub><mi>v</mi><mi>s</mi></msub></mrow></mfrac></mrow>",
    ),
    (
        "mutual information",
        "<mrow><mi>I</mi><mo>(</mo><mi>X</mi><mo>;</mo><mi>Y</mi><mo>)</mo><mo>=</mo><mi>H</mi><mo>(</mo><mi>X</mi><mo>)</mo><mo>-</mo><mi>H</mi><mo>(</mo><mi>X</mi><mo>|</mo><mi>Y</mi><mo>)</mo></mrow>",
    ),
    (
        "F-beta classification score",
        "<mrow><msub><mi>F</mi><mi>&beta;</mi></msub><mo>=</mo><mo>(</mo><mn>1</mn><mo>+</mo><msup><mi>&beta;</mi><mn>2</mn></msup><mo>)</mo><mfrac><mrow><mi>P</mi><mi>R</mi></mrow><mrow><msup><mi>&beta;</mi><mn>2</mn></msup><mi>P</mi><mo>+</mo><mi>R</mi></mrow></mfrac></mrow>",
    ),
    (
        "classification specificity",
        "<mrow><mi>Specificity</mi><mo>=</mo><mfrac><mi>TN</mi><mrow><mi>TN</mi><mo>+</mo><mi>FP</mi></mrow></mfrac></mrow>",
    ),
    (
        "balanced accuracy",
        "<mrow><mi>BA</mi><mo>=</mo><mfrac><mn>1</mn><mn>2</mn></mfrac><mo>(</mo><mfrac><mi>TP</mi><mrow><mi>TP</mi><mo>+</mo><mi>FN</mi></mrow></mfrac><mo>+</mo><mfrac><mi>TN</mi><mrow><mi>TN</mi><mo>+</mo><mi>FP</mi></mrow></mfrac><mo>)</mo></mrow>",
    ),
    (
        "Dice similarity coefficient",
        "<mrow><mi>DSC</mi><mo>=</mo><mfrac><mrow><mn>2</mn><mi>TP</mi></mrow><mrow><mn>2</mn><mi>TP</mi><mo>+</mo><mi>FP</mi><mo>+</mo><mi>FN</mi></mrow></mfrac></mrow>",
    ),
)


def _gen_parametric_katex(rng: random.Random) -> tuple[str, str, str]:
    """Generate a parameterized equation tuple (label, mathml_inner, plain_fallback)."""
    pattern = rng.choice(("weighted_linear", "power_law", "damped_exp", "definite_sum", "ratio_eff", "affine"))
    if pattern == "weighted_linear":
        var_y = rng.choice(("y", "z", "s"))
        a = round(rng.uniform(0.5, 9.5), 1)
        b = round(rng.uniform(0.2, 6.8), 1)
        c = round(rng.uniform(1.0, 15.0), 1)
        return (
            "weighted linear forecast",
            f"<mrow><mi>{var_y}</mi><mo>=</mo><mn>{a}</mn><msub><mi>x</mi><mn>1</mn></msub>"
            f"<mo>+</mo><mn>{b}</mn><msub><mi>x</mi><mn>2</mn></msub><mo>-</mo><mn>{c}</mn></mrow>",
            f"{var_y} = {a}*x_1 + {b}*x_2 - {c}",
        )
    if pattern == "power_law":
        coeff = rng.randint(2, 12)
        exp_n = rng.choice((2, 3, 4))
        denom = rng.randint(2, 9)
        return (
            "power-law scaling relation",
            f"<mrow><mi>T</mi><mo>(</mo><mi>n</mi><mo>)</mo><mo>=</mo>"
            f"<mfrac><mrow><mn>{coeff}</mn><msup><mi>n</mi><mn>{exp_n}</mn></msup></mrow><mn>{denom}</mn></mfrac></mrow>",
            f"T(n) = {coeff}*n^{exp_n}/{denom}",
        )
    if pattern == "damped_exp":
        amp = rng.randint(10, 95)
        rate = round(rng.uniform(0.05, 0.85), 2)
        return (
            "damped exponential decay",
            f"<mrow><mi>y</mi><mo>(</mo><mi>t</mi><mo>)</mo><mo>=</mo><mn>{amp}</mn>"
            f"<msup><mi>e</mi><mrow><mo>-</mo><mn>{rate}</mn><mi>t</mi></mrow></msup></mrow>",
            f"y(t) = {amp}*exp(-{rate}*t)",
        )
    if pattern == "definite_sum":
        lo = rng.choice((0, 1, 2))
        hi = rng.choice((5, 8, 10, 12, 20))
        coeff = rng.randint(2, 7)
        return (
            "finite weighted sum",
            f"<mrow><mi>S</mi><mo>=</mo><munderover><mo>&sum;</mo><mrow><mi>i</mi><mo>=</mo><mn>{lo}</mn></mrow>"
            f"<mn>{hi}</mn></munderover><mn>{coeff}</mn><msubsup><mi>x</mi><mi>i</mi><mn>2</mn></msubsup></mrow>",
            f"S = sum_{{i={lo}}}^{{{hi}}} {coeff}*x_i^2",
        )
    if pattern == "ratio_eff":
        k_num = rng.randint(1, 5)
        offset = rng.randint(2, 15)
        return (
            "rational throughput efficiency",
            f"<mrow><mi>E</mi><mo>(</mo><mi>u</mi><mo>)</mo><mo>=</mo>"
            f"<mfrac><mrow><mn>{k_num}</mn><mi>u</mi></mrow><mrow><mi>u</mi><mo>+</mo><mn>{offset}</mn></mrow></mfrac></mrow>",
            f"E(u) = {k_num}*u / (u + {offset})",
        )
    slope = round(rng.uniform(0.4, 4.9), 2)
    bias = round(rng.uniform(1.5, 24.5), 1)
    return (
        "calibrated affine transform",
        f"<mrow><mover><mi>y</mi><mo>^</mo></mover><mo>=</mo><mn>{slope}</mn><mi>x</mi><mo>+</mo><mn>{bias}</mn></mrow>",
        f"yhat = {slope}*x + {bias}",
    )


def _gen_parametric_mathml(rng: random.Random) -> tuple[str, str]:
    """Generate a parameterized native MathML tuple (label, mathml_inner)."""
    pattern = rng.choice(("weighted_linear", "power_law", "damped_exp", "definite_sum", "ratio_eff", "quadratic"))
    if pattern == "weighted_linear":
        w1 = round(rng.uniform(0.3, 5.5), 2)
        w2 = round(rng.uniform(0.4, 4.2), 2)
        return (
            "blended cost index",
            f"<mrow><mi>C</mi><mo>=</mo><mn>{w1}</mn><mi>a</mi><mo>+</mo><mn>{w2}</mn><mi>b</mi></mrow>",
        )
    if pattern == "power_law":
        base_c = rng.randint(3, 18)
        exp_k = rng.choice((2, 3))
        return (
            "scaled energy demand",
            f"<mrow><mi>P</mi><mo>=</mo><mn>{base_c}</mn><msup><mi>r</mi><mn>{exp_k}</mn></msup></mrow>",
        )
    if pattern == "damped_exp":
        init_v = rng.randint(50, 250)
        tau = rng.randint(4, 30)
        return (
            "exponential cooling curve",
            f"<mrow><mi>T</mi><mo>(</mo><mi>t</mi><mo>)</mo><mo>=</mo><mn>{init_v}</mn>"
            f"<msup><mi>e</mi><mrow><mo>-</mo><mi>t</mi><mo>/</mo><mn>{tau}</mn></mrow></msup></mrow>",
        )
    if pattern == "definite_sum":
        lo = rng.choice((1, 2))
        hi = rng.choice((6, 10, 15, 24))
        return (
            "indexed cumulative total",
            f"<mrow><mi>Q</mi><mo>=</mo><munderover><mo>&sum;</mo><mrow><mi>k</mi><mo>=</mo><mn>{lo}</mn></mrow>"
            f"<mn>{hi}</mn></munderover><mfrac><msub><mi>a</mi><mi>k</mi></msub><mi>k</mi></mfrac></mrow>",
        )
    if pattern == "ratio_eff":
        alpha = rng.randint(2, 9)
        beta = rng.randint(3, 14)
        return (
            "normalized response gain",
            f"<mrow><mi>G</mi><mo>=</mo><mfrac><mn>{alpha}</mn><mrow><mn>{beta}</mn><mo>+</mo><msqrt><mi>n</mi></msqrt></mrow></mfrac></mrow>",
        )
    a = rng.randint(2, 6)
    b = rng.randint(1, 9)
    c = rng.randint(2, 12)
    return (
        "quadratic cost curve",
        f"<mrow><mi>f</mi><mo>(</mo><mi>x</mi><mo>)</mo><mo>=</mo><mn>{a}</mn><msup><mi>x</mi><mn>2</mn></msup>"
        f"<mo>-</mo><mn>{b}</mn><mi>x</mi><mo>+</mo><mn>{c}</mn></mrow>",
    )


def _gen_saas_pricing(rng: random.Random, idx: int) -> str:
    org = rng.choice(_ORGS)
    prod = rng.choice(_PRODUCTS)
    cur_code, cur_sym, _ = rng.choice(_CURRENCIES)
    billing = rng.choice(("billed annually", "billed monthly"))
    growth = rng.choice((19, 24, 29, 39, 49, 59))
    scale = rng.choice((99, 129, 149, 179, 199, 249))
    seats = [rng.choice((1, 2, 3)), rng.choice((5, 10, 12)), rng.choice((25, 50, 75))]
    calls = [rng.choice((25000, 50000, 75000)), rng.choice((500000, 1000000)), rng.choice((10000000, 15000000, 20000000))]
    sla = rng.choice(("99.9%", "99.95%", "99.99%"))
    tier_names = rng.choice(
        (
            ("Starter", "Growth", "Scale", "Enterprise"),
            ("Free", "Team", "Business", "Enterprise"),
            ("Hobby", "Pro", "Studio", "Dedicated"),
        )
    )
    body = (
        f"    <h1>{org} {prod} Pricing Plans</h1>\n"
        f"    <p>{_pick_intro(rng, f'{org} subscription tiers')}</p>\n"
        f"    <table>\n"
        f"      <caption>Monthly subscription tiers ({cur_code}, {billing})</caption>\n"
        f"      <thead><tr><th>Feature</th><th>{tier_names[0]}</th><th>{tier_names[1]}</th><th>{tier_names[2]}</th><th>{tier_names[3]}</th></tr></thead>\n"
        f"      <tbody>\n"
        f"        <tr><td>Monthly base price</td><td>{cur_sym}0</td><td>{cur_sym}{growth}/mo</td><td>{cur_sym}{scale}/mo</td><td>Custom</td></tr>\n"
        f"        <tr><td>Included seats</td><td>{seats[0]}</td><td>{seats[1]}</td><td>{seats[2]}</td><td>Unlimited</td></tr>\n"
        f"        <tr><td>Monthly API calls</td><td>{calls[0]:,}</td><td>{calls[1]:,}</td><td>{calls[2]:,}</td><td>Dedicated</td></tr>\n"
        f"        <tr><td>Audit log retention<sup>1</sup></td><td>—</td><td>30 days</td><td>1 year</td><td>7 years</td></tr>\n"
        f"        <tr><td>SSO / SAML 2.0</td><td>—</td><td>—</td><td>&#10003;</td><td>&#10003;</td></tr>\n"
        f"        <tr><td>{sla} uptime SLA</td><td>—</td><td>—</td><td>—</td><td>&#10003;</td></tr>\n"
        f"      </tbody>\n"
        f"    </table>\n"
        f"    <p>{_pick_outro(rng, org)}</p>"
    )
    return _wrap_doc(f"{org} {prod} Pricing {idx}", body)


def _gen_financial_statement(rng: random.Random, idx: int) -> str:
    org = rng.choice(_ORGS)
    cur_code, cur_sym, _ = rng.choice(_CURRENCIES)
    scale_label = rng.choice(("in millions", "in thousands"))
    year = rng.choice((2024, 2025, 2026))
    fy_short = year % 100
    base_sub = round(rng.uniform(45.0, 180.0), 1)
    q_sub = [round(base_sub * (1 + 0.08 * k + rng.uniform(-0.02, 0.03)), 1) for k in range(4)]
    q_svc = [round(rng.uniform(6.0, 24.0), 1) for _ in range(4)]
    q_tot = [round(q_sub[k] + q_svc[k], 1) for k in range(4)]
    gm = [round(rng.uniform(68.0, 79.5), 1) for _ in range(4)]
    gm_bps = rng.randint(80, 280)
    op_inc = [round(rng.uniform(-18.0, -4.0), 1), round(rng.uniform(-9.0, 2.0), 1), round(rng.uniform(3.0, 14.0), 1), round(rng.uniform(12.0, 28.0), 1)]
    yoy_sub = round(rng.uniform(14.0, 39.0), 1)
    yoy_svc = round(rng.uniform(3.0, 16.0), 1)
    yoy_tot = round((yoy_sub + yoy_svc) / 2, 1)

    def _fmt_neg(v: float) -> str:
        return f"({abs(v):.1f})" if v < 0 else f"{v:.1f}"

    eps = [round(v / 75.0, 2) for v in op_inc]
    body = (
        f"    <h1>{org} Holdings Quarterly Operating Results</h1>\n"
        f"    <p>{_pick_intro(rng, f'{org} financial performance as of December 31, {year}')}</p>\n"
        f"    <table>\n"
        f"      <caption>Condensed results ({cur_code} {scale_label}, except per-share data and percentages)</caption>\n"
        f"      <thead><tr><th>Metric</th><th>Q1 FY{fy_short}</th><th>Q2 FY{fy_short}</th><th>Q3 FY{fy_short}</th><th>Q4 FY{fy_short}</th><th>YoY Change</th></tr></thead>\n"
        f"      <tbody>\n"
        f"        <tr><td>Subscription revenue</td><td>{q_sub[0]:.1f}</td><td>{q_sub[1]:.1f}</td><td>{q_sub[2]:.1f}</td><td>{q_sub[3]:.1f}</td><td>+{yoy_sub:.1f}%</td></tr>\n"
        f"        <tr><td>Services revenue</td><td>{q_svc[0]:.1f}</td><td>{q_svc[1]:.1f}</td><td>{q_svc[2]:.1f}</td><td>{q_svc[3]:.1f}</td><td>+{yoy_svc:.1f}%</td></tr>\n"
        f"        <tr><td>Total revenue</td><td>{q_tot[0]:.1f}</td><td>{q_tot[1]:.1f}</td><td>{q_tot[2]:.1f}</td><td>{q_tot[3]:.1f}</td><td>+{yoy_tot:.1f}%</td></tr>\n"
        f"        <tr><td>Gross margin (%)</td><td>{gm[0]:.1f}%</td><td>{gm[1]:.1f}%</td><td>{gm[2]:.1f}%</td><td>{gm[3]:.1f}%</td><td>+{gm_bps} bps</td></tr>\n"
        f"        <tr><td>Operating income</td><td>{_fmt_neg(op_inc[0])}</td><td>{_fmt_neg(op_inc[1])}</td><td>{_fmt_neg(op_inc[2])}</td><td>{_fmt_neg(op_inc[3])}</td><td>N/M</td></tr>\n"
        f"        <tr><td>Diluted EPS ({cur_sym}/share)</td><td>{_fmt_neg(eps[0])}</td><td>{_fmt_neg(eps[1])}</td><td>{_fmt_neg(eps[2])}</td><td>{_fmt_neg(eps[3])}</td><td>N/M</td></tr>\n"
        f"      </tbody>\n"
        f"    </table>\n"
        f"    <p>{_pick_outro(rng, org)}</p>"
    )
    return _wrap_doc(f"{org} Financial Report {idx}", body)


def _gen_hardware_sla_matrix(rng: random.Random, idx: int) -> str:
    org = rng.choice(_ORGS)
    if rng.random() < 0.5:
        regions = rng.sample(_REGIONS, 2)
        rows = []
        for reg in regions:
            for tier_idx, tier in enumerate(("Standard", "Dedicated")):
                span = f'<td rowspan="2">{reg}</td>' if tier_idx == 0 else ""
                avail = rng.choice(("99.90%", "99.95%", "99.99%"))
                p50 = rng.randint(8, 25)
                p95 = p50 + rng.randint(10, 35)
                p99 = p95 + rng.randint(12, 45)
                rows.append(
                    f"        <tr>{span}<td>{tier}</td><td>{avail}</td><td>{p50}</td><td>{p95}</td><td>{p99}</td></tr>"
                )
        body = (
            f"    <h1>{org} Regional Availability &amp; Latency SLA</h1>\n"
            f"    <p>{_pick_intro(rng, 'regional availability and tail latency targets')}</p>\n"
            f"    <table>\n"
            f"      <caption>Service targets across regions (latency in ms)</caption>\n"
            f"      <thead>\n"
            f'        <tr><th rowspan="2">Region</th><th rowspan="2">Tier</th><th rowspan="2">Availability</th><th colspan="3">Latency (ms)</th></tr>\n'
            f"        <tr><th>p50</th><th>p95</th><th>p99</th></tr>\n"
            f"      </thead>\n"
            f"      <tbody>\n" + "\n".join(rows) + "\n      </tbody>\n"
            f"    </table>\n"
            f"    <p>{_pick_outro(rng, org)}</p>"
        )
    else:
        chips = (
            ("GX-100", 80, 3.1, 920, 700),
            ("GX-40", 48, 0.9, 360, 350),
            ("VX-24", 24, 0.3, 125, 75),
            ("NX-16", 16, 0.2, 84, 55),
        )
        rows = []
        for name, mem, bw, flops, watts in chips:
            mem_j = mem
            bw_j = round(bw + rng.uniform(-0.05, 0.25), 2)
            flops_j = flops + rng.randint(-15, 25)
            watts_j = watts + rng.randint(-5, 10)
            rows.append(
                f"        <tr><td>{name}</td><td>{mem_j}</td><td>{bw_j:.2f}</td><td>{flops_j}</td><td>{watts_j}</td></tr>"
            )
        body = (
            f"    <h1>{org} Accelerator Hardware Spec Matrix</h1>\n"
            f"    <p>{_pick_intro(rng, 'accelerator memory, bandwidth, compute, and power envelopes')}</p>\n"
            f"    <table>\n"
            f"      <caption>Compute card specifications (synthetic SKU lineup)</caption>\n"
            f"      <thead>\n"
            f'        <tr><th rowspan="2">SKU</th><th colspan="2">Memory</th><th colspan="2">Compute &amp; Power</th></tr>\n'
            f"        <tr><th>Capacity (GB)</th><th>Bandwidth (TB/s)</th><th>FP16 (TFLOPS)</th><th>TDP (W)</th></tr>\n"
            f"      </thead>\n"
            f"      <tbody>\n" + "\n".join(rows) + "\n      </tbody>\n"
            f"    </table>\n"
            f"    <p>{_pick_outro(rng, org)}</p>"
        )
    return _wrap_doc(f"{org} Hardware SLA Matrix {idx}", body)


def _gen_large_benchmark(rng: random.Random, idx: int) -> str:
    org = rng.choice(_ORGS)
    n_rows = rng.randint(16, 26)
    families = ("TinyLM", "CoreLM", "ProLM", "MoELM")
    quants = ("fp16", "q8", "q4", "q4f16")
    rows = []
    for r in range(n_rows):
        fam = families[r % len(families)]
        params = round(0.5 + (r // 2) * rng.choice((1.0, 1.5, 2.5)), 1)
        quant = quants[r % len(quants)]
        q_factor = {"fp16": 2.0, "q8": 1.1, "q4": 0.65, "q4f16": 0.72}[quant]
        vram = round(max(0.5, params * q_factor + rng.uniform(0.1, 0.5)), 1)
        toks = max(24, int(310 / (0.8 + params * 0.14) / (1.0 if quant != "fp16" else 1.4) + rng.randint(-6, 8)))
        ttft = max(8, int(9 + params * 2.1 + rng.randint(0, 8)))
        cost = round(0.02 + params * 0.011, 2)
        rows.append(
            f"        <tr><td>{fam}-{r + 1:02d}</td><td>{params:.1f}</td><td>{quant}</td>"
            f"<td>{vram:.1f}</td><td>{toks}</td><td>{ttft}</td><td>${cost:.2f}</td></tr>"
        )
    body = (
        f"    <h1>{org} Inference Leaderboard ({n_rows} Configurations)</h1>\n"
        f"    <p>{_pick_intro(rng, 'single-stream decoding benchmarks across quantization formats')}</p>\n"
        f"    <table>\n"
        f"      <caption>Batch-size 1 decoding benchmark (synthetic measurements)</caption>\n"
        f"      <thead><tr><th>Model</th><th>Params (B)</th><th>Quant</th><th>VRAM (GB)</th><th>Throughput (tok/s)</th><th>TTFT (ms)</th><th>Cost ($/1M)</th></tr></thead>\n"
        f"      <tbody>\n" + "\n".join(rows) + "\n      </tbody>\n"
        f"    </table>\n"
        f"    <p>{_pick_outro(rng, org)}</p>"
    )
    return _wrap_doc(f"{org} Benchmark Leaderboard {idx}", body)


def _gen_clinical_nutrition(rng: random.Random, idx: int) -> str:
    org = rng.choice(_ORGS)
    if rng.random() < 0.5:
        compounds = ("Cefalyn", "Norapil", "Veratrine", "Solamex", "Borealin")
        c1, c2 = rng.sample(compounds, 2)
        d1 = [round(rng.uniform(5.0, 20.0), 1), round(rng.uniform(25.0, 50.0), 1)]
        d2 = [round(rng.uniform(1.0, 4.5), 2), round(rng.uniform(5.0, 12.0), 1)]
        body = (
            f"    <h1>{org} Clinical Dosage Reference Sheet</h1>\n"
            f"    <p>{_pick_intro(rng, 'synthetic weight-band dosing guidelines')}</p>\n"
            f"    <table>\n"
            f"      <caption>Weight-stratified reference doses (synthetic training data)</caption>\n"
            f"      <thead><tr><th>Compound</th><th>Weight Band (kg)</th><th>Dose (mg)</th><th>Volume (mL)</th></tr></thead>\n"
            f"      <tbody>\n"
            f'        <tr><td rowspan="2">{c1}</td><td>10 to 25 kg</td><td>{d1[0]:.1f}</td><td>{round(d1[0] / 2, 1):.1f}</td></tr>\n'
            f"        <tr><td>26 to 60 kg</td><td>{d1[1]:.1f}</td><td>{round(d1[1] / 2, 1):.1f}</td></tr>\n"
            f'        <tr><td rowspan="2">{c2}</td><td>10 to 25 kg</td><td>{d2[0]:.2f}</td><td>{round(d2[0] * 1.5, 1):.1f}</td></tr>\n'
            f"        <tr><td>26 to 60 kg</td><td>{d2[1]:.1f}</td><td>{round(d2[1] * 1.5, 1):.1f}</td></tr>\n"
            f"      </tbody>\n"
            f"    </table>\n"
            f"    <p>{_pick_outro(rng, org)}</p>"
        )
    else:
        serving_g = rng.choice((30, 40, 45, 55, 60))
        kcal = rng.randint(140, 240)
        fat = round(rng.uniform(2.5, 8.5), 1)
        sat = round(rng.uniform(0.5, 2.2), 1)
        fiber = round(rng.uniform(3.0, 8.0), 1)
        sodium = rng.randint(80, 260)
        calcium = rng.randint(110, 260)
        iron = round(rng.uniform(1.5, 4.5), 1)
        body = (
            f"    <h1>{org} Pantry Nutrition Label Breakdown</h1>\n"
            f"    <p>Each sealed pouch weighs {serving_g} g and supplies {kcal} kilocalories.</p>\n"
            f"    <table>\n"
            f"      <caption>Nutrition facts per {serving_g} g serving (amount and Daily Value %)</caption>\n"
            f"      <thead><tr><th>Nutrient</th><th>Amount</th><th>% Daily Value</th></tr></thead>\n"
            f"      <tbody>\n"
            f"        <tr><td>Total Fat</td><td>{fat:.1f} g</td><td>{max(2, round(fat / 0.78))}%</td></tr>\n"
            f"        <tr><td>Saturated Fat</td><td>{sat:.1f} g</td><td>{max(2, round(sat / 0.2))}%</td></tr>\n"
            f"        <tr><td>Dietary Fiber</td><td>{fiber:.1f} g</td><td>{max(5, round(fiber / 0.28))}%</td></tr>\n"
            f"        <tr><td>Sodium</td><td>{sodium} mg</td><td>{max(3, round(sodium / 23))}%</td></tr>\n"
            f"        <tr><td>Calcium</td><td>{calcium} mg</td><td>{max(5, round(calcium / 13))}%</td></tr>\n"
            f"        <tr><td>Iron</td><td>{iron:.1f} mg</td><td>{max(5, round(iron / 0.18))}%</td></tr>\n"
            f"      </tbody>\n"
            f"    </table>\n"
            f"    <p>{_pick_outro(rng, org)}</p>"
        )
    return _wrap_doc(f"{org} Clinical Nutrition {idx}", body)


def _gen_transit_timetable(rng: random.Random, idx: int) -> str:
    line = rng.choice(("Blue Line", "Green Line", "Harbor Loop", "Crosstown Express", "River Line"))
    org = rng.choice(_ORGS)
    prefix = line[0].upper() + "L"
    start_h = rng.choice((6, 7))
    t1 = start_h * 60 + rng.choice((5, 10, 15))
    t2 = t1 + 15
    t3 = t2 + 15
    t4 = start_h * 60 + 180 + rng.choice((10, 20))
    t5 = t4 + 30

    def _hm(total_m: int) -> str:
        return f"{total_m // 60:02d}:{total_m % 60:02d}"

    body = (
        f"    <h1>{org} Transit — {line} Weekday Departures</h1>\n"
        f"    <p>{_pick_intro(rng, f'{line} eastbound departures and total travel duration')}</p>\n"
        f"    <table>\n"
        f"      <caption>Weekday morning departures and total travel duration (min)</caption>\n"
        f"      <thead><tr><th>Train #</th><th>Platform</th><th>Central</th><th>Harbor</th><th>Midtown</th><th>Airport</th><th>Duration (min)</th></tr></thead>\n"
        f"      <tbody>\n"
        f'        <tr class="banner"><td colspan="7">Peak Express Window ({_hm(t1 - 15)} to {_hm(t3 + 45)})</td></tr>\n'
        f"        <tr><td>{prefix}-102</td><td>4</td><td>{_hm(t1)}</td><td>—</td><td>{_hm(t1 + 16)}</td><td>{_hm(t1 + 27)}</td><td>27</td></tr>\n"
        f"        <tr><td>{prefix}-104</td><td>2</td><td>{_hm(t2)}</td><td>{_hm(t2 + 9)}</td><td>{_hm(t2 + 21)}</td><td>{_hm(t2 + 33)}</td><td>33</td></tr>\n"
        f"        <tr><td>{prefix}-106</td><td>4</td><td>{_hm(t3)}</td><td>—</td><td>{_hm(t3 + 16)}</td><td>{_hm(t3 + 27)}</td><td>27</td></tr>\n"
        f'        <tr class="banner"><td colspan="7">Off-Peak Local Service</td></tr>\n'
        f"        <tr><td>{prefix}-202</td><td>1</td><td>{_hm(t4)}</td><td>{_hm(t4 + 11)}</td><td>{_hm(t4 + 24)}</td><td>{_hm(t4 + 36)}</td><td>36</td></tr>\n"
        f"        <tr><td>{prefix}-204</td><td>1</td><td>{_hm(t5)}</td><td>{_hm(t5 + 11)}</td><td>{_hm(t5 + 24)}</td><td>{_hm(t5 + 36)}</td><td>36</td></tr>\n"
        f"      </tbody>\n"
        f"    </table>\n"
        f"    <p>{_pick_outro(rng, org)}</p>"
    )
    return _wrap_doc(f"{org} Transit Schedule {idx}", body)


def _gen_api_quotas_changelog(rng: random.Random, idx: int) -> str:
    org = rng.choice(_ORGS)
    prod = rng.choice(_PRODUCTS)
    if rng.random() < 0.5:
        body = (
            f"    <h1>{org} {prod} API Rate Limits &amp; Quotas</h1>\n"
            f"    <p>{_pick_intro(rng, 'per-tier request and token quotas')}</p>\n"
            f"    <table>\n"
            f"      <caption>Default workspace rate limits</caption>\n"
            f"      <thead><tr><th>Tier</th><th>Requests (RPM)</th><th>Tokens (TPM)</th><th>Daily Cap (/day)</th><th>Burst Storage (GB)</th></tr></thead>\n"
            f"      <tbody>\n"
            f"        <tr><td>Sandbox</td><td>{rng.choice((30, 60))}</td><td>{rng.choice((40000, 60000)):,}</td><td>{rng.choice((1000, 2000)):,}</td><td>2</td></tr>\n"
            f"        <tr><td>Builder</td><td>{rng.choice((300, 500))}</td><td>{rng.choice((250000, 400000)):,}</td><td>{rng.choice((25000, 50000)):,}</td><td>25</td></tr>\n"
            f"        <tr><td>Production</td><td>{rng.choice((1500, 2500)):,}</td><td>{rng.choice((1200000, 2000000)):,}</td><td>{rng.choice((250000, 500000)):,}</td><td>200</td></tr>\n"
            f"        <tr><td>Dedicated</td><td>{rng.choice((5000, 8000)):,}</td><td>{rng.choice((5000000, 10000000)):,}</td><td>Unlimited</td><td>1000</td></tr>\n"
            f"      </tbody>\n"
            f"    </table>\n"
            f"    <p>{_pick_outro(rng, org)}</p>"
        )
    else:
        major = rng.randint(1, 4)
        body = (
            f"    <h1>{org} {prod} HTTP Retry Policy &amp; Release Notes</h1>\n"
            f"    <p>{_pick_intro(rng, 'HTTP retry behavior introduced in release ' + str(major) + '.2')}</p>\n"
            f"    <table>\n"
            f"      <caption>Client retry matrix for v{major}.2 (timeouts in ms)</caption>\n"
            f"      <thead><tr><th>Status</th><th>Category</th><th>Max Retries</th><th>Initial Backoff (ms)</th><th>Retryable</th></tr></thead>\n"
            f"      <tbody>\n"
            f"        <tr><td>200</td><td>Success</td><td>0</td><td>0</td><td>No</td></tr>\n"
            f"        <tr><td>400</td><td>Invalid request</td><td>0</td><td>0</td><td>No</td></tr>\n"
            f"        <tr><td>429</td><td>Rate limited</td><td>{rng.randint(4, 6)}</td><td>{rng.choice((500, 750, 1000))}</td><td>Yes</td></tr>\n"
            f"        <tr><td>502</td><td>Bad gateway</td><td>{rng.randint(2, 4)}</td><td>{rng.choice((250, 400, 500))}</td><td>Yes</td></tr>\n"
            f"        <tr><td>503</td><td>Unavailable</td><td>{rng.randint(3, 5)}</td><td>{rng.choice((800, 1200, 1500))}</td><td>Yes</td></tr>\n"
            f"      </tbody>\n"
            f"    </table>\n"
            f"    <p>{_pick_outro(rng, org)}</p>"
        )
    return _wrap_doc(f"{org} API Quotas {idx}", body)


def _gen_energy_ablation(rng: random.Random, idx: int) -> str:
    org = rng.choice(_ORGS)
    if rng.random() < 0.5:
        w_wind = rng.randint(320, 480)
        s_wind = rng.randint(180, 290)
        w_solar = rng.randint(70, 130)
        s_solar = rng.randint(300, 420)
        w_hydro = rng.randint(240, 340)
        s_hydro = rng.randint(210, 310)
        w_gas = rng.randint(300, 430)
        s_gas = rng.randint(260, 390)
        w_tot = w_wind + w_solar + w_hydro + w_gas
        s_tot = s_wind + s_solar + s_hydro + s_gas
        rows = [
            ("Wind", w_wind, round(100 * w_wind / w_tot), 11, s_wind, round(100 * s_wind / s_tot), 11),
            ("Solar", w_solar, round(100 * w_solar / w_tot), 45, s_solar, round(100 * s_solar / s_tot), 45),
            ("Hydro", w_hydro, round(100 * w_hydro / w_tot), 24, s_hydro, round(100 * s_hydro / s_tot), 24),
            ("Natural Gas", w_gas, round(100 * w_gas / w_tot), 410, s_gas, round(100 * s_gas / s_tot), 410),
        ]
        tr_html = "\n".join(
            f"        <tr><td>{src}</td><td>{wo}</td><td>{wp}%</td><td>{wi}</td><td>{so}</td><td>{sp}%</td><td>{si}</td></tr>"
            for src, wo, wp, wi, so, sp, si in rows
        )
        body = (
            f"    <h1>{org} Regional Grid Emissions Comparison</h1>\n"
            f"    <p>{_pick_intro(rng, 'seasonal generation mix and carbon intensity')}</p>\n"
            f"    <table>\n"
            f"      <caption>Winter vs. summer mix (output in GWh, intensity in gCO2e/kWh)</caption>\n"
            f"      <thead>\n"
            f'        <tr><th rowspan="2">Source</th><th colspan="3">Winter</th><th colspan="3">Summer</th></tr>\n'
            f"        <tr><th>Output (GWh)</th><th>Share</th><th>gCO2e/kWh</th><th>Output (GWh)</th><th>Share</th><th>gCO2e/kWh</th></tr>\n"
            f"      </thead>\n"
            f"      <tbody>\n{tr_html}\n"
            f"        <tr><td>Total</td><td>{w_tot}</td><td>100%</td><td>{round((w_wind*11+w_solar*45+w_hydro*24+w_gas*410)/w_tot)}</td>"
            f"<td>{s_tot}</td><td>100%</td><td>{round((s_wind*11+s_solar*45+s_hydro*24+s_gas*410)/s_tot)}</td></tr>\n"
            f"      </tbody>\n"
            f"    </table>\n"
            f"    <p>{_pick_outro(rng, org)}</p>"
        )
    else:
        f1_a = round(rng.uniform(71.0, 79.0), 1)
        f1_b = round(f1_a + rng.uniform(3.0, 6.5), 1)
        f1_c = round(f1_b + rng.uniform(2.5, 5.5), 1)
        f1_d = round(min(97.5, f1_c + rng.uniform(2.0, 4.5)), 1)
        body = (
            f"    <h1>{org} Ablation Study on Document Parsing</h1>\n"
            f"    <p>{_pick_intro(rng, 'validation scores across parser ablations')}</p>\n"
            f"    <table>\n"
            f"      <caption>Held-out evaluation metrics (%, latency in ms)</caption>\n"
            f"      <thead><tr><th>Configuration</th><th>Exact Match (%)</th><th>F1 (%)</th><th>Latency (ms)</th></tr></thead>\n"
            f"      <tbody>\n"
            f"        <tr><td>Baseline text dump</td><td>{f1_a - 4.2:.1f}%</td><td>{f1_a:.1f}% &plusmn; 0.8%</td><td>{rng.randint(18, 28)}</td></tr>\n"
            f"        <tr><td>+ Header binding</td><td>{f1_b - 3.0:.1f}%</td><td>{f1_b:.1f}% &plusmn; 0.6%</td><td>{rng.randint(32, 48)}</td></tr>\n"
            f"        <tr><td>+ Context window</td><td>{f1_c - 2.4:.1f}%</td><td>{f1_c:.1f}% &plusmn; 0.5%</td><td>{rng.randint(55, 82)}</td></tr>\n"
            f"        <tr><td><strong>Full pipeline</strong></td><td><strong>{f1_d - 1.8:.1f}%</strong></td><td><strong>{f1_d:.1f}% &plusmn; 0.4%</strong></td><td>{rng.randint(90, 145)}</td></tr>\n"
            f"      </tbody>\n"
            f"    </table>\n"
            f"    <p>{_pick_outro(rng, org)}</p>"
        )
    return _wrap_doc(f"{org} Energy Ablation {idx}", body)


def _gen_multi_table_dashboard(rng: random.Random, idx: int) -> str:
    org = rng.choice(_ORGS)
    cur_code, cur_sym, _ = rng.choice(_CURRENCIES)
    body = (
        f"    <h1>{org} Operations Dashboard Snapshot</h1>\n"
        f"    <p>{_pick_intro(rng, 'monthly storage spend and regional latency')}</p>\n"
        f"    <h2>Storage Tier Summary</h2>\n"
        f"    <table>\n"
        f"      <caption>Object storage spend ({cur_code}/mo)</caption>\n"
        f"      <thead><tr><th>Tier</th><th>Stored (GB)</th><th>Monthly Cost ({cur_code})</th></tr></thead>\n"
        f"      <tbody>\n"
        f"        <tr><td>Hot<sup>1</sup></td><td>{rng.randint(200, 900)}</td><td>{cur_sym}{rng.randint(25, 95)}/mo</td></tr>\n"
        f"        <tr><td>Warm</td><td>{rng.randint(1000, 4000)}</td><td>{cur_sym}{rng.randint(18, 65)}/mo</td></tr>\n"
        f"        <tr><td>Cold Archive</td><td>{rng.randint(5000, 18000)}</td><td>{cur_sym}{rng.randint(12, 48)}/mo</td></tr>\n"
        f"      </tbody>\n"
        f"    </table>\n"
        f"    <h2>Key-Value Readout (Headerless Legacy Table)</h2>\n"
        f"    <table>\n"
        f"      <tbody>\n"
        f"        <tr><td>Active clusters</td><td>{rng.randint(6, 32)}</td></tr>\n"
        f"        <tr><td>Error rate</td><td>{round(rng.uniform(0.05, 1.45), 2)}%</td></tr>\n"
        f"        <tr><td>Median read latency</td><td>{rng.randint(7, 29)} ms</td></tr>\n"
        f"      </tbody>\n"
        f"    </table>\n"
        f"    <p>{_pick_outro(rng, org)}</p>"
    )
    return _wrap_doc(f"{org} Multi-Table Dashboard {idx}", body)


def _gen_katex_doc(rng: random.Random, idx: int) -> str:
    org = rng.choice(_ORGS)
    eq1 = _gen_parametric_katex(rng) if rng.random() < 0.5 else rng.choice(_KATEX_EQUATIONS)
    eq2 = _gen_parametric_katex(rng) if rng.random() < 0.5 else rng.choice(_KATEX_EQUATIONS)
    if eq2[0] == eq1[0]:
        eq2 = rng.choice([e for e in _KATEX_EQUATIONS if e[0] != eq1[0]])
    body = (
        f"    <h1>{org} Technical Note: {eq1[0].title()} &amp; {eq2[0].title()}</h1>\n"
        f"    <p>{_pick_intro(rng, eq1[0], colon_prob=0.55)}</p>\n"
        f"{_katex_block(eq1[1], eq1[2])}\n"
        f"    <p>{_pick_intro(rng, eq2[0], colon_prob=0.55)}</p>\n"
        f"{_katex_block(eq2[1], eq2[2])}\n"
        f"    <p>{_pick_outro(rng, org)}</p>"
    )
    return _wrap_doc(f"{org} KaTeX Equations {idx}", body)


def _gen_mathml_doc(rng: random.Random, idx: int) -> str:
    org = rng.choice(_ORGS)
    eq1 = _gen_parametric_mathml(rng) if rng.random() < 0.5 else rng.choice(_MATHML_EQUATIONS)
    eq2 = _gen_parametric_mathml(rng) if rng.random() < 0.5 else rng.choice(_MATHML_EQUATIONS)
    if eq2[0] == eq1[0]:
        eq2 = rng.choice([e for e in _MATHML_EQUATIONS if e[0] != eq1[0]])
    body = (
        f"    <h1>{org} Reference Formulas: {eq1[0].title()} &amp; {eq2[0].title()}</h1>\n"
        f"    <p>{_pick_intro(rng, eq1[0], colon_prob=0.55)}</p>\n"
        f"{_mathml_block(eq1[1])}\n"
        f"    <p>{_pick_intro(rng, eq2[0], colon_prob=0.55)}</p>\n"
        f"{_mathml_block(eq2[1])}\n"
        f"    <p>{_pick_outro(rng, org)}</p>"
    )
    return _wrap_doc(f"{org} MathML Equations {idx}", body)


def _gen_mixed_article(rng: random.Random, idx: int) -> str:
    org = rng.choice(_ORGS)
    cur_code, cur_sym, _ = rng.choice(_CURRENCIES)
    use_katex = rng.random() < 0.5
    if use_katex:
        eq_label, eq_inner, eq_fb = (
            _gen_parametric_katex(rng) if rng.random() < 0.5 else rng.choice(_KATEX_EQUATIONS)
        )
        eq_html = _katex_block(eq_inner, eq_fb)
    else:
        eq_label, eq_inner = (
            _gen_parametric_mathml(rng) if rng.random() < 0.5 else rng.choice(_MATHML_EQUATIONS)
        )
        eq_html = _mathml_block(eq_inner)
    body = (
        f"    <h1>{org} Capacity Modeling Brief</h1>\n"
        f"    <p>This engineering brief combines cost assumptions with the underlying {eq_label} model.</p>\n"
        f"    <h2>Hourly Compute Rates</h2>\n"
        f"    <table>\n"
        f"      <caption>On-demand node rates ({cur_code}/hr)</caption>\n"
        f"      <thead><tr><th>Profile</th><th>Memory (GB)</th><th>Rate ({cur_code}/hr)</th><th>Target SLA</th></tr></thead>\n"
        f"      <tbody>\n"
        f"        <tr><td>Small</td><td>16</td><td>{cur_sym}{round(rng.uniform(0.35, 0.75), 2):.2f}/hr</td><td>99.5%</td></tr>\n"
        f"        <tr><td>Medium</td><td>48</td><td>{cur_sym}{round(rng.uniform(1.10, 1.95), 2):.2f}/hr</td><td>99.9%</td></tr>\n"
        f"        <tr><td>Large</td><td>80</td><td>{cur_sym}{round(rng.uniform(2.50, 3.85), 2):.2f}/hr</td><td>99.95%</td></tr>\n"
        f"      </tbody>\n"
        f"    </table>\n"
        f"    <h2>Analytical Expression</h2>\n"
        f"    <p>{_pick_intro(rng, eq_label, colon_prob=0.55)}</p>\n"
        f"{eq_html}\n"
        f"    <p>{_pick_outro(rng, org)}</p>"
    )
    return _wrap_doc(f"{org} Mixed Brief {idx}", body)


_FAMILIES: tuple[tuple[str, int, Callable[[random.Random, int], str]], ...] = (
    ("saas_pricing", 25, _gen_saas_pricing),
    ("financial", 25, _gen_financial_statement),
    ("hardware_sla", 25, _gen_hardware_sla_matrix),
    ("large_benchmark", 30, _gen_large_benchmark),
    ("clinical_nutrition", 25, _gen_clinical_nutrition),
    ("transit_timetable", 25, _gen_transit_timetable),
    ("api_quotas", 25, _gen_api_quotas_changelog),
    ("energy_ablation", 25, _gen_energy_ablation),
    ("multi_table", 25, _gen_multi_table_dashboard),
    ("katex_math", 30, _gen_katex_doc),
    ("native_mathml", 25, _gen_mathml_doc),
    ("mixed_article", 25, _gen_mixed_article),
)


def _interleaved_plan(
    scale: int = 1,
) -> list[tuple[str, int, Callable[[random.Random, int], str]]]:
    """Round-robin across families so sliced batch selection stays balanced."""
    if scale < 1:
        raise ValueError(f"scale must be >= 1 (got {scale}).")
    remaining = [[name, count * scale, fn, 1] for name, count, fn in _FAMILIES]
    plan: list[tuple[str, int, Callable[[random.Random, int], str]]] = []
    while any(item[1] > 0 for item in remaining):
        for item in remaining:
            if item[1] > 0:
                plan.append((item[0], item[3], item[2]))
                item[1] -= 1
                item[3] += 1
    return plan


def generate_corpus(
    output_dir: Path,
    *,
    seed: int = 42,
    scale: int = 1,
    prefix: str = "gen",
    run_pii_guard: bool = True,
) -> dict[str, object]:
    """Generate synthetic standalone HTML docs (310 * scale) and validate safety/parsing."""
    if scale < 1:
        raise ValueError(f"scale must be >= 1 (got {scale}).")
    clean_prefix = prefix.strip()
    if not clean_prefix:
        raise ValueError("prefix must be non-empty.")

    rng = random.Random(seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    for stale in output_dir.glob("*.html"):
        stale.unlink()

    plan = _interleaved_plan(scale=scale)
    family_counts: Counter[str] = Counter()
    table_count = 0
    math_count = 0
    written_files: list[Path] = []
    default_naming = scale == 1 and clean_prefix == "gen"

    for seq, (family, fam_idx, fn) in enumerate(plan, start=1):
        content = fn(rng, fam_idx)
        if "<script" in content.lower():
            raise RuntimeError(f"Generated doc {family}#{fam_idx} contains forbidden <script> tag.")
        if _EXTERNAL_URL_RE.search(content):
            raise RuntimeError(f"Generated doc {family}#{fam_idx} contains external asset URL.")
        filename = (
            f"gen_{seq:03d}_{family}_{fam_idx:02d}.html"
            if default_naming
            else f"{clean_prefix}_{seq:04d}_{family}_{fam_idx:03d}.html"
        )
        path = output_dir / filename
        path.write_text(content, encoding="utf-8")
        segs = parse_html_segments(content, path.stem)
        n_tbl = sum(1 for s in segs if s.kind == "table")
        n_mth = sum(1 for s in segs if s.kind == "math")
        if n_tbl + n_mth == 0:
            raise RuntimeError(f"Generated doc {path.name} parsed 0 table/math segments.")
        table_count += n_tbl
        math_count += n_mth
        family_counts[family] += 1
        written_files.append(path)

    if run_pii_guard:
        guard_script = REPO_ROOT / "scripts" / "pii_guard.py"
        if not guard_script.is_file():
            raise FileNotFoundError("scripts/pii_guard.py not found.")
        res = subprocess.run(
            [
                sys.executable,
                str(guard_script),
                "--skip-author-check",
                "--files",
                *[str(p) for p in written_files],
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0:
            raise RuntimeError(f"Generated corpus failed PII guard:\n{res.stderr.strip()}")

    selectable_500 = select_batch_segments(output_dir, max_samples=500)
    mode_counts_500 = Counter(f"{s.kind}_{s.reading_mode}" for s in selectable_500)
    selectable_total = select_batch_segments(
        output_dir, max_samples=min(MAX_BATCH_SIZE, 650 * scale)
    )
    mode_counts_total = Counter(f"{s.kind}_{s.reading_mode}" for s in selectable_total)
    return {
        "output_dir": str(output_dir),
        "seed": seed,
        "scale": scale,
        "prefix": clean_prefix,
        "doc_count": len(written_files),
        "table_count": table_count,
        "math_count": math_count,
        "selectable_500_count": len(selectable_500),
        "selectable_500_modes": dict(sorted(mode_counts_500.items())),
        "selectable_total_count": len(selectable_total),
        "selectable_total_modes": dict(sorted(mode_counts_total.items())),
        "families": dict(sorted(family_counts.items())),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate synthetic HTML corpus for domvox T-15.")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "corpus" / "generated", help="Output directory.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic PRNG seed (default 42).")
    parser.add_argument("--scale", type=int, default=1, help="Family count multiplier (default 1 -> 310 docs).")
    parser.add_argument("--prefix", type=str, default="gen", help="Filename prefix (default 'gen').")
    parser.add_argument("--skip-pii-guard", action="store_true", help="Skip batch PII guard scan.")
    args = parser.parse_args(argv)

    summary = generate_corpus(
        args.out,
        seed=args.seed,
        scale=args.scale,
        prefix=args.prefix,
        run_pii_guard=not args.skip_pii_guard,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
