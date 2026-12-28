import { describe, expect, test } from "bun:test";
import { existsSync, readdirSync, readFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { Window } from "happy-dom";
import {
  findSegmentIndexForElement,
  highlightPageSegment,
  isLayoutTable,
  walkRealWebDocument,
} from "../src/content/articleExtractor.ts";
import {
  isRawMarkdownDocument,
  parseRawMarkdownToSegments,
} from "../src/content/markdownExtractor.ts";
import { detectPdfContext } from "../src/content/pdfDetector.ts";
import {
  extractSelectionSegments,
  extractSingleElementSegment,
} from "../src/content/selectionExtractor.ts";
import { groupPdfPagesToBlocks, pdfBlocksToSegments } from "../src/reader/pdfExtractor.ts";
import {
  SPEED_SNAP_STOPS,
  clampExtensionSpeed,
  findNearestSpeedStopIndex,
  normalizeSettings,
} from "../src/shared/settings.ts";

function makeDoc(html: string, url = "https://example.com/article"): { window: Window; document: Document } {
  const win = new Window({ url });
  win.document.open();
  win.document.write(html);
  win.document.close();
  // Ensure global Node constants match happy-dom nodes during extraction.
  return { window: win, document: win.document as unknown as Document };
}

function withHappyDomGlobals<T>(win: Window, fn: () => T): T {
  const prevNode = (globalThis as { Node?: unknown }).Node;
  const prevRange = (globalThis as { Range?: unknown }).Range;
  (globalThis as { Node?: unknown }).Node = win.Node;
  (globalThis as { Range?: unknown }).Range = win.Range;
  try {
    return fn();
  } finally {
    (globalThis as { Node?: unknown }).Node = prevNode;
    (globalThis as { Range?: unknown }).Range = prevRange;
  }
}

describe("Real-web article extraction", () => {
  test("extracts headline, prose, data table, KaTeX, and MathJax while excluding ads, nav, cookies, sidebar, comments, and footer", () => {
    const html = `
      <!doctype html>
      <html>
        <head><title>Synthetic Benchmark Article</title></head>
        <body>
          <header class="site-header">
            <nav><a href="/">Home</a><a href="/pricing">Pricing</a><a href="/docs">Docs</a></nav>
          </header>
          <div id="onetrust-consent-sdk" class="cookie-banner">
            <p>Accept all cookies to continue browsing this site.</p>
          </div>
          <div class="page-grid">
            <aside class="sidebar">
              <div class="ad-slot"><p>Buy Cloud Pro Today SPONSORED AD</p></div>
              <div class="related-stories">
                <a href="/r1">Related Story One Here</a>
                <a href="/r2">Related Story Two Here</a>
                <a href="/r3">Related Story Three Here</a>
              </div>
            </aside>
            <main>
              <header>
                <h1>Quarterly Cloud Benchmark Report</h1>
              </header>
              <article class="post-content">
                <p>This report summarizes latency, throughput, and cost metrics measured across synthetic workloads during Q4 2026.</p>
                <div class="ad-unit"><p>Inline advertisement banner do not read aloud.</p></div>
                <div class="newsletter-box"><p>Subscribe to our weekly newsletter right now.</p></div>
                <table role="presentation"><tr><td><p>Layout wrapper paragraph that belongs in the article.</p></td></tr></table>
                <table>
                  <caption>Latency by Tier</caption>
                  <thead><tr><th>Tier</th><th colspan="2">Latency (ms)</th></tr><tr><th>Plan</th><th>p50</th><th>p95</th></tr></thead>
                  <tbody><tr><td>Starter</td><td>18</td><td>42</td></tr><tr><td>Scale</td><td>11</td><td>26</td></tr></tbody>
                </table>
                <div class="katex-display">
                  <span class="katex">
                    <span class="katex-mathml"><math><mi>f</mi><mo>(</mo><mi>x</mi><mo>)</mo><mo>=</mo><mfrac><mn>1</mn><mi>x</mi></mfrac></math></span>
                    <span class="katex-html" aria-hidden="true">1/x DUPLICATE</span>
                  </span>
                </div>
                <mjx-container display="true">
                  <svg><text>SVG_NOISE</text></svg>
                  <mjx-assistive-mml>
                    <math><mi>E</mi><mo>=</mo><mi>m</mi><msup><mi>c</mi><mn>2</mn></msup></math>
                  </mjx-assistive-mml>
                </mjx-container>
                <div class="related">
                  <a href="/a">Read next link one</a>
                  <a href="/b">Read next link two</a>
                  <a href="/c">Read next link three</a>
                </div>
                <p>Concluding observation confirming stable tail latency across all tested clusters.</p>
                <div style="display: none"><p>Hidden SEO spam text must never be read.</p></div>
              </article>
              <section id="comments" class="comments">
                <p>Anonymous commenter spam message should be ignored.</p>
              </section>
            </main>
          </div>
          <footer><p>Copyright 2026 Example Corp. All rights reserved.</p></footer>
        </body>
      </html>
    `;

    const { window: win, document: doc } = makeDoc(html);
    const result = withHappyDomGlobals(win, () => walkRealWebDocument(doc, "bench-doc", "detailed"));
    const joined = result.segments.map((s) => s.plain_text).join(" || ");
    const baselineJoined = Object.values(result.baselineSpokenBySegId).join(" || ");

    expect(result.segments.some((s) => s.kind === "heading" && s.plain_text.includes("Quarterly Cloud Benchmark Report"))).toBe(true);
    expect(result.segments.some((s) => s.kind === "table" && s.plain_text.includes("Starter"))).toBe(true);
    expect(result.segments.filter((s) => s.kind === "math").length).toBe(2);
    expect(joined).toContain("Layout wrapper paragraph that belongs in the article");
    expect(joined).toContain("Concluding observation confirming stable tail latency");

    // Verify MathJax raw_html prefers compact MathML over inline SVG noise.
    const mathSegs = result.segments.filter((s) => s.kind === "math");
    expect(mathSegs[1].raw_html).toContain("<math>");
    expect(mathSegs[1].raw_html).not.toContain("SVG_NOISE");
    expect(baselineJoined).not.toContain("DUPLICATE");
    expect(baselineJoined).not.toContain("SVG_NOISE");

    // Verify zero leakage from ads, nav, cookie banner, sidebar, newsletter, hidden text, comments, or footer.
    for (const forbidden of [
      "Pricing",
      "Accept all cookies",
      "SPONSORED AD",
      "Related Story One",
      "Inline advertisement banner",
      "Subscribe to our weekly newsletter",
      "Read next link one",
      "Hidden SEO spam",
      "Anonymous commenter spam",
      "Copyright 2026",
    ]) {
      expect(joined).not.toContain(forbidden);
      expect(baselineJoined).not.toContain(forbidden);
    }

    expect(result.filteredNoiseNodes).toBeGreaterThanOrEqual(4);
    expect(result.structuredBlocks).toBe(3);

    const layoutTbl = doc.querySelector('table[role="presentation"]')!;
    expect(isLayoutTable(layoutTbl)).toBe(true);

    const tableEl = doc.querySelectorAll("table")[1];
    const startIdx = findSegmentIndexForElement(doc, tableEl);
    expect(result.segments[startIdx].kind).toBe("table");
  });

  test("prepends sibling H1 from header outside article body", () => {
    const html = `
      <html><body>
        <header class="article-masthead"><h1>External Headline Title</h1><nav><a href="/">Home</a></nav></header>
        <article class="post-content">
          <p>First long paragraph with enough commas, details, and technical substance to clearly win scoring as the main article body container.</p>
          <p>Second paragraph describing experimental methodology, benchmark baselines, and statistical tests performed on synthetic datasets.</p>
        </article>
      </body></html>
    `;
    const { window: win, document: doc } = makeDoc(html);
    const result = withHappyDomGlobals(win, () => walkRealWebDocument(doc, "ext-h1", "detailed"));
    expect(result.segments[0].kind).toBe("heading");
    expect(result.segments[0].plain_text).toBe("External Headline Title");
  });

  test("splits Notion-style div-based pages into multiple distinct segments and skips sidebar/topbar chrome", () => {
    const html = `
      <html><head><title>NEURIPS 2026</title></head><body>
        <div class="notion-sidebar-container"><div>Workspace Sidebar Nav</div></div>
        <div class="notion-topbar"><div>Share Favorite Menu</div></div>
        <div class="notion-frame">
          <div class="notion-page-block">
            <div role="heading" aria-level="1" contenteditable="true">NEURIPS 2026</div>
          </div>
          <div class="notion-page-content" data-content-editable-root="true">
            <div data-block-id="b1" class="notion-subpage-block">
              <div role="button">Modal focus</div>
            </div>
            <div data-block-id="b2" class="notion-text-block">
              <div contenteditable="true">Extract all the technical, scientific expressions, acronyms, and concepts so first year students can understand the paper rapidly.</div>
            </div>
            <div data-block-id="b3" class="notion-text-block">
              <div contenteditable="true">Second distinct paragraph with study approach, key figures, and intuition across sections.</div>
            </div>
            <div data-block-id="b4" class="notion-bookmark-block">
              <div><a href="https://example.com/paper">example.com paper link</a></div>
            </div>
          </div>
        </div>
      </body></html>
    `;
    const { window: win, document: doc } = makeDoc(html, "https://example.com/notion-page");
    const result = withHappyDomGlobals(win, () => walkRealWebDocument(doc, "notion-doc", "detailed"));
    const joined = result.segments.map((s) => s.plain_text).join(" || ");

    expect(result.segments.length).toBeGreaterThanOrEqual(3);
    expect(result.segments[0].kind).toBe("heading");
    expect(result.segments[0].plain_text).toBe("NEURIPS 2026");
    expect(joined).toContain("Extract all the technical, scientific expressions");
    expect(joined).toContain("Second distinct paragraph with study approach");
    expect(joined).not.toContain("Workspace Sidebar Nav");
    expect(joined).not.toContain("Share Favorite Menu");
  });

  test("splits long prose paragraphs into streaming sentence segments sharing data-seg-ids", () => {
    const longText =
      "A corner office. A loving family. A deep personal sense of accomplishment. " +
      "We all have goals to which we aspire. But even the best of us can sometimes feel that our aims exceed our grasp. " +
      "Well, as it turns out, there is a proven way to tap into our hidden potential. " +
      "In these notes, we walk through core habits with clear examples that help you take charge of your daily routines and cultivate lasting success.";
    const html = `<html><body><article><p id="long">${longText}</p></article></body></html>`;
    const { window: win, document: doc } = makeDoc(html);
    const result = withHappyDomGlobals(win, () => walkRealWebDocument(doc, "long-doc", "detailed"));

    expect(result.segments.length).toBeGreaterThanOrEqual(2);
    for (const seg of result.segments) {
      expect(seg.kind).toBe("prose");
      expect(seg.plain_text.length).toBeLessThanOrEqual(240);
    }

    const pEl = doc.getElementById("long")!;
    const segIds = (pEl.getAttribute("data-seg-ids") ?? "").split(" ").filter(Boolean);
    expect(segIds.length).toBe(result.segments.length);

    highlightPageSegment(doc, segIds[segIds.length - 1], false);
    expect(pEl.getAttribute("data-domvox-active")).toBe("true");
  });
});

describe("Selection and single-element extraction", () => {
  test("partial selection inside a single paragraph speaks strictly the selected substring", () => {
    const html = `
      <html><head><title>Selection Test</title></head><body>
        <article>
          <h2>Overview</h2>
          <p id="p1">First sentence stays silent. Second sentence should be spoken aloud. Third sentence stays silent.</p>
        </article>
      </body></html>
    `;
    const { window: win, document: doc } = makeDoc(html);
    const textNode = doc.getElementById("p1")!.firstChild!;
    const range = doc.createRange();
    range.setStart(textNode, 29);
    range.setEnd(textNode, 68);
    const sel = win.getSelection()!;
    sel.removeAllRanges();
    sel.addRange(range);

    const extracted = withHappyDomGlobals(win, () =>
      extractSelectionSegments(doc, sel as unknown as Selection, "sel-doc", "detailed"),
    );
    expect(extracted).not.toBeNull();
    expect(extracted!.segments.length).toBe(1);
    const seg = extracted!.segments[0];
    expect(seg.plain_text).toBe("Second sentence should be spoken aloud.");
    expect(extracted!.baselineSpokenBySegId[seg.segment_id]).toBe(
      "Second sentence should be spoken aloud.",
    );
    expect(seg.plain_text).not.toContain("First sentence");
    expect(seg.plain_text).not.toContain("Third sentence");
    expect(seg.surrounding_context.heading_path).toEqual(["Overview"]);
  });

  test("multi-block selection preserves structured table with raw_html and surrounding context", () => {
    const html = `
      <html><head><title>Multi Select</title></head><body>
        <article>
          <p id="lead">Lead context sentence before the table.</p>
          <table id="tbl"><thead><tr><th>Region</th><th>Latency</th></tr></thead><tbody><tr><td>US</td><td>14 ms</td></tr></tbody></table>
          <p id="after">Following note after table.</p>
        </article>
      </body></html>
    `;
    const { window: win, document: doc } = makeDoc(html);
    const range = doc.createRange();
    range.setStart(doc.getElementById("lead")!.firstChild!, 0);
    range.setEnd(doc.getElementById("tbl")!, doc.getElementById("tbl")!.childNodes.length);
    const sel = win.getSelection()!;
    sel.removeAllRanges();
    sel.addRange(range);

    const extracted = withHappyDomGlobals(win, () =>
      extractSelectionSegments(doc, sel as unknown as Selection, "multi-sel", "detailed"),
    );
    expect(extracted).not.toBeNull();
    expect(extracted!.segments.map((s) => s.kind)).toEqual(["prose", "table"]);
    expect(extracted!.segments[1].raw_html).toContain("<table");
    expect(extracted!.structuredBlocks).toBe(1);
  });

  test("extractSingleElementSegment targets only clicked table while preserving context", () => {
    const html = `
      <html><head><title>Single Element</title></head><body>
        <article>
          <h2>Metrics</h2>
          <p>Context before table.</p>
          <table><thead><tr><th>Metric</th><th>Value</th></tr></thead><tbody><tr><td id="cell">Recall</td><td>94%</td></tr></tbody></table>
          <p>Context after table.</p>
        </article>
      </body></html>
    `;
    const { window: win, document: doc } = makeDoc(html);
    const single = withHappyDomGlobals(win, () =>
      extractSingleElementSegment(doc, doc.getElementById("cell"), "one-tbl", "detailed"),
    );
    expect(single).not.toBeNull();
    expect(single!.segments.length).toBe(1);
    expect(single!.segments[0].kind).toBe("table");
    expect(single!.segments[0].surrounding_context.preceding_text).toBe("Context before table.");
    expect(single!.segments[0].surrounding_context.following_text).toBe("Context after table.");
    expect(single!.segments[0].surrounding_context.heading_path).toEqual(["Metrics"]);
  });

  test("multi-block selection stays aligned after long earlier paragraphs split into multiple segments", () => {
    const longPara =
      "Sentence one introduces the methodology in full detail for an article that has many sections. " +
      "Sentence two expands on how the baseline benchmark behaves across runs and hardware setups. " +
      "Sentence three explains why variance matters across repeated evaluations. " +
      "Sentence four adds enough extra characters to force the prose splitter into multiple streaming segments.";
    const html = `
      <html><head><title>Long Doc Selection</title></head><body>
        <article>
          <p id="long1">${longPara}</p>
          <p id="long2">${longPara}</p>
          <p id="intro">Running the base model in your job avoids that in three ways:</p>
          <ul id="target-list">
            <li>Both models see the same problems and GPU.</li>
            <li>Each problem is compared with itself.</li>
          </ul>
          <p id="unrelated">Completely unrelated later paragraph that must never be spoken.</p>
        </article>
      </body></html>
    `;
    const { window: win, document: doc } = makeDoc(html);
    const intro = doc.getElementById("intro")!;
    const ul = doc.getElementById("target-list")!;
    const range = doc.createRange();
    range.setStart(intro, 0);
    range.setEnd(ul, ul.childNodes.length);
    const sel = win.getSelection()!;
    sel.removeAllRanges();
    sel.addRange(range);

    const extracted = withHappyDomGlobals(win, () =>
      extractSelectionSegments(doc, sel as unknown as Selection, "long-sel", "detailed"),
    );
    expect(extracted).not.toBeNull();
    const joined = extracted!.segments.map((s) => s.plain_text).join(" || ");
    expect(joined).toContain("Running the base model in your job avoids that in three ways:");
    expect(joined).toContain("Both models see the same problems and GPU.");
    expect(joined).not.toContain("Sentence one introduces");
    expect(joined).not.toContain("Completely unrelated later paragraph");

    // Also verify findSegmentIndexForElement aligns with walked.segments after split paragraphs.
    const walked = withHappyDomGlobals(win, () => walkRealWebDocument(doc, "long-sel", "detailed"));
    const idx = findSegmentIndexForElement(doc, doc.getElementById("intro"), walked.segments);
    expect(walked.segments[idx].plain_text).toBe(
      "Running the base model in your job avoids that in three ways:",
    );
  });

  test("skips button-only copy chrome inside article and detects language class on <pre>", () => {
    const html = `
      <html><body>
        <article>
          <div><button><span>Copy page</span></button></div>
          <p>Run the command below:</p>
          <div class="code-block">
            <div class="copy-wrap"><button>Copied</button></div>
            <pre class="language-bash">hf jobs uv run --flavor l4x1</pre>
          </div>
        </article>
      </body></html>
    `;
    const { window: win, document: doc } = makeDoc(html);
    const walked = withHappyDomGlobals(win, () => walkRealWebDocument(doc, "code-doc", "summary"));
    const joined = walked.segments.map((s) => s.plain_text).join(" || ");
    expect(joined).not.toContain("Copy page");
    expect(joined).not.toContain("Copied");
    const codeSeg = walked.segments.find((s) => s.kind === "code");
    expect(codeSeg).toBeDefined();
    expect(walked.baselineSpokenBySegId[codeSeg!.segment_id]).toBe(
      "bash code block with 1 line, starting with: hf jobs uv run --flavor l4x1.",
    );
  });

  test("clamps speed across 0.5x–2x and maps nearest snap stop while preserving custom edit overrides", () => {
    expect(SPEED_SNAP_STOPS).toEqual([0.5, 0.75, 1, 1.25, 1.5, 2]);
    expect(clampExtensionSpeed(0.1)).toBe(0.5);
    expect(clampExtensionSpeed(3.0)).toBe(2);
    expect(clampExtensionSpeed(1.37)).toBe(1.37);
    expect(findNearestSpeedStopIndex(0.5)).toBe(0);
    expect(findNearestSpeedStopIndex(1)).toBe(2);
    expect(findNearestSpeedStopIndex(1.35)).toBe(3);
    expect(findNearestSpeedStopIndex(1.85)).toBe(5);
    expect(normalizeSettings({ speed: 1.73 }).speed).toBe(1.73);
    expect(normalizeSettings({ speed: 0.5 }).speed).toBe(0.5);
    expect(normalizeSettings({ speed: 2 }).speed).toBe(2);
  });

  test("classifies arXiv ltx_equation tables and Wikipedia display math inside <p> as math blocks", () => {
    const html = `
      <html><head><title>Math Extraction</title></head><body>
        <article>
          <p>By definition, conditional probability gives:</p>
          <p>We write <math class="mwe-math-element mwe-math-element-block" display="block"><mi>P</mi><mo>(</mo><mi>A</mi><mo>|</mo><mi>B</mi><mo>)</mo><mo>=</mo><mfrac><mrow><mi>P</mi><mo>(</mo><mi>B</mi><mo>|</mo><mi>A</mi><mo>)</mo><mi>P</mi><mo>(</mo><mi>A</mi><mo>)</mo></mrow><mrow><mi>P</mi><mo>(</mo><mi>B</mi><mo>)</mo></mrow></mfrac></math> for non-zero denominator.</p>
          <table id="S3.E1" class="ltx_equation ltx_eqn_table">
            <tbody><tr><td><math display="block"><mi>E</mi><mo>=</mo><mi>m</mi><msup><mi>c</mi><mn>2</mn></msup></math></td><td>(1)</td></tr></tbody>
          </table>
        </article>
      </body></html>
    `;
    const { window: win, document: doc } = makeDoc(html);
    const walked = withHappyDomGlobals(win, () => walkRealWebDocument(doc, "math-doc", "detailed"));
    const mathSegs = walked.segments.filter((s) => s.kind === "math");
    expect(mathSegs.length).toBe(2);
    expect(walked.structuredBlocks).toBe(2);
    expect(mathSegs[0].raw_html).toContain("<math");
    expect(mathSegs[1].raw_html).toContain("<math");
    expect(mathSegs[1].raw_html).not.toContain("<table");
    const proseTexts = walked.segments.filter((s) => s.kind === "prose").map((s) => s.plain_text);
    expect(proseTexts.some((t) => t.includes("We write"))).toBe(true);
    expect(proseTexts.some((t) => t.includes("for non-zero denominator"))).toBe(true);
  });

  test("findSegmentIndexForElement resolves margin clicks via coordinates and first-click viewport/hint fallbacks", () => {
    const html = `
      <html><head><title>From Here Test</title></head><body>
        <article id="art">
          <p id="p1">First paragraph at the very top of the document.</p>
          <p id="p2">Second paragraph with a <a href="https://example.com/guide">guide link</a> inside.</p>
          <p id="p3">Third paragraph sitting lower in the scrolled viewport.</p>
          <p id="p4">Fourth paragraph below the third one.</p>
        </article>
      </body></html>
    `;
    const { window: win, document: doc } = makeDoc(html);
    const walked = withHappyDomGlobals(win, () => walkRealWebDocument(doc, "fh-doc", "detailed"));
    expect(walked.segments.length).toBe(4);

    // Mock bounding rects as if user scrolled so p3 is near the top of the viewport.
    const rects: Record<string, DOMRect> = {
      p1: { top: -400, bottom: -320, left: 40, right: 640, width: 600, height: 80, x: 40, y: -400, toJSON: () => ({}) },
      p2: { top: -220, bottom: -140, left: 40, right: 640, width: 600, height: 80, x: 40, y: -220, toJSON: () => ({}) },
      p3: { top: 60, bottom: 140, left: 40, right: 640, width: 600, height: 80, x: 40, y: 60, toJSON: () => ({}) },
      p4: { top: 180, bottom: 260, left: 40, right: 640, width: 600, height: 80, x: 40, y: 180, toJSON: () => ({}) },
    };
    for (const [id, rect] of Object.entries(rects)) {
      const el = doc.getElementById(id)!;
      el.getBoundingClientRect = () => rect;
    }
    Object.defineProperty(win, "innerHeight", { value: 700, configurable: true });

    // 1. Margin click on <article> at y=200 must resolve to p4 (index 3), NOT p1 (index 0).
    const art = doc.getElementById("art")!;
    const marginIdx = withHappyDomGlobals(win, () =>
      findSegmentIndexForElement(doc, art, walked.segments, { point: { x: 10, y: 200 } }),
    );
    expect(marginIdx).toBe(3);

    // 2. First right-click before injection with linkUrl hint resolves to p2 (index 1).
    const linkIdx = withHappyDomGlobals(win, () =>
      findSegmentIndexForElement(doc, null, walked.segments, {
        contextHint: { linkUrl: "https://example.com/guide" },
      }),
    );
    expect(linkIdx).toBe(1);

    // 3. First right-click before injection with selectionText hint resolves to p4 (index 3).
    const selHintIdx = withHappyDomGlobals(win, () =>
      findSegmentIndexForElement(doc, null, walked.segments, {
        contextHint: { selectionText: "below the third one" },
      }),
    );
    expect(selHintIdx).toBe(3);

    // 4. First right-click before injection with no hint falls back to topmost visible block p3 (index 2), NOT top of page.
    const viewportIdx = withHappyDomGlobals(win, () =>
      findSegmentIndexForElement(doc, null, walked.segments),
    );
    expect(viewportIdx).toBe(2);
  });
});

describe("Markdown and viewer-extension compatibility", () => {
  test("detects unrendered raw .md page and parses GFM table + display math + strips inline syntax", () => {
    const rawMd = `---
title: Demo
---
# Release Notes

Here is **bold** text with a [guide link](https://example.com/guide) and \`code()\`.

| Tier | Price |
| --- | --- |
| Free | $0 |
| Pro | $29 |

$$
x = \\frac{1}{2}
$$
`;
    const { window: win, document: doc } = makeDoc(
      `<html><body><pre>${rawMd}</pre></body></html>`,
      "https://example.com/README.md",
    );
    expect(isRawMarkdownDocument(doc, "https://example.com/README.md")).toBe(true);

    const parsed = withHappyDomGlobals(win, () =>
      parseRawMarkdownToSegments(rawMd, "readme-md", "README.md", "detailed"),
    );
    expect(parsed.segments.map((s) => s.kind)).toEqual(["heading", "prose", "table", "math"]);
    expect(parsed.segments[1].plain_text).toBe("Here is bold text with a guide link and code().");
    expect(parsed.segments[2].raw_html).toContain("<table><thead>");
    expect(parsed.segments[2].row_count).toBe(2);
    expect(parsed.structuredBlocks).toBe(2);
  });

  test("defers to articleExtractor when a Markdown viewer extension renders HTML", () => {
    const html = `
      <html><body>
        <article class="markdown-body">
          <h1>Rendered Markdown Title</h1>
          <p>Already converted to rich HTML by a viewer extension with full tables and prose.</p>
          <table><thead><tr><th>Key</th><th>Val</th></tr></thead><tbody><tr><td>A</td><td>1</td></tr></tbody></table>
        </article>
      </body></html>
    `;
    const { window: win, document: doc } = makeDoc(html, "https://example.com/notes.md");
    expect(isRawMarkdownDocument(doc, "https://example.com/notes.md")).toBe(false);
    const walked = withHappyDomGlobals(win, () => walkRealWebDocument(doc, "md-view", "detailed"));
    expect(walked.segments.map((s) => s.kind)).toEqual(["heading", "prose", "table"]);
  });
});

describe("PDF detection and block grouping", () => {
  test("detects Chrome native PDF viewer embed", () => {
    const { document: doc } = makeDoc(
      `<html><body><embed type="application/pdf" src="https://example.com/paper.pdf"></body></html>`,
      "https://example.com/paper.pdf",
    );
    const res = detectPdfContext(doc, "https://example.com/paper.pdf", "paper", "detailed");
    expect(res.kind).toBe("native_pdf");
  });

  test("extracts text layers from web PDF.js viewers", () => {
    const html = `
      <html><head><title>Web PDF</title></head><body>
        <div class="pdfViewer">
          <div class="page"><div class="textLayer"><span>First line hyper-</span><span>sonic speed.</span></div></div>
          <div class="page"><div class="textLayer"><span>Page two summary paragraph.</span></div></div>
        </div>
      </body></html>
    `;
    const { document: doc } = makeDoc(html, "https://example.com/viewer");
    const res = detectPdfContext(doc, "https://example.com/viewer", "web-pdf", "detailed");
    expect(res.kind).toBe("pdfjs");
    if (res.kind === "pdfjs") {
      expect(res.segments.length).toBe(2);
      expect(res.segments[0].plain_text).toBe("First line hypersonic speed.");
    }
  });

  test("groups PDF text runs into headings/prose, de-hyphenates, and drops repeated headers/page numbers", () => {
    const pages = [
      [
        { str: "Quarterly Technical Report", x: 50, y: 780, height: 9 },
        { str: "Introduction", x: 50, y: 720, height: 18 },
        { str: "Modern browsers support hyper-", x: 50, y: 690, height: 10 },
        { str: "efficient local neural audio.", x: 50, y: 676, height: 10 },
        { str: "1", x: 300, y: 30, height: 9 },
      ],
      [
        { str: "Quarterly Technical Report", x: 50, y: 780, height: 9 },
        { str: "Methods", x: 50, y: 720, height: 18 },
        { str: "We measure latency in milliseconds.", x: 50, y: 690, height: 10 },
        { str: "2", x: 300, y: 30, height: 9 },
      ],
      [
        { str: "Quarterly Technical Report", x: 50, y: 780, height: 9 },
        { str: "Results stay consistent across runs.", x: 50, y: 690, height: 10 },
        { str: "3", x: 300, y: 30, height: 9 },
      ],
    ];
    const blocks = groupPdfPagesToBlocks(pages);
    expect(blocks.some((b) => b.text.includes("Quarterly Technical Report"))).toBe(false);
    expect(blocks.some((b) => b.text === "1" || b.text === "2" || b.text === "3")).toBe(false);
    expect(blocks.map((b) => b.kind)).toEqual(["heading", "prose", "heading", "prose", "prose"]);
    expect(blocks[1].text).toBe("Modern browsers support hyperefficient local neural audio.");

    const segResult = pdfBlocksToSegments(blocks, "pdf-doc", "Report", "detailed");
    expect(segResult.segments.length).toBe(5);
    expect(segResult.segments[1].surrounding_context.heading_path).toEqual(["Introduction"]);
  });
});

describe("Extension dist artifact checks", () => {
  test("verifies built MV3 bundle layout and IIFE content script when dist exists", () => {
    const distDir = resolve(import.meta.dirname, "../dist");
    if (!existsSync(distDir)) {
      return;
    }
    const required = [
      "manifest.json",
      "background.js",
      "content.js",
      "popup.html",
      "offscreen.html",
      "reader.html",
      "icons/icon16.png",
      "icons/icon48.png",
      "icons/icon128.png",
      "ort/ort-wasm-simd-threaded.asyncify.mjs",
      "ort/ort-wasm-simd-threaded.asyncify.wasm",
      "vendor/neutts/neutts-web.mjs",
      "vendor/neutts/neutts-web.wasm",
      "vendor/pdfjs/pdf.worker.min.mjs",
    ];
    for (const rel of required) {
      expect(existsSync(join(distDir, rel))).toBe(true);
    }
    const contentJs = readFileSync(join(distDir, "content.js"), "utf-8");
    expect(/^import\s/m.test(contentJs)).toBe(false);

    // Ensure duplicate Vite-emitted ORT wasm assets are pruned.
    const assetsDir = join(distDir, "assets");
    const dupOrtWasms = readdirSync(assetsDir).filter(
      (name) => name.startsWith("ort-wasm-") && name.endsWith(".wasm"),
    );
    expect(dupOrtWasms).toEqual([]);

    // Ensure Chrome Web Store manifest excludes brevitech-tools remote code host.
    const manifest = JSON.parse(readFileSync(join(distDir, "manifest.json"), "utf-8")) as {
      host_permissions?: string[];
    };
    expect(manifest.host_permissions ?? []).not.toContain("https://brevitech-tools.static.hf.space/*");

    // Ensure NeuTTS worker uses bundled local .wasm under chrome-extension: + instantiateWasm.
    const neuttsWorkerSrc = readFileSync(
      resolve(import.meta.dirname, "../../workbench/src/tts/neutts.worker.ts"),
      "utf-8",
    );
    expect(neuttsWorkerSrc).toContain("WebAssembly.compile");
    expect(neuttsWorkerSrc).toContain("instantiateWasm");
    expect(neuttsWorkerSrc).toContain("/vendor/neutts/neutts-web.wasm");
    expect(neuttsWorkerSrc).not.toContain("wasmBinary:");

    // Ensure Student ONNX worker configures asyncify WASM + single thread under chrome-extension:.
    const studentWorkerSrc = readFileSync(
      resolve(import.meta.dirname, "../../workbench/src/llm/student.worker.ts"),
      "utf-8",
    );
    expect(studentWorkerSrc).toContain("ort-wasm-simd-threaded.asyncify.mjs");
    expect(studentWorkerSrc).toContain("ort-wasm-simd-threaded.asyncify.wasm");
    expect(studentWorkerSrc).toContain("numThreads = 1");
    expect(studentWorkerSrc).toContain("evictStaleModelCacheEntries");
    expect(studentWorkerSrc).not.toContain('features?.has?.("shader-f16")');
    expect(studentWorkerSrc).not.toContain("detectWebGpuF16Available");

    // Verify bundled dist assets reflect q4 migration & auto cache eviction.
    const studentBundleName = readdirSync(assetsDir).find(
      (name) => name.startsWith("student.worker-") && name.endsWith(".js"),
    );
    expect(studentBundleName).toBeDefined();
    const studentBundle = readFileSync(join(assetsDir, studentBundleName!), "utf-8");
    expect(studentBundle).toContain("ort-wasm-simd-threaded.asyncify.mjs");
    expect(studentBundle).toContain("ort-wasm-simd-threaded.asyncify.wasm");
    expect(studentBundle).toContain("numThreads");
    expect(studentBundle).toContain("model_q4f16.onnx");
    expect(studentBundle).not.toContain("detectWebGpuF16Available");

    const popupHtml = readFileSync(join(distDir, "popup.html"), "utf-8");
    expect(popupHtml).toContain("q4 ONNX");
    expect(popupHtml).not.toContain("q4f16 ONNX");
  });
});
