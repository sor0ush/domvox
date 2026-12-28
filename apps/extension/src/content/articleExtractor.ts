import type {
  BlockKind,
  ReadingMode,
  SegmentBlock,
  SurroundingContext,
} from "../../../../contracts/schema.ts";
import {
  extractCleanElementText,
  generateBaselineSpokenText,
  normalizeWhitespace,
} from "../../../workbench/src/dom/speechBaseline.ts";

export interface ArticleWalkResult {
  segments: SegmentBlock[];
  baselineSpokenBySegId: Record<string, string>;
  documentTitle: string | null;
  articleRoot: Element | null;
  filteredNoiseNodes: number;
  structuredBlocks: number;
}

export const HARD_SKIP_TAGS = new Set([
  "SCRIPT",
  "STYLE",
  "NOSCRIPT",
  "TEMPLATE",
  "META",
  "LINK",
  "NAV",
  "FOOTER",
  "ASIDE",
  "DIALOG",
  "FORM",
  "MENU",
  "IFRAME",
  "CANVAS",
  "AUDIO",
  "VIDEO",
  "BUTTON",
  "SELECT",
  "INPUT",
  "TEXTAREA",
  "SVG",
  "PATH",
]);

const CONTAINER_TAGS = new Set(["DIV", "SECTION", "ARTICLE", "MAIN", "FIGURE"]);

const BLOCK_SELECTOR =
  "h1,h2,h3,h4,h5,h6,table,pre,ul,ol,dl,p,blockquote,figcaption,.katex-display,math[display='block'],mjx-container[display='true']";

const HEADING_LEVEL_MAP: Record<string, number> = {
  H1: 1,
  H2: 2,
  H3: 3,
  H4: 4,
  H5: 5,
  H6: 6,
};

const NOISE_ROLES = new Set([
  "navigation",
  "banner",
  "contentinfo",
  "complementary",
  "search",
  "menubar",
  "menu",
  "toolbar",
  "tablist",
  "dialog",
  "alertdialog",
  "status",
]);

// Explicit ad/cookie/comment/chrome tokens that override positive container hints.
const STRONG_NOISE_RE =
  /(?:^|[\s_-])(?:ad|ads|adsense|ad-slot|adslot|ad-container|ad-unit|advert|advertisement|sponsored|sponsor|promo-box|promoted|cookie|cookies|consent|gdpr|onetrust|cybot|cc-banner|modal|popup|paywall-banner|newsletter|subscribe-box|signup-box|outbrain|taboola|disqus|comments?|comment-section|social-share|share-buttons?|share-bar|mw-editsection|noprint|catlinks|navbox|ambox|hatnote|reference-list-actions|notion-sidebar|notion-sidebar-container|notion-topbar|notion-help-button|notion-ai-button|notion-scroller-gutter)(?:$|[\s_-])/i;

// Secondary boilerplate hints skipped when element is not a positive content wrapper.
const UNLIKELY_NOISE_RE =
  /(?:^|[\s_-])(?:sidebar|side-bar|rail|widget|breadcrumb|breadcrumbs|pagination|pager|navbar|nav-bar|masthead|site-header|site-footer|page-header|page-footer|footer|social|related|recommended|trending|more-stories|read-next|author-bio|byline-links|toc|table-of-contents|sidebar-menu|overlay|floating-bar|toolbar|sticky-header|menu-drawer)(?:$|[\s_-])/i;

const POSITIVE_CONTENT_RE =
  /(?:^|[\s_-])(?:article|article-body|article-content|post|post-content|post-body|entry-content|main-content|markdown-body|mw-parser-output|ltx_document|story-body|story-content|prose|doc-content|content-body|blog-post|readable|notion-page-content)(?:$|[\s_-])/i;

const SR_ONLY_RE = /(?:^|[\s_-])(?:sr-only|visually-hidden|screen-reader-text)(?:$|[\s_-])/i;

const LAYOUT_TABLE_CLASS_RE =
  /(?:^|[\s_-])(?:highlighttable|blob-code|navbox|ambox|infobox-footer|sidebar|metadata)(?:$|[\s_-])/i;

export function truncateContext(text: string | null, maxLen = 240): string | null {
  if (!text) return null;
  const normalized = normalizeWhitespace(text);
  if (!normalized) return null;
  if (normalized.length <= maxLen) return normalized;
  return `${normalized.slice(0, maxLen - 1).trimEnd()}…`;
}

function getIdentityTokens(el: Element): string {
  const id = el.getAttribute("id") ?? "";
  const cls = typeof el.className === "string" ? el.className : el.getAttribute("class") ?? "";
  const dataTestId = el.getAttribute("data-testid") ?? "";
  return `${id} ${cls} ${dataTestId}`.trim();
}

function isMathAssistiveNode(el: Element): boolean {
  if (el.classList.contains("katex-mathml")) return true;
  if (el.tagName.toUpperCase() === "MJX-ASSISTIVE-MML") return true;
  if (el.classList.contains("MJX_Assistive_MathML")) return true;
  if (el.closest(".katex-mathml, mjx-assistive-mml, .MJX_Assistive_MathML") !== null) {
    return true;
  }
  return false;
}

function isElementHidden(el: Element, doc: Document): boolean {
  if (el.hasAttribute("hidden")) return true;
  if (el.getAttribute("aria-hidden") === "true" && !isMathAssistiveNode(el)) return true;

  const cls = typeof el.className === "string" ? el.className : el.getAttribute("class") ?? "";
  if (SR_ONLY_RE.test(cls) && !isMathAssistiveNode(el)) return true;

  const inlineStyle = (el.getAttribute("style") ?? "").toLowerCase();
  if (
    /display\s*:\s*none/.test(inlineStyle) ||
    /visibility\s*:\s*hidden/.test(inlineStyle) ||
    /opacity\s*:\s*0(?:\s*;|\s*$)/.test(inlineStyle)
  ) {
    return true;
  }

  const win = doc.defaultView;
  if (win && typeof win.getComputedStyle === "function" && !isMathAssistiveNode(el)) {
    try {
      const style = win.getComputedStyle(el);
      if (style.display === "none" || style.visibility === "hidden" || style.opacity === "0") {
        return true;
      }
    } catch {
      // Ignore getComputedStyle issues in detached or synthetic DOMs.
    }
  }
  return false;
}

export function isNoiseElement(el: Element, doc: Document): boolean {
  if (el.id === "domvox-shadow-host" || el.hasAttribute("data-domvox-ui")) {
    return true;
  }
  const tag = el.tagName.toUpperCase();
  if (tag === "HTML" || tag === "BODY") return false;
  if (HARD_SKIP_TAGS.has(tag)) return true;
  if (isElementHidden(el, doc)) return true;

  const role = (el.getAttribute("role") ?? "").trim().toLowerCase();
  if (role && NOISE_ROLES.has(role)) return true;

  // Keep <header> only when inside an article/main and it holds the main headline without <nav>.
  if (tag === "HEADER") {
    const insideArticle = el.closest("article, main, [role='main']") !== null;
    const hasHeadline = el.querySelector("h1") !== null;
    const hasNav = el.querySelector("nav, [role='navigation']") !== null;
    if (!insideArticle || !hasHeadline || hasNav) {
      return true;
    }
  }

  const tokens = getIdentityTokens(el);
  if (!tokens) return false;

  if (STRONG_NOISE_RE.test(tokens)) {
    // Do not drop an entire article root just because a class includes e.g. "ad-free".
    if (tag === "ARTICLE" || tag === "MAIN") return false;
    // Allow explicit math assistive wrappers.
    if (isMathAssistiveNode(el)) return false;
    return true;
  }

  if (UNLIKELY_NOISE_RE.test(tokens) && !POSITIVE_CONTENT_RE.test(tokens)) {
    if (tag === "ARTICLE" || tag === "MAIN" || tag === "TABLE") return false;
    return true;
  }

  return false;
}

export function computeLinkDensity(el: Element): number {
  const fullText = normalizeWhitespace(el.textContent ?? "");
  if (!fullText) return 0;
  const links = Array.from(el.querySelectorAll("a"));
  if (links.length === 0) return 0;
  let linkChars = 0;
  for (const link of links) {
    linkChars += normalizeWhitespace(link.textContent ?? "").length;
  }
  return Math.min(1, linkChars / fullText.length);
}

function isHighLinkDensityChrome(el: Element): boolean {
  const tag = el.tagName.toUpperCase();
  if (
    tag === "ARTICLE" ||
    tag === "MAIN" ||
    tag === "TABLE" ||
    tag === "P" ||
    tag === "PRE" ||
    tag === "BLOCKQUOTE" ||
    HEADING_LEVEL_MAP[tag] !== undefined
  ) {
    return false;
  }
  const text = normalizeWhitespace(el.textContent ?? "");
  if (!text || text.length > 600) return false;
  const linkCount = el.querySelectorAll("a").length;
  if (linkCount < 2) return false;
  return computeLinkDensity(el) > 0.55;
}

export function isLayoutTable(table: Element): boolean {
  if (table.tagName.toUpperCase() !== "TABLE") return false;
  const role = (table.getAttribute("role") ?? "").toLowerCase();
  if (role === "presentation" || role === "none") return true;

  const tokens = getIdentityTokens(table);
  if (tokens && LAYOUT_TABLE_CLASS_RE.test(tokens)) return true;

  const htmlTable = table as HTMLTableElement;
  const rows = Array.from(htmlTable.rows ?? table.querySelectorAll("tr"));
  if (rows.length === 0) return true;

  // Code line-number tables typically have two cells containing <pre>.
  if (table.querySelectorAll("pre").length > 0 && table.querySelectorAll("th").length === 0) {
    return true;
  }

  let maxCols = 0;
  let hasHeaderCell = false;
  for (const row of rows) {
    const cells = Array.from(row.cells ?? row.querySelectorAll("td,th"));
    if (cells.length > maxCols) maxCols = cells.length;
    if (cells.some((cell) => cell.tagName.toUpperCase() === "TH")) {
      hasHeaderCell = true;
    }
  }

  // Single-column or 1x1 wrapper table containing nested block prose/headings/articles.
  if (!hasHeaderCell && maxCols <= 1) {
    if (table.querySelector("p, article, main, h1, h2, h3, table")) {
      return true;
    }
  }
  return false;
}

const DISPLAY_MATH_SELECTOR =
  ".katex-display, math[display='block'], mjx-container[display='true'], .mwe-math-element-block";

function isEquationLayoutTable(el: Element): boolean {
  if (el.tagName.toUpperCase() !== "TABLE") return false;
  const cls = typeof el.className === "string" ? el.className : el.getAttribute("class") ?? "";
  return /(?:^|\s)(?:ltx_equation|ltx_equationgroup|ltx_eqn_table)(?:\s|$)/i.test(cls) &&
    el.querySelector("math") !== null;
}

function isDisplayMathOnlyWrapper(el: Element): boolean {
  const tag = el.tagName.toUpperCase();
  if (tag !== "DIV" && tag !== "P") return false;
  const nonMathSelector = BLOCK_SELECTOR.replace(
    ",.katex-display,math[display='block'],mjx-container[display='true']",
    "",
  );
  if (el.querySelector(nonMathSelector) !== null) return false;
  const displayMathNodes = Array.from(el.querySelectorAll(DISPLAY_MATH_SELECTOR));
  if (displayMathNodes.length !== 1) return false;
  // Treat wrapper as pure display math only when no meaningful non-math prose surrounds it.
  const clone = el.cloneNode(true) as Element;
  for (const m of Array.from(clone.querySelectorAll(DISPLAY_MATH_SELECTOR))) {
    m.remove();
  }
  const leftover = normalizeWhitespace(clone.textContent ?? "").replace(/^[\s.,;:()[\]]+|[\s.,;:()[\]]+$/g, "");
  return leftover.length === 0;
}

function isSingleMathWrapper(el: Element): boolean {
  if (el.tagName.toUpperCase() !== "DIV") return false;
  const nonMathSelector = BLOCK_SELECTOR.replace(
    ",.katex-display,math[display='block'],mjx-container[display='true']",
    "",
  );
  if (el.querySelector(nonMathSelector) !== null) return false;
  const children = Array.from(el.children).filter(
    (child) => !HARD_SKIP_TAGS.has(child.tagName.toUpperCase()),
  );
  if (children.length !== 1) return false;
  const only = children[0];
  return (
    only.tagName.toUpperCase() === "MATH" ||
    only.classList.contains("katex-display") ||
    (only.tagName.toUpperCase() === "MJX-CONTAINER" && only.getAttribute("display") === "true")
  );
}

function hasDirectText(el: Element): boolean {
  for (const child of Array.from(el.childNodes)) {
    if (child.nodeType === Node.TEXT_NODE && (child.textContent ?? "").trim().length > 0) {
      return true;
    }
  }
  return false;
}

function hasNonEmptyContainerChild(el: Element): { count: number; hasAny: boolean } {
  let count = 0;
  for (const child of Array.from(el.children)) {
    if (CONTAINER_TAGS.has(child.tagName.toUpperCase()) && extractCleanElementText(child).length > 0) {
      count += 1;
    }
  }
  return { count, hasAny: count > 0 };
}

export function classifyRealElement(el: Element): BlockKind | null {
  const tag = el.tagName.toUpperCase();
  if (HEADING_LEVEL_MAP[tag] !== undefined) return "heading";
  if (el.getAttribute("role") === "heading") {
    const hasNestedBlock = el.querySelector(`${BLOCK_SELECTOR},[role='heading']`) !== null;
    if (!hasNestedBlock && !hasNonEmptyContainerChild(el).hasAny) {
      return "heading";
    }
  }
  if (tag === "TABLE") {
    if (isEquationLayoutTable(el)) return "math";
    return isLayoutTable(el) ? null : "table";
  }
  if (el.classList.contains("katex-display")) return "math";
  if (tag === "MATH" && el.getAttribute("display") === "block") return "math";
  if (tag === "MJX-CONTAINER" && el.getAttribute("display") === "true") return "math";
  if (isSingleMathWrapper(el) || isDisplayMathOnlyWrapper(el)) return "math";
  if (tag === "PRE") return "code";
  if (tag === "UL" || tag === "OL" || tag === "DL") return "list";
  if (tag === "P" || tag === "BLOCKQUOTE") return "prose";
  if (tag === "FIGCAPTION") return "caption";

  if (CONTAINER_TAGS.has(tag)) {
    const hasBlockDescendant = el.querySelector(`${BLOCK_SELECTOR},[role='heading']`) !== null;
    if (hasBlockDescendant) return null;
    const containerChildren = hasNonEmptyContainerChild(el);
    // Avoid collapsing div-based layouts (Notion, ProseMirror, React apps) into one giant prose block.
    if (containerChildren.count >= 2) return null;
    if (containerChildren.hasAny && !hasDirectText(el)) return null;
    if (extractCleanElementText(el).length > 0) {
      return "prose";
    }
  }
  return null;
}

function scoreArticleCandidate(el: Element, doc: Document): number {
  if (isNoiseElement(el, doc)) return -1000;
  const tag = el.tagName.toUpperCase();
  const tokens = getIdentityTokens(el);

  let score = 0;
  if (tag === "ARTICLE") score += 28;
  else if (tag === "MAIN" || el.getAttribute("role") === "main") score += 22;
  else if (tag === "SECTION") score += 6;

  if (POSITIVE_CONTENT_RE.test(tokens)) score += 25;
  if (UNLIKELY_NOISE_RE.test(tokens) && !POSITIVE_CONTENT_RE.test(tokens)) score -= 25;

  const paragraphs = Array.from(el.querySelectorAll("p")).filter(
    (p) => !isNoiseElement(p, doc),
  );
  for (const p of paragraphs) {
    const text = normalizeWhitespace(p.textContent ?? "");
    if (text.length < 25) continue;
    const commas = (text.match(/,/g) ?? []).length;
    score += 1 + commas + Math.min(Math.floor(text.length / 100), 3);
  }

  // Score block-editor leaf text blocks (Notion, Docs, ProseMirror) like paragraphs.
  const editorBlocks = Array.from(
    el.querySelectorAll("[data-block-id], [contenteditable='true']"),
  ).filter((blk) => {
    if (isNoiseElement(blk, doc)) return false;
    if (blk.querySelector("p, [data-block-id], [contenteditable='true']") !== null) return false;
    return true;
  });
  for (const blk of editorBlocks) {
    const text = normalizeWhitespace(blk.textContent ?? "");
    if (text.length < 25) continue;
    const commas = (text.match(/,/g) ?? []).length;
    score += 1 + commas + Math.min(Math.floor(text.length / 100), 3);
  }

  // Reward structured data tables and display math inside the candidate container.
  const dataTables = Array.from(el.querySelectorAll("table")).filter(
    (t) => !isNoiseElement(t, doc) && !isLayoutTable(t),
  );
  score += dataTables.length * 4;

  const mathBlocks = el.querySelectorAll(
    ".katex-display, math[display='block'], mjx-container[display='true']",
  );
  score += mathBlocks.length * 3;

  const density = computeLinkDensity(el);
  return score * (1 - density);
}

export function findArticleRoot(doc: Document): Element | null {
  const body = doc.body;
  if (!body) return null;

  const explicitSelectors = [
    ".notion-page-content",
    "[data-content-editable-root='true']",
    "#mw-content-text .mw-parser-output",
    ".markdown-body",
    ".ltx_document",
    "article",
    "main",
    "[role='main']",
  ];

  // Collect strong explicit roots plus general container candidates.
  const candidateSet = new Set<Element>();
  for (const selector of explicitSelectors) {
    for (const el of Array.from(body.querySelectorAll(selector))) {
      if (!isNoiseElement(el, doc)) {
        candidateSet.add(el);
      }
    }
  }
  for (const el of Array.from(body.querySelectorAll("section, div"))) {
    if (
      el.querySelector(
        "p, table, .katex-display, math[display='block'], mjx-container, [data-block-id], [contenteditable='true']",
      ) &&
      !isNoiseElement(el, doc)
    ) {
      candidateSet.add(el);
    }
  }

  let bestEl: Element | null = null;
  let bestScore = -Infinity;

  for (const candidate of candidateSet) {
    const score = scoreArticleCandidate(candidate, doc);
    if (score > bestScore) {
      bestScore = score;
      bestEl = candidate;
    }
  }

  // On short docs/pricing tables/dashboards with low text score, fall back to filtered body.
  if (!bestEl || bestScore < 4) {
    return body;
  }
  return bestEl;
}

function findExternalHeadline(doc: Document, root: Element): Element | null {
  if (root === doc.body) return null;
  if (root.querySelector("h1, [role='heading'][aria-level='1']") !== null) return null;
  for (const h1 of Array.from(
    doc.querySelectorAll(
      "h1, [role='heading'][aria-level='1'], .notion-page-block h1, .notion-page-block [contenteditable='true']",
    ),
  )) {
    if (h1.closest("#domvox-shadow-host, [data-domvox-ui]")) continue;
    if (isElementHidden(h1, doc)) continue;
    const text = extractCleanElementText(h1);
    if (!text) continue;
    // Skip tiny nav/logo h1s inside a <nav>.
    if (h1.closest("nav, [role='navigation'], footer, aside, .notion-sidebar, .notion-topbar")) continue;
    return h1;
  }
  return null;
}

function countTableRows(table: HTMLTableElement): number {
  const rows = Array.from(table.rows ?? table.querySelectorAll("tr"));
  if (rows.length === 0) return 0;
  const hasThead = rows.some((r) => r.parentElement?.tagName.toUpperCase() === "THEAD");
  let dataRows = 0;
  for (let i = 0; i < rows.length; i += 1) {
    const row = rows[i];
    const inThead = row.parentElement?.tagName.toUpperCase() === "THEAD";
    const cells = Array.from(row.cells ?? row.querySelectorAll("td,th"));
    const allTh = cells.length > 0 && cells.every((cell) => cell.tagName.toUpperCase() === "TH");
    if (inThead || allTh) continue;
    if (!hasThead && i === 0) continue;
    const isFullSpanNote =
      cells.length === 1 &&
      (Number.parseInt(cells[0].getAttribute("colspan") ?? "1", 10) || 1) >= 2;
    if (isFullSpanNote) continue;
    dataRows += 1;
  }
  return dataRows;
}

export function extractRawHtmlForSegment(el: Element, kind: BlockKind): string {
  if (kind === "math") {
    // Prefer compact MathML from MathJax v3 assistive node over verbose inline SVG paths.
    const assistiveMath = el.querySelector("mjx-assistive-mml math, .MJX_Assistive_MathML math");
    if (assistiveMath) {
      return assistiveMath.outerHTML;
    }
    // For LaTeXML/arXiv equation tables or single-equation wrappers, pass clean <math> elements
    // instead of layout table boilerplate.
    const tag = el.tagName.toUpperCase();
    if (tag !== "MATH" && !el.classList.contains("katex-display")) {
      const mathNodes = Array.from(el.querySelectorAll("math"));
      if (mathNodes.length === 1) {
        return mathNodes[0].outerHTML;
      }
      if (mathNodes.length > 1) {
        return `<div class="math-group">${mathNodes.map((m) => m.outerHTML).join("")}</div>`;
      }
    }
  }
  return el.outerHTML;
}

export function injectDomvoxHighlightStyles(doc: Document): void {
  if (doc.querySelector('style[data-domvox-style="true"]')) return;
  const style = doc.createElement("style");
  style.setAttribute("data-domvox-style", "true");
  style.textContent = `
    [data-seg-id] {
      border-radius: 4px;
      transition: background-color 140ms ease, outline-color 140ms ease;
    }
    [data-domvox-session="true"] [data-seg-id] {
      cursor: pointer;
    }
    [data-seg-id][data-domvox-active="true"] {
      outline: 2px solid #2563eb !important;
      outline-offset: 3px;
      background-color: rgba(219, 234, 254, 0.55) !important;
    }
  `;
  (doc.head ?? doc.body).appendChild(style);
}

export function splitLongProseForStreaming(text: string, maxChars = 220): string[] {
  const normalized = normalizeWhitespace(text);
  if (normalized.length <= 260) {
    return normalized ? [normalized] : [];
  }
  const sentences = normalized
    .split(/(?<=[.!?…])\s+/)
    .map((s) => s.trim())
    .filter(Boolean);
  if (sentences.length === 0) return [normalized];

  const chunks: string[] = [];
  let current = "";

  const pushOversized = (sentence: string): void => {
    const words = sentence.split(/\s+/);
    let buf = "";
    for (const word of words) {
      if (!buf) {
        buf = word;
      } else if (buf.length + 1 + word.length <= maxChars) {
        buf = `${buf} ${word}`;
      } else {
        chunks.push(buf);
        buf = word;
      }
    }
    if (buf) chunks.push(buf);
  };

  for (const sentence of sentences) {
    if (sentence.length > maxChars) {
      if (current) {
        chunks.push(current);
        current = "";
      }
      pushOversized(sentence);
      continue;
    }
    if (!current) {
      current = sentence;
    } else if (current.length + 1 + sentence.length <= maxChars) {
      current = `${current} ${sentence}`;
    } else {
      chunks.push(current);
      current = sentence;
    }
  }
  if (current) chunks.push(current);
  return chunks;
}

export function clearDomvoxHighlightAttrs(doc: Document): void {
  doc.body?.removeAttribute("data-domvox-session");
  for (const existing of Array.from(doc.querySelectorAll("[data-seg-id], [data-seg-ids]"))) {
    existing.removeAttribute("data-seg-id");
    existing.removeAttribute("data-seg-ids");
    existing.removeAttribute("data-domvox-active");
  }
}

export function walkRealWebDocument(
  doc: Document,
  docId: string,
  readingMode: ReadingMode,
  options?: { rootOverride?: Element | null },
): ArticleWalkResult {
  const body = doc.body;
  if (!body) {
    return {
      segments: [],
      baselineSpokenBySegId: {},
      documentTitle: null,
      articleRoot: null,
      filteredNoiseNodes: 0,
      structuredBlocks: 0,
    };
  }

  injectDomvoxHighlightStyles(doc);
  clearDomvoxHighlightAttrs(doc);
  body.setAttribute("data-domvox-session", "true");

  const documentTitle = truncateContext(doc.title || null, 200);
  const articleRoot = options?.rootOverride ?? findArticleRoot(doc) ?? body;
  const headingStack: Array<{ level: number; text: string }> = [];
  const collected: Array<{
    el: Element;
    kind: BlockKind;
    headingPath: string[];
    caption: string | null;
    overridePlainText?: string;
  }> = [];
  let filteredNoiseNodes = 0;

  // Include external headline if it sits in a sibling <header> outside the article root.
  const externalH1 = options?.rootOverride ? null : findExternalHeadline(doc, articleRoot);
  if (externalH1) {
    const h1Text = extractCleanElementText(externalH1);
    if (h1Text) {
      headingStack.push({ level: 1, text: h1Text });
      collected.push({
        el: externalH1,
        kind: "heading",
        headingPath: [h1Text],
        caption: null,
      });
    }
  }

  function walk(node: Element): void {
    if (isNoiseElement(node, doc) || isHighLinkDensityChrome(node)) {
      filteredNoiseNodes += 1;
      return;
    }

    const kind = classifyRealElement(node);
    if (kind !== null) {
      const plain = extractCleanElementText(node);
      if (!plain) return;

      // Wikipedia and academic articles often place <math display="block"> inline inside a <p>.
      // Split such paragraphs cleanly into prose + math segments so the Student ONNX model rewrites the formula.
      if (kind === "prose" && node.tagName.toUpperCase() === "P") {
        const displayMathChildren = Array.from(node.querySelectorAll(DISPLAY_MATH_SELECTOR)).filter(
          (m) => m.parentElement === node || m.closest("p") === node,
        );
        if (displayMathChildren.length > 0) {
          const pieces: Array<{ kind: BlockKind; el: Element; text: string }> = [];
          let proseBuf = "";
          const flushProse = (): void => {
            const clean = normalizeWhitespace(proseBuf);
            proseBuf = "";
            if (clean && clean.replace(/^[\s.,;:()[\]]+|[\s.,;:()[\]]+$/g, "").length > 0) {
              pieces.push({ kind: "prose", el: node, text: clean });
            }
          };
          for (const child of Array.from(node.childNodes)) {
            if (child.nodeType === Node.ELEMENT_NODE) {
              const childEl = child as Element;
              const isDisplayMath =
                childEl.matches(DISPLAY_MATH_SELECTOR) ||
                (childEl.tagName.toUpperCase() === "SPAN" &&
                  childEl.classList.contains("mwe-math-element-block"));
              if (isDisplayMath) {
                flushProse();
                const mText = extractCleanElementText(childEl);
                if (mText) {
                  pieces.push({ kind: "math", el: childEl, text: mText });
                }
                continue;
              }
              proseBuf += ` ${extractCleanElementText(childEl)}`;
            } else if (child.nodeType === Node.TEXT_NODE) {
              proseBuf += child.textContent ?? "";
            }
          }
          flushProse();
          if (pieces.some((p) => p.kind === "math")) {
            for (const piece of pieces) {
              collected.push({
                el: piece.el,
                kind: piece.kind,
                headingPath: headingStack.map((item) => item.text),
                caption: null,
                overridePlainText: piece.kind === "prose" ? piece.text : undefined,
              });
            }
            return;
          }
        }
      }

      if (kind === "heading") {
        const level = HEADING_LEVEL_MAP[node.tagName.toUpperCase()] ?? 6;
        while (headingStack.length > 0 && headingStack[headingStack.length - 1].level >= level) {
          headingStack.pop();
        }
        headingStack.push({ level, text: plain });
      }

      const captionEl = kind === "table" ? node.querySelector("caption") : null;
      const caption = captionEl ? truncateContext(extractCleanElementText(captionEl), 240) : null;

      collected.push({
        el: node,
        kind,
        headingPath: headingStack.map((item) => item.text),
        caption,
      });
      return;
    }

    for (const child of Array.from(node.children)) {
      walk(child);
    }
  }

  if (articleRoot !== body && classifyRealElement(articleRoot) !== null) {
    walk(articleRoot);
  } else {
    for (const child of Array.from(articleRoot.children)) {
      walk(child);
    }
  }

  const plainTexts = collected.map(
    (entry) => entry.overridePlainText ?? extractCleanElementText(entry.el),
  );
  const segments: SegmentBlock[] = [];
  const baselineSpokenBySegId: Record<string, string> = {};
  let structuredBlocks = 0;

  const appendSegIdToElement = (el: Element, segIds: string[]): void => {
    if (segIds.length === 0) return;
    if (!el.getAttribute("data-seg-id")) {
      el.setAttribute("data-seg-id", segIds[0]);
    }
    const existing = (el.getAttribute("data-seg-ids") ?? "").trim().split(/\s+/).filter(Boolean);
    const merged = [...existing, ...segIds];
    el.setAttribute("data-seg-ids", merged.join(" "));
  };

  for (let i = 0; i < collected.length; i += 1) {
    const entry = collected[i];
    const plainText = plainTexts[i];
    const precedingText = i > 0 ? truncateContext(plainTexts[i - 1], 240) : null;
    const followingText = i + 1 < plainTexts.length ? truncateContext(plainTexts[i + 1], 240) : null;
    const surroundingContext: SurroundingContext = {
      document_title: documentTitle,
      heading_path: entry.headingPath,
      preceding_text: precedingText,
      following_text: followingText,
      caption: entry.caption,
    };

    if (entry.kind === "prose" && plainText.length > 260) {
      const proseChunks = splitLongProseForStreaming(plainText, 220);
      const elementSegIds: string[] = [];
      for (const chunk of proseChunks) {
        const segmentId = `seg-${String(segments.length + 1).padStart(3, "0")}`;
        elementSegIds.push(segmentId);
        const segment: SegmentBlock = {
          segment_id: segmentId,
          doc_id: docId,
          order_index: segments.length,
          kind: "prose",
          raw_html: `<p>${chunk.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")}</p>`,
          plain_text: chunk,
          surrounding_context: surroundingContext,
          reading_mode: readingMode,
          char_count: chunk.length,
          row_count: null,
        };
        segments.push(segment);
        baselineSpokenBySegId[segmentId] = chunk;
      }
      appendSegIdToElement(entry.el, elementSegIds);
      continue;
    }

    const segmentId = `seg-${String(segments.length + 1).padStart(3, "0")}`;
    appendSegIdToElement(entry.el, [segmentId]);
    if (entry.kind === "table" || entry.kind === "math") {
      structuredBlocks += 1;
    }

    const rowCount =
      entry.kind === "table" && entry.el.tagName.toUpperCase() === "TABLE"
        ? countTableRows(entry.el as HTMLTableElement)
        : null;

    const rawHtml =
      entry.overridePlainText !== undefined
        ? `<p>${plainText.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")}</p>`
        : extractRawHtmlForSegment(entry.el, entry.kind);

    const segment: SegmentBlock = {
      segment_id: segmentId,
      doc_id: docId,
      order_index: segments.length,
      kind: entry.kind,
      raw_html: rawHtml,
      plain_text: plainText,
      surrounding_context: surroundingContext,
      reading_mode: readingMode,
      char_count: plainText.length,
      row_count: rowCount,
    };

    segments.push(segment);
    baselineSpokenBySegId[segmentId] =
      entry.overridePlainText !== undefined
        ? plainText
        : generateBaselineSpokenText(segment, entry.el, readingMode);
  }

  return {
    segments,
    baselineSpokenBySegId,
    documentTitle,
    articleRoot,
    filteredNoiseNodes,
    structuredBlocks,
  };
}

export interface FindSegmentOptions {
  point?: { x: number; y: number } | null;
  contextHint?: { selectionText?: string; linkUrl?: string };
}

function resolveSegIdToIndex(
  doc: Document,
  segId: string,
  segments?: readonly SegmentBlock[],
): number {
  if (segments && segments.length > 0) {
    const idx = segments.findIndex((s) => s.segment_id === segId);
    if (idx >= 0) return idx;
  }
  const all = Array.from(doc.querySelectorAll("[data-seg-id]"));
  const idx = all.findIndex((el) => el.getAttribute("data-seg-id") === segId);
  return idx >= 0 ? idx : 0;
}

function isRectVisibleInViewport(rect: DOMRect, viewportHeight: number): boolean {
  return (rect.width > 0 || rect.height > 0) && rect.bottom > 16 && rect.top < viewportHeight - 16;
}

function findNearestTaggedElementToPoint(
  candidates: readonly Element[],
  point: { x: number; y: number },
): Element | null {
  let hasLayout = false;
  let bestBandEl: Element | null = null;
  let bestBandDx = Infinity;
  let bestBelowEl: Element | null = null;
  let bestBelowDy = Infinity;
  let bestOverallEl: Element | null = null;
  let bestOverallDist = Infinity;

  for (const el of candidates) {
    if (typeof el.getBoundingClientRect !== "function") continue;
    const rect = el.getBoundingClientRect();
    if (rect.width === 0 && rect.height === 0) continue;
    hasLayout = true;

    const dx =
      point.x < rect.left ? rect.left - point.x : point.x > rect.right ? point.x - rect.right : 0;
    const dy =
      point.y < rect.top ? rect.top - point.y : point.y > rect.bottom ? point.y - rect.bottom : 0;

    if (point.y >= rect.top - 4 && point.y <= rect.bottom + 4) {
      if (dx < bestBandDx) {
        bestBandDx = dx;
        bestBandEl = el;
      }
    } else if (rect.top >= point.y && rect.top - point.y < bestBelowDy) {
      bestBelowDy = rect.top - point.y;
      bestBelowEl = el;
    }

    const dist = dy * 2 + dx * 0.25;
    if (dist < bestOverallDist) {
      bestOverallDist = dist;
      bestOverallEl = el;
    }
  }

  if (!hasLayout) return null;
  if (bestBandEl) return bestBandEl;
  if (bestBelowEl && bestBelowDy <= 80) return bestBelowEl;
  return bestOverallEl;
}

function findTopmostVisibleTaggedElement(doc: Document): Element | null {
  const win = doc.defaultView;
  const viewportHeight = win?.innerHeight ?? 0;
  if (viewportHeight <= 0) return null;

  const all = Array.from(doc.querySelectorAll("[data-seg-id]"));
  let bestInView: Element | null = null;
  let bestTop = Infinity;
  let firstIntersecting: Element | null = null;
  let hasLayout = false;

  for (const el of all) {
    if (typeof el.getBoundingClientRect !== "function") continue;
    const rect = el.getBoundingClientRect();
    if (rect.width === 0 && rect.height === 0) continue;
    hasLayout = true;
    if (!isRectVisibleInViewport(rect, viewportHeight)) continue;
    if (!firstIntersecting) firstIntersecting = el;
    if (rect.top >= -8 && rect.top < bestTop) {
      bestTop = rect.top;
      bestInView = el;
    }
  }

  if (!hasLayout) return null;
  return bestInView ?? firstIntersecting;
}

export function findSegmentIndexForElement(
  doc: Document,
  targetEl: Element | null,
  segments?: readonly SegmentBlock[],
  options?: FindSegmentOptions,
): number {
  // 1. Direct hit on (or inside) a tagged segment element.
  if (targetEl) {
    const direct = targetEl.closest("[data-seg-id]");
    const directId = direct?.getAttribute("data-seg-id");
    if (directId) {
      return resolveSegIdToIndex(doc, directId, segments);
    }
  }

  // 2. Right-click coordinate hit-testing (handles clicking in margins/gaps inside an article wrapper).
  const point = options?.point ?? null;
  if (point) {
    if (typeof doc.elementsFromPoint === "function") {
      try {
        for (const hit of doc.elementsFromPoint(point.x, point.y)) {
          if (hit.closest("#domvox-shadow-host")) continue;
          const segId = hit.closest("[data-seg-id]")?.getAttribute("data-seg-id");
          if (segId) return resolveSegIdToIndex(doc, segId, segments);
        }
      } catch {
        // Ignore synthetic DOM elementsFromPoint errors.
      }
    }
    const scoped = targetEl ? Array.from(targetEl.querySelectorAll("[data-seg-id]")) : [];
    const candidates = scoped.length > 0 ? scoped : Array.from(doc.querySelectorAll("[data-seg-id]"));
    const nearest = findNearestTaggedElementToPoint(candidates, point);
    const nearestId = nearest?.getAttribute("data-seg-id");
    if (nearestId) {
      return resolveSegIdToIndex(doc, nearestId, segments);
    }
  }

  // 3. Small wrapper target without coordinates (e.g., right-clicked a single-block wrapper).
  if (targetEl) {
    const insideAll = Array.from(targetEl.querySelectorAll("[data-seg-id]"));
    if (insideAll.length === 1) {
      const onlyId = insideAll[0].getAttribute("data-seg-id");
      if (onlyId) return resolveSegIdToIndex(doc, onlyId, segments);
    }
  }

  // 4. First right-click fallback when content.js was injected on-demand after the contextmenu event:
  //    try selection caret, contextHint (selectionText / linkUrl), deepest :hover, then visible viewport.
  const win = doc.defaultView;
  const viewportHeight = win?.innerHeight ?? 0;

  const sel = win?.getSelection?.();
  if (sel && sel.rangeCount > 0) {
    const anchorNode = sel.anchorNode ?? sel.focusNode;
    const anchorEl =
      anchorNode && anchorNode.nodeType === Node.ELEMENT_NODE
        ? (anchorNode as Element)
        : anchorNode?.parentElement ?? null;
    const selSegId = anchorEl?.closest("[data-seg-id]")?.getAttribute("data-seg-id");
    if (selSegId) return resolveSegIdToIndex(doc, selSegId, segments);
  }

  const hintText = normalizeWhitespace(options?.contextHint?.selectionText ?? "");
  if (hintText && segments && segments.length > 0) {
    const matches = segments
      .map((seg, idx) => ({ seg, idx }))
      .filter(({ seg }) => seg.plain_text.includes(hintText));
    if (matches.length > 0) {
      if (viewportHeight > 0) {
        for (const match of matches) {
          const el = doc.querySelector(
            `[data-seg-id="${match.seg.segment_id}"], [data-seg-ids~="${match.seg.segment_id}"]`,
          );
          if (el && typeof el.getBoundingClientRect === "function") {
            if (isRectVisibleInViewport(el.getBoundingClientRect(), viewportHeight)) {
              return match.idx;
            }
          }
        }
      }
      return matches[0].idx;
    }
  }

  const hintLink = options?.contextHint?.linkUrl?.trim();
  if (hintLink) {
    const links = Array.from(doc.querySelectorAll("a[href]")).filter(
      (a) => (a as HTMLAnchorElement).href === hintLink || a.getAttribute("href") === hintLink,
    );
    let firstSegId: string | null = null;
    for (const link of links) {
      const segEl = link.closest("[data-seg-id]");
      const segId = segEl?.getAttribute("data-seg-id") ?? null;
      if (!segId) continue;
      if (!firstSegId) firstSegId = segId;
      if (
        viewportHeight > 0 &&
        typeof link.getBoundingClientRect === "function" &&
        isRectVisibleInViewport(link.getBoundingClientRect(), viewportHeight)
      ) {
        return resolveSegIdToIndex(doc, segId, segments);
      }
    }
    if (firstSegId) return resolveSegIdToIndex(doc, firstSegId, segments);
  }

  try {
    const hovered = Array.from(doc.querySelectorAll(":hover")).reverse();
    for (const el of hovered) {
      if (el.closest("#domvox-shadow-host")) continue;
      const segEl = el.closest("[data-seg-id]");
      const segId = segEl?.getAttribute("data-seg-id");
      if (!segId) continue;
      if (
        viewportHeight > 0 &&
        segEl &&
        typeof segEl.getBoundingClientRect === "function" &&
        !isRectVisibleInViewport(segEl.getBoundingClientRect(), viewportHeight)
      ) {
        continue;
      }
      return resolveSegIdToIndex(doc, segId, segments);
    }
  } catch {
    // Ignore :hover selector issues in synthetic DOMs.
  }

  const visibleEl = findTopmostVisibleTaggedElement(doc);
  const visibleId = visibleEl?.getAttribute("data-seg-id");
  if (visibleId) {
    return resolveSegIdToIndex(doc, visibleId, segments);
  }

  // Final synthetic-DOM fallback when targetEl wraps multiple segments with no layout rects.
  if (targetEl) {
    const insideId = targetEl.querySelector("[data-seg-id]")?.getAttribute("data-seg-id");
    if (insideId) return resolveSegIdToIndex(doc, insideId, segments);
  }

  return 0;
}

export function highlightPageSegment(
  doc: Document | null,
  segmentId: string | null,
  scroll = true,
): void {
  if (!doc?.body) return;
  for (const prev of Array.from(doc.querySelectorAll('[data-domvox-active="true"]'))) {
    prev.removeAttribute("data-domvox-active");
  }
  if (!segmentId) return;
  const target = doc.querySelector(`[data-seg-id="${segmentId}"], [data-seg-ids~="${segmentId}"]`);
  if (!target) return;
  target.setAttribute("data-domvox-active", "true");
  if (scroll) {
    target.scrollIntoView({ behavior: "smooth", block: "center" });
  }
}
