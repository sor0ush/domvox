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
    return isLayoutTable(el) ? null : "table";
  }
  if (el.classList.contains("katex-display")) return "math";
  if (tag === "MATH" && el.getAttribute("display") === "block") return "math";
  if (tag === "MJX-CONTAINER" && el.getAttribute("display") === "true") return "math";
  if (isSingleMathWrapper(el)) return "math";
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

  const plainTexts = collected.map((entry) => extractCleanElementText(entry.el));
  const segments: SegmentBlock[] = [];
  const baselineSpokenBySegId: Record<string, string> = {};
  let structuredBlocks = 0;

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
      if (elementSegIds.length > 0) {
        entry.el.setAttribute("data-seg-id", elementSegIds[0]);
        entry.el.setAttribute("data-seg-ids", elementSegIds.join(" "));
      }
      continue;
    }

    const segmentId = `seg-${String(segments.length + 1).padStart(3, "0")}`;
    entry.el.setAttribute("data-seg-id", segmentId);
    entry.el.setAttribute("data-seg-ids", segmentId);
    if (entry.kind === "table" || entry.kind === "math") {
      structuredBlocks += 1;
    }

    const rowCount =
      entry.kind === "table" && entry.el.tagName.toUpperCase() === "TABLE"
        ? countTableRows(entry.el as HTMLTableElement)
        : null;

    const segment: SegmentBlock = {
      segment_id: segmentId,
      doc_id: docId,
      order_index: segments.length,
      kind: entry.kind,
      raw_html: extractRawHtmlForSegment(entry.el, entry.kind),
      plain_text: plainText,
      surrounding_context: surroundingContext,
      reading_mode: readingMode,
      char_count: plainText.length,
      row_count: rowCount,
    };

    segments.push(segment);
    baselineSpokenBySegId[segmentId] = generateBaselineSpokenText(segment, entry.el, readingMode);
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

export function findSegmentIndexForElement(doc: Document, targetEl: Element | null): number {
  if (!targetEl) return 0;
  const direct = targetEl.closest("[data-seg-id]");
  const segId = direct?.getAttribute("data-seg-id");
  if (!segId) {
    // Target might wrap a segment (e.g., user right-clicked a section container).
    const inside = targetEl.querySelector("[data-seg-id]");
    const insideId = inside?.getAttribute("data-seg-id");
    if (!insideId) return 0;
    const all = Array.from(doc.querySelectorAll("[data-seg-id]"));
    const idx = all.findIndex((el) => el.getAttribute("data-seg-id") === insideId);
    return idx >= 0 ? idx : 0;
  }
  const all = Array.from(doc.querySelectorAll("[data-seg-id]"));
  const idx = all.findIndex((el) => el.getAttribute("data-seg-id") === segId);
  return idx >= 0 ? idx : 0;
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
