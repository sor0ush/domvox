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
} from "./speechBaseline.ts";

export interface WalkResult {
  segments: SegmentBlock[];
  baselineSpokenBySegId: Record<string, string>;
  documentTitle: string | null;
}

const SKIP_TAGS = new Set(["SCRIPT", "STYLE", "NOSCRIPT", "TEMPLATE", "META", "LINK", "NAV"]);
const CONTAINER_TAGS = new Set(["DIV", "SECTION", "ARTICLE", "ASIDE", "FOOTER", "MAIN"]);
const BLOCK_SELECTOR =
  "h1,h2,h3,h4,h5,h6,table,pre,ul,ol,dl,p,blockquote,figcaption,.katex-display,math[display='block']";

const HEADING_LEVEL_MAP: Record<string, number> = {
  H1: 1,
  H2: 2,
  H3: 3,
  H4: 4,
  H5: 5,
  H6: 6,
};

function truncateContext(text: string | null, maxLen = 240): string | null {
  if (!text) return null;
  const normalized = normalizeWhitespace(text);
  if (!normalized) return null;
  if (normalized.length <= maxLen) return normalized;
  return `${normalized.slice(0, maxLen - 1).trimEnd()}…`;
}

function isSingleMathWrapper(el: Element): boolean {
  if (el.tagName.toUpperCase() !== "DIV") return false;
  if (el.querySelector(BLOCK_SELECTOR.replace(",.katex-display,math[display='block']", "")) !== null) {
    return false;
  }
  const meaningfulChildren = Array.from(el.children).filter(
    (child) => !SKIP_TAGS.has(child.tagName.toUpperCase()),
  );
  if (meaningfulChildren.length !== 1) return false;
  const only = meaningfulChildren[0];
  if (only.tagName.toUpperCase() === "MATH") return true;
  if (only.classList.contains("katex-display")) return true;
  return false;
}

function classifyElement(el: Element): BlockKind | null {
  const tag = el.tagName.toUpperCase();
  if (HEADING_LEVEL_MAP[tag] !== undefined) return "heading";
  if (tag === "TABLE") return "table";
  if (el.classList.contains("katex-display")) return "math";
  if (tag === "MATH" && el.getAttribute("display") === "block") return "math";
  if (isSingleMathWrapper(el)) return "math";
  if (tag === "PRE") return "code";
  if (tag === "UL" || tag === "OL" || tag === "DL") return "list";
  if (tag === "P" || tag === "BLOCKQUOTE") return "prose";
  if (tag === "FIGCAPTION") return "caption";

  if (CONTAINER_TAGS.has(tag)) {
    const hasBlockDescendant = el.querySelector(BLOCK_SELECTOR) !== null;
    if (!hasBlockDescendant && extractCleanElementText(el).length > 0) {
      return "prose";
    }
  }
  return null;
}

function countTableRows(table: HTMLTableElement): number {
  const rows = Array.from(table.rows);
  if (rows.length === 0) return 0;
  const hasThead = rows.some((r) => r.parentElement?.tagName.toUpperCase() === "THEAD");
  let dataRows = 0;
  for (let i = 0; i < rows.length; i += 1) {
    const row = rows[i];
    const inThead = row.parentElement?.tagName.toUpperCase() === "THEAD";
    const allTh =
      row.cells.length > 0 &&
      Array.from(row.cells).every((cell) => cell.tagName.toUpperCase() === "TH");
    if (inThead || allTh) continue;
    if (!hasThead && i === 0) continue;
    const isFullSpanNote =
      row.cells.length === 1 &&
      (Number.parseInt(row.cells[0].getAttribute("colspan") ?? "1", 10) || 1) >= 2;
    if (isFullSpanNote) continue;
    dataRows += 1;
  }
  return dataRows;
}

function injectHighlightStyles(doc: Document): void {
  if (doc.querySelector('style[data-domvox-style="true"]')) return;
  const style = doc.createElement("style");
  style.setAttribute("data-domvox-style", "true");
  style.textContent = `
    [data-seg-id] {
      cursor: pointer;
      border-radius: 5px;
      transition: background-color 140ms ease, outline-color 140ms ease;
      outline: 2px solid transparent;
      outline-offset: 3px;
    }
    [data-seg-id]:hover {
      outline-color: rgba(37, 99, 235, 0.35);
      background-color: rgba(219, 234, 254, 0.32);
    }
    [data-seg-id][data-domvox-active="true"] {
      outline: 2px solid #2563eb !important;
      outline-offset: 4px;
      background-color: rgba(219, 234, 254, 0.65) !important;
    }
  `;
  (doc.head ?? doc.body).appendChild(style);
}

export function walkAndTagIframeDocument(
  doc: Document,
  docId: string,
  readingMode: ReadingMode,
): WalkResult {
  const body = doc.body;
  if (!body) {
    return { segments: [], baselineSpokenBySegId: {}, documentTitle: null };
  }

  injectHighlightStyles(doc);

  // Clear stale domvox attributes if re-walking an already tagged document.
  for (const existing of Array.from(body.querySelectorAll("[data-seg-id]"))) {
    existing.removeAttribute("data-seg-id");
    existing.removeAttribute("data-domvox-active");
  }

  const documentTitle = truncateContext(doc.title || null, 200);
  const headingStack: Array<{ level: number; text: string }> = [];
  const collected: Array<{ el: Element; kind: BlockKind; headingPath: string[]; caption: string | null }> = [];

  function walk(node: Element): void {
    const tag = node.tagName.toUpperCase();
    if (SKIP_TAGS.has(tag)) return;

    const kind = classifyElement(node);
    if (kind !== null) {
      const plain = extractCleanElementText(node);
      if (!plain) return;

      if (kind === "heading") {
        const level = HEADING_LEVEL_MAP[tag] ?? 6;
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

  for (const child of Array.from(body.children)) {
    walk(child);
  }

  const plainTexts = collected.map((entry) => extractCleanElementText(entry.el));
  const segments: SegmentBlock[] = [];
  const baselineSpokenBySegId: Record<string, string> = {};

  for (let i = 0; i < collected.length; i += 1) {
    const entry = collected[i];
    const segmentId = `seg-${String(i + 1).padStart(3, "0")}`;
    entry.el.setAttribute("data-seg-id", segmentId);

    const plainText = plainTexts[i];
    const surroundingContext: SurroundingContext = {
      document_title: documentTitle,
      heading_path: entry.headingPath,
      preceding_text: i > 0 ? truncateContext(plainTexts[i - 1], 240) : null,
      following_text: i + 1 < plainTexts.length ? truncateContext(plainTexts[i + 1], 240) : null,
      caption: entry.caption,
    };

    const rowCount =
      entry.kind === "table" && entry.el.tagName.toUpperCase() === "TABLE"
        ? countTableRows(entry.el as HTMLTableElement)
        : null;

    const segment: SegmentBlock = {
      segment_id: segmentId,
      doc_id: docId,
      order_index: i,
      kind: entry.kind,
      raw_html: entry.el.outerHTML,
      plain_text: plainText,
      surrounding_context: surroundingContext,
      reading_mode: readingMode,
      char_count: plainText.length,
      row_count: rowCount,
    };

    segments.push(segment);
    baselineSpokenBySegId[segmentId] = generateBaselineSpokenText(segment, entry.el, readingMode);
  }

  return { segments, baselineSpokenBySegId, documentTitle };
}

export function highlightIframeSegment(
  doc: Document | null,
  segmentId: string | null,
  scroll = true,
): void {
  if (!doc?.body) return;
  for (const prev of Array.from(doc.querySelectorAll('[data-domvox-active="true"]'))) {
    prev.removeAttribute("data-domvox-active");
  }
  if (!segmentId) return;
  const target = doc.querySelector(`[data-seg-id="${segmentId}"]`);
  if (!target) return;
  target.setAttribute("data-domvox-active", "true");
  if (scroll) {
    target.scrollIntoView({ behavior: "smooth", block: "center" });
  }
}

export function attachIframeSegmentClickHandler(
  doc: Document,
  onSelect: (segmentId: string) => void,
): void {
  if (!doc.body) return;
  doc.body.addEventListener("click", (event) => {
    const target = event.target as Element | null;
    if (!target) return;
    const block = target.closest("[data-seg-id]");
    const segmentId = block?.getAttribute("data-seg-id");
    if (segmentId) {
      onSelect(segmentId);
    }
  });
}
