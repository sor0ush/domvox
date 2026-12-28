import type { ReadingMode, SegmentBlock, SurroundingContext } from "../../../../contracts/schema.ts";
import {
  extractCleanElementText,
  generateBaselineSpokenText,
  normalizeTtsText,
  normalizeWhitespace,
  stripArticleNoise,
} from "../../../workbench/src/dom/speechBaseline.ts";
import {
  classifyRealElement,
  clearDomvoxHighlightAttrs,
  extractRawHtmlForSegment,
  injectDomvoxHighlightStyles,
  isNoiseElement,
  truncateContext,
  walkRealWebDocument,
} from "./articleExtractor.ts";

export interface SelectionExtractResult {
  segments: SegmentBlock[];
  baselineSpokenBySegId: Record<string, string>;
  documentTitle: string | null;
  structuredBlocks: number;
}

function getElementFromNode(node: Node | null): Element | null {
  if (!node) return null;
  if (node.nodeType === Node.ELEMENT_NODE) return node as Element;
  return node.parentElement;
}

function closestBlockElement(node: Node | null, stopAt: Element): Element | null {
  let cur = getElementFromNode(node);
  while (cur && cur !== stopAt) {
    if (classifyRealElement(cur) !== null) return cur;
    cur = cur.parentElement;
  }
  return null;
}

function getRangeTextWithinElement(doc: Document, range: Range, el: Element): string {
  const clipped = doc.createRange();
  clipped.selectNodeContents(el);
  if (clipped.compareBoundaryPoints(Range.START_TO_START, range) < 0) {
    clipped.setStart(range.startContainer, range.startOffset);
  }
  if (clipped.compareBoundaryPoints(Range.END_TO_END, range) > 0) {
    clipped.setEnd(range.endContainer, range.endOffset);
  }
  return normalizeWhitespace(clipped.toString());
}

function buildContextFromNeighbors(
  doc: Document,
  targetEl: Element,
): SurroundingContext {
  const documentTitle = truncateContext(doc.title || null, 200);
  const headingPath: string[] = [];
  let prevText: string | null = null;
  let nextText: string | null = null;

  // Walk preceding siblings and ancestor preceding siblings for nearest heading/context.
  const prevEl = targetEl.previousElementSibling;
  if (prevEl && !isNoiseElement(prevEl, doc)) {
    prevText = truncateContext(extractCleanElementText(prevEl), 240);
  }
  const nextEl = targetEl.nextElementSibling;
  if (nextEl && !isNoiseElement(nextEl, doc)) {
    nextText = truncateContext(extractCleanElementText(nextEl), 240);
  }

  let cursor: Element | null = targetEl;
  while (cursor && cursor !== doc.body) {
    let sib = cursor.previousElementSibling;
    while (sib) {
      if (/^H[1-6]$/.test(sib.tagName.toUpperCase()) && !isNoiseElement(sib, doc)) {
        const text = extractCleanElementText(sib);
        if (text && !headingPath.includes(text)) {
          headingPath.unshift(text);
        }
        break;
      }
      sib = sib.previousElementSibling;
    }
    cursor = cursor.parentElement;
  }

  const captionEl =
    targetEl.tagName.toUpperCase() === "TABLE" ? targetEl.querySelector("caption") : null;
  const caption = captionEl ? truncateContext(extractCleanElementText(captionEl), 240) : null;

  return {
    document_title: documentTitle,
    heading_path: headingPath,
    preceding_text: prevText,
    following_text: nextText,
    caption,
  };
}

function escapeHtml(text: string): string {
  return text
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

function countOverlapRatio(selected: string, full: string): number {
  if (!full) return 1;
  return selected.length / full.length;
}

export function extractSelectionSegments(
  doc: Document,
  selection: Selection | null,
  docId: string,
  readingMode: ReadingMode,
): SelectionExtractResult | null {
  if (!doc.body || !selection || selection.rangeCount === 0 || selection.isCollapsed) {
    return null;
  }
  const range = selection.getRangeAt(0);
  const selectedRaw = normalizeWhitespace(selection.toString());
  if (!selectedRaw) return null;

  injectDomvoxHighlightStyles(doc);
  clearDomvoxHighlightAttrs(doc);
  doc.body.setAttribute("data-domvox-session", "true");

  const documentTitle = truncateContext(doc.title || null, 200);
  const startBlock = closestBlockElement(range.startContainer, doc.body);
  const endBlock = closestBlockElement(range.endContainer, doc.body);

  // Case 1: Selection stays inside a single block element.
  if (startBlock && startBlock === endBlock) {
    const kind = classifyRealElement(startBlock) ?? "prose";
    const fullPlain = extractCleanElementText(startBlock);
    const segId = "seg-001";
    startBlock.setAttribute("data-seg-id", segId);
    const ctx = buildContextFromNeighbors(doc, startBlock);

    // If user selected nearly the whole table/math block, keep structured block intact.
    if (
      (kind === "table" || kind === "math") &&
      countOverlapRatio(selectedRaw, fullPlain) >= 0.7
    ) {
      const seg: SegmentBlock = {
        segment_id: segId,
        doc_id: docId,
        order_index: 0,
        kind,
        raw_html: extractRawHtmlForSegment(startBlock, kind),
        plain_text: fullPlain,
        surrounding_context: ctx,
        reading_mode: readingMode,
        char_count: fullPlain.length,
        row_count:
          kind === "table" && startBlock.tagName.toUpperCase() === "TABLE"
            ? (startBlock as HTMLTableElement).rows.length
            : null,
      };
      return {
        segments: [seg],
        baselineSpokenBySegId: {
          [segId]: generateBaselineSpokenText(seg, startBlock, readingMode),
        },
        documentTitle,
        structuredBlocks: 1,
      };
    }

    // Partial text selection: read strictly the highlighted substring without touching host DOM.
    const cleanSelected = stripArticleNoise(normalizeTtsText(selectedRaw));
    const seg: SegmentBlock = {
      segment_id: segId,
      doc_id: docId,
      order_index: 0,
      kind: "prose",
      raw_html: `<p>${escapeHtml(selectedRaw)}</p>`,
      plain_text: selectedRaw,
      surrounding_context: ctx,
      reading_mode: readingMode,
      char_count: selectedRaw.length,
      row_count: null,
    };
    return {
      segments: [seg],
      baselineSpokenBySegId: {
        [segId]: cleanSelected || selectedRaw,
      },
      documentTitle,
      structuredBlocks: 0,
    };
  }

  // Case 2: Multi-block selection spanning paragraphs, tables, and/or math.
  const fullWalk = walkRealWebDocument(doc, docId, readingMode, { rootOverride: doc.body });
  const elBySegId = new Map<string, Element>();
  for (const el of Array.from(doc.querySelectorAll("[data-seg-id], [data-seg-ids]"))) {
    const primaryId = el.getAttribute("data-seg-id");
    if (primaryId) elBySegId.set(primaryId, el);
    const idsAttr = el.getAttribute("data-seg-ids");
    if (idsAttr) {
      for (const id of idsAttr.split(/\s+/).filter(Boolean)) {
        elBySegId.set(id, el);
      }
    }
  }

  const intersecting: Array<{ seg: SegmentBlock; el: Element }> = [];
  const seenSplitEls = new Set<Element>();

  for (const seg of fullWalk.segments) {
    const el = elBySegId.get(seg.segment_id);
    if (!el) continue;
    let hits = false;
    try {
      hits = range.intersectsNode(el);
    } catch {
      hits = false;
    }
    if (!hits) continue;

    // A long prose element can own multiple split segments via data-seg-ids;
    // collect one full block entry per intersecting DOM element so edge clipping works cleanly.
    const multiIds = (el.getAttribute("data-seg-ids") ?? "").trim().split(/\s+/).filter(Boolean);
    if (multiIds.length > 1) {
      if (seenSplitEls.has(el)) continue;
      seenSplitEls.add(el);
      const fullPlain = extractCleanElementText(el);
      intersecting.push({
        seg: {
          ...seg,
          plain_text: fullPlain || seg.plain_text,
          char_count: (fullPlain || seg.plain_text).length,
        },
        el,
      });
      continue;
    }

    intersecting.push({ seg, el });
  }

  if (intersecting.length === 0) {
    // Fallback if selection lives inside non-standard inline nodes.
    const cleanSelected = stripArticleNoise(normalizeTtsText(selectedRaw));
    const segId = "seg-001";
    const anchor = getElementFromNode(range.commonAncestorContainer);
    anchor?.setAttribute("data-seg-id", segId);
    const seg: SegmentBlock = {
      segment_id: segId,
      doc_id: docId,
      order_index: 0,
      kind: "prose",
      raw_html: `<p>${escapeHtml(selectedRaw)}</p>`,
      plain_text: selectedRaw,
      surrounding_context: {
        document_title: documentTitle,
        heading_path: [],
        preceding_text: null,
        following_text: null,
        caption: null,
      },
      reading_mode: readingMode,
      char_count: selectedRaw.length,
      row_count: null,
    };
    return {
      segments: [seg],
      baselineSpokenBySegId: { [segId]: cleanSelected || selectedRaw },
      documentTitle,
      structuredBlocks: 0,
    };
  }

  // Clear full-page attributes and re-tag strictly the selected blocks.
  clearDomvoxHighlightAttrs(doc);
  doc.body.setAttribute("data-domvox-session", "true");

  const segments: SegmentBlock[] = [];
  const baselineSpokenBySegId: Record<string, string> = {};
  let structuredBlocks = 0;

  for (let i = 0; i < intersecting.length; i += 1) {
    const { seg: orig, el } = intersecting[i];
    const segId = `seg-${String(segments.length + 1).padStart(3, "0")}`;

    const isEdge = i === 0 || i === intersecting.length - 1;
    const isTextOnly = orig.kind === "prose" || orig.kind === "heading" || orig.kind === "caption";
    if (isEdge && isTextOnly) {
      const clipped = getRangeTextWithinElement(doc, range, el);
      if (!clipped) continue;
      if (clipped.length < orig.plain_text.length * 0.95) {
        const cleanClipped = stripArticleNoise(normalizeTtsText(clipped));
        el.setAttribute("data-seg-id", segId);
        el.setAttribute("data-seg-ids", segId);
        segments.push({
          ...orig,
          segment_id: segId,
          order_index: segments.length,
          raw_html: `<p>${escapeHtml(clipped)}</p>`,
          plain_text: clipped,
          char_count: clipped.length,
          row_count: null,
        });
        baselineSpokenBySegId[segId] = cleanClipped || clipped;
        continue;
      }
    }

    el.setAttribute("data-seg-id", segId);
    el.setAttribute("data-seg-ids", segId);
    if (orig.kind === "table" || orig.kind === "math") {
      structuredBlocks += 1;
    }
    const nextSeg: SegmentBlock = {
      ...orig,
      segment_id: segId,
      order_index: segments.length,
    };
    segments.push(nextSeg);
    baselineSpokenBySegId[segId] =
      (el.getAttribute("data-seg-ids") === segId && orig.kind === "prose" && orig.plain_text.length > 260)
        ? generateBaselineSpokenText(nextSeg, el, readingMode)
        : (fullWalk.baselineSpokenBySegId[orig.segment_id] ??
            generateBaselineSpokenText(nextSeg, el, readingMode));
  }

  return segments.length > 0
    ? { segments, baselineSpokenBySegId, documentTitle, structuredBlocks }
    : null;
}

export function extractSingleElementSegment(
  doc: Document,
  targetEl: Element | null,
  docId: string,
  readingMode: ReadingMode,
): SelectionExtractResult | null {
  if (!doc.body || !targetEl) return null;

  // Prefer the closest structured block if user right-clicked inside a table cell or formula.
  const structuredAncestor = targetEl.closest(
    "table, .katex-display, math[display='block'], mjx-container[display='true']",
  );
  let block: Element | null = structuredAncestor;
  if (!block) {
    block = closestBlockElement(targetEl, doc.body) ?? targetEl;
  }

  const kind = classifyRealElement(block);
  if (!kind) {
    const walked = walkRealWebDocument(doc, docId, readingMode, { rootOverride: block });
    if (walked.segments.length > 0) {
      return {
        segments: walked.segments,
        baselineSpokenBySegId: walked.baselineSpokenBySegId,
        documentTitle: walked.documentTitle,
        structuredBlocks: walked.structuredBlocks,
      };
    }
    return null;
  }

  const plainText = extractCleanElementText(block);
  if (!plainText) return null;

  injectDomvoxHighlightStyles(doc);
  clearDomvoxHighlightAttrs(doc);
  doc.body.setAttribute("data-domvox-session", "true");

  const segId = "seg-001";
  block.setAttribute("data-seg-id", segId);

  const seg: SegmentBlock = {
    segment_id: segId,
    doc_id: docId,
    order_index: 0,
    kind,
    raw_html: extractRawHtmlForSegment(block, kind),
    plain_text: plainText,
    surrounding_context: buildContextFromNeighbors(doc, block),
    reading_mode: readingMode,
    char_count: plainText.length,
    row_count:
      kind === "table" && block.tagName.toUpperCase() === "TABLE"
        ? (block as HTMLTableElement).rows.length
        : null,
  };

  return {
    segments: [seg],
    baselineSpokenBySegId: {
      [segId]: generateBaselineSpokenText(seg, block, readingMode),
    },
    documentTitle: truncateContext(doc.title || null, 200),
    structuredBlocks: kind === "table" || kind === "math" ? 1 : 0,
  };
}
