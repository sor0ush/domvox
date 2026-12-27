import type { BlockKind, ReadingMode, SegmentBlock } from "../../../../contracts/schema.ts";
import {
  ensureTerminalPunctuation,
  normalizeTtsText,
  normalizeWhitespace,
} from "../../../workbench/src/dom/speechBaseline.ts";
import { truncateContext } from "../content/articleExtractor.ts";

export interface PdfTextRun {
  str: string;
  x: number;
  y: number;
  height: number;
}

export interface PdfGroupedBlock {
  pageNumber: number;
  kind: BlockKind;
  text: string;
}

export interface PdfExtractResult {
  segments: SegmentBlock[];
  baselineSpokenBySegId: Record<string, string>;
  documentTitle: string | null;
}

function escapeHtml(text: string): string {
  return text
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

function joinDehyphenatedLines(lines: string[]): string {
  let out = "";
  for (const raw of lines) {
    const line = normalizeWhitespace(raw);
    if (!line) continue;
    if (!out) {
      out = line;
    } else if (out.endsWith("-") && /^[a-z]/.test(line)) {
      out = `${out.slice(0, -1)}${line}`;
    } else {
      out = `${out} ${line}`;
    }
  }
  return normalizeWhitespace(out);
}

/**
 * Pure helper grouping PDF.js text runs per page into headings and prose blocks,
 * de-hyphenating wrapped words and suppressing repeated running headers/footers.
 */
export function groupPdfPagesToBlocks(pages: readonly (readonly PdfTextRun[])[]): PdfGroupedBlock[] {
  const allHeights: number[] = [];
  const pageLines: Array<Array<{ y: number; text: string; height: number }>> = [];

  for (const runs of pages) {
    const sorted = [...runs]
      .filter((r) => r.str.trim().length > 0)
      .sort((a, b) => (Math.abs(b.y - a.y) > 2 ? b.y - a.y : a.x - b.x));

    const lines: Array<{ y: number; text: string; height: number }> = [];
    for (const run of sorted) {
      if (run.height > 0) allHeights.push(run.height);
      const last = lines[lines.length - 1];
      if (last && Math.abs(last.y - run.y) <= Math.max(3, run.height * 0.4)) {
        last.text = `${last.text} ${run.str}`;
        last.height = Math.max(last.height, run.height);
      } else {
        lines.push({ y: run.y, text: run.str, height: run.height || 10 });
      }
    }
    pageLines.push(lines.map((l) => ({ ...l, text: normalizeWhitespace(l.text) })));
  }

  // Median font height estimates body text size for heading detection.
  allHeights.sort((a, b) => a - b);
  const bodyFont = allHeights.length > 0 ? allHeights[Math.floor(allHeights.length / 2)] : 10;

  // Detect running headers/footers that repeat identically across >=3 pages.
  const edgeCounts = new Map<string, number>();
  if (pageLines.length >= 3) {
    for (const lines of pageLines) {
      if (lines.length === 0) continue;
      const first = lines[0].text;
      const last = lines[lines.length - 1].text;
      if (first.length <= 90) edgeCounts.set(first, (edgeCounts.get(first) ?? 0) + 1);
      if (last.length <= 90 && last !== first) {
        edgeCounts.set(last, (edgeCounts.get(last) ?? 0) + 1);
      }
    }
  }
  const repeatedEdges = new Set<string>();
  for (const [text, count] of edgeCounts.entries()) {
    if (count >= 3) repeatedEdges.add(text);
  }

  const blocks: PdfGroupedBlock[] = [];
  for (let pageIdx = 0; pageIdx < pageLines.length; pageIdx += 1) {
    const pageNumber = pageIdx + 1;
    const rawLines = pageLines[pageIdx];
    const filtered = rawLines.filter((line, idx) => {
      const isEdge = idx === 0 || idx === rawLines.length - 1;
      if (isEdge && repeatedEdges.has(line.text)) return false;
      if (isEdge && /^\d{1,4}$/.test(line.text)) return false;
      return true;
    });

    let paraLines: string[] = [];
    let prevY: number | null = null;
    let prevHeight = bodyFont;

    const flushPara = (): void => {
      if (paraLines.length === 0) return;
      const joined = joinDehyphenatedLines(paraLines);
      if (joined) {
        blocks.push({ pageNumber, kind: "prose", text: joined });
      }
      paraLines = [];
    };

    for (const line of filtered) {
      const isHeading =
        line.height >= bodyFont * 1.24 && line.text.length <= 140 && !/[.!?]$/.test(line.text);
      const largeGap = prevY !== null && Math.abs(prevY - line.y) > prevHeight * 1.65;

      if (isHeading) {
        flushPara();
        blocks.push({ pageNumber, kind: "heading", text: line.text });
        prevY = line.y;
        prevHeight = line.height;
        continue;
      }

      if (largeGap) {
        flushPara();
      }
      paraLines.push(line.text);
      prevY = line.y;
      prevHeight = line.height;
    }
    flushPara();
  }

  return blocks;
}

export function pdfBlocksToSegments(
  blocks: readonly PdfGroupedBlock[],
  docId: string,
  title: string | null,
  readingMode: ReadingMode,
): PdfExtractResult {
  const documentTitle = truncateContext(title, 200);
  const headingPath: string[] = [];
  const segments: SegmentBlock[] = [];
  const baselineSpokenBySegId: Record<string, string> = {};

  for (let i = 0; i < blocks.length; i += 1) {
    const blk = blocks[i];
    if (blk.kind === "heading") {
      headingPath.splice(0, headingPath.length, blk.text);
    }
    const segId = `seg-${String(i + 1).padStart(3, "0")}`;
    const rawHtml =
      blk.kind === "heading" ? `<h2>${escapeHtml(blk.text)}</h2>` : `<p>${escapeHtml(blk.text)}</p>`;
    segments.push({
      segment_id: segId,
      doc_id: docId,
      order_index: i,
      kind: blk.kind,
      raw_html: rawHtml,
      plain_text: blk.text,
      surrounding_context: {
        document_title: documentTitle,
        heading_path: headingPath.length > 0 ? [...headingPath] : [`Page ${blk.pageNumber}`],
        preceding_text: i > 0 ? truncateContext(blocks[i - 1].text, 240) : null,
        following_text: i + 1 < blocks.length ? truncateContext(blocks[i + 1].text, 240) : null,
        caption: null,
      },
      reading_mode: readingMode,
      char_count: blk.text.length,
      row_count: null,
    });
    baselineSpokenBySegId[segId] =
      blk.kind === "heading"
        ? ensureTerminalPunctuation(normalizeTtsText(blk.text))
        : normalizeTtsText(blk.text);
  }

  return { segments, baselineSpokenBySegId, documentTitle };
}

export async function extractPdfFromArrayBuffer(
  bytes: ArrayBuffer,
  docId: string,
  fallbackTitle: string | null,
  readingMode: ReadingMode,
): Promise<PdfExtractResult> {
  const pdfjs = await import("pdfjs-dist");
  if (typeof chrome !== "undefined" && chrome.runtime?.getURL) {
    pdfjs.GlobalWorkerOptions.workerSrc = chrome.runtime.getURL("vendor/pdfjs/pdf.worker.min.mjs");
  }

  const loadingTask = pdfjs.getDocument({ data: new Uint8Array(bytes) });
  const pdfDoc = await loadingTask.promise;
  const pages: PdfTextRun[][] = [];

  for (let p = 1; p <= pdfDoc.numPages; p += 1) {
    const page = await pdfDoc.getPage(p);
    const content = await page.getTextContent();
    const runs: PdfTextRun[] = [];
    for (const item of content.items) {
      if ("str" in item && typeof item.str === "string" && item.str.trim()) {
        const transform = Array.isArray(item.transform) ? item.transform : [1, 0, 0, 1, 0, 0];
        runs.push({
          str: item.str,
          x: Number(transform[4] ?? 0),
          y: Number(transform[5] ?? 0),
          height: Number(item.height ?? Math.abs(Number(transform[3] ?? 10))),
        });
      }
    }
    pages.push(runs);
  }

  const blocks = groupPdfPagesToBlocks(pages);
  return pdfBlocksToSegments(blocks, docId, fallbackTitle, readingMode);
}
