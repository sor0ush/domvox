import type { ReadingMode, SegmentBlock } from "../../../../contracts/schema.ts";
import {
  normalizeTtsText,
  normalizeWhitespace,
} from "../../../workbench/src/dom/speechBaseline.ts";
import {
  clearDomvoxHighlightAttrs,
  injectDomvoxHighlightStyles,
  truncateContext,
} from "./articleExtractor.ts";

export type PdfDetectionResult =
  | { kind: "native_pdf"; pdfUrl: string }
  | { kind: "pdfjs"; segments: SegmentBlock[]; baselineSpokenBySegId: Record<string, string>; documentTitle: string | null }
  | { kind: "none" };

const PDF_URL_RE = /\.pdf(?:[?#].*)?$/i;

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

export function detectPdfContext(
  doc: Document,
  url: string,
  docId: string,
  readingMode: ReadingMode,
): PdfDetectionResult {
  const body = doc.body;
  const contentType = (doc.contentType ?? "").toLowerCase();

  // 1. Check for web-hosted PDF.js viewer with rendered `.textLayer`.
  const textLayers = body ? Array.from(body.querySelectorAll(".pdfViewer .page .textLayer, .page .textLayer")) : [];
  if (textLayers.length > 0) {
    injectDomvoxHighlightStyles(doc);
    clearDomvoxHighlightAttrs(doc);
    body.setAttribute("data-domvox-session", "true");

    const documentTitle = truncateContext(doc.title || null, 200);
    const segments: SegmentBlock[] = [];
    const baselineSpokenBySegId: Record<string, string> = {};

    for (let pageIdx = 0; pageIdx < textLayers.length; pageIdx += 1) {
      const layer = textLayers[pageIdx];
      const spans = Array.from(layer.querySelectorAll("span, div")).filter(
        (node) => node.children.length === 0 && normalizeWhitespace(node.textContent ?? "").length > 0,
      );
      if (spans.length === 0) continue;

      // Group spans into page paragraphs separated by <br> or >180 char chunks.
      const lines = spans.map((s) => normalizeWhitespace(s.textContent ?? ""));
      const pageText = joinDehyphenatedLines(lines);
      if (!pageText) continue;

      const segId = `seg-${String(segments.length + 1).padStart(3, "0")}`;
      layer.setAttribute("data-seg-id", segId);
      segments.push({
        segment_id: segId,
        doc_id: docId,
        order_index: segments.length,
        kind: "prose",
        raw_html: `<p>${escapeHtml(pageText)}</p>`,
        plain_text: pageText,
        surrounding_context: {
          document_title: documentTitle,
          heading_path: [`Page ${pageIdx + 1}`],
          preceding_text: null,
          following_text: null,
          caption: null,
        },
        reading_mode: readingMode,
        char_count: pageText.length,
        row_count: null,
      });
      baselineSpokenBySegId[segId] = normalizeTtsText(pageText);
    }

    if (segments.length > 0) {
      return { kind: "pdfjs", segments, baselineSpokenBySegId, documentTitle };
    }
  }

  // 2. Detect Chrome's native PDF plugin viewer.
  const hasPdfEmbed =
    body?.querySelector('embed[type="application/pdf"], object[type="application/pdf"]') !== null;
  if (contentType === "application/pdf" || hasPdfEmbed) {
    return { kind: "native_pdf", pdfUrl: url };
  }
  const hasRichArticle = body?.querySelector("article, main, p, h1") !== null;
  if (PDF_URL_RE.test(url) && !hasRichArticle) {
    return { kind: "native_pdf", pdfUrl: url };
  }

  return { kind: "none" };
}
