import type {
  BlockKind,
  ReadingMode,
  SegmentBlock,
  SurroundingContext,
} from "../../../../contracts/schema.ts";
import {
  ensureTerminalPunctuation,
  normalizeTtsText,
  normalizeWhitespace,
} from "../../../workbench/src/dom/speechBaseline.ts";
import { truncateContext } from "./articleExtractor.ts";

export interface MarkdownParseResult {
  segments: SegmentBlock[];
  baselineSpokenBySegId: Record<string, string>;
  documentTitle: string | null;
  structuredBlocks: number;
}

const MARKDOWN_URL_RE = /\.(?:md|markdown|mdown|mkd)(?:[?#].*)?$/i;

/**
 * Returns true ONLY for unrendered raw Markdown/text documents.
 * If a Markdown viewer extension is installed and replaced `<pre>` with rendered
 * HTML (`<h1>`, `<p>`, `<table>`, etc.), this returns `false` so the normal
 * DOM articleExtractor handles the rendered page with live highlighting.
 */
export function isRawMarkdownDocument(doc: Document, url: string): boolean {
  const body = doc.body;
  if (!body) return false;
  const contentType = (doc.contentType ?? "").toLowerCase();
  const hasRenderedHtml =
    body.querySelector("h1, h2, h3, p, table, article, main, .markdown-body") !== null;
  if (hasRenderedHtml) return false;

  if (contentType.startsWith("text/markdown") || contentType.startsWith("text/x-markdown")) {
    return true;
  }

  const children = Array.from(body.children);
  const singlePre = children.length === 1 && children[0].tagName.toUpperCase() === "PRE";
  if (singlePre && (MARKDOWN_URL_RE.test(url) || contentType.startsWith("text/plain"))) {
    return MARKDOWN_URL_RE.test(url);
  }
  return false;
}

function escapeHtml(text: string): string {
  return text
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

export function stripInlineMarkdown(text: string): string {
  return normalizeWhitespace(
    text
      .replace(/!\[([^\]]*)\]\([^)]+\)/g, "$1")
      .replace(/\[([^\]]+)\]\([^)]+\)/g, "$1")
      .replace(/`([^`]+)`/g, "$1")
      .replace(/\*\*([^*]+)\*\*/g, "$1")
      .replace(/__([^_]+)__/g, "$1")
      .replace(/\*([^*]+)\*/g, "$1")
      .replace(/_([^_]+)_/g, "$1")
      .replace(/~~([^~]+)~~/g, "$1"),
  );
}

function splitTableRow(line: string): string[] {
  const trimmed = line.trim().replace(/^\|/, "").replace(/\|$/, "");
  return trimmed.split("|").map((cell) => cell.trim());
}

function isTableSeparatorLine(line: string): boolean {
  return /^\s*\|?(?:\s*:?-{3,}:?\s*\|)+\s*:?-{3,}:?\s*\|?\s*$/.test(line);
}

function markdownTableToHtmlAndSpoken(
  headerCells: string[],
  dataRows: string[][],
  mode: ReadingMode,
): { html: string; plainText: string; spoken: string; rowCount: number } {
  const cleanHeaders = headerCells.map(stripInlineMarkdown);
  const cleanRows = dataRows.map((row) => row.map(stripInlineMarkdown));

  const thead = `<thead><tr>${cleanHeaders.map((h) => `<th>${escapeHtml(h)}</th>`).join("")}</tr></thead>`;
  const tbodyRows = cleanRows
    .map(
      (row) =>
        `<tr>${cleanHeaders.map((_, idx) => `<td>${escapeHtml(row[idx] ?? "")}</td>`).join("")}</tr>`,
    )
    .join("");
  const html = `<table>${thead}<tbody>${tbodyRows}</tbody></table>`;
  const plainText = normalizeWhitespace(
    [cleanHeaders.join(" | "), ...cleanRows.map((r) => r.join(" | "))].join("\n"),
  );

  const formatRow = (row: string[]): string =>
    cleanHeaders
      .map((h, idx) => {
        const val = row[idx] ?? "";
        return val ? `${h}: ${normalizeTtsText(val)}` : "";
      })
      .filter(Boolean)
      .join(", ");

  let spoken: string;
  if (mode === "summary" && cleanRows.length > 3) {
    const first = formatRow(cleanRows[0]);
    const last = formatRow(cleanRows[cleanRows.length - 1]);
    spoken = normalizeWhitespace(
      `Table with ${cleanRows.length} rows and columns ${cleanHeaders.join(", ")}. First row: ${first}. Final row: ${last}.`,
    );
  } else {
    const parts = [`Columns are ${cleanHeaders.join(", ")}.`];
    for (const row of cleanRows) {
      const line = formatRow(row);
      if (line) parts.push(`${line}.`);
    }
    spoken = normalizeWhitespace(parts.join(" "));
  }
  return { html, plainText, spoken, rowCount: cleanRows.length };
}

function stripYamlFrontmatter(raw: string): string {
  if (!raw.startsWith("---\n") && !raw.startsWith("---\r\n")) return raw;
  const match = raw.match(/^---\r?\n[\s\S]*?\r?\n---\r?\n?/);
  return match ? raw.slice(match[0].length) : raw;
}

export function parseRawMarkdownToSegments(
  markdown: string,
  docId: string,
  fallbackTitle: string | null,
  readingMode: ReadingMode,
): MarkdownParseResult {
  const cleaned = stripYamlFrontmatter(markdown.replace(/\r\n/g, "\n"));
  const lines = cleaned.split("\n");

  const draft: Array<{
    kind: BlockKind;
    rawHtml: string;
    plainText: string;
    spoken: string;
    rowCount: number | null;
    headingLevel?: number;
  }> = [];

  let i = 0;
  let inferredTitle: string | null = fallbackTitle;

  while (i < lines.length) {
    const line = lines[i];
    if (!line.trim()) {
      i += 1;
      continue;
    }

    // Fenced code block ```...```
    const fenceMatch = line.match(/^\s*```([a-z0-9_+-]*)\s*$/i);
    if (fenceMatch) {
      const lang = fenceMatch[1] || "code";
      const codeLines: string[] = [];
      i += 1;
      while (i < lines.length && !/^\s*```\s*$/.test(lines[i])) {
        codeLines.push(lines[i]);
        i += 1;
      }
      if (i < lines.length) i += 1;
      const body = codeLines.join("\n").trim();
      const spoken =
        readingMode === "summary" && codeLines.length > 2
          ? `${lang} code block with ${codeLines.length} lines, starting with: ${codeLines[0].trim()}.`
          : `${lang} code block. ${codeLines.map((l) => l.trim()).filter(Boolean).join(" ; ")}`;
      draft.push({
        kind: "code",
        rawHtml: `<pre><code class="language-${escapeHtml(lang)}">${escapeHtml(body)}</code></pre>`,
        plainText: body || `${lang} code block`,
        spoken: normalizeWhitespace(spoken),
        rowCount: null,
      });
      continue;
    }

    // Display math block $$...$$
    if (line.trim().startsWith("$$")) {
      const singleLineMatch = line.trim().match(/^\$\$(.+)\$\$$/);
      let latex = "";
      if (singleLineMatch) {
        latex = singleLineMatch[1].trim();
        i += 1;
      } else {
        const mathLines: string[] = [];
        const rest = line.trim().slice(2).trim();
        if (rest) mathLines.push(rest);
        i += 1;
        while (i < lines.length) {
          const cur = lines[i];
          const closeIdx = cur.indexOf("$$");
          if (closeIdx >= 0) {
            const before = cur.slice(0, closeIdx).trim();
            if (before) mathLines.push(before);
            i += 1;
            break;
          }
          mathLines.push(cur.trim());
          i += 1;
        }
        latex = mathLines.join(" ").trim();
      }
      if (latex) {
        const spokenLatex = normalizeTtsText(latex.replace(/\\/g, " "));
        draft.push({
          kind: "math",
          rawHtml: `<div class="katex-display"><span class="katex-mathml">${escapeHtml(latex)}</span></div>`,
          plainText: latex,
          spoken: `Equation: ${spokenLatex}`,
          rowCount: null,
        });
      }
      continue;
    }

    // ATX headings (# .. ######)
    const headingMatch = line.match(/^(#{1,6})\s+(.+?)\s*#*$/);
    if (headingMatch) {
      const level = headingMatch[1].length;
      const text = stripInlineMarkdown(headingMatch[2]);
      if (level === 1 && !inferredTitle) inferredTitle = text;
      draft.push({
        kind: "heading",
        rawHtml: `<h${level}>${escapeHtml(text)}</h${level}>`,
        plainText: text,
        spoken: ensureTerminalPunctuation(normalizeTtsText(text)),
        rowCount: null,
        headingLevel: level,
      });
      i += 1;
      continue;
    }

    // GFM pipe table
    if (
      line.includes("|") &&
      i + 1 < lines.length &&
      isTableSeparatorLine(lines[i + 1])
    ) {
      const headerCells = splitTableRow(line);
      const dataRows: string[][] = [];
      i += 2;
      while (i < lines.length && lines[i].trim() && lines[i].includes("|")) {
        dataRows.push(splitTableRow(lines[i]));
        i += 1;
      }
      const converted = markdownTableToHtmlAndSpoken(headerCells, dataRows, readingMode);
      draft.push({
        kind: "table",
        rawHtml: converted.html,
        plainText: converted.plainText,
        spoken: converted.spoken,
        rowCount: converted.rowCount,
      });
      continue;
    }

    // Unordered or ordered list
    if (/^\s*(?:[-*+]|\d+[.)])\s+/.test(line)) {
      const isOrdered = /^\s*\d+[.)]\s+/.test(line);
      const items: string[] = [];
      while (i < lines.length && /^\s*(?:[-*+]|\d+[.)])\s+/.test(lines[i])) {
        items.push(stripInlineMarkdown(lines[i].replace(/^\s*(?:[-*+]|\d+[.)])\s+/, "")));
        i += 1;
      }
      const tag = isOrdered ? "ol" : "ul";
      const html = `<${tag}>${items.map((item) => `<li>${escapeHtml(item)}</li>`).join("")}</${tag}>`;
      const formatted = isOrdered
        ? items.map((item, idx) => `${idx + 1}. ${ensureTerminalPunctuation(normalizeTtsText(item))}`)
        : items.map((item) => ensureTerminalPunctuation(normalizeTtsText(item)));
      const spoken =
        readingMode === "summary" && formatted.length > 3
          ? `List with ${formatted.length} items. First items: ${formatted.slice(0, 2).join(" ")}`
          : formatted.join(" ");
      draft.push({
        kind: "list",
        rawHtml: html,
        plainText: items.join(". "),
        spoken: normalizeWhitespace(spoken),
        rowCount: null,
      });
      continue;
    }

    // Blockquote
    if (/^\s*>\s?/.test(line)) {
      const quoteLines: string[] = [];
      while (i < lines.length && /^\s*>\s?/.test(lines[i])) {
        quoteLines.push(lines[i].replace(/^\s*>\s?/, ""));
        i += 1;
      }
      const text = stripInlineMarkdown(quoteLines.join(" "));
      if (text) {
        draft.push({
          kind: "prose",
          rawHtml: `<blockquote>${escapeHtml(text)}</blockquote>`,
          plainText: text,
          spoken: `Quote: ${ensureTerminalPunctuation(normalizeTtsText(text))} End quote.`,
          rowCount: null,
        });
      }
      continue;
    }

    // Horizontal rule
    if (/^\s*(?:---+|\*\*\*+|___+)\s*$/.test(line)) {
      i += 1;
      continue;
    }

    // Standard paragraph
    const paraLines: string[] = [];
    while (
      i < lines.length &&
      lines[i].trim() &&
      !/^\s*(?:#{1,6}\s|```|\$\$|>\s?|[-*+]\s|\d+[.)]\s)/.test(lines[i]) &&
      !(lines[i].includes("|") && i + 1 < lines.length && isTableSeparatorLine(lines[i + 1]))
    ) {
      paraLines.push(lines[i].trim());
      i += 1;
    }
    const text = stripInlineMarkdown(paraLines.join(" "));
    if (text) {
      draft.push({
        kind: "prose",
        rawHtml: `<p>${escapeHtml(text)}</p>`,
        plainText: text,
        spoken: normalizeTtsText(text),
        rowCount: null,
      });
    }
  }

  const documentTitle = truncateContext(inferredTitle, 200);
  const headingStack: Array<{ level: number; text: string }> = [];
  const segments: SegmentBlock[] = [];
  const baselineSpokenBySegId: Record<string, string> = {};
  let structuredBlocks = 0;

  for (let idx = 0; idx < draft.length; idx += 1) {
    const entry = draft[idx];
    if (entry.kind === "heading" && entry.headingLevel !== undefined) {
      while (headingStack.length > 0 && headingStack[headingStack.length - 1].level >= entry.headingLevel) {
        headingStack.pop();
      }
      headingStack.push({ level: entry.headingLevel, text: entry.plainText });
    }
    if (entry.kind === "table" || entry.kind === "math") {
      structuredBlocks += 1;
    }
    const segId = `seg-${String(idx + 1).padStart(3, "0")}`;
    const ctx: SurroundingContext = {
      document_title: documentTitle,
      heading_path: headingStack.map((h) => h.text),
      preceding_text: idx > 0 ? truncateContext(draft[idx - 1].plainText, 240) : null,
      following_text: idx + 1 < draft.length ? truncateContext(draft[idx + 1].plainText, 240) : null,
      caption: null,
    };
    segments.push({
      segment_id: segId,
      doc_id: docId,
      order_index: idx,
      kind: entry.kind,
      raw_html: entry.rawHtml,
      plain_text: entry.plainText,
      surrounding_context: ctx,
      reading_mode: readingMode,
      char_count: entry.plainText.length,
      row_count: entry.rowCount,
    });
    baselineSpokenBySegId[segId] = entry.spoken;
  }

  return { segments, baselineSpokenBySegId, documentTitle, structuredBlocks };
}
