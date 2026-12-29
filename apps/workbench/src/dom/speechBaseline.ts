import type { ReadingMode, SegmentBlock } from "../../../../contracts/schema.ts";

export const PARSER_VERSION = "dom-walker-v1";
export const PROMPT_URI = "prompts:/domvox-baseline-js/1";
export const MODEL_ARTIFACT_ID = "naive-js-baseline-v1";

const SKIP_TAGS = new Set(["SCRIPT", "STYLE", "NOSCRIPT", "TEMPLATE", "META", "LINK", "NAV", "BUTTON"]);
const FOOTNOTE_SUP_RE = /^(?:\[\d{1,3}\]|\d{1,3}|\[edit\])$/i;
const INLINE_CITATION_RE = /\s*(?:\[\d{1,3}\]|\[\s*edit\s*\])/gi;
const BARE_URL_RE = /\bhttps?:\/\/[^\s<>()]+/gi;

const SYMBOL_MAP: ReadonlyArray<readonly [RegExp, string]> = [
  [/\u00a0/g, " "],
  [/\u2265/g, " greater than or equal to "],
  [/\u2264/g, " less than or equal to "],
  [/\u2260/g, " not equal to "],
  [/\u00b1/g, " plus or minus "],
  [/\u2192/g, " to "],
  [/\u2190/g, " from "],
  [/\u2191/g, " up "],
  [/\u2193/g, " down "],
  [/\u00d7/g, " times "],
  [/\u00f7/g, " divided by "],
  [/\u00b7/g, " times "],
  [/\u221e/g, " infinity "],
  [/\u2208/g, " in "],
  [/\u2211/g, " sum "],
  [/\u222b/g, " integral "],
  [/\u2016|\u2225/g, " norm "],
  [/\u03bc/g, " mu "],
  [/\u03c3/g, " sigma "],
  [/\u03c0/g, " pi "],
  [/\u03b1/g, " alpha "],
  [/\u03b2/g, " beta "],
  [/\u03b3/g, " gamma "],
  [/\u03bb/g, " lambda "],
  [/\u03c7/g, " chi "],
  [/\u211d/g, " R "],
  [/\u2713|\u2714/g, " included "],
  [/\u2717|\u2718/g, " not included "],
  [/\u20ac/g, " euro "],
  [/\u00a3/g, " pounds "],
  [/\u2014/g, ", "],
  [/\u2013/g, " to "],
];

export function normalizeWhitespace(text: string): string {
  return text.replace(/\u00a0/g, " ").replace(/\s+/g, " ").trim();
}

export function normalizeTtsText(text: string): string {
  let result = text;
  for (const [pattern, replacement] of SYMBOL_MAP) {
    result = result.replace(pattern, replacement);
  }
  result = result.replace(/\s+/g, " ").replace(/\s+([,.;:!?])/g, "$1").trim();
  return result;
}

export function ensureTerminalPunctuation(text: string): string {
  const trimmed = normalizeWhitespace(text);
  if (!trimmed) return "";
  return /[.!?…]$/.test(trimmed) ? trimmed : `${trimmed}.`;
}

export function stripArticleNoise(text: string): string {
  let cleaned = text.replace(INLINE_CITATION_RE, "");
  cleaned = cleaned.replace(BARE_URL_RE, (rawUrl) => {
    const trailingPunct = rawUrl.match(/[.,;:!?)]+$/)?.[0] ?? "";
    const core = trailingPunct ? rawUrl.slice(0, -trailingPunct.length) : rawUrl;
    try {
      const host = new URL(core).hostname.replace(/^www\./i, "");
      return host ? `${host}${trailingPunct}` : rawUrl;
    } catch {
      return rawUrl;
    }
  });
  return normalizeWhitespace(cleaned).replace(/\s+([,.;:!?])/g, "$1");
}

function getElementChildren(el: Element): Element[] {
  return Array.from(el.children);
}

function isHiddenMathDuplicate(el: Element): boolean {
  if (el.classList.contains("katex-html")) return true;
  if (el.getAttribute("aria-hidden") === "true" && el.closest(".katex") !== null) {
    return true;
  }
  const tagUpper = el.tagName.toUpperCase();
  // MathJax v3: keep <mjx-assistive-mml><math>...</math>, skip visual <mjx-math>/<svg>.
  if (tagUpper === "MJX-MATH") return true;
  const mjxContainer = el.closest("mjx-container");
  if (mjxContainer !== null && tagUpper === "SVG") {
    if (mjxContainer.querySelector("mjx-assistive-mml math") !== null) return true;
  }
  // MathJax v2: keep .MathJax_MathML / assistive MathML, skip visual preview spans.
  if (
    el.classList.contains("MathJax_Preview") ||
    el.classList.contains("MathJax_SVG") ||
    (el.classList.contains("MathJax") &&
      (el.parentElement?.querySelector("math, .MathJax_MathML, .MJX_Assistive_MathML") !== null))
  ) {
    return true;
  }
  return false;
}

function speakOperator(raw: string): string {
  const trimmed = normalizeWhitespace(raw);
  switch (trimmed) {
    case "=":
      return "equals";
    case "+":
      return "plus";
    case "-":
    case "\u2212":
      return "minus";
    case "*":
    case "\u00b7":
      return "times";
    case "/":
      return "divided by";
    case "<":
      return "is less than";
    case ">":
      return "is greater than";
    case "|":
      return "given";
    case ",":
      return ",";
    default:
      return normalizeTtsText(trimmed);
  }
}

export function mathmlElementToSpoken(el: Element): string {
  const tag = el.tagName.toLowerCase();
  const children = getElementChildren(el);

  switch (tag) {
    case "math":
    case "mrow":
    case "mstyle":
    case "semantics":
      return normalizeWhitespace(children.map(mathmlElementToSpoken).join(" "));
    case "annotation":
    case "annotation-xml":
      return "";
    case "mi":
    case "mn":
    case "mtext":
      return normalizeTtsText(normalizeWhitespace(el.textContent ?? ""));
    case "mo":
      return speakOperator(el.textContent ?? "");
    case "mfrac": {
      const [num, den] = children;
      const numText = num ? mathmlElementToSpoken(num) : "";
      const denText = den ? mathmlElementToSpoken(den) : "";
      return normalizeWhitespace(`${numText} over ${denText}`);
    }
    case "msqrt": {
      const inner = children.map(mathmlElementToSpoken).join(" ");
      return normalizeWhitespace(`square root of ${inner}`);
    }
    case "mroot": {
      const [base, index] = children;
      const baseText = base ? mathmlElementToSpoken(base) : "";
      const idxText = index ? mathmlElementToSpoken(index) : "";
      return normalizeWhitespace(`${idxText}th root of ${baseText}`);
    }
    case "msup": {
      const [base, exp] = children;
      const baseText = base ? mathmlElementToSpoken(base) : "";
      const expText = exp ? mathmlElementToSpoken(exp) : "";
      if (expText === "2") return normalizeWhitespace(`${baseText} squared`);
      if (expText === "3") return normalizeWhitespace(`${baseText} cubed`);
      return normalizeWhitespace(`${baseText} to the power of ${expText}`);
    }
    case "msub": {
      const [base, sub] = children;
      const baseText = base ? mathmlElementToSpoken(base) : "";
      const subText = sub ? mathmlElementToSpoken(sub) : "";
      return normalizeWhitespace(`${baseText} sub ${subText}`);
    }
    case "msubsup": {
      const [base, sub, sup] = children;
      const baseText = base ? mathmlElementToSpoken(base) : "";
      const subText = sub ? mathmlElementToSpoken(sub) : "";
      const supText = sup ? mathmlElementToSpoken(sup) : "";
      return normalizeWhitespace(`${baseText} from ${subText} to ${supText}`);
    }
    case "munderover":
    case "munder": {
      const [base, lower, upper] = children;
      const baseText = base ? mathmlElementToSpoken(base) : "";
      const lowerText = lower ? mathmlElementToSpoken(lower) : "";
      const upperText = upper ? mathmlElementToSpoken(upper) : "";
      if (upperText) {
        return normalizeWhitespace(`${baseText} from ${lowerText} to ${upperText}`);
      }
      return normalizeWhitespace(`${baseText} over ${lowerText}`);
    }
    case "mover": {
      const [base, over] = children;
      const baseText = base ? mathmlElementToSpoken(base) : "";
      const overRaw = normalizeWhitespace(over?.textContent ?? "");
      if (overRaw === "\u00af" || overRaw === "\u203e" || overRaw === "-") {
        return normalizeWhitespace(`${baseText} bar`);
      }
      if (overRaw === "^" || overRaw === "\u02c6") {
        return normalizeWhitespace(`${baseText} hat`);
      }
      return normalizeWhitespace(`${baseText} ${over ? mathmlElementToSpoken(over) : ""}`);
    }
    default: {
      if (children.length > 0) {
        return normalizeWhitespace(children.map(mathmlElementToSpoken).join(" "));
      }
      return normalizeTtsText(normalizeWhitespace(el.textContent ?? ""));
    }
  }
}

function collectCleanText(node: Node, out: string[]): void {
  if (node.nodeType === Node.TEXT_NODE) {
    const text = node.textContent ?? "";
    if (text.trim().length > 0) {
      out.push(text);
    }
    return;
  }
  if (node.nodeType !== Node.ELEMENT_NODE) {
    return;
  }
  const el = node as Element;
  const tagUpper = el.tagName.toUpperCase();
  if (SKIP_TAGS.has(tagUpper)) return;
  if (isHiddenMathDuplicate(el)) return;
  if (tagUpper === "SUP") {
    const supText = normalizeWhitespace(el.textContent ?? "");
    if (!supText || FOOTNOTE_SUP_RE.test(supText)) return;
  }

  if (tagUpper === "MATH") {
    const spoken = mathmlElementToSpoken(el);
    if (spoken) out.push(` ${spoken} `);
    return;
  }

  for (const child of Array.from(el.childNodes)) {
    collectCleanText(child, out);
  }
}

export function extractCleanElementText(el: Element): string {
  const parts: string[] = [];
  collectCleanText(el, parts);
  return normalizeWhitespace(parts.join(" "));
}

function speakCellValue(raw: string): string {
  const cleaned = normalizeWhitespace(raw);
  if (!cleaned || cleaned === "\u2014" || cleaned === "-" || cleaned === "\u2013") {
    return "not applicable";
  }
  if (cleaned === "\u2713" || cleaned === "\u2714") {
    return "included";
  }
  if (cleaned === "\u2717" || cleaned === "\u2718") {
    return "not included";
  }
  return normalizeTtsText(cleaned);
}

interface ResolvedGridRow {
  cells: string[];
  rawCellCount: number;
  inThead: boolean;
  allTh: boolean;
  isHeaderLike: boolean;
  isFullSpanNote: boolean;
  isFullSpanBanner: boolean;
  isKeyValueRow: boolean;
}

const INFOBOX_CLASS_RE = /(?:^|[\s_-])(?:infobox|sinottico|vcard|biography)(?:$|[\s_-])/i;

function getDirectRowCells(row: HTMLTableRowElement): HTMLTableCellElement[] {
  return Array.from(row.children).filter((child) => {
    const tag = child.tagName.toUpperCase();
    return tag === "TD" || tag === "TH";
  }) as HTMLTableCellElement[];
}

function getDirectTableRows(table: HTMLTableElement): HTMLTableRowElement[] {
  const rows: HTMLTableRowElement[] = [];
  for (const child of Array.from(table.children)) {
    const tag = child.tagName.toUpperCase();
    if (tag === "TR") {
      rows.push(child as HTMLTableRowElement);
    } else if (tag === "THEAD" || tag === "TBODY" || tag === "TFOOT") {
      for (const grand of Array.from(child.children)) {
        if (grand.tagName.toUpperCase() === "TR") {
          rows.push(grand as HTMLTableRowElement);
        }
      }
    }
  }
  return rows;
}

function extractTableCellText(cell: Element): string {
  const nestedTables = Array.from(cell.querySelectorAll("table"));
  if (nestedTables.length === 0) {
    return stripArticleNoise(extractCleanElementText(cell));
  }

  // Extract each direct child nested table cleanly so nested layout rows stay separated
  // without duplicating descendant rows into the outer table.
  const ownerTable = cell.closest("table");
  const rowTexts: string[] = [];
  for (const nested of nestedTables) {
    if (nested.parentElement?.closest("table") !== ownerTable) {
      continue;
    }
    const innerRows = getDirectTableRows(nested as HTMLTableElement);
    for (const innerRow of innerRows) {
      const innerCells = getDirectRowCells(innerRow)
        .map((c) => extractTableCellText(c))
        .filter((txt) => txt.length > 0);
      if (innerCells.length > 0) {
        rowTexts.push(innerCells.join("; "));
      }
    }
  }
  if (rowTexts.length > 0) {
    return normalizeWhitespace(rowTexts.join(". "));
  }
  return stripArticleNoise(extractCleanElementText(cell));
}

function resolveTableRows(rows: HTMLTableRowElement[]): {
  grid: ResolvedGridRow[];
  colCount: number;
} {
  const occupied = new Map<string, string>();
  const grid: ResolvedGridRow[] = [];
  let maxCols = 0;

  for (let r = 0; r < rows.length; r += 1) {
    const row = rows[r];
    const rowCells = getDirectRowCells(row);
    const values: string[] = [];
    let c = 0;

    for (const cell of rowCells) {
      while (occupied.has(`${r}:${c}`)) {
        values[c] = occupied.get(`${r}:${c}`) ?? "";
        occupied.delete(`${r}:${c}`);
        c += 1;
      }

      const text = extractTableCellText(cell);
      const colSpan = Math.max(1, Number.parseInt(cell.getAttribute("colspan") ?? "1", 10) || 1);
      const rowSpan = Math.max(1, Number.parseInt(cell.getAttribute("rowspan") ?? "1", 10) || 1);

      for (let dc = 0; dc < colSpan; dc += 1) {
        values[c + dc] = text;
        for (let dr = 1; dr < rowSpan; dr += 1) {
          occupied.set(`${r + dr}:${c + dc}`, text);
        }
      }
      c += colSpan;
    }

    while (occupied.has(`${r}:${c}`)) {
      values[c] = occupied.get(`${r}:${c}`) ?? "";
      occupied.delete(`${r}:${c}`);
      c += 1;
    }

    if (values.length > maxCols) maxCols = values.length;

    const rawCellCount = rowCells.length;
    const inThead = row.parentElement?.tagName.toUpperCase() === "THEAD";
    const allTh =
      rawCellCount > 0 && rowCells.every((cell) => cell.tagName.toUpperCase() === "TH");
    const firstColSpan =
      rawCellCount > 0
        ? Math.max(1, Number.parseInt(rowCells[0].getAttribute("colspan") ?? "1", 10) || 1)
        : 1;
    const isFullSpanNote = rawCellCount === 1 && firstColSpan >= 2;
    const isKeyValueRow =
      rawCellCount === 2 &&
      rowCells[0].tagName.toUpperCase() === "TH" &&
      rowCells[1].tagName.toUpperCase() === "TD";

    grid.push({
      cells: values,
      rawCellCount,
      inThead,
      allTh,
      isHeaderLike: inThead || (allTh && !isFullSpanNote),
      isFullSpanNote,
      isFullSpanBanner: isFullSpanNote && allTh,
      isKeyValueRow,
    });
  }

  for (const row of grid) {
    while (row.cells.length < maxCols) {
      row.cells.push("");
    }
    if (row.rawCellCount === 1 && maxCols >= 2) {
      row.isFullSpanNote = true;
      if (row.allTh) {
        row.isFullSpanBanner = true;
        row.isHeaderLike = row.inThead;
      }
    }
  }

  return { grid, colCount: maxCols };
}

function combineHeaderLabels(headerRows: ResolvedGridRow[], colCount: number): string[] {
  const labels: string[] = [];
  for (let c = 0; c < colCount; c += 1) {
    const parts: string[] = [];
    for (const row of headerRows) {
      const value = normalizeTtsText(row.cells[c] ?? "");
      if (value && parts[parts.length - 1] !== value) {
        parts.push(value);
      }
    }
    labels.push(parts.join(" ") || `Column ${c + 1}`);
  }
  return labels;
}

function formatDataRow(row: ResolvedGridRow, headers: string[], rowIndex: number): string {
  if (row.isFullSpanNote) {
    const noteText = normalizeTtsText(row.cells[0] ?? "");
    if (!noteText) return "";
    return row.isFullSpanBanner
      ? ensureTerminalPunctuation(noteText)
      : `Note: ${ensureTerminalPunctuation(noteText)}`;
  }
  const label = speakCellValue(row.cells[0] ?? "");
  const parts: string[] = [];
  for (let c = 1; c < headers.length; c += 1) {
    const header = headers[c] ?? `Column ${c + 1}`;
    const value = speakCellValue(row.cells[c] ?? "");
    parts.push(`${header}: ${value}`);
  }
  const headLabel = headers[0] ? `${headers[0]} ${label}` : label || `Row ${rowIndex + 1}`;
  if (parts.length === 0) {
    return `${headLabel}.`;
  }
  return `${headLabel}; ${parts.join(", ")}.`;
}

function formatKeyValueRow(row: ResolvedGridRow): string {
  if (row.rawCellCount === 1 || row.isFullSpanNote) {
    const text = normalizeTtsText(row.cells[0] ?? "");
    return text ? ensureTerminalPunctuation(text) : "";
  }
  const nonEmpty: string[] = [];
  for (let i = 0; i < row.cells.length; i += 1) {
    const val = normalizeTtsText(row.cells[i] ?? "");
    if (val && nonEmpty[nonEmpty.length - 1] !== val) {
      nonEmpty.push(val);
    }
  }
  if (nonEmpty.length === 0) return "";
  if (nonEmpty.length === 1) return ensureTerminalPunctuation(nonEmpty[0]);
  if (nonEmpty.length === 2) {
    return `${nonEmpty[0]}: ${ensureTerminalPunctuation(nonEmpty[1])}`;
  }
  return ensureTerminalPunctuation(nonEmpty.join(", "));
}

export function tableElementToSpoken(
  table: HTMLTableElement,
  mode: ReadingMode,
  caption: string | null,
): { spoken: string; rowCount: number } {
  const allRows = getDirectTableRows(table);
  if (allRows.length === 0) {
    return {
      spoken: caption ? `Empty table: ${normalizeTtsText(caption)}.` : "Empty table.",
      rowCount: 0,
    };
  }

  const { grid, colCount } = resolveTableRows(allRows);
  let headerRows: ResolvedGridRow[] = [];
  let bodyRows: ResolvedGridRow[] = [];

  // Only treat rows inside <thead> or leading contiguous multi-column <th> rows as column headers.
  // Full-width <th colspan="2"> banners and mid-table section dividers stay in bodyRows in order.
  let seenBodyRow = false;
  for (const row of grid) {
    if (row.inThead || (!seenBodyRow && row.allTh && !row.isFullSpanBanner)) {
      headerRows.push(row);
    } else {
      if (!row.isFullSpanBanner) {
        seenBodyRow = true;
      }
      bodyRows.push(row);
    }
  }

  const tableClass = typeof table.className === "string" ? table.className : table.getAttribute("class") ?? "";
  const isKeyValueOrInfobox =
    headerRows.length === 0 &&
    (INFOBOX_CLASS_RE.test(tableClass) || bodyRows.some((row) => row.isKeyValueRow));

  if (isKeyValueOrInfobox) {
    const formatted = bodyRows.map(formatKeyValueRow).filter((s) => s.length > 0);
    const parts: string[] = [];
    if (caption) {
      parts.push(ensureTerminalPunctuation(normalizeTtsText(caption)));
    }
    const selected = mode === "summary" ? formatted.slice(0, 5) : formatted;
    parts.push(...selected);
    return {
      spoken: normalizeWhitespace(parts.join(" ")),
      rowCount: formatted.length,
    };
  }

  // Headerless table fallback (e.g. legacy exported tables with only <td> rows).
  if (headerRows.length === 0 && grid.length >= 2) {
    headerRows = [grid[0]];
    bodyRows = grid.slice(1);
  }

  const headers = combineHeaderLabels(headerRows, colCount);
  const dataRowCount = bodyRows.filter((row) => !row.isFullSpanNote).length;
  const captionPrefix = caption ? `Table: ${normalizeTtsText(caption)}. ` : "Table. ";

  if (mode === "summary") {
    const headerList = headers.join(", ");
    const nonNoteRows = bodyRows.filter((row) => !row.isFullSpanNote);
    const sentences: string[] = [
      `${captionPrefix}${dataRowCount} rows and ${colCount} columns with headers ${headerList}.`,
    ];

    if (nonNoteRows.length > 0) {
      sentences.push(`First row: ${formatDataRow(nonNoteRows[0], headers, 0)}`);
    }
    if (nonNoteRows.length > 1) {
      sentences.push(`Second row: ${formatDataRow(nonNoteRows[1], headers, 1)}`);
    }
    if (nonNoteRows.length > 2) {
      const lastIdx = nonNoteRows.length - 1;
      sentences.push(`Final row: ${formatDataRow(nonNoteRows[lastIdx], headers, lastIdx)}`);
    }
    const notes = bodyRows.filter((row) => row.isFullSpanNote);
    if (notes.length > 0) {
      const noteText = normalizeTtsText(notes[notes.length - 1].cells[0] ?? "");
      if (noteText) {
        sentences.push(`Table note: ${noteText}.`);
      }
    }
    return {
      spoken: normalizeWhitespace(sentences.join(" ")),
      rowCount: dataRowCount,
    };
  }

  const sentences: string[] = [
    `${captionPrefix}Columns are ${headers.join(", ")}.`,
  ];
  for (let i = 0; i < bodyRows.length; i += 1) {
    const line = formatDataRow(bodyRows[i], headers, i);
    if (line) sentences.push(line);
  }
  return {
    spoken: normalizeWhitespace(sentences.join(" ")),
    rowCount: dataRowCount,
  };
}

function codeElementToSpoken(el: Element, mode: ReadingMode): string {
  const codeEl = el.tagName.toUpperCase() === "CODE" ? el : el.querySelector("code");
  const className = `${codeEl?.getAttribute("class") ?? ""} ${el.getAttribute("class") ?? ""}`.trim();
  const langMatch = className.match(/(?:language|lang)-([a-z0-9_+-]+)/i);
  const language = langMatch ? langMatch[1] : null;
  const label = language ? `${language} code block` : "Code block";
  const raw = (codeEl?.textContent ?? el.textContent ?? "").replace(/\r\n/g, "\n").trim();
  const lines = raw
    .split("\n")
    .map((line) => line.trim())
    .filter((line) => line.length > 0);

  if (lines.length === 0) {
    return language ? `Empty ${language} code block.` : "Empty code block.";
  }
  if (mode === "summary") {
    const lineUnit = lines.length === 1 ? "line" : "lines";
    return normalizeWhitespace(
      `${label} with ${lines.length} ${lineUnit}, starting with: ${lines[0]}.`,
    );
  }
  return normalizeWhitespace(`${label}. ${lines.join(" ; ")}`);
}

function listElementToSpoken(el: Element, mode: ReadingMode): string {
  const tag = el.tagName.toUpperCase();
  if (tag === "DL") {
    const items: string[] = [];
    const children = getElementChildren(el);
    let currentTerm = "";
    for (const child of children) {
      const childTag = child.tagName.toUpperCase();
      if (childTag === "DT") {
        currentTerm = normalizeTtsText(extractCleanElementText(child));
      } else if (childTag === "DD") {
        const desc = normalizeTtsText(extractCleanElementText(child));
        items.push(currentTerm ? `${currentTerm}: ${desc}` : desc);
        currentTerm = "";
      }
    }
    if (mode === "summary" && items.length > 2) {
      return `Definition list with ${items.length} entries. ${items.slice(0, 2).join(". ")}.`;
    }
    return normalizeWhitespace(items.join(". ")) + (items.length > 0 ? "." : "");
  }

  const listItems = Array.from(el.children)
    .filter((child) => child.tagName.toUpperCase() === "LI")
    .map((li) => stripArticleNoise(normalizeTtsText(extractCleanElementText(li))))
    .filter((text) => text.length > 0);

  if (listItems.length === 0) return "";
  const formatted =
    tag === "OL"
      ? listItems.map((item, idx) =>
          /^\d+[.)]\s+/.test(item) ? ensureTerminalPunctuation(item) : `${idx + 1}. ${ensureTerminalPunctuation(item)}`,
        )
      : listItems.map((item) => ensureTerminalPunctuation(item));

  if (mode === "summary" && formatted.length > 3) {
    return `List with ${formatted.length} items. First items: ${formatted.slice(0, 2).join(" ")}`;
  }
  return normalizeWhitespace(formatted.join(" "));
}

export function generateBaselineSpokenText(
  segment: SegmentBlock,
  element: Element,
  mode: ReadingMode,
): string {
  switch (segment.kind) {
    case "heading": {
      const clean = stripArticleNoise(normalizeTtsText(segment.plain_text));
      return clean ? ensureTerminalPunctuation(clean) : "Heading.";
    }
    case "table": {
      if (element.tagName.toUpperCase() === "TABLE") {
        return tableElementToSpoken(
          element as HTMLTableElement,
          mode,
          segment.surrounding_context.caption,
        ).spoken;
      }
      return normalizeTtsText(segment.plain_text);
    }
    case "math": {
      const mathEl =
        element.tagName.toUpperCase() === "MATH" ? element : element.querySelector("math");
      const expr = mathEl
        ? mathmlElementToSpoken(mathEl)
        : normalizeTtsText(extractCleanElementText(element));
      return normalizeWhitespace(`Equation: ${expr}`);
    }
    case "code":
      return codeElementToSpoken(element, mode);
    case "list":
      return listElementToSpoken(element, mode);
    case "caption": {
      const clean = stripArticleNoise(normalizeTtsText(segment.plain_text));
      return clean ? `Caption: ${ensureTerminalPunctuation(clean)}` : "Caption.";
    }
    case "prose": {
      const rawClean = stripArticleNoise(normalizeTtsText(extractCleanElementText(element)));
      const clean = rawClean || stripArticleNoise(normalizeTtsText(segment.plain_text));
      if (element.tagName.toUpperCase() === "BLOCKQUOTE" && clean) {
        return /^quote:/i.test(clean)
          ? ensureTerminalPunctuation(clean)
          : `Quote: ${ensureTerminalPunctuation(clean)} End quote.`;
      }
      return clean;
    }
  }
}
