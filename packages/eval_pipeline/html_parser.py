"""Pure-stdlib HTML visible-text extractor, segmenter, and structure inspector."""

from __future__ import annotations

import re
from html.parser import HTMLParser
from typing import Any

from contracts.schema import BlockKind, ReadingMode, SegmentBlock, SurroundingContext

PARSER_VERSION = "py-html-v1.0"

_VOID_TAGS = frozenset(
    {
        "area",
        "base",
        "br",
        "col",
        "embed",
        "hr",
        "img",
        "input",
        "link",
        "meta",
        "param",
        "source",
        "track",
        "wbr",
    }
)
_HARD_SKIP_TAGS = frozenset({"style", "script", "head", "title", "noscript"})
_SPACE_BOUNDARY_TAGS = frozenset(
    {
        "td",
        "th",
        "tr",
        "p",
        "div",
        "li",
        "dt",
        "dd",
        "br",
        "caption",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "section",
        "article",
        "main",
        "mn",
        "mi",
        "mo",
        "mtext",
        "mfrac",
        "msup",
        "msub",
        "mrow",
        "msqrt",
        "munderover",
        "mtable",
        "mtr",
        "mtd",
    }
)
_HEADING_TAGS = frozenset({"h1", "h2", "h3", "h4", "h5", "h6"})
_LIST_TAGS = frozenset({"ul", "ol", "dl"})
_WRAPPER_TAGS = frozenset({"html", "body", "article", "main", "section", "div", "header", "footer"})
_WHITESPACE_RE = re.compile(r"\s+")
_FOOTNOTE_SUP_RE = re.compile(r"^\d{1,2}$")


def _attrs_dict(attrs: list[tuple[str, str | None]]) -> dict[str, str]:
    return {k.lower(): (v or "") for k, v in attrs}


def _class_tokens(attrs: dict[str, str]) -> set[str]:
    return set(attrs.get("class", "").lower().split())


def _normalize_ws(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", text.replace("\xa0", " ")).strip()


def _compute_line_starts(html_text: str) -> list[int]:
    starts = [0]
    for idx, ch in enumerate(html_text):
        if ch == "\n":
            starts.append(idx + 1)
    return starts


def _offset_from_pos(line_starts: list[int], lineno: int, col: int) -> int:
    line_idx = max(0, min(lineno - 1, len(line_starts) - 1))
    return line_starts[line_idx] + col


class _VisibleTextParser(HTMLParser):
    def __init__(self, *, skip_footnote_sups: bool = True) -> None:
        super().__init__(convert_charrefs=True)
        self.skip_footnote_sups = skip_footnote_sups
        self._parts: list[str] = []
        self._stack: list[tuple[str, bool]] = []
        self._skip_depth = 0
        self._math_depth = 0
        self._sup_depth = 0
        self._sup_buf: list[str] = []

    def _emit(self, text: str) -> None:
        if self._skip_depth > 0:
            return
        if self._sup_depth > 0:
            self._sup_buf.append(text)
        else:
            self._parts.append(text)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in _SPACE_BOUNDARY_TAGS:
            self._emit(" ")

        attr_map = _attrs_dict(attrs)
        classes = _class_tokens(attr_map)
        should_skip = (
            t in _HARD_SKIP_TAGS
            or attr_map.get("aria-hidden", "").strip().lower() == "true"
            or "katex-html" in classes
        )
        if t in _VOID_TAGS:
            return

        self._stack.append((t, should_skip))
        if should_skip:
            self._skip_depth += 1
        if t == "math" and self._skip_depth == 0:
            self._math_depth += 1
        if (
            self.skip_footnote_sups
            and t == "sup"
            and self._skip_depth == 0
            and self._math_depth == 0
        ):
            if self._sup_depth == 0:
                self._sup_buf = []
            self._sup_depth += 1

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() in _SPACE_BOUNDARY_TAGS:
            self._emit(" ")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in _VOID_TAGS:
            return

        while self._stack:
            popped_tag, was_skip = self._stack.pop()
            if popped_tag == "sup" and self._sup_depth > 0 and self._skip_depth == 0:
                self._sup_depth -= 1
                if self._sup_depth == 0:
                    sup_text = _normalize_ws("".join(self._sup_buf))
                    self._sup_buf = []
                    if sup_text and not _FOOTNOTE_SUP_RE.match(sup_text):
                        self._parts.append(f" {sup_text} ")
            if popped_tag == "math" and self._math_depth > 0 and self._skip_depth == 0:
                self._math_depth -= 1
            if was_skip and self._skip_depth > 0:
                self._skip_depth -= 1
            if popped_tag == t:
                break

        if t in _SPACE_BOUNDARY_TAGS:
            self._emit(" ")

    def handle_data(self, data: str) -> None:
        if data:
            self._emit(data)

    def get_text(self) -> str:
        if self._sup_buf:
            leftover = _normalize_ws("".join(self._sup_buf))
            self._sup_buf = []
            if leftover and not _FOOTNOTE_SUP_RE.match(leftover):
                self._parts.append(f" {leftover} ")
        return _normalize_ws("".join(self._parts))


def extract_visible_text(raw_html: str, *, skip_footnote_sups: bool = True) -> str:
    """Extract clean visible text, decoding entities and omitting hidden KaTeX HTML."""
    parser = _VisibleTextParser(skip_footnote_sups=skip_footnote_sups)
    parser.feed(raw_html)
    parser.close()
    return parser.get_text()


class _TitleParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._in_title = False
        self._parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() == "title":
            self._in_title = True

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "title":
            self._in_title = False

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self._parts.append(data)

    def get_title(self) -> str | None:
        text = _normalize_ws("".join(self._parts))
        return text or None


def extract_html_title(html_text: str) -> str | None:
    """Return the document <title> text if present."""
    parser = _TitleParser()
    parser.feed(html_text)
    parser.close()
    return parser.get_title()


class _TableMetaParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.has_thead = False
        self.has_colspan = False
        self.has_rowspan = False
        self.headers: list[str] = []
        self.caption: str | None = None
        self.max_cols = 0
        self.tbody_rows = 0
        self.all_rows = 0
        self.thead_rows = 0

        self._section: str | None = None
        self._in_caption = False
        self._caption_parts: list[str] = []
        self._in_header_cell = False
        self._header_parts: list[str] = []
        self._current_row_cols = 0
        self._in_first_row_no_thead = False
        self._row_has_only_header_like = True
        self._row_cell_count = 0
        self._row_cells_text: list[str] = []
        self._in_cell = False
        self._cell_parts: list[str] = []

    def _span_int(self, attr_map: dict[str, str], name: str) -> int:
        raw = attr_map.get(name, "").strip()
        if not raw:
            return 1
        try:
            val = int(raw)
        except ValueError:
            return 1
        return max(1, val)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        attr_map = _attrs_dict(attrs)
        if t == "thead":
            self.has_thead = True
            self._section = "thead"
        elif t == "tbody":
            self._section = "tbody"
        elif t == "tfoot":
            self._section = "tfoot"
        elif t == "caption":
            self._in_caption = True
            self._caption_parts = []
        elif t == "tr":
            self.all_rows += 1
            self._current_row_cols = 0
            self._row_cell_count = 0
            self._row_has_only_header_like = True
            self._row_cells_text = []
            if self._section == "thead":
                self.thead_rows += 1
            elif self._section == "tbody":
                self.tbody_rows += 1
            self._in_first_row_no_thead = not self.has_thead and self.all_rows == 1
        elif t in {"th", "td"}:
            colspan = self._span_int(attr_map, "colspan")
            rowspan = self._span_int(attr_map, "rowspan")
            if colspan > 1:
                self.has_colspan = True
            if rowspan > 1:
                self.has_rowspan = True
            self._current_row_cols += colspan
            self._row_cell_count += 1
            if t == "td":
                self._row_has_only_header_like = False
            self._in_cell = True
            self._cell_parts = []
            if t == "th" or self._section == "thead":
                self._in_header_cell = True
                self._header_parts = []

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t == "caption" and self._in_caption:
            self._in_caption = False
            cap = _normalize_ws("".join(self._caption_parts))
            if cap:
                self.caption = cap
        elif t in {"th", "td"}:
            cell_text = _normalize_ws("".join(self._cell_parts))
            self._row_cells_text.append(cell_text)
            self._in_cell = False
            if self._in_header_cell:
                self._in_header_cell = False
                hdr = _normalize_ws("".join(self._header_parts))
                if hdr:
                    self.headers.append(hdr)
        elif t == "tr":
            if self._current_row_cols > self.max_cols:
                self.max_cols = self._current_row_cols
            if self._in_first_row_no_thead and not self.headers:
                self.headers = [c for c in self._row_cells_text if c]
            self._in_first_row_no_thead = False
        elif t in {"thead", "tbody", "tfoot"}:
            self._section = None

    def handle_data(self, data: str) -> None:
        if self._in_caption:
            self._caption_parts.append(data)
        if self._in_header_cell:
            self._header_parts.append(data)
        if self._in_cell:
            self._cell_parts.append(data)

    @property
    def data_row_count(self) -> int:
        if self.tbody_rows > 0:
            return self.tbody_rows
        if self.has_thead:
            return max(0, self.all_rows - self.thead_rows)
        return max(0, self.all_rows - 1) if self.all_rows > 0 else 0


def _inspect_table(raw_html: str) -> _TableMetaParser:
    parser = _TableMetaParser()
    parser.feed(raw_html)
    parser.close()
    return parser


class _SegmentExtractor(HTMLParser):
    def __init__(self, html_text: str) -> None:
        super().__init__(convert_charrefs=False)
        self._html = html_text
        self._line_starts = _compute_line_starts(html_text)
        self._in_body = False
        self._body_found = "<body" not in html_text.lower()
        if self._body_found:
            self._in_body = True
        self._capture_stack: list[tuple[str, BlockKind, int]] = []
        self._tag_stack: list[str] = []
        self._raw_blocks: list[tuple[BlockKind, str]] = []

    def _current_offset(self) -> int:
        lineno, col = self.getpos()
        return _offset_from_pos(self._line_starts, lineno, col)

    def _determine_block_kind(
        self, tag: str, attr_map: dict[str, str]
    ) -> BlockKind | None:
        classes = _class_tokens(attr_map)
        if tag in _HEADING_TAGS:
            return "heading"
        if tag == "table":
            return "table"
        if tag == "span" and "katex-display" in classes:
            return "math"
        if tag == "div" and "eq-box" in classes:
            return "math"
        if tag == "math" and attr_map.get("display", "").strip().lower() == "block":
            return "math"
        if tag in _LIST_TAGS:
            return "list"
        if tag == "pre":
            return "code"
        if tag == "p":
            return "prose"
        if tag == "figcaption":
            return "caption"
        return None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t == "body":
            self._in_body = True
            self._body_found = True
            return
        if t in _VOID_TAGS:
            return

        if not self._in_body:
            return

        attr_map = _attrs_dict(attrs)
        self._tag_stack.append(t)

        if not self._capture_stack:
            kind = self._determine_block_kind(t, attr_map)
            if kind is not None:
                start_offset = self._current_offset()
                self._capture_stack.append((t, kind, start_offset))
        else:
            # Track nested tags matching the captured outer tag so nested tables/divs close properly.
            if t == self._capture_stack[0][0]:
                self._capture_stack.append((t, self._capture_stack[0][1], -1))

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in _VOID_TAGS:
            return
        if t == "body" and self._in_body:
            self._in_body = False
            return
        if not self._in_body:
            return

        if self._tag_stack:
            while self._tag_stack:
                popped = self._tag_stack.pop()
                if popped == t:
                    break

        if self._capture_stack and self._capture_stack[-1][0] == t:
            _, kind, start_offset = self._capture_stack.pop()
            if not self._capture_stack and start_offset >= 0:
                end_tag_start = self._current_offset()
                end_tag_close = self._html.find(">", end_tag_start)
                end_offset = end_tag_close + 1 if end_tag_close != -1 else end_tag_start
                raw_slice = self._html[start_offset:end_offset].strip()
                if raw_slice:
                    self._raw_blocks.append((kind, raw_slice))

    def get_blocks(self) -> list[tuple[BlockKind, str]]:
        return self._raw_blocks


def _truncate_context(text: str | None, max_chars: int = 240) -> str | None:
    if not text:
        return None
    cleaned = _normalize_ws(text)
    if not cleaned:
        return None
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max_chars - 3].rstrip() + "..."


def _heading_level(raw_html: str) -> int:
    match = re.match(r"^\s*<h([1-6])\b", raw_html, re.IGNORECASE)
    return int(match.group(1)) if match else 1


def parse_html_segments(
    html_text: str,
    doc_id: str,
    *,
    default_summary_row_threshold: int = 15,
) -> list[SegmentBlock]:
    """Segment standalone HTML into validated ordered SegmentBlock items."""
    doc_title = extract_html_title(html_text)
    extractor = _SegmentExtractor(html_text)
    extractor.feed(html_text)
    extractor.close()

    staged: list[dict[str, Any]] = []
    heading_stack: list[tuple[int, str]] = []

    for kind, raw_html in extractor.get_blocks():
        if kind == "math" and "<math" not in raw_html.lower() and "katex" not in raw_html.lower():
            kind = "prose"
        plain_text = extract_visible_text(raw_html, skip_footnote_sups=True)
        if not plain_text:
            continue

        row_count: int | None = None
        caption: str | None = None
        reading_mode: ReadingMode = "detailed"
        if kind == "table":
            table_meta = _inspect_table(raw_html)
            row_count = table_meta.data_row_count
            caption = table_meta.caption
            if row_count >= default_summary_row_threshold:
                reading_mode = "summary"

        current_path = [text for _, text in heading_stack]
        if kind == "heading":
            level = _heading_level(raw_html)
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, plain_text))
            current_path = [text for _, text in heading_stack]

        staged.append(
            {
                "kind": kind,
                "raw_html": raw_html,
                "plain_text": plain_text,
                "row_count": row_count,
                "caption": caption,
                "reading_mode": reading_mode,
                "heading_path": list(current_path),
            }
        )

    segments: list[SegmentBlock] = []
    for idx, item in enumerate(staged):
        preceding = staged[idx - 1]["plain_text"] if idx > 0 else None
        following = staged[idx + 1]["plain_text"] if idx + 1 < len(staged) else None
        context = SurroundingContext(
            document_title=doc_title,
            heading_path=item["heading_path"],
            preceding_text=_truncate_context(preceding),
            following_text=_truncate_context(following),
            caption=item["caption"],
        )
        segments.append(
            SegmentBlock(
                segment_id=f"{doc_id}-seg-{idx:03d}",
                doc_id=doc_id,
                order_index=idx,
                kind=item["kind"],
                raw_html=item["raw_html"],
                plain_text=item["plain_text"],
                surrounding_context=context,
                reading_mode=item["reading_mode"],
                char_count=len(item["plain_text"]),
                row_count=item["row_count"],
            )
        )
    return segments


def inspect_html_structure(
    raw_html: str,
    *,
    kind: BlockKind = "table",
    reading_mode: ReadingMode = "detailed",
    row_count: int | None = None,
    caption: str | None = None,
) -> dict[str, Any]:
    """Return a JSON-serializable structural summary for Teacher Agent step 1."""
    lower = raw_html.lower()
    visible_text = extract_visible_text(raw_html, skip_footnote_sups=True)
    summary: dict[str, Any] = {
        "kind": kind,
        "reading_mode": reading_mode,
        "word_count": len(visible_text.split()),
        "has_katex": "katex" in lower,
        "has_mathml": "<math" in lower,
        "has_table": "<table" in lower,
        "has_thead": False,
        "has_colspan": False,
        "has_rowspan": False,
        "headers": [],
        "row_count": row_count,
        "col_count": 0,
        "caption": caption,
    }
    if "<table" in lower:
        meta = _inspect_table(raw_html)
        summary.update(
            {
                "has_thead": meta.has_thead,
                "has_colspan": meta.has_colspan,
                "has_rowspan": meta.has_rowspan,
                "headers": meta.headers,
                "row_count": row_count if row_count is not None else meta.data_row_count,
                "col_count": meta.max_cols,
                "caption": caption or meta.caption,
            }
        )
    return summary
