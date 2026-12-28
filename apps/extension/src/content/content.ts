import type { ReadingMode } from "../../../../contracts/schema.ts";
import type {
  BackgroundRequest,
  ContentScriptRequest,
  ContextClickHint,
  ExtractRequestMode,
  ExtractedDocument,
  PlaybackSnapshot,
} from "../shared/protocol.ts";
import {
  clearDomvoxHighlightAttrs,
  findSegmentIndexForElement,
  highlightPageSegment,
  walkRealWebDocument,
} from "./articleExtractor.ts";
import { FloatingPlayerOverlay } from "./floatingPlayer.ts";
import { isRawMarkdownDocument, parseRawMarkdownToSegments } from "./markdownExtractor.ts";
import { detectPdfContext } from "./pdfDetector.ts";
import {
  extractSelectionSegments,
  extractSingleElementSegment,
} from "./selectionExtractor.ts";

declare global {
  interface Window {
    __domvoxContentLoaded?: boolean;
  }
}

function makeDocId(url: string): string {
  try {
    const parsed = new URL(url);
    const slug = `${parsed.hostname}${parsed.pathname}`
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, "-")
      .replace(/^-+|-+$/g, "")
      .slice(0, 48);
    return slug || "web-page";
  } catch {
    return "web-page";
  }
}

function sendBackgroundAction(msg: BackgroundRequest): void {
  try {
    void chrome.runtime.sendMessage(msg).catch(() => {});
  } catch {
    // Ignore disconnected extension context during reload.
  }
}

if (!window.__domvoxContentLoaded) {
  window.__domvoxContentLoaded = true;

  let lastContextElement: Element | null = null;
  let lastContextPoint: { x: number; y: number } | null = null;
  let sessionActive = false;

  function toElement(target: EventTarget | null): Element | null {
    if (target instanceof Element) return target;
    if (target instanceof Node) return target.parentElement;
    return null;
  }

  function recordContextEvent(event: MouseEvent): void {
    const el = toElement(event.target);
    if (el && !el.closest("#domvox-shadow-host")) {
      lastContextElement = el;
      lastContextPoint = { x: event.clientX, y: event.clientY };
    }
  }

  function resolveFallbackElement(contextHint?: ContextClickHint): Element | null {
    const sel = window.getSelection();
    if (sel && sel.rangeCount > 0) {
      const node = sel.anchorNode ?? sel.focusNode;
      const el = toElement(node);
      if (el && !el.closest("#domvox-shadow-host")) return el;
    }
    if (contextHint?.linkUrl) {
      const match = Array.from(document.querySelectorAll("a[href]")).find(
        (a) =>
          (a as HTMLAnchorElement).href === contextHint.linkUrl ||
          a.getAttribute("href") === contextHint.linkUrl,
      );
      if (match) return match;
    }
    try {
      const hovered = Array.from(document.querySelectorAll(":hover")).reverse();
      for (const el of hovered) {
        if (!el.closest("#domvox-shadow-host") && el !== document.documentElement && el !== document.body) {
          return el;
        }
      }
    } catch {
      // Ignore :hover errors.
    }
    return null;
  }

  const overlay = new FloatingPlayerOverlay({
    onPlayPause: () => sendBackgroundAction({ type: "DOMVOX_CONTENT_ACTION", action: "play_pause" }),
    onRewind: () => sendBackgroundAction({ type: "DOMVOX_CONTENT_ACTION", action: "rewind" }),
    onPrev: () => sendBackgroundAction({ type: "DOMVOX_CONTENT_ACTION", action: "prev" }),
    onNext: () => sendBackgroundAction({ type: "DOMVOX_CONTENT_ACTION", action: "next" }),
    onStop: () => {
      cleanupUi();
      sendBackgroundAction({ type: "DOMVOX_CONTENT_ACTION", action: "stop" });
    },
    onToggleMode: () => sendBackgroundAction({ type: "DOMVOX_CONTENT_ACTION", action: "toggle_mode" }),
  });

  function cleanupUi(): void {
    sessionActive = false;
    highlightPageSegment(document, null, false);
    clearDomvoxHighlightAttrs(document);
    overlay.destroy();
  }

  document.addEventListener(
    "contextmenu",
    (event) => {
      recordContextEvent(event);
    },
    true,
  );

  document.addEventListener(
    "mousedown",
    (event) => {
      if (event.button === 2) {
        recordContextEvent(event);
      }
    },
    true,
  );

  document.addEventListener(
    "click",
    (event) => {
      if (!sessionActive) return;
      const target = event.target instanceof Element ? event.target : null;
      if (!target || target.closest("#domvox-shadow-host")) return;
      const segEl = target.closest("[data-seg-id]");
      const segId = segEl?.getAttribute("data-seg-id");
      if (segId) {
        sendBackgroundAction({
          type: "DOMVOX_CONTENT_ACTION",
          action: "jump",
          segmentId: segId,
        });
      }
    },
    false,
  );

  document.addEventListener("keydown", (event) => {
    if (sessionActive && event.key === "Escape") {
      cleanupUi();
      sendBackgroundAction({ type: "DOMVOX_CONTENT_ACTION", action: "stop" });
    }
  });

  function extractDocument(
    mode: ExtractRequestMode,
    readingMode: ReadingMode,
    contextHint?: ContextClickHint,
  ): ExtractedDocument {
    const url = window.location.href;
    const docId = makeDocId(url);
    const title = document.title || url;

    // 1. Check PDF context first (native PDF viewer or web PDF.js viewer).
    const pdfInfo = detectPdfContext(document, url, docId, readingMode);
    if (pdfInfo.kind === "native_pdf") {
      return {
        docId,
        title,
        url,
        sourceMode: "native_pdf",
        segments: [],
        baselineSpokenBySegId: {},
        startIndex: 0,
        pdfUrl: pdfInfo.pdfUrl,
        stats: { filteredNoiseNodes: 0, structuredBlocks: 0 },
      };
    }

    // 2. Selection-only extraction (explicit or auto when text is highlighted).
    const selection = window.getSelection();
    const hasSelection = Boolean(selection && !selection.isCollapsed && selection.toString().trim());
    if (mode === "selection" || (mode === "auto" && hasSelection)) {
      const selResult = extractSelectionSegments(document, selection, docId, readingMode);
      if (selResult && selResult.segments.length > 0) {
        return {
          docId,
          title: selResult.documentTitle ?? title,
          url,
          sourceMode: "selection",
          segments: selResult.segments,
          baselineSpokenBySegId: selResult.baselineSpokenBySegId,
          startIndex: 0,
          stats: {
            filteredNoiseNodes: 0,
            structuredBlocks: selResult.structuredBlocks,
          },
        };
      }
    }

    // 3. Single-element right-click extraction.
    if (mode === "element") {
      const target = lastContextElement ?? resolveFallbackElement(contextHint);
      if (target) {
        const single = extractSingleElementSegment(document, target, docId, readingMode);
        if (single && single.segments.length > 0) {
          return {
            docId,
            title: single.documentTitle ?? title,
            url,
            sourceMode: "element",
            segments: single.segments,
            baselineSpokenBySegId: single.baselineSpokenBySegId,
            startIndex: 0,
            stats: {
              filteredNoiseNodes: 0,
              structuredBlocks: single.structuredBlocks,
            },
          };
        }
      }
    }

    // 4. Web PDF.js `.textLayer` extraction.
    if (pdfInfo.kind === "pdfjs") {
      return {
        docId,
        title: pdfInfo.documentTitle ?? title,
        url,
        sourceMode: "pdfjs",
        segments: pdfInfo.segments,
        baselineSpokenBySegId: pdfInfo.baselineSpokenBySegId,
        startIndex: 0,
        stats: { filteredNoiseNodes: 0, structuredBlocks: 0 },
      };
    }

    // 5. Raw unrendered Markdown document (rendered Markdown viewers fall through to articleExtractor).
    if (isRawMarkdownDocument(document, url)) {
      const pre = document.body.querySelector("pre");
      const rawMd = pre?.textContent ?? document.body.textContent ?? "";
      const parsed = parseRawMarkdownToSegments(rawMd, docId, title, readingMode);
      if (parsed.segments.length > 0) {
        return {
          docId,
          title: parsed.documentTitle ?? title,
          url,
          sourceMode: "markdown",
          segments: parsed.segments,
          baselineSpokenBySegId: parsed.baselineSpokenBySegId,
          startIndex: 0,
          stats: {
            filteredNoiseNodes: 0,
            structuredBlocks: parsed.structuredBlocks,
          },
        };
      }
    }

    // 6. Standard messy real-world HTML article extraction.
    const walked = walkRealWebDocument(document, docId, readingMode);
    const startIndex =
      mode === "from_here"
        ? findSegmentIndexForElement(document, lastContextElement, walked.segments, {
            point: lastContextPoint,
            contextHint,
          })
        : 0;

    return {
      docId,
      title: walked.documentTitle ?? title,
      url,
      sourceMode: "article",
      segments: walked.segments,
      baselineSpokenBySegId: walked.baselineSpokenBySegId,
      startIndex,
      stats: {
        filteredNoiseNodes: walked.filteredNoiseNodes,
        structuredBlocks: walked.structuredBlocks,
      },
    };
  }

  chrome.runtime.onMessage.addListener((message: ContentScriptRequest, _sender, sendResponse) => {
    if (message.type === "DOMVOX_PING") {
      sendResponse({ ok: true });
      return;
    }

    if (message.type === "DOMVOX_HAS_SELECTION") {
      const sel = window.getSelection();
      sendResponse({
        hasSelection: Boolean(sel && !sel.isCollapsed && sel.toString().trim().length > 0),
      });
      return;
    }

    if (message.type === "DOMVOX_EXTRACT") {
      try {
        const doc = extractDocument(message.mode, message.readingMode, message.contextHint);
        if (doc.segments.length > 0) {
          sessionActive = true;
        }
        sendResponse({ ok: true, doc });
      } catch (err) {
        sendResponse({
          ok: false,
          error: err instanceof Error ? err.message : String(err),
        });
      }
      return;
    }

    if (message.type === "DOMVOX_SNAPSHOT") {
      const snap: PlaybackSnapshot = message.snapshot;
      if (snap.playbackState === "idle" && snap.totalSegments === 0) {
        cleanupUi();
      } else {
        sessionActive = true;
        highlightPageSegment(document, snap.activeSegmentId, true);
        overlay.update(snap);
      }
      sendResponse({ ok: true });
      return;
    }

    if (message.type === "DOMVOX_CLEAR_UI") {
      cleanupUi();
      sendResponse({ ok: true });
    }
  });
}
