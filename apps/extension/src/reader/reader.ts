import { walkRealWebDocument } from "../content/articleExtractor.ts";
import { parseRawMarkdownToSegments } from "../content/markdownExtractor.ts";
import { extractSelectionSegments } from "../content/selectionExtractor.ts";
import type {
  BackgroundRequest,
  ExtractedDocument,
  PlaybackSnapshot,
} from "../shared/protocol.ts";
import { loadSettings } from "../shared/settings.ts";
import { extractPdfFromArrayBuffer } from "./pdfExtractor.ts";

const fileInput = document.getElementById("file-input") as HTMLInputElement;
const dropzone = document.getElementById("dropzone") as HTMLDivElement;
const statusEl = document.getElementById("status") as HTMLDivElement;
const docTitleEl = document.getElementById("doc-title") as HTMLSpanElement;
const docContainer = document.getElementById("doc-container") as HTMLElement;
const btnReadAll = document.getElementById("btn-read-all") as HTMLButtonElement;
const btnReadSel = document.getElementById("btn-read-sel") as HTMLButtonElement;
const btnStop = document.getElementById("btn-stop") as HTMLButtonElement;
const btnGrantPerm = document.getElementById("btn-grant-perm") as HTMLButtonElement;

let loadedDoc: ExtractedDocument | null = null;
let pendingRemotePdfUrl: string | null = null;

function setStatus(msg: string): void {
  statusEl.textContent = msg;
}

function sendBg(msg: BackgroundRequest): Promise<Record<string, unknown>> {
  return chrome.runtime.sendMessage(msg) as Promise<Record<string, unknown>>;
}

function renderDocument(doc: ExtractedDocument): void {
  loadedDoc = doc;
  docTitleEl.textContent = doc.title;
  docContainer.innerHTML = "";
  btnReadAll.disabled = doc.segments.length === 0;
  btnReadSel.disabled = doc.segments.length === 0;
  btnStop.disabled = doc.segments.length === 0;

  for (const seg of doc.segments) {
    const card = document.createElement("div");
    card.className = "segment";
    card.dataset.readerSegId = seg.segment_id;

    const meta = document.createElement("div");
    meta.className = "seg-meta";
    meta.textContent = `${seg.order_index + 1} · ${seg.kind}`;
    card.appendChild(meta);

    const body = document.createElement("div");
    body.textContent = seg.plain_text;
    card.appendChild(body);

    card.addEventListener("click", () => {
      if (!loadedDoc) return;
      const startDoc: ExtractedDocument = { ...loadedDoc, startIndex: seg.order_index };
      void sendBg({ type: "DOMVOX_START_DOC", doc: startDoc });
    });
    docContainer.appendChild(card);
  }

  setStatus(`Loaded ${doc.segments.length} segments (${doc.sourceMode}). Click any block to start listening.`);
}

async function loadLocalFile(file: File): Promise<void> {
  const settings = await loadSettings();
  const name = file.name.toLowerCase();
  const docId = file.name.replace(/[^a-z0-9]+/gi, "-").toLowerCase().slice(0, 48) || "local-doc";
  setStatus(`Parsing ${file.name}…`);
  btnGrantPerm.classList.add("hidden");

  if (name.endsWith(".pdf")) {
    const buf = await file.arrayBuffer();
    const res = await extractPdfFromArrayBuffer(buf, docId, file.name, settings.readingMode);
    renderDocument({
      docId,
      title: res.documentTitle ?? file.name,
      url: file.name,
      sourceMode: "pdfjs",
      segments: res.segments,
      baselineSpokenBySegId: res.baselineSpokenBySegId,
      startIndex: 0,
      stats: { filteredNoiseNodes: 0, structuredBlocks: 0 },
    });
    return;
  }

  const text = await file.text();
  if (name.endsWith(".md") || name.endsWith(".markdown")) {
    const parsed = parseRawMarkdownToSegments(text, docId, file.name, settings.readingMode);
    renderDocument({
      docId,
      title: parsed.documentTitle ?? file.name,
      url: file.name,
      sourceMode: "markdown",
      segments: parsed.segments,
      baselineSpokenBySegId: parsed.baselineSpokenBySegId,
      startIndex: 0,
      stats: { filteredNoiseNodes: 0, structuredBlocks: parsed.structuredBlocks },
    });
    return;
  }

  if (name.endsWith(".html") || name.endsWith(".htm")) {
    const parser = new DOMParser();
    const htmlDoc = parser.parseFromString(text, "text/html");
    const walked = walkRealWebDocument(htmlDoc, docId, settings.readingMode);
    renderDocument({
      docId,
      title: walked.documentTitle ?? file.name,
      url: file.name,
      sourceMode: "article",
      segments: walked.segments,
      baselineSpokenBySegId: walked.baselineSpokenBySegId,
      startIndex: 0,
      stats: {
        filteredNoiseNodes: walked.filteredNoiseNodes,
        structuredBlocks: walked.structuredBlocks,
      },
    });
    return;
  }

  // Plain text fallback via paragraph splitting.
  const parsed = parseRawMarkdownToSegments(text, docId, file.name, settings.readingMode);
  renderDocument({
    docId,
    title: file.name,
    url: file.name,
    sourceMode: "markdown",
    segments: parsed.segments,
    baselineSpokenBySegId: parsed.baselineSpokenBySegId,
    startIndex: 0,
    stats: { filteredNoiseNodes: 0, structuredBlocks: 0 },
  });
}

async function loadRemotePdf(pdfUrl: string): Promise<void> {
  pendingRemotePdfUrl = pdfUrl;
  setStatus(`Fetching PDF: ${pdfUrl}`);
  try {
    const res = await fetch(pdfUrl);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const buf = await res.arrayBuffer();
    const settings = await loadSettings();
    const docId = pdfUrl.replace(/[^a-z0-9]+/gi, "-").toLowerCase().slice(0, 48) || "remote-pdf";
    const parsed = await extractPdfFromArrayBuffer(buf, docId, pdfUrl.split("/").pop() ?? "PDF", settings.readingMode);
    btnGrantPerm.classList.add("hidden");
    renderDocument({
      docId,
      title: parsed.documentTitle ?? "PDF Document",
      url: pdfUrl,
      sourceMode: "pdfjs",
      segments: parsed.segments,
      baselineSpokenBySegId: parsed.baselineSpokenBySegId,
      startIndex: 0,
      pdfUrl,
      stats: { filteredNoiseNodes: 0, structuredBlocks: 0 },
    });
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    setStatus(`Could not fetch PDF directly (${msg}). Grant site permission or drop the downloaded PDF below.`);
    if (/^https?:\/\//i.test(pdfUrl)) {
      btnGrantPerm.classList.remove("hidden");
    }
  }
}

btnGrantPerm.addEventListener("click", async () => {
  if (!pendingRemotePdfUrl) return;
  try {
    const originPattern = `${new URL(pendingRemotePdfUrl).origin}/*`;
    const granted = await chrome.permissions.request({ origins: [originPattern] });
    if (granted) {
      await loadRemotePdf(pendingRemotePdfUrl);
    }
  } catch (err) {
    setStatus(`Permission error: ${err instanceof Error ? err.message : String(err)}`);
  }
});

fileInput.addEventListener("change", () => {
  const file = fileInput.files?.[0];
  if (file) void loadLocalFile(file);
});

dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropzone.classList.add("drag");
});

dropzone.addEventListener("dragleave", () => {
  dropzone.classList.remove("drag");
});

dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("drag");
  const file = e.dataTransfer?.files?.[0];
  if (file) void loadLocalFile(file);
});

btnReadAll.addEventListener("click", () => {
  if (!loadedDoc) return;
  void sendBg({ type: "DOMVOX_START_DOC", doc: { ...loadedDoc, startIndex: 0 } });
});

btnReadSel.addEventListener("click", async () => {
  if (!loadedDoc) return;
  const settings = await loadSettings();
  const sel = window.getSelection();
  const extracted = extractSelectionSegments(document, sel, loadedDoc.docId, settings.readingMode);
  if (!extracted || extracted.segments.length === 0) {
    setStatus("Select text inside the document first, then click Read Selection.");
    return;
  }
  void sendBg({
    type: "DOMVOX_START_DOC",
    doc: {
      ...loadedDoc,
      sourceMode: "selection",
      segments: extracted.segments,
      baselineSpokenBySegId: extracted.baselineSpokenBySegId,
      startIndex: 0,
    },
  });
});

btnStop.addEventListener("click", () => {
  void sendBg({ type: "DOMVOX_STOP" });
});

chrome.runtime.onMessage.addListener((msg: unknown) => {
  if (
    msg &&
    typeof msg === "object" &&
    (msg as { type?: string }).type === "DOMVOX_OFFSCREEN_SNAPSHOT"
  ) {
    const snap = (msg as { snapshot?: PlaybackSnapshot }).snapshot;
    if (!snap) return;
    for (const el of Array.from(docContainer.querySelectorAll(".segment"))) {
      el.classList.toggle("active", el.getAttribute("data-reader-seg-id") === snap.activeSegmentId);
    }
  }
});

const params = new URLSearchParams(window.location.search);
const initialPdfUrl = params.get("pdfUrl");
if (initialPdfUrl) {
  void loadRemotePdf(initialPdfUrl);
}
