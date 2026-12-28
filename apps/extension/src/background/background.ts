import {
  createIdleSnapshot,
  type BackgroundRequest,
  type ContentScriptRequest,
  type ContextClickHint,
  type ExtractRequestMode,
  type ExtractedDocument,
  type OffscreenCommand,
  type PlaybackSnapshot,
  type TabInspectionInfo,
} from "../shared/protocol.ts";
import { loadSettings, saveSettings } from "../shared/settings.ts";

const OFFSCREEN_URL = "offscreen.html";
const RESTRICTED_URL_RE = /^(?:chrome|edge|brave|chrome-extension|about|devtools|view-source):/i;
const PDF_URL_RE = /\.pdf(?:[?#].*)?$/i;

let latestSnapshot: PlaybackSnapshot = createIdleSnapshot();
let activeTabId: number | null = null;
let creatingOffscreen: Promise<void> | null = null;
let sessionCounter = 0;

function nextSessionId(): string {
  sessionCounter += 1;
  return `sess-${Date.now()}-${sessionCounter}`;
}

function isRestrictedUrl(url: string): boolean {
  if (!url) return true;
  if (RESTRICTED_URL_RE.test(url)) return true;
  if (url.startsWith("https://chromewebstore.google.com/")) return true;
  return false;
}

async function hasOffscreenDocument(): Promise<boolean> {
  const existingContexts = await chrome.runtime.getContexts({
    contextTypes: [chrome.runtime.ContextType.OFFSCREEN_DOCUMENT],
    documentUrls: [chrome.runtime.getURL(OFFSCREEN_URL)],
  });
  return existingContexts.length > 0;
}

function updateExtensionBadge(snapshot: PlaybackSnapshot): void {
  if (!chrome.action) return;
  const num = snapshot.activeIndex >= 0 ? snapshot.activeIndex + 1 : 0;
  const progress = snapshot.totalSegments > 0 ? ` (${num}/${snapshot.totalSegments})` : "";
  const label = snapshot.title || "DomVox";

  if (snapshot.playbackState === "playing") {
    void chrome.action.setBadgeText({ text: "▶" });
    void chrome.action.setBadgeBackgroundColor({ color: "#2563eb" });
    void chrome.action.setTitle({ title: `DomVox Playing: ${label}${progress}` });
  } else if (snapshot.playbackState === "loading") {
    void chrome.action.setBadgeText({ text: "…" });
    void chrome.action.setBadgeBackgroundColor({ color: "#2563eb" });
    void chrome.action.setTitle({ title: `DomVox Loading: ${label}${progress}` });
  } else if (snapshot.playbackState === "paused") {
    void chrome.action.setBadgeText({ text: "||" });
    void chrome.action.setBadgeBackgroundColor({ color: "#d97706" });
    void chrome.action.setTitle({ title: `DomVox Paused: ${label}${progress}` });
  } else {
    void chrome.action.setBadgeText({ text: "" });
    void chrome.action.setTitle({ title: "DomVox — Read Aloud" });
  }
}

async function ensureOffscreenDocument(): Promise<void> {
  if (await hasOffscreenDocument()) return;

  if (!creatingOffscreen) {
    creatingOffscreen = chrome.offscreen
      .createDocument({
        url: OFFSCREEN_URL,
        reasons: [
          chrome.offscreen.Reason.AUDIO_PLAYBACK,
          chrome.offscreen.Reason.WORKERS,
        ],
        justification:
          "Run local WebGPU/WASM Qwen3.5-0.8B ONNX and NeuTTS/Supertonic audio synthesis across tabs.",
      })
      .finally(() => {
        creatingOffscreen = null;
      });
  }
  await creatingOffscreen;
}

async function sendToOffscreen(cmd: OffscreenCommand): Promise<PlaybackSnapshot> {
  await ensureOffscreenDocument();
  const res = (await chrome.runtime.sendMessage(cmd)) as
    | { ok?: boolean; snapshot?: PlaybackSnapshot; error?: string }
    | undefined;
  if (res?.snapshot) {
    latestSnapshot = res.snapshot;
    activeTabId = res.snapshot.tabId ?? activeTabId;
    updateExtensionBadge(latestSnapshot);
  }
  if (res && res.ok === false && res.error) {
    throw new Error(res.error);
  }
  return latestSnapshot;
}

async function syncStateFromOffscreenIfAlive(): Promise<PlaybackSnapshot> {
  if (await hasOffscreenDocument()) {
    try {
      return await sendToOffscreen({ target: "offscreen", type: "OFFSCREEN_GET_STATE" });
    } catch {
      return latestSnapshot;
    }
  }
  updateExtensionBadge(latestSnapshot);
  return latestSnapshot;
}

async function sendToTab(
  tabId: number,
  msg: ContentScriptRequest,
): Promise<Record<string, unknown> | null> {
  try {
    return (await chrome.tabs.sendMessage(tabId, msg)) as Record<string, unknown>;
  } catch {
    return null;
  }
}

async function ensureContentScriptInjected(tabId: number): Promise<boolean> {
  const ping = await sendToTab(tabId, { type: "DOMVOX_PING" });
  if (ping?.ok) return true;
  try {
    await chrome.scripting.executeScript({
      target: { tabId },
      files: ["content.js"],
    });
    return true;
  } catch {
    return false;
  }
}

async function openReaderTab(pdfUrl?: string): Promise<void> {
  const base = chrome.runtime.getURL("reader.html");
  const url = pdfUrl ? `${base}?pdfUrl=${encodeURIComponent(pdfUrl)}` : base;
  await chrome.tabs.create({ url });
}

async function relaySnapshotToTab(snapshot: PlaybackSnapshot): Promise<void> {
  const targetTabId = snapshot.tabId ?? activeTabId;
  if (targetTabId === null) return;
  await sendToTab(targetTabId, { type: "DOMVOX_SNAPSHOT", snapshot });
}

async function startReadFromTab(
  targetTabId: number | undefined,
  mode: ExtractRequestMode,
  contextHint?: ContextClickHint,
): Promise<PlaybackSnapshot> {
  let tab: chrome.tabs.Tab | undefined;
  if (targetTabId !== undefined) {
    tab = await chrome.tabs.get(targetTabId);
  } else {
    const [active] = await chrome.tabs.query({ active: true, currentWindow: true });
    tab = active;
  }
  if (!tab?.id) {
    throw new Error("No active browser tab found.");
  }

  const url = tab.url ?? "";
  if (isRestrictedUrl(url)) {
    throw new Error("Chrome blocks extensions on this internal page. Open a regular webpage or use DomVox Document Reader.");
  }

  if (PDF_URL_RE.test(url)) {
    // Check whether it is a Chrome native PDF viewer or a web PDF.js page.
    const injected = await ensureContentScriptInjected(tab.id);
    if (!injected) {
      await openReaderTab(url);
      return latestSnapshot;
    }
  } else {
    const injected = await ensureContentScriptInjected(tab.id);
    if (!injected) {
      throw new Error("Could not inject DomVox into this tab. Refresh the page and try again.");
    }
  }

  const settings = await loadSettings();
  const extractRes = await sendToTab(tab.id, {
    type: "DOMVOX_EXTRACT",
    mode,
    readingMode: settings.readingMode,
    contextHint,
  });
  if (!extractRes || !extractRes.ok || !extractRes.doc) {
    throw new Error(
      typeof extractRes?.error === "string"
        ? extractRes.error
        : "Failed to extract readable content from this page.",
    );
  }

  const doc = extractRes.doc as ExtractedDocument;
  if (doc.sourceMode === "native_pdf" && doc.pdfUrl) {
    await openReaderTab(doc.pdfUrl);
    return latestSnapshot;
  }
  if (doc.segments.length === 0) {
    throw new Error("No readable article text found on this page.");
  }

  if (activeTabId !== null && activeTabId !== tab.id) {
    await sendToTab(activeTabId, { type: "DOMVOX_CLEAR_UI" });
  }
  activeTabId = tab.id;
  return sendToOffscreen({
    target: "offscreen",
    type: "OFFSCREEN_START",
    sessionId: nextSessionId(),
    tabId: tab.id,
    doc,
    settings,
  });
}

async function inspectTab(targetTabId?: number): Promise<TabInspectionInfo> {
  let tab: chrome.tabs.Tab | undefined;
  if (targetTabId !== undefined) {
    tab = await chrome.tabs.get(targetTabId);
  } else {
    const [active] = await chrome.tabs.query({ active: true, currentWindow: true });
    tab = active;
  }
  if (!tab?.id) {
    return {
      tabId: null,
      url: "",
      title: "",
      isRestricted: true,
      isNativePdf: false,
      hasSelection: false,
    };
  }
  const url = tab.url ?? "";
  const isRestricted = isRestrictedUrl(url);
  const isNativePdf = !isRestricted && PDF_URL_RE.test(url);
  let hasSelection = false;
  if (!isRestricted) {
    const ping = await sendToTab(tab.id, { type: "DOMVOX_PING" });
    if (ping?.ok) {
      const sel = await sendToTab(tab.id, { type: "DOMVOX_HAS_SELECTION" });
      hasSelection = Boolean(sel?.hasSelection);
    }
  }
  return {
    tabId: tab.id,
    url,
    title: tab.title ?? "",
    isRestricted,
    isNativePdf,
    hasSelection,
  };
}

function registerContextMenus(): void {
  chrome.contextMenus.removeAll(() => {
    chrome.contextMenus.create({
      id: "domvox-read-article",
      title: "DomVox: Read article",
      contexts: ["page"],
    });
    chrome.contextMenus.create({
      id: "domvox-read-selection",
      title: "DomVox: Read selection",
      contexts: ["selection"],
    });
    chrome.contextMenus.create({
      id: "domvox-read-from-here",
      title: "DomVox: Read from here",
      contexts: ["page", "selection"],
    });
    chrome.contextMenus.create({
      id: "domvox-read-element",
      title: "DomVox: Read this element only",
      contexts: ["page", "selection"],
    });
  });
}

chrome.runtime.onInstalled.addListener(() => {
  registerContextMenus();
});

chrome.contextMenus.onClicked.addListener((info, tab) => {
  if (!tab?.id) return;
  let mode: ExtractRequestMode = "article";
  if (info.menuItemId === "domvox-read-selection") mode = "selection";
  else if (info.menuItemId === "domvox-read-from-here") mode = "from_here";
  else if (info.menuItemId === "domvox-read-element") mode = "element";
  const contextHint: ContextClickHint | undefined =
    info.selectionText || info.linkUrl
      ? { selectionText: info.selectionText, linkUrl: info.linkUrl }
      : undefined;
  void startReadFromTab(tab.id, mode, contextHint).catch((err) => {
    latestSnapshot = {
      ...latestSnapshot,
      errorMessage: err instanceof Error ? err.message : String(err),
    };
  });
});

chrome.commands.onCommand.addListener((command) => {
  if (command === "toggle-read") {
    void startReadFromTab(undefined, "auto").catch(() => {});
  } else if (command === "pause-resume") {
    void sendToOffscreen({ target: "offscreen", type: "OFFSCREEN_PLAY_PAUSE" }).catch(() => {});
  }
});

chrome.tabs.onRemoved.addListener((removedTabId) => {
  if (activeTabId !== null && removedTabId === activeTabId) {
    activeTabId = null;
    void sendToOffscreen({ target: "offscreen", type: "OFFSCREEN_STOP" }).catch(() => {});
  }
});

chrome.runtime.onMessage.addListener((msg: BackgroundRequest, sender, sendResponse) => {
  if (!msg || typeof msg !== "object" || (msg as { target?: string }).target === "offscreen") {
    return;
  }

  const run = async (): Promise<unknown> => {
    switch (msg.type) {
      case "DOMVOX_OFFSCREEN_SNAPSHOT": {
        latestSnapshot = msg.snapshot;
        activeTabId = msg.snapshot.tabId ?? activeTabId;
        updateExtensionBadge(latestSnapshot);
        await relaySnapshotToTab(msg.snapshot);
        return { ok: true };
      }
      case "DOMVOX_CHECK_TAB": {
        return { ok: true, tabInfo: await inspectTab(msg.tabId) };
      }
      case "DOMVOX_START_TAB_READ": {
        const snapshot = await startReadFromTab(msg.tabId, msg.mode ?? "auto");
        return { ok: true, snapshot };
      }
      case "DOMVOX_START_DOC": {
        const settings = await loadSettings();
        const targetTab = msg.tabId ?? sender.tab?.id ?? null;
        if (activeTabId !== null && activeTabId !== targetTab) {
          await sendToTab(activeTabId, { type: "DOMVOX_CLEAR_UI" });
        }
        activeTabId = targetTab;
        const snapshot = await sendToOffscreen({
          target: "offscreen",
          type: "OFFSCREEN_START",
          sessionId: nextSessionId(),
          tabId: targetTab,
          doc: msg.doc,
          settings,
        });
        return { ok: true, snapshot };
      }
      case "DOMVOX_PLAY_PAUSE": {
        const snapshot = await sendToOffscreen({ target: "offscreen", type: "OFFSCREEN_PLAY_PAUSE" });
        await relaySnapshotToTab(snapshot);
        return { ok: true, snapshot };
      }
      case "DOMVOX_REWIND": {
        const snapshot = await sendToOffscreen({
          target: "offscreen",
          type: "OFFSCREEN_REWIND",
          seconds: msg.seconds ?? 5,
        });
        await relaySnapshotToTab(snapshot);
        return { ok: true, snapshot };
      }
      case "DOMVOX_STOP": {
        const current = await syncStateFromOffscreenIfAlive();
        const targetTab = current.tabId ?? activeTabId;
        if (targetTab !== null) {
          await sendToTab(targetTab, { type: "DOMVOX_CLEAR_UI" });
        }
        activeTabId = null;
        const snapshot = await sendToOffscreen({ target: "offscreen", type: "OFFSCREEN_STOP" });
        return { ok: true, snapshot };
      }
      case "DOMVOX_NEXT": {
        const snapshot = await sendToOffscreen({ target: "offscreen", type: "OFFSCREEN_NEXT" });
        await relaySnapshotToTab(snapshot);
        return { ok: true, snapshot };
      }
      case "DOMVOX_PREV": {
        const snapshot = await sendToOffscreen({ target: "offscreen", type: "OFFSCREEN_PREV" });
        await relaySnapshotToTab(snapshot);
        return { ok: true, snapshot };
      }
      case "DOMVOX_FOCUS_READING_TAB": {
        const current = await syncStateFromOffscreenIfAlive();
        const targetTabId = current.tabId ?? activeTabId;
        if (targetTabId === null) {
          return { ok: false, error: "No active reading tab." };
        }
        const tab = await chrome.tabs.get(targetTabId);
        if (tab.windowId !== undefined) {
          await chrome.windows.update(tab.windowId, { focused: true });
        }
        await chrome.tabs.update(targetTabId, { active: true });
        return { ok: true };
      }
      case "DOMVOX_JUMP_TO": {
        const snapshot = await sendToOffscreen({
          target: "offscreen",
          type: "OFFSCREEN_JUMP_TO",
          segmentId: msg.segmentId,
        });
        await relaySnapshotToTab(snapshot);
        return { ok: true, snapshot };
      }
      case "DOMVOX_OVERRIDE_STUDENT": {
        const snapshot = await sendToOffscreen({
          target: "offscreen",
          type: "OFFSCREEN_OVERRIDE_STUDENT",
        });
        await relaySnapshotToTab(snapshot);
        return { ok: true, snapshot };
      }
      case "DOMVOX_RETRY_STUDENT": {
        const snapshot = await sendToOffscreen({
          target: "offscreen",
          type: "OFFSCREEN_RETRY_STUDENT",
        });
        await relaySnapshotToTab(snapshot);
        return { ok: true, snapshot };
      }
      case "DOMVOX_SET_MODE": {
        const cur = await loadSettings();
        const updated = await saveSettings({ ...cur, readingMode: msg.readingMode });
        const snapshot = await sendToOffscreen({
          target: "offscreen",
          type: "OFFSCREEN_UPDATE_SETTINGS",
          settings: updated,
        });
        return { ok: true, snapshot, settings: updated };
      }
      case "DOMVOX_UPDATE_SETTINGS": {
        const updated = await saveSettings(msg.settings);
        const snapshot = await sendToOffscreen({
          target: "offscreen",
          type: "OFFSCREEN_UPDATE_SETTINGS",
          settings: updated,
        });
        return { ok: true, snapshot, settings: updated };
      }
      case "DOMVOX_LOAD_STUDENT": {
        const cur = await loadSettings();
        const updated = await saveSettings({ ...cur, studentModelId: msg.modelId });
        const snapshot = await sendToOffscreen({
          target: "offscreen",
          type: "OFFSCREEN_LOAD_STUDENT",
          modelId: updated.studentModelId,
          settings: updated,
        });
        return { ok: true, snapshot, settings: updated };
      }
      case "DOMVOX_GET_STATE": {
        const snapshot = await syncStateFromOffscreenIfAlive();
        return { ok: true, snapshot, settings: await loadSettings() };
      }
      case "DOMVOX_OPEN_READER": {
        await openReaderTab(msg.pdfUrl);
        return { ok: true };
      }
      case "DOMVOX_CONTENT_ACTION": {
        if (msg.action === "play_pause") {
          const snapshot = await sendToOffscreen({ target: "offscreen", type: "OFFSCREEN_PLAY_PAUSE" });
          await relaySnapshotToTab(snapshot);
          return { ok: true, snapshot };
        }
        if (msg.action === "rewind") {
          const snapshot = await sendToOffscreen({ target: "offscreen", type: "OFFSCREEN_REWIND", seconds: 5 });
          await relaySnapshotToTab(snapshot);
          return { ok: true, snapshot };
        }
        if (msg.action === "prev") {
          return { ok: true, snapshot: await sendToOffscreen({ target: "offscreen", type: "OFFSCREEN_PREV" }) };
        }
        if (msg.action === "next") {
          return { ok: true, snapshot: await sendToOffscreen({ target: "offscreen", type: "OFFSCREEN_NEXT" }) };
        }
        if (msg.action === "stop") {
          if (activeTabId !== null) {
            await sendToTab(activeTabId, { type: "DOMVOX_CLEAR_UI" });
          }
          return { ok: true, snapshot: await sendToOffscreen({ target: "offscreen", type: "OFFSCREEN_STOP" }) };
        }
        if (msg.action === "toggle_mode") {
          const cur = await loadSettings();
          const nextMode = cur.readingMode === "detailed" ? "summary" : "detailed";
          const updated = await saveSettings({ ...cur, readingMode: nextMode });
          return {
            ok: true,
            snapshot: await sendToOffscreen({
              target: "offscreen",
              type: "OFFSCREEN_UPDATE_SETTINGS",
              settings: updated,
            }),
          };
        }
        if (msg.action === "jump" && msg.segmentId) {
          return {
            ok: true,
            snapshot: await sendToOffscreen({
              target: "offscreen",
              type: "OFFSCREEN_JUMP_TO",
              segmentId: msg.segmentId,
            }),
          };
        }
        return { ok: false };
      }
    }
  };

  run()
    .then((result) => sendResponse(result))
    .catch((err) => {
      sendResponse({
        ok: false,
        error: err instanceof Error ? err.message : String(err),
        snapshot: latestSnapshot,
      });
    });
  return true;
});
