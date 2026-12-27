import "./style.css";
import {
  FAILURE_TAGS,
  type AgentTrace,
  type BlockKind,
  type FailureTag,
  type HumanReview,
  type QualityFlag,
  type ReadingMode,
  type ReviewVerdict,
  type SegmentBlock,
} from "../../../contracts/schema.ts";
import { PlaybackQueueController, type PlaybackState } from "./audio/player.ts";
import { computeInterSegmentPauseMs, createMergedWavBlob } from "./audio/wavEncoder.ts";
import {
  buildHumanReview,
  createInitialTrace,
  loadLocalReviews,
  postHumanReview,
  saveLocalReview,
  serializeTracesToJsonl,
  triggerBlobDownload,
  type StoredReviewRecord,
} from "./data/reviews.ts";
import {
  BRIDGE_BASE_URL,
  fetchSampleHtml,
  loadSamples,
  preparePastedHtml,
  type SampleDocument,
} from "./data/samples.ts";
import {
  fetchTracesForDocument,
  formatTraceSourceBadge,
  matchBridgeTraceToSegment,
  type ScriptSource,
} from "./data/traces.ts";
import {
  attachIframeSegmentClickHandler,
  highlightIframeSegment,
  walkAndTagIframeDocument,
} from "./dom/walker.ts";
import {
  DEFAULT_STUDENT_MODEL_ID,
  STUDENT_MODEL_STORAGE_KEY,
  STUDENT_PROMPT_URI,
  buildSafeStudentArtifactId,
  isStructuredRewriteKind,
} from "./llm/prompt.ts";
import {
  StudentOnnxManager,
  type CachedRewriteEntry,
  type SegmentRewriteStatus,
  type StudentLoadState,
} from "./llm/studentManager.ts";
import {
  DEFAULT_TTS_ENGINE_ID,
  NEUTTS_ENGINE_ID,
  NEUTTS_LANGUAGES,
  NEUTTS_LANGUAGE_LABELS,
  NEUTTS_SAMPLE_RATE,
  NEUTTS_VOICE_PRESETS,
  SUPERTONIC_LANGUAGES,
  SUPERTONIC_LANGUAGE_LABELS,
  SUPERTONIC_SAMPLE_RATE,
  SUPERTONIC_VOICES,
  TTS_ENGINE_IDS,
  TTS_ENGINE_LABELS,
  getDefaultVoiceForEngine,
  type TtsEngineId,
} from "./tts/adapter.ts";
import {
  TtsManager,
  type CachedAudioEntry,
  type EngineLoadState,
  type SegmentAudioStatus,
  type TtsSettings,
} from "./tts/ttsManager.ts";

interface ReviewDraft {
  script_listenability: QualityFlag;
  voice_delivery: QualityFlag;
  failure_tags: Set<FailureTag>;
  notes: string;
  editing: boolean;
  editText: string;
}

const KIND_DISPLAY_LABELS: Readonly<Record<BlockKind, string>> = {
  prose: "paragraph",
  heading: "heading",
  table: "table",
  math: "math",
  code: "code",
  list: "list",
  caption: "caption",
};

function makeRunNonce(): string {
  return typeof globalThis.crypto?.randomUUID === "function"
    ? globalThis.crypto.randomUUID().slice(0, 8)
    : Math.random().toString(16).slice(2, 10).padEnd(8, "0");
}

function escapeHtml(text: string): string {
  return text
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function truncate(text: string, maxLen: number): string {
  if (text.length <= maxLen) return text;
  return `${text.slice(0, maxLen - 1).trimEnd()}…`;
}

function resolveInitialStudentModelId(): string {
  const isUsable = (value: string | undefined | null): value is string =>
    Boolean(value && value.trim() && !value.includes("<hf-user>"));
  try {
    const param = new URLSearchParams(window.location.search).get("model")?.trim();
    if (isUsable(param)) {
      window.localStorage.setItem(STUDENT_MODEL_STORAGE_KEY, param);
      return param;
    }
  } catch {
    // Ignore invalid URL contexts.
  }
  try {
    const saved = window.localStorage.getItem(STUDENT_MODEL_STORAGE_KEY)?.trim();
    if (isUsable(saved)) return saved;
  } catch {
    // Ignore restricted storage.
  }
  const envVal = (import.meta.env.VITE_STUDENT_MODEL_ID as string | undefined)?.trim();
  if (isUsable(envVal)) return envVal;
  return DEFAULT_STUDENT_MODEL_ID;
}

function saveStudentModelId(modelId: string): void {
  try {
    if (modelId.trim()) window.localStorage.setItem(STUDENT_MODEL_STORAGE_KEY, modelId.trim());
    else window.localStorage.removeItem(STUDENT_MODEL_STORAGE_KEY);
  } catch {
    // Ignore restricted storage.
  }
}

// ---------- State ----------
let samples: SampleDocument[] = [];
let currentSample: SampleDocument | null = null;
let bridgeOnline = false;
let readingMode: ReadingMode = "detailed";
let initialStudentModelId = resolveInitialStudentModelId();
let scriptSource: ScriptSource = initialStudentModelId ? "student" : "teacher";
let bridgeTracesForDoc: AgentTrace[] = [];
let renderSeq = 0;
let runNonce = makeRunNonce();
let exportingWav = false;

let segments: SegmentBlock[] = [];
let baselineSpokenBySegId = new Map<string, string>();
let spokenTextBySegId = new Map<string, string>();
let editedSegIds = new Set<string>();
let tracesBySegId = new Map<string, AgentTrace>();
let draftsBySegId = new Map<string, ReviewDraft>();
let storedReviews: Record<string, StoredReviewRecord> = loadLocalReviews();
let cardElements = new Map<string, HTMLElement>();
let activeSegmentIndex = -1;

const ttsSettings: TtsSettings = {
  engineId: DEFAULT_TTS_ENGINE_ID,
  language: "en",
  voice: "amelia",
  steps: 5,
  speed: 1.05,
  pauseMs: 350,
};

function getSynthSettings(): Omit<TtsSettings, "pauseMs"> {
  return {
    engineId: ttsSettings.engineId,
    language: ttsSettings.language,
    voice: ttsSettings.voice,
    steps: ttsSettings.steps,
    speed: ttsSettings.speed,
  };
}

function getReviewKey(docId: string, segId: string): string {
  return `${docId}:${segId}`;
}

// ---------- Shell DOM ----------
const app = document.querySelector<HTMLDivElement>("#app")!;
app.innerHTML = `
  <header class="topbar">
    <div class="topbar-row">
      <div class="brand-group">
        <h1 class="brand-title">domvox</h1>
        <span class="brand-sub">Read-Aloud Workbench</span>
        <span id="bridge-pill" class="status-pill warn">Loading samples…</span>
        <span id="student-pill" class="status-pill">Student ONNX Unset</span>
        <span class="control-field" title="Hugging Face repo ID for the quantized q4 student model">
          <label for="input-student-model">Student</label>
          <input id="input-student-model" class="student-model-input" type="text" placeholder="Sor0ush/domvox-qwen3.5-0.8b-onnx" aria-label="Student ONNX Hub repo ID" />
        </span>
        <button id="btn-load-student" type="button" class="btn btn-sm">Load Student</button>
        <span id="engine-pill" class="status-pill">NeuTTS Mini 1 Idle</span>
        <button id="btn-preload" type="button" class="btn btn-sm">Preload TTS</button>
      </div>
      <div class="transport-group">
        <button id="btn-prev" type="button" class="btn" title="Previous Segment">Prev</button>
        <button id="btn-play" type="button" class="btn btn-primary">Play</button>
        <button id="btn-pause" type="button" class="btn" disabled>Pause</button>
        <button id="btn-stop" type="button" class="btn" disabled>Stop</button>
        <button id="btn-next" type="button" class="btn" title="Next Segment">Next</button>
        <span id="seg-counter" class="seg-counter">Seg 0 / 0</span>
      </div>
      <div class="export-group">
        <button id="btn-export-wav" type="button" class="btn">Export Full Audio (.wav)</button>
        <button id="btn-export-jsonl" type="button" class="btn">Export Traces (.jsonl)</button>
      </div>
    </div>
    <div class="topbar-row">
      <div class="settings-group">
        <span class="control-field">
          <label for="sel-engine">TTS</label>
          <select id="sel-engine"></select>
        </span>
        <span class="control-field">
          <label for="sel-lang">Lang</label>
          <select id="sel-lang"></select>
        </span>
        <span class="control-field">
          <label for="sel-voice">Voice</label>
          <select id="sel-voice"></select>
        </span>
        <span class="control-field">
          <label for="rng-steps">Steps</label>
          <input id="rng-steps" type="range" min="2" max="10" step="1" />
          <span id="val-steps" class="mono-val">5</span>
        </span>
        <span class="control-field">
          <label for="rng-speed">Speed</label>
          <input id="rng-speed" type="range" min="0.75" max="1.40" step="0.05" />
          <span id="val-speed" class="mono-val">1.05</span>
        </span>
        <span class="control-field">
          <label for="num-pause">Pause ms</label>
          <input id="num-pause" type="number" min="0" max="1500" step="50" style="width: 56px;" />
        </span>
        <div class="segmented-toggle" role="group" aria-label="Reading mode">
          <button id="mode-detailed" type="button" class="active">Detailed</button>
          <button id="mode-summary" type="button">Summary</button>
        </div>
        <div class="segmented-toggle" role="group" aria-label="Script source" title="Use Student ONNX in-browser rewriter, Teacher Agent scripts, or Naive JS baseline">
          <button id="src-student" type="button">Student ONNX</button>
          <button id="src-teacher" type="button" class="active">Teacher</button>
          <button id="src-baseline" type="button">JS Baseline</button>
        </div>
      </div>
      <span id="cache-pill" class="status-pill">Audio cache: 0 / 0</span>
    </div>
  </header>

  <div id="toast-bar" class="toast-bar" role="status">
    <span id="toast-text"></span>
    <button id="toast-close" type="button" class="btn btn-sm">Dismiss</button>
  </div>

  <main class="workbench-grid">
    <section class="pane pane-left">
      <div class="pane-toolbar">
        <span class="pane-title">Source</span>
        <select id="sample-select" class="sample-select" aria-label="Sample HTML picker"></select>
        <button id="btn-refresh-samples" type="button" class="btn btn-sm">Refresh</button>
        <button id="btn-toggle-paste" type="button" class="btn btn-sm">Paste HTML</button>
      </div>
      <div id="paste-drawer" class="paste-drawer">
        <textarea id="paste-textarea" class="paste-textarea" placeholder="Paste standalone HTML or a fragment (tables, math, headings, prose, code)..."></textarea>
        <div class="paste-actions">
          <button id="btn-render-pasted" type="button" class="btn btn-primary btn-sm">Render Pasted HTML</button>
          <button id="btn-clear-pasted" type="button" class="btn btn-sm">Clear</button>
          <span style="font-size:11px;color:var(--text-subtle);">Rendered in a same-origin sandboxed srcdoc iframe (scripts stripped).</span>
        </div>
      </div>
      <div id="doc-summary" class="doc-summary">
        <span>No document loaded.</span>
      </div>
      <iframe
        id="doc-frame"
        class="doc-frame"
        sandbox="allow-same-origin"
        title="Source document preview"
      ></iframe>
    </section>

    <section class="pane pane-right">
      <div class="pane-toolbar">
        <span class="pane-title">Segments &amp; Audio Review</span>
        <span id="review-summary-pill" class="status-pill">0 reviewed</span>
        <span id="active-lang-hint" class="status-pill accent">NeuTTS · en</span>
      </div>
      <div id="segment-list" class="segment-list">
        <div class="empty-state">Select a sample HTML page or paste HTML to extract segments.</div>
      </div>
    </section>
  </main>
`;

// ---------- Element refs ----------
const bridgePill = document.querySelector<HTMLSpanElement>("#bridge-pill")!;
const studentPill = document.querySelector<HTMLSpanElement>("#student-pill")!;
const inputStudentModel = document.querySelector<HTMLInputElement>("#input-student-model")!;
const btnLoadStudent = document.querySelector<HTMLButtonElement>("#btn-load-student")!;
const enginePill = document.querySelector<HTMLSpanElement>("#engine-pill")!;
const cachePill = document.querySelector<HTMLSpanElement>("#cache-pill")!;
const reviewSummaryPill = document.querySelector<HTMLSpanElement>("#review-summary-pill")!;
const activeLangHint = document.querySelector<HTMLSpanElement>("#active-lang-hint")!;
const btnPreload = document.querySelector<HTMLButtonElement>("#btn-preload")!;
const btnPrev = document.querySelector<HTMLButtonElement>("#btn-prev")!;
const btnPlay = document.querySelector<HTMLButtonElement>("#btn-play")!;
const btnPause = document.querySelector<HTMLButtonElement>("#btn-pause")!;
const btnStop = document.querySelector<HTMLButtonElement>("#btn-stop")!;
const btnNext = document.querySelector<HTMLButtonElement>("#btn-next")!;
const segCounter = document.querySelector<HTMLSpanElement>("#seg-counter")!;
const btnExportWav = document.querySelector<HTMLButtonElement>("#btn-export-wav")!;
const btnExportJsonl = document.querySelector<HTMLButtonElement>("#btn-export-jsonl")!;
const selEngine = document.querySelector<HTMLSelectElement>("#sel-engine")!;
const selLang = document.querySelector<HTMLSelectElement>("#sel-lang")!;
const selVoice = document.querySelector<HTMLSelectElement>("#sel-voice")!;
const rngSteps = document.querySelector<HTMLInputElement>("#rng-steps")!;
const valSteps = document.querySelector<HTMLSpanElement>("#val-steps")!;
const rngSpeed = document.querySelector<HTMLInputElement>("#rng-speed")!;
const valSpeed = document.querySelector<HTMLSpanElement>("#val-speed")!;
const numPause = document.querySelector<HTMLInputElement>("#num-pause")!;
const modeDetailedBtn = document.querySelector<HTMLButtonElement>("#mode-detailed")!;
const modeSummaryBtn = document.querySelector<HTMLButtonElement>("#mode-summary")!;
const srcStudentBtn = document.querySelector<HTMLButtonElement>("#src-student")!;
const srcTeacherBtn = document.querySelector<HTMLButtonElement>("#src-teacher")!;
const srcBaselineBtn = document.querySelector<HTMLButtonElement>("#src-baseline")!;
const toastBar = document.querySelector<HTMLDivElement>("#toast-bar")!;
const toastText = document.querySelector<HTMLSpanElement>("#toast-text")!;
const toastClose = document.querySelector<HTMLButtonElement>("#toast-close")!;
const sampleSelect = document.querySelector<HTMLSelectElement>("#sample-select")!;
const btnRefreshSamples = document.querySelector<HTMLButtonElement>("#btn-refresh-samples")!;
const btnTogglePaste = document.querySelector<HTMLButtonElement>("#btn-toggle-paste")!;
const pasteDrawer = document.querySelector<HTMLDivElement>("#paste-drawer")!;
const pasteTextarea = document.querySelector<HTMLTextAreaElement>("#paste-textarea")!;
const btnRenderPasted = document.querySelector<HTMLButtonElement>("#btn-render-pasted")!;
const btnClearPasted = document.querySelector<HTMLButtonElement>("#btn-clear-pasted")!;
const docSummary = document.querySelector<HTMLDivElement>("#doc-summary")!;
const docFrame = document.querySelector<HTMLIFrameElement>("#doc-frame")!;
const segmentListEl = document.querySelector<HTMLDivElement>("#segment-list")!;

// Populate engine, language, and voice selects
for (const engineId of TTS_ENGINE_IDS) {
  const opt = document.createElement("option");
  opt.value = engineId;
  opt.textContent = TTS_ENGINE_LABELS[engineId];
  selEngine.appendChild(opt);
}
selEngine.value = ttsSettings.engineId ?? DEFAULT_TTS_ENGINE_ID;

function syncEngineControls(): void {
  const activeEngine: TtsEngineId = ttsSettings.engineId ?? DEFAULT_TTS_ENGINE_ID;
  const isNeuTts = activeEngine === NEUTTS_ENGINE_ID;

  selLang.innerHTML = "";
  const langs: readonly string[] = isNeuTts ? NEUTTS_LANGUAGES : SUPERTONIC_LANGUAGES;
  for (const lang of langs) {
    const opt = document.createElement("option");
    opt.value = lang;
    opt.textContent = isNeuTts
      ? NEUTTS_LANGUAGE_LABELS[lang as keyof typeof NEUTTS_LANGUAGE_LABELS]
      : SUPERTONIC_LANGUAGE_LABELS[lang as keyof typeof SUPERTONIC_LANGUAGE_LABELS];
    selLang.appendChild(opt);
  }
  if (!langs.includes(ttsSettings.language)) {
    ttsSettings.language = "en";
  }
  selLang.value = ttsSettings.language;

  selVoice.innerHTML = "";
  if (isNeuTts) {
    for (const preset of NEUTTS_VOICE_PRESETS) {
      const opt = document.createElement("option");
      opt.value = preset.id;
      opt.textContent = preset.label;
      selVoice.appendChild(opt);
    }
    if (!NEUTTS_VOICE_PRESETS.some((preset) => preset.id === ttsSettings.voice)) {
      ttsSettings.voice = getDefaultVoiceForEngine(activeEngine, ttsSettings.language);
    }
    rngSteps.disabled = true;
    rngSpeed.disabled = true;
    rngSteps.title = "Supertonic 3 only";
    rngSpeed.title = "Supertonic 3 only";
    activeLangHint.textContent = `NeuTTS · ${ttsSettings.language}`;
  } else {
    for (const voice of SUPERTONIC_VOICES) {
      const opt = document.createElement("option");
      opt.value = voice;
      opt.textContent = voice;
      selVoice.appendChild(opt);
    }
    if (!(SUPERTONIC_VOICES as readonly string[]).includes(ttsSettings.voice)) {
      ttsSettings.voice = getDefaultVoiceForEngine(activeEngine, ttsSettings.language);
    }
    rngSteps.disabled = false;
    rngSpeed.disabled = false;
    rngSteps.title = "";
    rngSpeed.title = "";
    activeLangHint.textContent = `<${ttsSettings.language}>`;
  }
  selVoice.value = ttsSettings.voice;
}

syncEngineControls();

rngSteps.value = String(ttsSettings.steps);
valSteps.textContent = String(ttsSettings.steps);
rngSpeed.value = ttsSettings.speed.toFixed(2);
valSpeed.textContent = ttsSettings.speed.toFixed(2);
numPause.value = String(ttsSettings.pauseMs);
inputStudentModel.value = initialStudentModelId;
const initSrc = scriptSource as ScriptSource;
srcStudentBtn.classList.toggle("active", initSrc === "student");
srcTeacherBtn.classList.toggle("active", initSrc === "teacher");
srcBaselineBtn.classList.toggle("active", initSrc === "baseline");

// ---------- Notifications ----------
function showToast(message: string, isError = false): void {
  toastText.textContent = message;
  toastBar.classList.add("visible");
  toastBar.classList.toggle("error", isError);
}

function hideToast(): void {
  toastBar.classList.remove("visible");
}

// ---------- Student ONNX, TTS & Playback ----------
const studentManager = new StudentOnnxManager({
  onModelState: (state: StudentLoadState, detail: string) => {
    studentPill.textContent = detail;
    studentPill.className = "status-pill";
    if (state === "ready") studentPill.classList.add("student");
    else if (state === "loading") studentPill.classList.add("accent");
    else if (state === "error") studentPill.classList.add("bad");
    btnLoadStudent.disabled = state === "loading";
  },
  onSegmentStatus: (
    segmentId: string,
    status: SegmentRewriteStatus,
    entry?: CachedRewriteEntry,
    error?: string,
  ) => {
    updateCardRewriteBadge(segmentId, status, entry, error);
    if ((status === "ready" || status === "fallback") && entry) {
      const seg = segments.find((s) => s.segment_id === segmentId);
      if (seg && scriptSource === "student") {
        applyStudentRewriteToSegment(seg, entry);
      }
    }
  },
});
if (initialStudentModelId) {
  studentManager.setModelId(initialStudentModelId);
}

const ttsManager = new TtsManager({
  onEngineState: (state: EngineLoadState, detail: string) => {
    enginePill.textContent = detail;
    enginePill.className = "status-pill";
    if (state === "ready") enginePill.classList.add("ok");
    else if (state === "loading") enginePill.classList.add("accent");
    else if (state === "error") enginePill.classList.add("bad");
    btnPreload.disabled = state === "loading" || state === "ready";
  },
  onSegmentStatus: (
    segmentId: string,
    status: SegmentAudioStatus,
    entry?: CachedAudioEntry,
    error?: string,
  ) => {
    updateCardAudioBadge(segmentId, status, entry, error);
    updateCachePill();
  },
});

const player = new PlaybackQueueController(ttsManager, {
  getItems: () =>
    segments.map((seg) => ({
      segmentId: seg.segment_id,
      text: spokenTextBySegId.get(seg.segment_id) ?? "",
      kind: seg.kind,
    })),
  getSettings: () => ({ ...ttsSettings }),
  canPrefetchItem: (_index: number, segmentId: string) => {
    if (scriptSource !== "student" || !studentManager.getModelId()) return true;
    const seg = segments.find((s) => s.segment_id === segmentId);
    if (!seg || !isStructuredRewriteKind(seg.kind) || editedSegIds.has(segmentId)) return true;
    return studentManager.getCachedEntry(segmentId, readingMode, seg.raw_html) !== null;
  },
  prepareSegment: async (_index: number, segmentId: string) => {
    if (scriptSource !== "student" || !studentManager.getModelId()) return null;
    const seg = segments.find((s) => s.segment_id === segmentId);
    if (!seg || !isStructuredRewriteKind(seg.kind) || editedSegIds.has(segmentId)) return null;
    const cached = studentManager.getCachedEntry(segmentId, readingMode, seg.raw_html);
    if (cached) {
      applyStudentRewriteToSegment(seg, cached);
      return cached.spokenText;
    }
    const baseline = baselineSpokenBySegId.get(segmentId) ?? seg.plain_text;
    try {
      const entry = await studentManager.rewriteSegment(seg, readingMode, baseline, "high");
      applyStudentRewriteToSegment(seg, entry);
      if (entry.usedFallback) {
        showToast(
          `Guardrail fallback on ${segmentId}: ${entry.guardrail.reason}. Using JS baseline.`,
        );
      }
      return entry.spokenText;
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      showToast(`Student rewrite failed on ${segmentId} (${msg}); using JS baseline.`, true);
      return baseline;
    }
  },
  onStateChange: (state: PlaybackState, activeIdx: number, errorMessage?: string) => {
    updateTransportUi(state, activeIdx);
    if (errorMessage) {
      showToast(`Playback error: ${errorMessage}`, true);
    }
  },
  onActiveSegmentChange: (index: number, segmentId: string | null) => {
    activeSegmentIndex = index;
    updateActiveHighlight(segmentId);
    updateTransportUi(player.getState(), index);
    if (scriptSource === "student" && index >= 0 && studentManager.getModelId()) {
      studentManager.prefetchAhead(index, segments, readingMode, baselineSpokenBySegId);
    }
  },
});

function updateTransportUi(state: PlaybackState, activeIdx: number): void {
  const total = segments.length;
  const displayIdx = activeIdx >= 0 && activeIdx < total ? activeIdx + 1 : 0;
  segCounter.textContent = `Seg ${displayIdx} / ${total}`;

  const hasSegments = total > 0;
  btnPrev.disabled = !hasSegments || activeIdx <= 0;
  btnNext.disabled = !hasSegments || activeIdx >= total - 1;
  btnPlay.disabled = !hasSegments || state === "loading" || state === "playing";
  btnPause.disabled = state !== "playing" && state !== "loading";
  btnStop.disabled = state === "idle";
  btnPlay.textContent = state === "paused" ? "Resume" : state === "loading" ? "Loading…" : "Play";
}

function updateCachePill(): void {
  const synthSettings = getSynthSettings();
  let cachedCount = 0;
  for (const seg of segments) {
    const text = spokenTextBySegId.get(seg.segment_id) ?? "";
    if (ttsManager.getCachedEntry(seg.segment_id, text, synthSettings)) {
      cachedCount += 1;
    }
  }
  cachePill.textContent = `Audio cache: ${cachedCount} / ${segments.length}`;
  cachePill.className = "status-pill";
  if (segments.length > 0 && cachedCount === segments.length) {
    cachePill.classList.add("ok");
  }
  if (!exportingWav) {
    btnExportWav.textContent =
      cachedCount > 0 && cachedCount === segments.length
        ? `Export Full Audio (.wav)`
        : `Export Full Audio (.wav · ${cachedCount}/${segments.length})`;
  }
}

function updateReviewSummaryPill(): void {
  if (!currentSample) {
    reviewSummaryPill.textContent = "0 reviewed";
    return;
  }
  let count = 0;
  let synced = 0;
  for (const seg of segments) {
    const record = storedReviews[getReviewKey(currentSample.doc_id, seg.segment_id)];
    if (record) {
      count += 1;
      if (record.synced) synced += 1;
    }
  }
  reviewSummaryPill.textContent = `${count} reviewed (${synced} synced)`;
  reviewSummaryPill.className = "status-pill";
  if (count > 0 && synced === count) reviewSummaryPill.classList.add("ok");
  else if (count > 0) reviewSummaryPill.classList.add("warn");
}

function updateActiveHighlight(segmentId: string | null): void {
  highlightIframeSegment(docFrame.contentDocument, segmentId, true);
  for (const [id, card] of cardElements.entries()) {
    const isActive = id === segmentId;
    card.classList.toggle("active", isActive);
    if (isActive) {
      card.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
  }
}

function updateCardAudioBadge(
  segmentId: string,
  status: SegmentAudioStatus,
  entry?: CachedAudioEntry,
  error?: string,
): void {
  const card = cardElements.get(segmentId);
  if (!card) return;
  const badge = card.querySelector<HTMLSpanElement>("[data-audio-badge]");
  if (!badge) return;

  badge.className = "status-pill";
  badge.title = error ?? "";
  switch (status) {
    case "queued":
      badge.textContent = "Queued";
      badge.classList.add("accent");
      break;
    case "synthesizing":
      badge.textContent = "Synthesizing…";
      badge.classList.add("accent");
      break;
    case "ready": {
      const secs = entry ? (entry.durationMs / 1000).toFixed(1) : "0.0";
      badge.textContent = `Cached · ${secs}s`;
      badge.classList.add("ok");
      break;
    }
    case "error":
      badge.textContent = "TTS Error";
      badge.classList.add("bad");
      break;
    default:
      badge.textContent = "Idle";
      break;
  }
}

function updateCardRewriteBadge(
  segmentId: string,
  status: SegmentRewriteStatus,
  entry?: CachedRewriteEntry,
  error?: string,
): void {
  const card = cardElements.get(segmentId);
  if (!card) return;
  const badge = card.querySelector<HTMLSpanElement>("[data-rewrite-badge]");
  if (!badge) return;

  badge.className = "status-pill";
  badge.title = error ?? entry?.guardrail.reason ?? "";
  switch (status) {
    case "queued":
      badge.textContent = "Queued LLM";
      badge.classList.add("accent");
      break;
    case "rewriting":
      badge.textContent = "Rewriting…";
      badge.classList.add("accent");
      break;
    case "ready": {
      const secs = entry ? (entry.latencyMs / 1000).toFixed(1) : "0.0";
      badge.textContent = `ONNX · ${secs}s`;
      badge.classList.add("student");
      break;
    }
    case "fallback":
      badge.textContent = "Fallback · JS";
      badge.classList.add("warn");
      break;
    case "error":
      badge.textContent = "LLM Error";
      badge.classList.add("bad");
      break;
    default:
      badge.textContent = "";
      badge.style.display = "none";
      return;
  }
  badge.style.display = "inline-flex";
}

function renderFallbackDiagnostics(
  card: HTMLElement,
  seg: SegmentBlock,
  entry: CachedRewriteEntry | null,
): void {
  const box = card.querySelector<HTMLDivElement>("[data-fallback-box]");
  if (!box) return;
  if (scriptSource !== "student" || !entry || !entry.usedFallback) {
    box.style.display = "none";
    box.innerHTML = "";
    return;
  }

  box.style.display = "block";
  box.innerHTML = "";

  const header = document.createElement("div");
  header.className = "fallback-header";

  const msg = document.createElement("span");
  msg.textContent =
    `Student ONNX guardrail fallback: ${entry.guardrail.reason} ` +
    `(${entry.outputTokens} tok · ${(entry.latencyMs / 1000).toFixed(1)}s · ${entry.backend})`;
  header.appendChild(msg);

  const overrideBtn = document.createElement("button");
  overrideBtn.type = "button";
  overrideBtn.className = "btn btn-sm";
  overrideBtn.textContent = "Use Student output anyway";
  overrideBtn.disabled = !entry.rawStudentText.trim();
  overrideBtn.addEventListener("click", (ev) => {
    ev.stopPropagation();
    const rawText = entry.rawStudentText.trim();
    if (!rawText) return;
    spokenTextBySegId.set(seg.segment_id, rawText);
    const textEl = card.querySelector<HTMLParagraphElement>("[data-spoken-text]");
    if (textEl) textEl.textContent = rawText;
    const srcPill = card.querySelector<HTMLSpanElement>("[data-source-badge]");
    if (srcPill) {
      srcPill.textContent = "Student ONNX · override";
      srcPill.className = "status-pill student";
      srcPill.title = STUDENT_PROMPT_URI;
    }
    const existingTrace = tracesBySegId.get(seg.segment_id);
    if (existingTrace) {
      existingTrace.spoken_text = rawText;
      existingTrace.lineage.label_source = "student_onnx";
    }
    ttsManager.invalidateSegment(seg.segment_id);
    updateCachePill();
    box.style.display = "none";
    box.innerHTML = "";
  });
  header.appendChild(overrideBtn);
  box.appendChild(header);

  const details = document.createElement("details");
  details.open = true;
  const summary = document.createElement("summary");
  summary.textContent = "Raw Student ONNX output";
  details.appendChild(summary);

  const pre = document.createElement("pre");
  pre.className = "fallback-raw";
  const lines = [entry.rawStudentText || "(empty output)"];
  if (entry.diagnostics) {
    const d = entry.diagnostics;
    lines.push("");
    lines.push("--- Diagnostics ---");
    lines.push(
      `firstTokenIds (${d.firstTokenIds.length}): [${d.firstTokenIds.join(", ")}] (unique: ${d.uniqueTokenCount})`,
    );
    lines.push(`rawWithSpecial: ${JSON.stringify(d.rawWithSpecial)}`);
    lines.push(`promptTailIds: [${d.promptTailIds.join(", ")}]`);
    if (d.prefillLogitSummary) {
      lines.push(`prefill: ${d.prefillLogitSummary}`);
    }
  }
  pre.textContent = lines.join("\n");
  details.appendChild(pre);
  box.appendChild(details);
}

function applyStudentRewriteToSegment(seg: SegmentBlock, entry: CachedRewriteEntry): void {
  if (editedSegIds.has(seg.segment_id)) return;
  const prevText = spokenTextBySegId.get(seg.segment_id);
  spokenTextBySegId.set(seg.segment_id, entry.spokenText);

  const trace: AgentTrace = {
    segment: seg,
    spoken_text: entry.spokenText,
    reading_mode: readingMode,
    lineage: {
      corpus_version: currentSample?.corpus_version ?? "local",
      parser_version: "dom-walker-v1",
      prompt_uri: STUDENT_PROMPT_URI,
      trace_id: `tr-${seg.doc_id}-${seg.segment_id}-${runNonce}-onnx`,
      label_source: entry.usedFallback ? "baseline_naive" : "student_onnx",
      model_artifact_id: buildSafeStudentArtifactId(studentManager.getModelId()),
      provider_base_url: null,
    },
    deterministic_checks: {
      all_passed: entry.guardrail.passed,
      numeric_parity: entry.guardrail.numericParityScore,
      tts_hygiene: entry.guardrail.hygienePassed ? 1.0 : 0.0,
      length_budget: 1.0,
      checks: [
        {
          name: "js_guardrail",
          passed: entry.guardrail.passed,
          score: entry.guardrail.numericParityScore,
          details: entry.guardrail.reason,
        },
      ],
    },
    judge_review: null,
    human_review: storedReviews[getReviewKey(seg.doc_id, seg.segment_id)]?.review ?? null,
    latency_ms: entry.latencyMs,
    input_tokens: entry.inputTokens,
    output_tokens: entry.outputTokens,
    estimated_cost_usd: 0,
    created_at_iso: new Date().toISOString(),
  };
  tracesBySegId.set(seg.segment_id, trace);

  const card = cardElements.get(seg.segment_id);
  if (card) {
    const textEl = card.querySelector<HTMLParagraphElement>("[data-spoken-text]");
    if (textEl) textEl.textContent = entry.spokenText;
    const srcPill = card.querySelector<HTMLSpanElement>("[data-source-badge]");
    if (srcPill) {
      const badge = formatTraceSourceBadge(trace, { usedFallback: entry.usedFallback });
      srcPill.textContent = badge.label;
      srcPill.className = `status-pill ${badge.isStudent ? "student" : badge.isTeacher ? "ok" : entry.usedFallback ? "warn" : ""}`;
      srcPill.title = trace.lineage.prompt_uri;
    }
    renderFallbackDiagnostics(card, seg, entry);
  }
  if (prevText !== entry.spokenText) {
    ttsManager.invalidateSegment(seg.segment_id);
    updateCachePill();
  }
  updateDocSummary();
}

// ---------- Card Rendering ----------
function getOrCreateDraft(segId: string, currentText: string): ReviewDraft {
  const existing = draftsBySegId.get(segId);
  if (existing) return existing;

  const docId = currentSample?.doc_id ?? "";
  const stored = storedReviews[getReviewKey(docId, segId)]?.review;
  const draft: ReviewDraft = {
    script_listenability: stored?.script_listenability ?? "pass",
    voice_delivery: stored?.voice_delivery ?? "pass",
    failure_tags: new Set<FailureTag>(stored?.failure_tags ?? []),
    notes: stored?.notes ?? "",
    editing: false,
    editText: stored?.edited_spoken_text ?? currentText,
  };
  draftsBySegId.set(segId, draft);
  return draft;
}

function renderReviewStatus(card: HTMLElement, docId: string, segId: string): void {
  const statusEl = card.querySelector<HTMLDivElement>("[data-review-status]");
  if (!statusEl) return;
  const record = storedReviews[getReviewKey(docId, segId)];
  if (!record) {
    statusEl.className = "review-status";
    statusEl.textContent = "";
    return;
  }
  const verbMap: Record<ReviewVerdict, string> = {
    approve: "Approved",
    reject: "Rejected",
    edit: "Edited",
  };
  const verb = verbMap[record.review.verdict];
  if (record.synced) {
    statusEl.className = "review-status synced";
    statusEl.innerHTML = `${verb} · Synced to bridge (${escapeHtml(record.review.script_listenability)}/${escapeHtml(record.review.voice_delivery)})`;
  } else {
    statusEl.className = "review-status local";
    statusEl.innerHTML = `<span>${verb} · Saved locally (${escapeHtml(record.lastError ?? "bridge offline")})</span>`;
    const retryBtn = document.createElement("button");
    retryBtn.type = "button";
    retryBtn.className = "btn btn-sm";
    retryBtn.textContent = "Retry Sync";
    retryBtn.addEventListener("click", () => void retrySyncReview(docId, segId, card));
    statusEl.appendChild(retryBtn);
  }
}

async function retrySyncReview(docId: string, segId: string, card: HTMLElement): Promise<void> {
  const key = getReviewKey(docId, segId);
  const record = storedReviews[key];
  if (!record) return;
  const result = await postHumanReview(record.review, BRIDGE_BASE_URL);
  const updated: StoredReviewRecord = {
    review: { ...record.review, mlflow_logged: result.mlflowLogged },
    synced: result.ok,
    lastError: result.ok ? null : (result.error ?? "Bridge offline"),
  };
  storedReviews[key] = updated;
  saveLocalReview(updated);
  const trace = tracesBySegId.get(segId);
  if (trace) {
    trace.human_review = updated.review;
  }
  renderReviewStatus(card, docId, segId);
  updateReviewSummaryPill();
  showToast(
    result.ok
      ? `Synced review for ${segId} to ${BRIDGE_BASE_URL}/reviews.`
      : `Sync failed for ${segId}: ${result.error ?? "Bridge offline"}`,
    !result.ok,
  );
}

async function submitReview(
  seg: SegmentBlock,
  verdict: ReviewVerdict,
  editedText: string | null,
  card: HTMLElement,
): Promise<void> {
  const trace = tracesBySegId.get(seg.segment_id);
  if (!trace) return;
  const draft = getOrCreateDraft(seg.segment_id, spokenTextBySegId.get(seg.segment_id) ?? "");

  let review: HumanReview;
  try {
    review = buildHumanReview({
      trace,
      verdict,
      script_listenability: draft.script_listenability,
      voice_delivery: draft.voice_delivery,
      edited_spoken_text: verdict === "edit" ? editedText : null,
      failure_tags: Array.from(draft.failure_tags),
      notes: draft.notes,
      tts_engine: ttsSettings.engineId ?? DEFAULT_TTS_ENGINE_ID,
      listened_duration_ms: player.getListenedDurationMs(seg.segment_id),
    });
  } catch (err) {
    showToast(err instanceof Error ? err.message : String(err), true);
    return;
  }

  if (verdict === "edit" && review.edited_spoken_text) {
    spokenTextBySegId.set(seg.segment_id, review.edited_spoken_text);
    editedSegIds.add(seg.segment_id);
    trace.spoken_text = review.edited_spoken_text;
    const textEl = card.querySelector<HTMLParagraphElement>("[data-spoken-text]");
    if (textEl) textEl.textContent = review.edited_spoken_text;
    ttsManager.invalidateSegment(seg.segment_id);
    updateCachePill();
  }

  const key = getReviewKey(seg.doc_id, seg.segment_id);
  const optimistic: StoredReviewRecord = {
    review,
    synced: false,
    lastError: "Sending…",
  };
  storedReviews[key] = optimistic;
  trace.human_review = review;
  renderReviewStatus(card, seg.doc_id, seg.segment_id);

  const postRes = await postHumanReview(review, BRIDGE_BASE_URL);
  const finalRecord: StoredReviewRecord = {
    review: { ...review, mlflow_logged: postRes.mlflowLogged },
    synced: postRes.ok,
    lastError: postRes.ok ? null : (postRes.error ?? "Bridge offline"),
  };
  storedReviews[key] = finalRecord;
  trace.human_review = finalRecord.review;
  saveLocalReview(finalRecord);

  renderReviewStatus(card, seg.doc_id, seg.segment_id);
  updateReviewSummaryPill();

  if (postRes.ok) {
    showToast(`Saved ${verdict} review for ${seg.segment_id} to bridge.`);
  } else {
    showToast(
      `Bridge offline (${postRes.error ?? "unreachable"}): review for ${seg.segment_id} saved locally.`,
    );
  }
}

function buildSegmentCard(seg: SegmentBlock, index: number): HTMLElement {
  const spokenText = spokenTextBySegId.get(seg.segment_id) ?? "";
  const draft = getOrCreateDraft(seg.segment_id, spokenText);

  const card = document.createElement("article");
  card.className = "segment-card";
  card.dataset.cardSegId = seg.segment_id;

  const headingCrumb =
    seg.surrounding_context.heading_path.length > 0
      ? seg.surrounding_context.heading_path.join(" › ")
      : (seg.surrounding_context.document_title ?? "Document root");

  const contextLines: string[] = [`<div><strong>Heading:</strong> ${escapeHtml(headingCrumb)}</div>`];
  if (seg.surrounding_context.caption) {
    contextLines.push(
      `<div><strong>Caption:</strong> ${escapeHtml(truncate(seg.surrounding_context.caption, 140))}</div>`,
    );
  }
  if (seg.surrounding_context.preceding_text) {
    contextLines.push(
      `<div><strong>Prev:</strong> ${escapeHtml(truncate(seg.surrounding_context.preceding_text, 140))}</div>`,
    );
  }

  const rowPillHtml =
    seg.row_count !== null ? `<span class="row-pill">${seg.row_count} rows</span>` : "";
  const trace = tracesBySegId.get(seg.segment_id);
  const cachedRewrite = isStructuredRewriteKind(seg.kind)
    ? studentManager.getCachedEntry(seg.segment_id, readingMode, seg.raw_html)
    : null;
  const sourceBadge = formatTraceSourceBadge(trace, {
    usedFallback: Boolean(scriptSource === "student" && cachedRewrite?.usedFallback),
  });
  const sourceClass = sourceBadge.isStudent
    ? "student"
    : sourceBadge.isTeacher
      ? "ok"
      : cachedRewrite?.usedFallback
        ? "warn"
        : "";
  const sourcePillHtml = `<span data-source-badge class="status-pill ${sourceClass}" title="${escapeHtml(trace?.lineage.prompt_uri ?? "")}">${escapeHtml(sourceBadge.label)}</span>`;
  const rewriteControlsHtml = isStructuredRewriteKind(seg.kind)
    ? `<span data-rewrite-badge class="status-pill" style="display:none;"></span><button data-btn-rewrite type="button" class="btn btn-sm" title="Rewrite with in-browser Student ONNX model">Rewrite</button>`
    : "";

  card.innerHTML = `
    <div class="card-header">
      <div class="card-meta-left">
        <span class="seg-id-label">#${index + 1} · ${escapeHtml(seg.segment_id)}</span>
        <span class="kind-badge kind-${seg.kind}">${escapeHtml(KIND_DISPLAY_LABELS[seg.kind])}</span>
        ${rowPillHtml}
        ${sourcePillHtml}
      </div>
      <div class="card-meta-right">
        ${rewriteControlsHtml}
        <span data-audio-badge class="status-pill">Idle</span>
        <button data-btn-play-seg type="button" class="btn btn-sm">Play</button>
      </div>
    </div>
    <div class="context-bar">${contextLines.join("")}</div>
    <p data-spoken-text class="spoken-text"></p>
    <div data-fallback-box class="fallback-box"></div>
    <div data-edit-box class="edit-box">
      <textarea data-edit-textarea class="edit-textarea"></textarea>
      <div class="review-actions-row">
        <button data-btn-save-edit type="button" class="btn btn-primary btn-sm">Save Edit</button>
        <button data-btn-cancel-edit type="button" class="btn btn-sm">Cancel</button>
      </div>
    </div>
    <div class="review-panel">
      <div class="rating-row">
        <div class="rating-group">
          <span class="rating-label">script_listenability:</span>
          <button data-script-flag="pass" type="button" class="flag-btn">Pass</button>
          <button data-script-flag="fail" type="button" class="flag-btn">Fail</button>
        </div>
        <div class="rating-group">
          <span class="rating-label">voice_delivery:</span>
          <button data-voice-flag="pass" type="button" class="flag-btn">Pass</button>
          <button data-voice-flag="fail" type="button" class="flag-btn">Fail</button>
        </div>
      </div>
      <div class="tag-row" data-tag-row></div>
      <div data-review-actions class="review-actions-row">
        <div data-notes-wrap class="notes-wrap">
          <textarea
            data-notes-input
            class="notes-input"
            rows="1"
            placeholder="Optional review note…"
          ></textarea>
          <button
            data-btn-expand-notes
            type="button"
            class="notes-expand-btn"
            title="Expand feedback box"
            aria-label="Expand feedback box"
            aria-expanded="false"
          >⤢</button>
        </div>
        <div class="review-buttons">
          <button data-btn-approve type="button" class="btn btn-approve btn-sm">Approve</button>
          <button data-btn-reject type="button" class="btn btn-reject btn-sm">Reject</button>
          <button data-btn-edit type="button" class="btn btn-sm">Edit</button>
        </div>
      </div>
      <div data-review-status class="review-status"></div>
    </div>
  `;

  const spokenEl = card.querySelector<HTMLParagraphElement>("[data-spoken-text]")!;
  spokenEl.textContent = spokenText;
  renderFallbackDiagnostics(card, seg, cachedRewrite);

  const editBox = card.querySelector<HTMLDivElement>("[data-edit-box]")!;
  const editTextarea = card.querySelector<HTMLTextAreaElement>("[data-edit-textarea]")!;
  editTextarea.value = draft.editText;

  const reviewActionsRow = card.querySelector<HTMLDivElement>("[data-review-actions]")!;
  const notesWrap = card.querySelector<HTMLDivElement>("[data-notes-wrap]")!;
  const notesInput = card.querySelector<HTMLTextAreaElement>("[data-notes-input]")!;
  const expandNotesBtn = card.querySelector<HTMLButtonElement>("[data-btn-expand-notes]")!;
  notesInput.value = draft.notes;

  let notesExpanded = draft.notes.includes("\n") || draft.notes.length > 100;
  const autoSizeNotes = (): void => {
    if (notesExpanded) return;
    notesInput.style.height = "auto";
    notesInput.style.height = `${Math.min(180, Math.max(28, notesInput.scrollHeight))}px`;
  };
  const syncNotesExpanded = (focusInput: boolean): void => {
    reviewActionsRow.classList.toggle("notes-expanded", notesExpanded);
    notesWrap.classList.toggle("expanded", notesExpanded);
    expandNotesBtn.setAttribute("aria-expanded", String(notesExpanded));
    expandNotesBtn.textContent = notesExpanded ? "⤡" : "⤢";
    const label = notesExpanded ? "Collapse feedback box" : "Expand feedback box";
    expandNotesBtn.title = label;
    expandNotesBtn.setAttribute("aria-label", label);
    if (notesExpanded) {
      notesInput.style.height = "";
    } else {
      autoSizeNotes();
    }
    if (focusInput) {
      notesInput.focus();
    }
  };
  syncNotesExpanded(false);
  if (!notesExpanded && draft.notes.length > 0) {
    autoSizeNotes();
  }

  notesInput.addEventListener("input", () => {
    draft.notes = notesInput.value;
    autoSizeNotes();
  });
  expandNotesBtn.addEventListener("click", (ev) => {
    ev.stopPropagation();
    notesExpanded = !notesExpanded;
    syncNotesExpanded(true);
  });

  // Sync script/voice quality buttons
  const scriptPassBtn = card.querySelector<HTMLButtonElement>('[data-script-flag="pass"]')!;
  const scriptFailBtn = card.querySelector<HTMLButtonElement>('[data-script-flag="fail"]')!;
  const voicePassBtn = card.querySelector<HTMLButtonElement>('[data-voice-flag="pass"]')!;
  const voiceFailBtn = card.querySelector<HTMLButtonElement>('[data-voice-flag="fail"]')!;

  const syncFlags = (): void => {
    scriptPassBtn.className = `flag-btn${draft.script_listenability === "pass" ? " selected-pass" : ""}`;
    scriptFailBtn.className = `flag-btn${draft.script_listenability === "fail" ? " selected-fail" : ""}`;
    voicePassBtn.className = `flag-btn${draft.voice_delivery === "pass" ? " selected-pass" : ""}`;
    voiceFailBtn.className = `flag-btn${draft.voice_delivery === "fail" ? " selected-fail" : ""}`;
  };
  syncFlags();

  scriptPassBtn.addEventListener("click", () => {
    draft.script_listenability = "pass";
    syncFlags();
  });
  scriptFailBtn.addEventListener("click", () => {
    draft.script_listenability = "fail";
    syncFlags();
  });
  voicePassBtn.addEventListener("click", () => {
    draft.voice_delivery = "pass";
    syncFlags();
  });
  voiceFailBtn.addEventListener("click", () => {
    draft.voice_delivery = "fail";
    syncFlags();
  });

  // Failure tag chips
  const tagRow = card.querySelector<HTMLDivElement>("[data-tag-row]")!;
  for (const tag of FAILURE_TAGS) {
    const chip = document.createElement("button");
    chip.type = "button";
    chip.className = `tag-chip${draft.failure_tags.has(tag) ? " selected" : ""}`;
    chip.textContent = tag;
    chip.addEventListener("click", () => {
      if (draft.failure_tags.has(tag)) draft.failure_tags.delete(tag);
      else draft.failure_tags.add(tag);
      chip.classList.toggle("selected", draft.failure_tags.has(tag));
    });
    tagRow.appendChild(chip);
  }

  // Play this segment
  card.querySelector<HTMLButtonElement>("[data-btn-play-seg]")!.addEventListener("click", (ev) => {
    ev.stopPropagation();
    player.selectSegment(index, true);
  });

  // Per-card Student ONNX rewrite button (tables & math only)
  const rewriteBtn = card.querySelector<HTMLButtonElement>("[data-btn-rewrite]");
  if (rewriteBtn) {
    rewriteBtn.addEventListener("click", (ev) => {
      ev.stopPropagation();
      const modelId = inputStudentModel.value.trim();
      if (!modelId) {
        showToast("Enter a Hugging Face Student ONNX repo ID in the top bar first.", true);
        inputStudentModel.focus();
        return;
      }
      studentManager.setModelId(modelId);
      saveStudentModelId(modelId);
      editedSegIds.delete(seg.segment_id);
      const baseline = baselineSpokenBySegId.get(seg.segment_id) ?? seg.plain_text;
      void studentManager
        .rewriteSegment(seg, readingMode, baseline, "high", true)
        .then((entry) => {
          applyStudentRewriteToSegment(seg, entry);
          if (entry.usedFallback) {
            showToast(`Guardrail fallback on ${seg.segment_id}: ${entry.guardrail.reason}.`);
          } else {
            showToast(
              `Rewrote ${seg.segment_id} with Student ONNX (${(entry.latencyMs / 1000).toFixed(1)}s, ${entry.backend}).`,
            );
          }
        })
        .catch((err) => {
          showToast(
            `Rewrite failed for ${seg.segment_id}: ${err instanceof Error ? err.message : String(err)}`,
            true,
          );
        });
    });
  }

  // Clicking card highlights matching block in iframe
  card.addEventListener("click", (ev) => {
    const target = ev.target as HTMLElement;
    if (target.closest("button, input, textarea, select")) return;
    player.selectSegment(index, false);
  });

  // Approve / Reject / Edit
  card.querySelector<HTMLButtonElement>("[data-btn-approve]")!.addEventListener("click", () => {
    void submitReview(seg, "approve", null, card);
  });
  card.querySelector<HTMLButtonElement>("[data-btn-reject]")!.addEventListener("click", () => {
    void submitReview(seg, "reject", null, card);
  });
  card.querySelector<HTMLButtonElement>("[data-btn-edit]")!.addEventListener("click", () => {
    draft.editing = !draft.editing;
    if (draft.editing) {
      draft.editText = spokenTextBySegId.get(seg.segment_id) ?? "";
      editTextarea.value = draft.editText;
    }
    editBox.classList.toggle("open", draft.editing);
  });
  editTextarea.addEventListener("input", () => {
    draft.editText = editTextarea.value;
  });
  card.querySelector<HTMLButtonElement>("[data-btn-save-edit]")!.addEventListener("click", () => {
    const edited = editTextarea.value.trim();
    if (!edited) {
      showToast("Edited spoken text cannot be empty.", true);
      return;
    }
    draft.editing = false;
    editBox.classList.remove("open");
    void submitReview(seg, "edit", edited, card);
  });
  card.querySelector<HTMLButtonElement>("[data-btn-cancel-edit]")!.addEventListener("click", () => {
    draft.editing = false;
    editBox.classList.remove("open");
  });

  // Initial audio, rewrite & review statuses
  if (isStructuredRewriteKind(seg.kind)) {
    const rwEntry = studentManager.getCachedEntry(seg.segment_id, readingMode, seg.raw_html);
    updateCardRewriteBadge(
      seg.segment_id,
      rwEntry ? (rwEntry.usedFallback ? "fallback" : "ready") : studentManager.getStatus(seg.segment_id),
      rwEntry ?? undefined,
      studentManager.getError(seg.segment_id),
    );
  }
  const cached = ttsManager.getCachedEntry(seg.segment_id, spokenText, getSynthSettings());
  updateCardAudioBadge(
    seg.segment_id,
    cached ? "ready" : ttsManager.getStatus(seg.segment_id),
    cached ?? undefined,
    ttsManager.getError(seg.segment_id),
  );
  renderReviewStatus(card, seg.doc_id, seg.segment_id);

  return card;
}

function renderSegmentList(): void {
  segmentListEl.innerHTML = "";
  cardElements.clear();

  if (segments.length === 0) {
    segmentListEl.innerHTML = `<div class="empty-state">No readable blocks extracted from this document.</div>`;
    updateTransportUi("idle", -1);
    updateCachePill();
    updateReviewSummaryPill();
    return;
  }

  const fragment = document.createDocumentFragment();
  segments.forEach((seg, index) => {
    const card = buildSegmentCard(seg, index);
    cardElements.set(seg.segment_id, card);
    fragment.appendChild(card);
  });
  segmentListEl.appendChild(fragment);

  // Reflect cached badges immediately on rendered cards.
  const synthSettings = getSynthSettings();
  for (const seg of segments) {
    const text = spokenTextBySegId.get(seg.segment_id) ?? "";
    const entry = ttsManager.getCachedEntry(seg.segment_id, text, synthSettings);
    if (entry) {
      updateCardAudioBadge(seg.segment_id, "ready", entry);
    }
  }

  const activeId = segments[activeSegmentIndex]?.segment_id ?? null;
  if (activeId) {
    updateActiveHighlight(activeId);
  }
  updateTransportUi(player.getState(), activeSegmentIndex);
  updateCachePill();
  updateReviewSummaryPill();
}

function updateDocSummary(): void {
  if (!currentSample) {
    docSummary.innerHTML = "<span>No document loaded.</span>";
    return;
  }
  const counts = new Map<string, number>();
  for (const seg of segments) {
    const label = KIND_DISPLAY_LABELS[seg.kind];
    counts.set(label, (counts.get(label) ?? 0) + 1);
  }
  const breakdown = Array.from(counts.entries())
    .map(([kind, count]) => `${count} ${kind}`)
    .join(" · ");
  let teacherCount = 0;
  let studentCount = 0;
  for (const seg of segments) {
    const b = formatTraceSourceBadge(tracesBySegId.get(seg.segment_id));
    if (b.isStudent) studentCount += 1;
    else if (b.isTeacher) teacherCount += 1;
  }
  const sourceSummary =
    studentCount > 0
      ? ` · ${studentCount} Student ONNX`
      : scriptSource === "teacher" && teacherCount > 0
        ? ` · ${teacherCount} Teacher`
        : " · JS Baseline";

  docSummary.innerHTML = `
    <span><strong>${escapeHtml(currentSample.title)}</strong> (${escapeHtml(currentSample.doc_id)})</span>
    <span>${segments.length} segments${breakdown ? ` — ${escapeHtml(breakdown)}` : ""}${escapeHtml(sourceSummary)}</span>
  `;
}

// ---------- Document Loading & Walking ----------
function processLoadedIframe(sample: SampleDocument, preserveEdits: boolean): void {
  const doc = docFrame.contentDocument;
  if (!doc?.body) return;

  const walked = walkAndTagIframeDocument(doc, sample.doc_id, readingMode);
  const nextSegments = walked.segments;
  const nextBaseline = new Map<string, string>();
  const nextSpoken = new Map<string, string>();
  const nextTraces = new Map<string, AgentTrace>();

  for (const seg of nextSegments) {
    const baselineText = walked.baselineSpokenBySegId[seg.segment_id];
    nextBaseline.set(seg.segment_id, baselineText);

    const cachedStudent =
      scriptSource === "student" && isStructuredRewriteKind(seg.kind)
        ? studentManager.getCachedEntry(seg.segment_id, readingMode, seg.raw_html)
        : null;
    const matched =
      scriptSource === "teacher"
        ? matchBridgeTraceToSegment(seg, bridgeTracesForDoc, readingMode)
        : null;
    const defaultSpoken = cachedStudent
      ? cachedStudent.spokenText
      : matched
        ? matched.spoken_text
        : baselineText;
    const keepEdited = preserveEdits && editedSegIds.has(seg.segment_id);
    const spokenText = keepEdited
      ? (spokenTextBySegId.get(seg.segment_id) ?? defaultSpoken)
      : defaultSpoken;
    nextSpoken.set(seg.segment_id, spokenText);

    const existingTrace = preserveEdits ? tracesBySegId.get(seg.segment_id) : undefined;
    if (existingTrace) {
      nextTraces.set(seg.segment_id, {
        ...existingTrace,
        spoken_text: spokenText,
        reading_mode:
          existingTrace.lineage.label_source === "baseline_naive"
            ? readingMode
            : existingTrace.reading_mode,
      });
    } else if (cachedStudent) {
      nextTraces.set(seg.segment_id, {
        segment: seg,
        spoken_text: spokenText,
        reading_mode: readingMode,
        lineage: {
          corpus_version: sample.corpus_version,
          parser_version: "dom-walker-v1",
          prompt_uri: STUDENT_PROMPT_URI,
          trace_id: `tr-${seg.doc_id}-${seg.segment_id}-${runNonce}-onnx`,
          label_source: cachedStudent.usedFallback ? "baseline_naive" : "student_onnx",
          model_artifact_id: buildSafeStudentArtifactId(studentManager.getModelId()),
          provider_base_url: null,
        },
        deterministic_checks: {
          all_passed: cachedStudent.guardrail.passed,
          numeric_parity: cachedStudent.guardrail.numericParityScore,
          tts_hygiene: cachedStudent.guardrail.hygienePassed ? 1.0 : 0.0,
          length_budget: 1.0,
          checks: [
            {
              name: "js_guardrail",
              passed: cachedStudent.guardrail.passed,
              score: cachedStudent.guardrail.numericParityScore,
              details: cachedStudent.guardrail.reason,
            },
          ],
        },
        judge_review: null,
        human_review: storedReviews[getReviewKey(sample.doc_id, seg.segment_id)]?.review ?? null,
        latency_ms: cachedStudent.latencyMs,
        input_tokens: cachedStudent.inputTokens,
        output_tokens: cachedStudent.outputTokens,
        estimated_cost_usd: 0,
        created_at_iso: new Date().toISOString(),
      });
    } else if (matched) {
      const overlayTrace: AgentTrace = {
        ...matched,
        spoken_text: spokenText,
      };
      const reviewKey = getReviewKey(sample.doc_id, seg.segment_id);
      if (matched.human_review && !storedReviews[reviewKey]) {
        storedReviews[reviewKey] = {
          review: matched.human_review,
          synced: true,
          lastError: null,
        };
      }
      nextTraces.set(seg.segment_id, overlayTrace);
    } else {
      const trace = createInitialTrace(seg, spokenText, sample.corpus_version, runNonce);
      const saved = storedReviews[getReviewKey(sample.doc_id, seg.segment_id)];
      if (saved) {
        trace.human_review = saved.review;
      }
      nextTraces.set(seg.segment_id, trace);
    }
  }

  segments = nextSegments;
  baselineSpokenBySegId = nextBaseline;
  spokenTextBySegId = nextSpoken;
  tracesBySegId = nextTraces;

  attachIframeSegmentClickHandler(doc, (segId) => {
    const idx = segments.findIndex((item) => item.segment_id === segId);
    if (idx >= 0) {
      player.selectSegment(idx, false);
    }
  });

  if (!preserveEdits) {
    draftsBySegId.clear();
    editedSegIds.clear();
    activeSegmentIndex = segments.length > 0 ? 0 : -1;
  } else if (activeSegmentIndex >= segments.length) {
    activeSegmentIndex = segments.length > 0 ? 0 : -1;
  }

  updateDocSummary();
  renderSegmentList();
  if (segments.length > 0 && activeSegmentIndex >= 0) {
    const activeId = segments[activeSegmentIndex].segment_id;
    player.selectSegment(activeSegmentIndex, false);
    highlightIframeSegment(doc, activeId, false);
  }
}

async function openSample(sample: SampleDocument): Promise<void> {
  const mySeq = ++renderSeq;
  player.resetTracking();
  ttsManager.clearCache();
  runNonce = makeRunNonce();
  currentSample = sample;
  bridgeTracesForDoc = [];

  const tracesPromise =
    sample.source === "pasted"
      ? Promise.resolve<AgentTrace[]>([])
      : fetchTracesForDocument(sample.doc_id, BRIDGE_BASE_URL);

  let html = sample.html;
  if (!html) {
    try {
      html = await fetchSampleHtml(sample, BRIDGE_BASE_URL);
      sample.html = html;
    } catch (err) {
      if (mySeq !== renderSeq) return;
      showToast(
        `Failed to load sample ${sample.doc_id}: ${err instanceof Error ? err.message : String(err)}`,
        true,
      );
      return;
    }
  }
  const fetchedTraces = await tracesPromise;
  if (mySeq !== renderSeq) return;
  bridgeTracesForDoc = fetchedTraces;

  // Always attach load handler BEFORE setting srcdoc.
  docFrame.addEventListener(
    "load",
    () => {
      if (mySeq !== renderSeq) return;
      processLoadedIframe(sample, false);
    },
    { once: true },
  );
  docFrame.srcdoc = html;
}

function populateSamplePicker(list: readonly SampleDocument[], selectedDocId?: string): void {
  sampleSelect.innerHTML = "";
  for (const sample of list) {
    const opt = document.createElement("option");
    opt.value = sample.doc_id;
    const prefix = sample.source === "pasted" ? "[Pasted] " : "";
    opt.textContent = `${prefix}${sample.filename} — ${sample.title}`;
    sampleSelect.appendChild(opt);
  }
  if (selectedDocId && list.some((s) => s.doc_id === selectedDocId)) {
    sampleSelect.value = selectedDocId;
  }
}

async function refreshSamples(autoOpenFirst: boolean): Promise<void> {
  const result = await loadSamples(BRIDGE_BASE_URL);
  bridgeOnline = result.bridgeOnline;

  const pasted = currentSample?.source === "pasted" ? [currentSample] : [];
  samples = [...pasted, ...result.samples];

  bridgePill.textContent = bridgeOnline ? `Bridge Online (${result.samples.length})` : result.sourceLabel;
  bridgePill.className = `status-pill ${bridgeOnline ? "ok" : "warn"}`;

  const keepDocId = currentSample?.doc_id;
  populateSamplePicker(samples, keepDocId);

  if (autoOpenFirst && samples.length > 0) {
    const first = samples[0];
    sampleSelect.value = first.doc_id;
    await openSample(first);
  }
}

// ---------- Export Handlers ----------
async function handleExportWav(): Promise<void> {
  if (segments.length === 0 || exportingWav) return;
  exportingWav = true;
  btnExportWav.disabled = true;

  try {
    const synthSettings = getSynthSettings();
    const activeEngine: TtsEngineId = ttsSettings.engineId ?? DEFAULT_TTS_ENGINE_ID;
    const buffers: Float32Array[] = [];
    const bufferKinds: BlockKind[] = [];
    let sampleRate =
      activeEngine === NEUTTS_ENGINE_ID ? NEUTTS_SAMPLE_RATE : SUPERTONIC_SAMPLE_RATE;

    for (let i = 0; i < segments.length; i += 1) {
      const seg = segments[i];
      if (
        scriptSource === "student" &&
        studentManager.getModelId() &&
        isStructuredRewriteKind(seg.kind) &&
        !editedSegIds.has(seg.segment_id) &&
        !studentManager.getCachedEntry(seg.segment_id, readingMode, seg.raw_html)
      ) {
        btnExportWav.textContent = `Rewriting ${i + 1}/${segments.length}…`;
        const baseline = baselineSpokenBySegId.get(seg.segment_id) ?? seg.plain_text;
        try {
          const rw = await studentManager.rewriteSegment(seg, readingMode, baseline, "high");
          applyStudentRewriteToSegment(seg, rw);
        } catch (err) {
          showToast(
            `Export fallback on ${seg.segment_id}: ${err instanceof Error ? err.message : String(err)}`,
          );
        }
      }
      const text = spokenTextBySegId.get(seg.segment_id) ?? "";
      let entry = ttsManager.getCachedEntry(seg.segment_id, text, synthSettings);
      if (!entry) {
        btnExportWav.textContent = `Synthesizing ${i + 1}/${segments.length}…`;
        entry = await ttsManager.synthesizeSegment(seg.segment_id, text, synthSettings, "high");
      }
      if (entry.pcm.length > 0) {
        sampleRate = entry.sampleRate || SUPERTONIC_SAMPLE_RATE;
        buffers.push(entry.pcm);
        bufferKinds.push(seg.kind);
      }
    }

    if (buffers.length === 0) {
      showToast("No synthesized audio available to export.", true);
      return;
    }

    const boundaryPausesMs = bufferKinds
      .slice(0, -1)
      .map((kind, idx) => computeInterSegmentPauseMs(kind, bufferKinds[idx + 1], ttsSettings.pauseMs));
    const blob = createMergedWavBlob(buffers, boundaryPausesMs, sampleRate);
    const engineShort = activeEngine === NEUTTS_ENGINE_ID ? "neutts" : "s3";
    const filename = `${currentSample?.doc_id ?? "domvox"}-${readingMode}-${engineShort}-${ttsSettings.voice}.wav`;
    triggerBlobDownload(blob, filename);
    showToast(`Downloaded ${filename} (${sampleRate} Hz mono 16-bit PCM WAV).`);
  } catch (err) {
    showToast(`WAV export failed: ${err instanceof Error ? err.message : String(err)}`, true);
  } finally {
    exportingWav = false;
    btnExportWav.disabled = false;
    updateCachePill();
  }
}

function handleExportJsonl(): void {
  const traces = segments
    .map((seg) => tracesBySegId.get(seg.segment_id))
    .filter((trace): trace is AgentTrace => trace !== undefined);
  if (traces.length === 0) {
    showToast("No traces to export yet.", true);
    return;
  }
  const jsonl = serializeTracesToJsonl(traces);
  const blob = new Blob([jsonl], { type: "application/x-ndjson" });
  const filename = `${currentSample?.doc_id ?? "domvox"}-traces.jsonl`;
  triggerBlobDownload(blob, filename);
  showToast(`Downloaded ${traces.length} traces to ${filename}.`);
}

// ---------- Wire Events ----------
toastClose.addEventListener("click", hideToast);

btnPreload.addEventListener("click", () => {
  void ttsManager.init().catch((err) => {
    showToast(`TTS load failed: ${err instanceof Error ? err.message : String(err)}`, true);
  });
});

inputStudentModel.addEventListener("change", () => {
  const modelId = inputStudentModel.value.trim();
  saveStudentModelId(modelId);
  studentManager.setModelId(modelId);
});

btnLoadStudent.addEventListener("click", () => {
  const modelId = inputStudentModel.value.trim();
  if (!modelId) {
    showToast("Enter a Hugging Face Student ONNX repo ID first.", true);
    inputStudentModel.focus();
    return;
  }
  saveStudentModelId(modelId);
  void studentManager
    .init(modelId)
    .then(() => {
      showToast(`Student ONNX ready (${studentManager.getBackendLabel()}).`);
    })
    .catch((err) => {
      showToast(`Student ONNX load failed: ${err instanceof Error ? err.message : String(err)}`, true);
    });
});

btnPrev.addEventListener("click", () => player.prev());
btnNext.addEventListener("click", () => player.next());
btnPlay.addEventListener("click", () => void player.play());
btnPause.addEventListener("click", () => player.pause());
btnStop.addEventListener("click", () => player.stop());
btnExportWav.addEventListener("click", () => void handleExportWav());
btnExportJsonl.addEventListener("click", handleExportJsonl);

selEngine.addEventListener("change", () => {
  const nextEngine = selEngine.value as TtsEngineId;
  player.stop();
  ttsSettings.engineId = nextEngine;
  syncEngineControls();
  ttsManager.setEngine(nextEngine);
  updateCachePill();
  showToast(`Switched TTS engine to ${TTS_ENGINE_LABELS[nextEngine]}.`);
});

selLang.addEventListener("change", () => {
  ttsSettings.language = selLang.value;
  if (ttsSettings.engineId === NEUTTS_ENGINE_ID) {
    ttsSettings.voice = getDefaultVoiceForEngine(NEUTTS_ENGINE_ID, ttsSettings.language);
    selVoice.value = ttsSettings.voice;
    activeLangHint.textContent = `NeuTTS · ${ttsSettings.language}`;
  } else {
    activeLangHint.textContent = `<${ttsSettings.language}>`;
  }
  ttsManager.clearCache();
  updateCachePill();
});

selVoice.addEventListener("change", () => {
  ttsSettings.voice = selVoice.value;
  ttsManager.clearCache();
  updateCachePill();
});

rngSteps.addEventListener("input", () => {
  ttsSettings.steps = Number.parseInt(rngSteps.value, 10);
  valSteps.textContent = String(ttsSettings.steps);
});
rngSteps.addEventListener("change", () => {
  ttsManager.clearCache();
  updateCachePill();
});

rngSpeed.addEventListener("input", () => {
  ttsSettings.speed = Number.parseFloat(rngSpeed.value);
  valSpeed.textContent = ttsSettings.speed.toFixed(2);
});
rngSpeed.addEventListener("change", () => {
  ttsManager.clearCache();
  updateCachePill();
});

numPause.addEventListener("change", () => {
  const parsed = Number.parseInt(numPause.value, 10);
  ttsSettings.pauseMs = Number.isFinite(parsed) ? Math.max(0, Math.min(1500, parsed)) : 350;
  numPause.value = String(ttsSettings.pauseMs);
});

function setReadingMode(next: ReadingMode): void {
  if (readingMode === next) return;
  readingMode = next;
  modeDetailedBtn.classList.toggle("active", next === "detailed");
  modeSummaryBtn.classList.toggle("active", next === "summary");
  if (currentSample && docFrame.contentDocument?.body) {
    player.stop();
    ttsManager.clearCache();
    processLoadedIframe(currentSample, true);
    showToast(`Switched to ${next} reading mode.`);
  }
}

function setScriptSource(next: ScriptSource): void {
  if (scriptSource === next) return;
  scriptSource = next;
  srcStudentBtn.classList.toggle("active", next === "student");
  srcTeacherBtn.classList.toggle("active", next === "teacher");
  srcBaselineBtn.classList.toggle("active", next === "baseline");
  if (currentSample && docFrame.contentDocument?.body) {
    player.stop();
    ttsManager.clearCache();
    processLoadedIframe(currentSample, false);
    const toastMsg =
      next === "student"
        ? studentManager.getModelId()
          ? "Using in-browser Student ONNX (q4) for tables & math with JS fallback."
          : "Student ONNX selected — enter a Hub repo ID in the top bar and click Load Student."
        : next === "teacher"
          ? "Using Teacher Agent scripts where available."
          : "Showing Naive JS baseline scripts.";
    showToast(toastMsg);
  }
}

modeDetailedBtn.addEventListener("click", () => setReadingMode("detailed"));
modeSummaryBtn.addEventListener("click", () => setReadingMode("summary"));
srcStudentBtn.addEventListener("click", () => setScriptSource("student"));
srcTeacherBtn.addEventListener("click", () => setScriptSource("teacher"));
srcBaselineBtn.addEventListener("click", () => setScriptSource("baseline"));

sampleSelect.addEventListener("change", () => {
  const selected = samples.find((s) => s.doc_id === sampleSelect.value);
  if (selected) {
    void openSample(selected);
  }
});

btnRefreshSamples.addEventListener("click", () => {
  void (async () => {
    await refreshSamples(false);
    if (currentSample && currentSample.source !== "pasted" && docFrame.contentDocument?.body) {
      const sample = currentSample;
      const mySeq = renderSeq;
      const refreshedTraces = await fetchTracesForDocument(sample.doc_id, BRIDGE_BASE_URL);
      if (mySeq !== renderSeq || currentSample !== sample) return;
      bridgeTracesForDoc = refreshedTraces;
      player.stop();
      ttsManager.clearCache();
      processLoadedIframe(sample, false);
    }
  })();
});

btnTogglePaste.addEventListener("click", () => {
  pasteDrawer.classList.toggle("open");
});

btnRenderPasted.addEventListener("click", () => {
  const raw = pasteTextarea.value.trim();
  if (!raw) {
    showToast("Paste some HTML first.", true);
    return;
  }
  const pastedDoc = preparePastedHtml(raw);
  samples = [pastedDoc, ...samples.filter((s) => s.doc_id !== pastedDoc.doc_id)];
  populateSamplePicker(samples, pastedDoc.doc_id);
  pasteDrawer.classList.remove("open");
  void openSample(pastedDoc);
});

btnClearPasted.addEventListener("click", () => {
  pasteTextarea.value = "";
});

window.addEventListener("beforeunload", () => {
  player.dispose();
  ttsManager.dispose();
  studentManager.dispose();
});

// Boot
void refreshSamples(true);
