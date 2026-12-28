import {
  NEUTTS_ENGINE_ID,
  NEUTTS_LANGUAGES,
  NEUTTS_LANGUAGE_LABELS,
  NEUTTS_VOICE_PRESETS,
  SUPERTONIC_LANGUAGES,
  SUPERTONIC_LANGUAGE_LABELS,
  SUPERTONIC_VOICES,
  getDefaultVoiceForEngine,
  type TtsEngineId,
} from "../../../workbench/src/tts/adapter.ts";
import type {
  BackgroundRequest,
  ExtensionSettings,
  PlaybackSnapshot,
  TabInspectionInfo,
} from "../shared/protocol.ts";
import {
  SPEED_SNAP_STOPS,
  clampExtensionSpeed,
  createDefaultSettings,
  findNearestSpeedStopIndex,
  loadSettings,
  saveSettings,
} from "../shared/settings.ts";

const SOURCE_LABELS: Record<PlaybackSnapshot["activeRewriteSource"], string> = {
  student_onnx: "Student ONNX",
  fallback_js: "Fallback · JS",
  baseline_js: "JS Baseline",
  rewriting: "Rewriting…",
  direct: "Direct",
};

const pillTts = document.getElementById("pill-tts") as HTMLSpanElement;
const pillStudent = document.getElementById("pill-student") as HTMLSpanElement;
const pdfBanner = document.getElementById("pdf-banner") as HTMLElement;
const btnOpenPdf = document.getElementById("btn-open-pdf") as HTMLButtonElement;
const readingTabBar = document.getElementById("reading-tab-bar") as HTMLElement;
const rtDot = document.getElementById("rt-dot") as HTMLSpanElement;
const rtLabel = document.getElementById("rt-label") as HTMLSpanElement;
const rtTitle = document.getElementById("rt-title") as HTMLSpanElement;
const btnGotoTab = document.getElementById("btn-goto-tab") as HTMLButtonElement;
const btnRead = document.getElementById("btn-read") as HTMLButtonElement;
const btnPrev = document.getElementById("btn-prev") as HTMLButtonElement;
const btnRewind = document.getElementById("btn-rewind") as HTMLButtonElement;
const btnPlayPause = document.getElementById("btn-play-pause") as HTMLButtonElement;
const btnNext = document.getElementById("btn-next") as HTMLButtonElement;
const btnStop = document.getElementById("btn-stop") as HTMLButtonElement;
const npProgress = document.getElementById("np-progress") as HTMLSpanElement;
const npKind = document.getElementById("np-kind") as HTMLSpanElement;
const npSource = document.getElementById("np-source") as HTMLSpanElement;
const npText = document.getElementById("np-text") as HTMLParagraphElement;
const fallbackBox = document.getElementById("fallback-box") as HTMLDivElement;
const fallbackReasonEl = document.getElementById("fallback-reason") as HTMLSpanElement;
const btnOverrideStudent = document.getElementById("btn-override-student") as HTMLButtonElement;
const btnRetryStudent = document.getElementById("btn-retry-student") as HTMLButtonElement;
const npError = document.getElementById("np-error") as HTMLParagraphElement;
const selMode = document.getElementById("sel-mode") as HTMLSelectElement;
const selEngine = document.getElementById("sel-engine") as HTMLSelectElement;
const selVoice = document.getElementById("sel-voice") as HTMLSelectElement;
const selLanguage = document.getElementById("sel-language") as HTMLSelectElement;
const inpPause = document.getElementById("inp-pause") as HTMLInputElement;
const rngSpeed = document.getElementById("rng-speed") as HTMLInputElement;
const inpSpeed = document.getElementById("inp-speed") as HTMLInputElement;
const chkStudent = document.getElementById("chk-student") as HTMLInputElement;
const inpStudentModel = document.getElementById("inp-student-model") as HTMLInputElement;
const btnLoadStudent = document.getElementById("btn-load-student") as HTMLButtonElement;
const btnReader = document.getElementById("btn-reader") as HTMLButtonElement;

let currentSettings: ExtensionSettings = createDefaultSettings();
let currentTab: TabInspectionInfo | null = null;

function sendBg(msg: BackgroundRequest): Promise<Record<string, unknown>> {
  return chrome.runtime.sendMessage(msg) as Promise<Record<string, unknown>>;
}

function populateEngineOptions(engineId: TtsEngineId, voice: string, language: string): void {
  selVoice.innerHTML = "";
  selLanguage.innerHTML = "";

  if (engineId === NEUTTS_ENGINE_ID) {
    for (const preset of NEUTTS_VOICE_PRESETS) {
      const opt = document.createElement("option");
      opt.value = preset.id;
      opt.textContent = preset.label;
      selVoice.appendChild(opt);
    }
    for (const lang of NEUTTS_LANGUAGES) {
      const opt = document.createElement("option");
      opt.value = lang;
      opt.textContent = NEUTTS_LANGUAGE_LABELS[lang];
      selLanguage.appendChild(opt);
    }
  } else {
    for (const v of SUPERTONIC_VOICES) {
      const opt = document.createElement("option");
      opt.value = v;
      opt.textContent = v;
      selVoice.appendChild(opt);
    }
    for (const lang of SUPERTONIC_LANGUAGES) {
      const opt = document.createElement("option");
      opt.value = lang;
      opt.textContent = SUPERTONIC_LANGUAGE_LABELS[lang];
      selLanguage.appendChild(opt);
    }
  }

  const validVoice = Array.from(selVoice.options).some((o) => o.value === voice)
    ? voice
    : getDefaultVoiceForEngine(engineId, language);
  const validLang = Array.from(selLanguage.options).some((o) => o.value === language)
    ? language
    : "en";
  selVoice.value = validVoice;
  selLanguage.value = validLang;
}

function syncSpeedUi(speed: number): void {
  const clamped = clampExtensionSpeed(speed);
  inpSpeed.value = String(clamped);
  rngSpeed.value = String(findNearestSpeedStopIndex(clamped));
}

function syncSettingsUi(settings: ExtensionSettings): void {
  selMode.value = settings.readingMode;
  selEngine.value = settings.ttsEngineId;
  populateEngineOptions(settings.ttsEngineId, settings.voice, settings.language);
  inpPause.value = String(settings.pauseMs);
  syncSpeedUi(settings.speed);
  chkStudent.checked = settings.useStudentOnnx;
  inpStudentModel.value = settings.studentModelId;
}

function setPillClass(el: HTMLSpanElement, state: string, mutedDefault = false): void {
  el.classList.remove("ready", "error", "muted");
  if (state === "ready") el.classList.add("ready");
  else if (state === "error") el.classList.add("error");
  else if (mutedDefault) el.classList.add("muted");
}

function formatHost(url: string): string {
  try {
    return new URL(url).hostname.replace(/^www\./i, "");
  } catch {
    return "";
  }
}

function renderSnapshot(snapshot: PlaybackSnapshot): void {
  pillTts.textContent = snapshot.ttsDetail || "TTS Idle";
  pillTts.title = pillTts.textContent;
  setPillClass(pillTts, snapshot.ttsState);

  pillStudent.textContent = snapshot.studentDetail || "Student Idle";
  pillStudent.title = pillStudent.textContent;
  setPillClass(pillStudent, snapshot.studentState, true);

  const hasSession = snapshot.totalSegments > 0;
  if (hasSession) {
    const num = snapshot.activeIndex >= 0 ? snapshot.activeIndex + 1 : 0;
    const stateSuffix = snapshot.playbackState === "loading" ? " · Loading…" : snapshot.playbackState === "paused" ? " · Paused" : "";
    npProgress.textContent = `${num} / ${snapshot.totalSegments} · ${snapshot.sourceMode ?? "page"}${stateSuffix}`;

    const host = formatHost(snapshot.tabUrl);
    const titleLabel = snapshot.title || host || "Active page";
    rtTitle.textContent = host && !titleLabel.includes(host) ? `${titleLabel} · ${host}` : titleLabel;
    rtTitle.title = snapshot.tabUrl ? `${titleLabel}\n${snapshot.tabUrl}` : titleLabel;

    rtDot.className = `status-dot ${snapshot.playbackState}`;
    readingTabBar.classList.remove("hidden", "paused");
    if (snapshot.playbackState === "paused") {
      readingTabBar.classList.add("paused");
      rtLabel.textContent = "Paused tab";
    } else if (snapshot.playbackState === "playing") {
      rtLabel.textContent = "Reading tab";
    } else if (snapshot.playbackState === "loading") {
      rtLabel.textContent = "Loading audio";
    } else {
      rtLabel.textContent = "Loaded tab";
    }

    const onSameTab = currentTab?.tabId !== null && currentTab?.tabId === snapshot.tabId;
    if (snapshot.tabId === null) {
      btnGotoTab.disabled = true;
      btnGotoTab.textContent = "No Tab";
    } else if (onSameTab) {
      btnGotoTab.disabled = true;
      btnGotoTab.textContent = "This Tab";
    } else {
      btnGotoTab.disabled = false;
      btnGotoTab.textContent = "Go to Tab ↗";
    }

    if (!currentTab?.isNativePdf && !currentTab?.hasSelection && !currentTab?.isRestricted) {
      btnRead.textContent = onSameTab ? "Restart Page" : "Read This Tab";
    }
  } else {
    readingTabBar.classList.add("hidden");
    npProgress.textContent = "Ready";
    if (!currentTab?.isNativePdf && !currentTab?.hasSelection && !currentTab?.isRestricted) {
      btnRead.textContent = "Read Article";
    }
  }

  btnPrev.disabled = !hasSession;
  btnRewind.disabled = !hasSession;
  btnPlayPause.disabled = !hasSession;
  btnNext.disabled = !hasSession;
  btnStop.disabled = !hasSession;

  npKind.textContent = snapshot.activeKind ?? "—";
  npSource.textContent =
    snapshot.activeRewriteSource === "student_onnx" && snapshot.activeStudentBackend
      ? `Student ONNX · ${snapshot.activeStudentBackend}`
      : (SOURCE_LABELS[snapshot.activeRewriteSource] ?? "Direct");
  if (snapshot.activeSpokenText) {
    npText.textContent = snapshot.activeSpokenText;
  } else if (snapshot.title) {
    npText.textContent = snapshot.title;
  }

  if (snapshot.activeRewriteSource === "fallback_js" && snapshot.activeFallbackReason) {
    fallbackReasonEl.textContent = snapshot.activeFallbackReason;
    btnOverrideStudent.disabled = !(snapshot.activeRawStudentText && snapshot.activeRawStudentText.trim());
    fallbackBox.classList.remove("hidden");
  } else {
    fallbackReasonEl.textContent = "";
    fallbackBox.classList.add("hidden");
  }

  if (snapshot.playbackState === "playing" || snapshot.playbackState === "loading") {
    btnPlayPause.textContent = "Pause";
    btnPlayPause.classList.add("primary");
  } else if (snapshot.playbackState === "paused") {
    btnPlayPause.textContent = "Resume";
    btnPlayPause.classList.add("primary");
  } else {
    btnPlayPause.textContent = "Play";
    btnPlayPause.classList.remove("primary");
  }

  if (snapshot.errorMessage) {
    npError.textContent = snapshot.errorMessage;
    npError.classList.remove("hidden");
  } else {
    npError.textContent = "";
    npError.classList.add("hidden");
  }
}

async function persistSettingsPatch(patch: Partial<ExtensionSettings>): Promise<void> {
  currentSettings = await saveSettings({ ...currentSettings, ...patch });
  const res = await sendBg({ type: "DOMVOX_UPDATE_SETTINGS", settings: currentSettings });
  if (res.snapshot) {
    renderSnapshot(res.snapshot as PlaybackSnapshot);
  }
}

async function init(): Promise<void> {
  currentSettings = await loadSettings();
  syncSettingsUi(currentSettings);

  const [stateRes, tabRes] = await Promise.all([
    sendBg({ type: "DOMVOX_GET_STATE" }),
    sendBg({ type: "DOMVOX_CHECK_TAB" }),
  ]);

  if (tabRes.tabInfo) {
    currentTab = tabRes.tabInfo as TabInspectionInfo;
    if (currentTab.isNativePdf) {
      pdfBanner.classList.remove("hidden");
      btnRead.textContent = "Open PDF in Reader";
    } else if (currentTab.hasSelection) {
      btnRead.textContent = "Read Selection";
    } else if (currentTab.isRestricted) {
      btnRead.disabled = true;
      btnRead.textContent = "Restricted Page";
    }
  }
  if (stateRes.snapshot) {
    renderSnapshot(stateRes.snapshot as PlaybackSnapshot);
  }

  btnGotoTab.addEventListener("click", () => {
    void sendBg({ type: "DOMVOX_FOCUS_READING_TAB" });
  });

  btnRead.addEventListener("click", async () => {
    npError.classList.add("hidden");
    if (currentTab?.isNativePdf && currentTab.url) {
      await sendBg({ type: "DOMVOX_OPEN_READER", pdfUrl: currentTab.url });
      return;
    }
    const res = await sendBg({ type: "DOMVOX_START_TAB_READ", mode: "auto" });
    if (res.ok === false && typeof res.error === "string") {
      npError.textContent = res.error;
      npError.classList.remove("hidden");
    } else if (res.snapshot) {
      renderSnapshot(res.snapshot as PlaybackSnapshot);
    }
  });

  btnOpenPdf.addEventListener("click", () => {
    void sendBg({ type: "DOMVOX_OPEN_READER", pdfUrl: currentTab?.url });
  });

  btnReader.addEventListener("click", () => {
    void sendBg({ type: "DOMVOX_OPEN_READER" });
  });

  btnPlayPause.addEventListener("click", async () => {
    const res = await sendBg({ type: "DOMVOX_PLAY_PAUSE" });
    if (res.snapshot) renderSnapshot(res.snapshot as PlaybackSnapshot);
  });

  btnPrev.addEventListener("click", async () => {
    const res = await sendBg({ type: "DOMVOX_PREV" });
    if (res.snapshot) renderSnapshot(res.snapshot as PlaybackSnapshot);
  });

  btnRewind.addEventListener("click", async () => {
    const res = await sendBg({ type: "DOMVOX_REWIND", seconds: 5 });
    if (res.snapshot) renderSnapshot(res.snapshot as PlaybackSnapshot);
  });

  btnNext.addEventListener("click", async () => {
    const res = await sendBg({ type: "DOMVOX_NEXT" });
    if (res.snapshot) renderSnapshot(res.snapshot as PlaybackSnapshot);
  });

  btnStop.addEventListener("click", async () => {
    const res = await sendBg({ type: "DOMVOX_STOP" });
    if (res.snapshot) renderSnapshot(res.snapshot as PlaybackSnapshot);
  });

  btnOverrideStudent.addEventListener("click", async () => {
    const res = await sendBg({ type: "DOMVOX_OVERRIDE_STUDENT" });
    if (res.snapshot) renderSnapshot(res.snapshot as PlaybackSnapshot);
  });

  btnRetryStudent.addEventListener("click", async () => {
    btnRetryStudent.disabled = true;
    try {
      const res = await sendBg({ type: "DOMVOX_RETRY_STUDENT" });
      if (res.snapshot) renderSnapshot(res.snapshot as PlaybackSnapshot);
    } finally {
      btnRetryStudent.disabled = false;
    }
  });

  selMode.addEventListener("change", () => {
    void persistSettingsPatch({
      readingMode: selMode.value === "summary" ? "summary" : "detailed",
    });
  });

  selEngine.addEventListener("change", () => {
    const nextEngine: TtsEngineId =
      selEngine.value === "supertonic-3-onnx" ? "supertonic-3-onnx" : "neutts-mini-1-wasm";
    const nextVoice = getDefaultVoiceForEngine(nextEngine, "en");
    populateEngineOptions(nextEngine, nextVoice, "en");
    void persistSettingsPatch({
      ttsEngineId: nextEngine,
      voice: nextVoice,
      language: "en",
    });
  });

  selVoice.addEventListener("change", () => {
    void persistSettingsPatch({ voice: selVoice.value });
  });

  selLanguage.addEventListener("change", () => {
    void persistSettingsPatch({ language: selLanguage.value });
  });

  inpPause.addEventListener("change", () => {
    const parsed = Number.parseInt(inpPause.value, 10);
    void persistSettingsPatch({ pauseMs: Number.isFinite(parsed) ? parsed : 260 });
  });

  rngSpeed.addEventListener("input", () => {
    const parsedIdx = Number.parseInt(rngSpeed.value, 10);
    const idx = Math.max(
      0,
      Math.min(SPEED_SNAP_STOPS.length - 1, Number.isFinite(parsedIdx) ? parsedIdx : 2),
    );
    const nextSpeed = SPEED_SNAP_STOPS[idx];
    inpSpeed.value = String(nextSpeed);
    void persistSettingsPatch({ speed: nextSpeed });
  });

  inpSpeed.addEventListener("change", () => {
    const raw = Number.parseFloat(inpSpeed.value);
    const nextSpeed = clampExtensionSpeed(Number.isFinite(raw) ? raw : currentSettings.speed);
    syncSpeedUi(nextSpeed);
    void persistSettingsPatch({ speed: nextSpeed });
  });

  chkStudent.addEventListener("change", () => {
    void persistSettingsPatch({ useStudentOnnx: chkStudent.checked });
  });

  btnLoadStudent.addEventListener("click", async () => {
    const modelId = inpStudentModel.value.trim();
    if (!modelId) return;
    btnLoadStudent.disabled = true;
    try {
      const res = await sendBg({ type: "DOMVOX_LOAD_STUDENT", modelId });
      if (res.snapshot) {
        const snap = res.snapshot as PlaybackSnapshot;
        renderSnapshot(snap);
        if (snap.studentState === "error") {
          npError.textContent = snap.studentDetail || "Student ONNX failed to load.";
          npError.classList.remove("hidden");
        }
      }
    } finally {
      btnLoadStudent.disabled = false;
    }
  });

  chrome.runtime.onMessage.addListener((msg: unknown) => {
    if (
      msg &&
      typeof msg === "object" &&
      (msg as { type?: string }).type === "DOMVOX_OFFSCREEN_SNAPSHOT"
    ) {
      const snap = (msg as { snapshot?: PlaybackSnapshot }).snapshot;
      if (snap) renderSnapshot(snap);
    }
  });
}

void init();
