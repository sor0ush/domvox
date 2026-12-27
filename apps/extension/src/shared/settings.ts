import { DEFAULT_STUDENT_MODEL_ID } from "../../../workbench/src/llm/prompt.ts";
import {
  DEFAULT_TTS_ENGINE_ID,
  getDefaultVoiceForEngine,
  type TtsEngineId,
} from "../../../workbench/src/tts/adapter.ts";
import type { ExtensionSettings } from "./protocol.ts";

export const SETTINGS_STORAGE_KEY = "domvox.ext.settings.v1";

export function createDefaultSettings(): ExtensionSettings {
  return {
    readingMode: "detailed",
    ttsEngineId: DEFAULT_TTS_ENGINE_ID,
    voice: getDefaultVoiceForEngine(DEFAULT_TTS_ENGINE_ID, "en"),
    language: "en",
    steps: 5,
    speed: 1.05,
    pauseMs: 260,
    useStudentOnnx: true,
    studentModelId: DEFAULT_STUDENT_MODEL_ID,
  };
}

function normalizeEngineId(value: unknown): TtsEngineId {
  return value === "supertonic-3-onnx" ? "supertonic-3-onnx" : "neutts-mini-1-wasm";
}

export function normalizeSettings(raw: unknown): ExtensionSettings {
  const defaults = createDefaultSettings();
  if (!raw || typeof raw !== "object") return defaults;
  const rec = raw as Record<string, unknown>;
  const ttsEngineId = normalizeEngineId(rec.ttsEngineId);
  const language =
    typeof rec.language === "string" && rec.language.trim() ? rec.language.trim() : "en";
  return {
    readingMode: rec.readingMode === "summary" ? "summary" : "detailed",
    ttsEngineId,
    voice:
      typeof rec.voice === "string" && rec.voice.trim()
        ? rec.voice.trim()
        : getDefaultVoiceForEngine(ttsEngineId, language),
    language,
    steps:
      typeof rec.steps === "number" && Number.isFinite(rec.steps)
        ? Math.max(2, Math.min(10, Math.round(rec.steps)))
        : defaults.steps,
    speed:
      typeof rec.speed === "number" && Number.isFinite(rec.speed)
        ? Math.max(0.7, Math.min(1.5, Number(rec.speed.toFixed(2))))
        : defaults.speed,
    pauseMs:
      typeof rec.pauseMs === "number" && Number.isFinite(rec.pauseMs)
        ? Math.max(0, Math.min(1500, Math.round(rec.pauseMs)))
        : defaults.pauseMs,
    useStudentOnnx: typeof rec.useStudentOnnx === "boolean" ? rec.useStudentOnnx : true,
    studentModelId:
      typeof rec.studentModelId === "string" && rec.studentModelId.trim()
        ? rec.studentModelId.trim()
        : DEFAULT_STUDENT_MODEL_ID,
  };
}

export async function loadSettings(): Promise<ExtensionSettings> {
  if (typeof chrome === "undefined" || !chrome.storage?.local) {
    return createDefaultSettings();
  }
  const stored = await chrome.storage.local.get(SETTINGS_STORAGE_KEY);
  return normalizeSettings(stored[SETTINGS_STORAGE_KEY]);
}

export async function saveSettings(settings: ExtensionSettings): Promise<ExtensionSettings> {
  const normalized = normalizeSettings(settings);
  if (typeof chrome !== "undefined" && chrome.storage?.local) {
    await chrome.storage.local.set({ [SETTINGS_STORAGE_KEY]: normalized });
  }
  return normalized;
}
