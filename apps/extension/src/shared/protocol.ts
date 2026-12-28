import type { BlockKind, ReadingMode, SegmentBlock } from "../../../../contracts/schema.ts";
import type { PlaybackState } from "../../../workbench/src/audio/player.ts";
import type { StudentLoadState } from "../../../workbench/src/llm/studentManager.ts";
import type { TtsEngineId } from "../../../workbench/src/tts/adapter.ts";
import type { EngineLoadState } from "../../../workbench/src/tts/ttsManager.ts";

export type { EngineLoadState, TtsEngineId };

export type DocumentSourceMode =
  | "article"
  | "selection"
  | "element"
  | "markdown"
  | "pdfjs"
  | "native_pdf";

export type RewriteSource =
  | "student_onnx"
  | "fallback_js"
  | "baseline_js"
  | "rewriting"
  | "direct";

export interface ExtensionSettings {
  readingMode: ReadingMode;
  ttsEngineId: TtsEngineId;
  voice: string;
  language: string;
  steps: number;
  speed: number;
  pauseMs: number;
  useStudentOnnx: boolean;
  studentModelId: string;
}

export interface ExtractionStats {
  filteredNoiseNodes: number;
  structuredBlocks: number;
}

export interface ExtractedDocument {
  docId: string;
  title: string;
  url: string;
  sourceMode: DocumentSourceMode;
  segments: SegmentBlock[];
  baselineSpokenBySegId: Record<string, string>;
  startIndex: number;
  pdfUrl?: string;
  stats: ExtractionStats;
}

export interface PlaybackSnapshot {
  sessionId: string | null;
  tabId: number | null;
  tabUrl: string;
  title: string;
  sourceMode: DocumentSourceMode | null;
  readingMode: ReadingMode;
  playbackState: PlaybackState;
  activeIndex: number;
  activeSegmentId: string | null;
  totalSegments: number;
  activeKind: BlockKind | null;
  activeSpokenText: string;
  activeRewriteSource: RewriteSource;
  activeStudentBackend: string | null;
  activeFallbackReason: string | null;
  activeRawStudentText: string | null;
  ttsState: EngineLoadState;
  ttsDetail: string;
  studentState: StudentLoadState;
  studentDetail: string;
  errorMessage: string | null;
}

export type ExtractRequestMode =
  | "auto"
  | "article"
  | "selection"
  | "from_here"
  | "element";

export interface ContextClickHint {
  selectionText?: string;
  linkUrl?: string;
}

export type ContentScriptRequest =
  | { type: "DOMVOX_PING" }
  | { type: "DOMVOX_HAS_SELECTION" }
  | {
      type: "DOMVOX_EXTRACT";
      mode: ExtractRequestMode;
      readingMode: ReadingMode;
      contextHint?: ContextClickHint;
    }
  | { type: "DOMVOX_SNAPSHOT"; snapshot: PlaybackSnapshot }
  | { type: "DOMVOX_CLEAR_UI" };

export type BackgroundRequest =
  | { type: "DOMVOX_START_TAB_READ"; tabId?: number; mode?: ExtractRequestMode }
  | { type: "DOMVOX_START_DOC"; doc: ExtractedDocument; tabId?: number | null }
  | { type: "DOMVOX_PLAY_PAUSE" }
  | { type: "DOMVOX_REWIND"; seconds?: number }
  | { type: "DOMVOX_STOP" }
  | { type: "DOMVOX_NEXT" }
  | { type: "DOMVOX_PREV" }
  | { type: "DOMVOX_JUMP_TO"; segmentId: string }
  | { type: "DOMVOX_OVERRIDE_STUDENT" }
  | { type: "DOMVOX_RETRY_STUDENT" }
  | { type: "DOMVOX_FOCUS_READING_TAB" }
  | { type: "DOMVOX_SET_MODE"; readingMode: ReadingMode }
  | { type: "DOMVOX_UPDATE_SETTINGS"; settings: ExtensionSettings }
  | { type: "DOMVOX_LOAD_STUDENT"; modelId: string }
  | { type: "DOMVOX_GET_STATE" }
  | { type: "DOMVOX_OPEN_READER"; pdfUrl?: string }
  | { type: "DOMVOX_CHECK_TAB"; tabId?: number }
  | { type: "DOMVOX_OFFSCREEN_SNAPSHOT"; snapshot: PlaybackSnapshot }
  | { type: "DOMVOX_CONTENT_ACTION"; action: "play_pause" | "rewind" | "prev" | "next" | "stop" | "toggle_mode" | "jump"; segmentId?: string };

export type OffscreenCommand =
  | { target: "offscreen"; type: "OFFSCREEN_START"; sessionId: string; tabId: number | null; doc: ExtractedDocument; settings: ExtensionSettings }
  | { target: "offscreen"; type: "OFFSCREEN_PLAY_PAUSE" }
  | { target: "offscreen"; type: "OFFSCREEN_REWIND"; seconds?: number }
  | { target: "offscreen"; type: "OFFSCREEN_STOP" }
  | { target: "offscreen"; type: "OFFSCREEN_NEXT" }
  | { target: "offscreen"; type: "OFFSCREEN_PREV" }
  | { target: "offscreen"; type: "OFFSCREEN_JUMP_TO"; segmentId: string }
  | { target: "offscreen"; type: "OFFSCREEN_OVERRIDE_STUDENT" }
  | { target: "offscreen"; type: "OFFSCREEN_RETRY_STUDENT" }
  | { target: "offscreen"; type: "OFFSCREEN_UPDATE_SETTINGS"; settings: ExtensionSettings }
  | { target: "offscreen"; type: "OFFSCREEN_LOAD_STUDENT"; modelId: string; settings: ExtensionSettings }
  | { target: "offscreen"; type: "OFFSCREEN_GET_STATE" };

export interface TabInspectionInfo {
  tabId: number | null;
  url: string;
  title: string;
  isRestricted: boolean;
  isNativePdf: boolean;
  hasSelection: boolean;
}

export function createIdleSnapshot(
  readingMode: ReadingMode = "detailed",
): PlaybackSnapshot {
  return {
    sessionId: null,
    tabId: null,
    tabUrl: "",
    title: "",
    sourceMode: null,
    readingMode,
    playbackState: "idle",
    activeIndex: -1,
    activeSegmentId: null,
    totalSegments: 0,
    activeKind: null,
    activeSpokenText: "",
    activeRewriteSource: "direct",
    activeStudentBackend: null,
    activeFallbackReason: null,
    activeRawStudentText: null,
    ttsState: "unloaded",
    ttsDetail: "TTS Idle",
    studentState: "unloaded",
    studentDetail: "Student ONNX Idle",
    errorMessage: null,
  };
}
