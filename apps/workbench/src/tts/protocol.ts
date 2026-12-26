import type {
  SupertonicLanguage,
  SupertonicVoice,
  TtsProgressEvent,
} from "./adapter.ts";

export type MainToWorkerMessage =
  | { type: "init"; requestId: string }
  | {
      type: "synthesize";
      requestId: string;
      segmentId: string;
      text: string;
      language: SupertonicLanguage;
      voice: SupertonicVoice;
      steps: number;
      speed: number;
    }
  | { type: "dispose"; requestId: string };

export type WorkerToMainMessage =
  | { type: "progress"; event: TtsProgressEvent }
  | { type: "ready"; requestId: string; engineId: string; sampleRate: number; backend?: string }
  | {
      type: "synthesized";
      requestId: string;
      segmentId: string;
      pcm: Float32Array;
      sampleRate: number;
      durationMs: number;
      latencyMs: number;
      engineId: string;
    }
  | { type: "error"; requestId: string; segmentId?: string; message: string };
