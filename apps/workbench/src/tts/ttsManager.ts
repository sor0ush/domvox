import {
  DEFAULT_TTS_ENGINE_ID,
  NEUTTS_ENGINE_ID,
  NEUTTS_SAMPLE_RATE,
  SUPERTONIC_SAMPLE_RATE,
  clampDenoisingSteps,
  clampSpeed,
  type TtsEngineId,
  type TtsProgressEvent,
} from "./adapter.ts";
import type { MainToWorkerMessage, WorkerToMainMessage } from "./protocol.ts";

export interface TtsSettings {
  engineId?: TtsEngineId;
  language: string;
  voice: string;
  steps: number;
  speed: number;
  pauseMs: number;
}

export type SegmentAudioStatus = "idle" | "queued" | "synthesizing" | "ready" | "error";

export type EngineLoadState = "unloaded" | "loading" | "ready" | "error";

export interface CachedAudioEntry {
  key: string;
  segmentId: string;
  pcm: Float32Array;
  sampleRate: number;
  durationMs: number;
  latencyMs: number;
  engineId: string;
}

export interface SynthItem {
  segmentId: string;
  text: string;
}

interface PendingJob {
  requestId: string;
  key: string;
  segmentId: string;
  text: string;
  settings: Omit<TtsSettings, "pauseMs">;
  priority: "high" | "prefetch";
  resolve: (entry: CachedAudioEntry) => void;
  reject: (error: Error) => void;
}

interface InFlightRequest {
  segmentId?: string;
  resolve: (msg: WorkerToMainMessage) => void;
  reject: (error: Error) => void;
}

export interface TtsManagerCallbacks {
  onEngineState?: (state: EngineLoadState, detail: string) => void;
  onProgress?: (event: TtsProgressEvent) => void;
  onSegmentStatus?: (
    segmentId: string,
    status: SegmentAudioStatus,
    entry?: CachedAudioEntry,
    error?: string,
  ) => void;
}

export function buildSynthesisCacheKey(
  segmentId: string,
  text: string,
  settings: Omit<TtsSettings, "pauseMs">,
): string {
  const engineId = settings.engineId ?? DEFAULT_TTS_ENGINE_ID;
  const steps = clampDenoisingSteps(settings.steps);
  const speed = clampSpeed(settings.speed);
  return `${engineId}|${segmentId}|${settings.language}|${settings.voice}|s${steps}|v${speed}|${text.trim()}`;
}

export function computeLookaheadIndices(
  currentIndex: number,
  totalSegments: number,
  lookahead = 2,
): number[] {
  if (totalSegments <= 0 || currentIndex < 0 || currentIndex >= totalSegments) {
    return [];
  }
  const indices: number[] = [];
  for (let offset = 1; offset <= lookahead; offset += 1) {
    const idx = currentIndex + offset;
    if (idx < totalSegments) {
      indices.push(idx);
    }
  }
  return indices;
}

export class TtsManager {
  private worker: Worker | null = null;
  private activeEngineId: TtsEngineId = DEFAULT_TTS_ENGINE_ID;
  private engineState: EngineLoadState = "unloaded";
  private backendLabel = "";
  private requestCounter = 0;

  private readonly cache = new Map<string, CachedAudioEntry>();
  private readonly statuses = new Map<string, SegmentAudioStatus>();
  private readonly errors = new Map<string, string>();
  private readonly inFlightByKey = new Map<string, Promise<CachedAudioEntry>>();
  private readonly rpcRequests = new Map<string, InFlightRequest>();
  private readonly queue: PendingJob[] = [];
  private activeJob: PendingJob | null = null;
  private callbacks: TtsManagerCallbacks;

  constructor(callbacks: TtsManagerCallbacks = {}) {
    this.callbacks = callbacks;
  }

  getEngineState(): EngineLoadState {
    return this.engineState;
  }

  getActiveEngineId(): TtsEngineId {
    return this.activeEngineId;
  }

  private getEngineDisplayName(engineId: TtsEngineId = this.activeEngineId): string {
    return engineId === NEUTTS_ENGINE_ID ? "NeuTTS Mini 1" : "Supertonic-3";
  }

  private getDefaultSampleRate(engineId: TtsEngineId = this.activeEngineId): number {
    return engineId === NEUTTS_ENGINE_ID ? NEUTTS_SAMPLE_RATE : SUPERTONIC_SAMPLE_RATE;
  }

  setEngine(engineId: TtsEngineId): void {
    if (engineId === this.activeEngineId) return;
    while (this.queue.length > 0) {
      const job = this.queue.shift();
      job?.reject(new Error("TTS engine switched."));
    }
    for (const [reqId, pending] of this.rpcRequests.entries()) {
      this.rpcRequests.delete(reqId);
      pending.reject(new Error("TTS engine switched."));
    }
    this.worker?.terminate();
    this.worker = null;
    this.activeJob = null;
    this.clearCache();
    this.activeEngineId = engineId;
    this.backendLabel = "";
    this.setEngineState("unloaded", `${this.getEngineDisplayName(engineId)} Idle`);
  }

  getStatus(segmentId: string): SegmentAudioStatus {
    return this.statuses.get(segmentId) ?? "idle";
  }

  getError(segmentId: string): string | undefined {
    return this.errors.get(segmentId);
  }

  getCachedEntry(
    segmentId: string,
    text: string,
    settings: Omit<TtsSettings, "pauseMs">,
  ): CachedAudioEntry | null {
    const cached = this.cache.get(segmentId);
    if (!cached) return null;
    const expectedKey = buildSynthesisCacheKey(segmentId, text, settings);
    return cached.key === expectedKey ? cached : null;
  }

  getAnyCachedEntry(segmentId: string): CachedAudioEntry | null {
    return this.cache.get(segmentId) ?? null;
  }

  private ensureWorker(): Worker {
    if (this.worker) return this.worker;
    const worker =
      this.activeEngineId === NEUTTS_ENGINE_ID
        ? new Worker(new URL("./neutts.worker.ts", import.meta.url), {
            type: "module",
          })
        : new Worker(new URL("./supertonic.worker.ts", import.meta.url), {
            type: "module",
          });

    worker.onmessage = (event: MessageEvent<WorkerToMainMessage>) => {
      const msg = event.data;
      if (msg.type === "progress") {
        this.callbacks.onProgress?.(msg.event);
        const pct =
          typeof msg.event.progress === "number"
            ? `${Math.round(msg.event.progress)}%`
            : "";
        const fileLabel = msg.event.file ? ` · ${msg.event.file.split("/").pop()}` : "";
        this.setEngineState("loading", `Loading model ${pct}${fileLabel}`.trim());
        return;
      }

      if (msg.type === "ready") {
        if (msg.backend) {
          this.backendLabel = msg.backend;
        }
        const backendSuffix = this.backendLabel ? ` · ${this.backendLabel}` : "";
        this.setEngineState(
          "ready",
          `${this.getEngineDisplayName()} Ready${backendSuffix} (${msg.sampleRate || this.getDefaultSampleRate()} Hz)`,
        );
        const pending = this.rpcRequests.get(msg.requestId);
        if (pending) {
          this.rpcRequests.delete(msg.requestId);
          pending.resolve(msg);
        }
        return;
      }

      if (msg.type === "synthesized") {
        const pending = this.rpcRequests.get(msg.requestId);
        if (pending) {
          this.rpcRequests.delete(msg.requestId);
          pending.resolve(msg);
        }
        return;
      }

      if (msg.type === "error") {
        const pending = this.rpcRequests.get(msg.requestId);
        if (pending) {
          this.rpcRequests.delete(msg.requestId);
          pending.reject(new Error(msg.message));
        } else {
          this.setEngineState("error", msg.message);
        }
      }
    };

    worker.onerror = (event) => {
      const message = event.message || "TTS Web Worker crashed.";
      this.setEngineState("error", message);
      for (const [reqId, pending] of this.rpcRequests.entries()) {
        this.rpcRequests.delete(reqId);
        pending.reject(new Error(message));
      }
    };

    this.worker = worker;
    return worker;
  }

  private setEngineState(state: EngineLoadState, detail: string): void {
    this.engineState = state;
    this.callbacks.onEngineState?.(state, detail);
  }

  private nextRequestId(): string {
    this.requestCounter += 1;
    return `tts-${this.requestCounter}`;
  }

  private postRpc(msg: MainToWorkerMessage, segmentId?: string): Promise<WorkerToMainMessage> {
    const worker = this.ensureWorker();
    return new Promise((resolve, reject) => {
      this.rpcRequests.set(msg.requestId, { segmentId, resolve, reject });
      worker.postMessage(msg);
    });
  }

  async init(): Promise<void> {
    if (this.engineState === "ready") return;
    const label = this.activeEngineId === NEUTTS_ENGINE_ID ? "WASM" : "ONNX";
    this.setEngineState("loading", `Initializing ${this.getEngineDisplayName()} ${label}…`);
    try {
      await this.postRpc({ type: "init", requestId: this.nextRequestId() });
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      this.setEngineState("error", message);
      throw err;
    }
  }

  synthesizeSegment(
    segmentId: string,
    text: string,
    settings: Omit<TtsSettings, "pauseMs">,
    priority: "high" | "prefetch" = "high",
  ): Promise<CachedAudioEntry> {
    if (settings.engineId && settings.engineId !== this.activeEngineId) {
      this.setEngine(settings.engineId);
    }
    const trimmed = text.trim();
    const key = buildSynthesisCacheKey(segmentId, trimmed, settings);

    const existing = this.cache.get(segmentId);
    if (existing && existing.key === key) {
      this.statuses.set(segmentId, "ready");
      this.callbacks.onSegmentStatus?.(segmentId, "ready", existing);
      return Promise.resolve(existing);
    }

    const inFlight = this.inFlightByKey.get(key);
    if (inFlight) {
      if (priority === "high") {
        const idx = this.queue.findIndex((job) => job.key === key);
        if (idx > 0) {
          const [job] = this.queue.splice(idx, 1);
          job.priority = "high";
          this.queue.unshift(job);
        }
      }
      return inFlight;
    }

    if (!trimmed) {
      const emptyEntry: CachedAudioEntry = {
        key,
        segmentId,
        pcm: new Float32Array(0),
        sampleRate: this.getDefaultSampleRate(),
        durationMs: 0,
        latencyMs: 0,
        engineId: this.activeEngineId,
      };
      this.cache.set(segmentId, emptyEntry);
      this.statuses.set(segmentId, "ready");
      this.callbacks.onSegmentStatus?.(segmentId, "ready", emptyEntry);
      return Promise.resolve(emptyEntry);
    }

    const promise = new Promise<CachedAudioEntry>((resolve, reject) => {
      const job: PendingJob = {
        requestId: this.nextRequestId(),
        key,
        segmentId,
        text: trimmed,
        settings: {
          language: settings.language,
          voice: settings.voice,
          steps: clampDenoisingSteps(settings.steps),
          speed: clampSpeed(settings.speed),
        },
        priority,
        resolve,
        reject,
      };

      if (priority === "high") {
        const firstPrefetch = this.queue.findIndex((item) => item.priority === "prefetch");
        if (firstPrefetch === -1) {
          this.queue.push(job);
        } else {
          this.queue.splice(firstPrefetch, 0, job);
        }
      } else {
        this.queue.push(job);
      }

      this.statuses.set(segmentId, "queued");
      this.errors.delete(segmentId);
      this.callbacks.onSegmentStatus?.(segmentId, "queued");
      this.pump();
    });

    this.inFlightByKey.set(key, promise);
    promise.finally(() => {
      this.inFlightByKey.delete(key);
    });
    return promise;
  }

  private pump(): void {
    if (this.activeJob || this.queue.length === 0) return;
    const job = this.queue.shift();
    if (!job) return;

    this.activeJob = job;
    this.statuses.set(job.segmentId, "synthesizing");
    this.callbacks.onSegmentStatus?.(job.segmentId, "synthesizing");

    if (this.engineState === "unloaded") {
      const label = this.activeEngineId === NEUTTS_ENGINE_ID ? "WASM" : "ONNX";
      this.setEngineState("loading", `Loading ${this.getEngineDisplayName()} ${label}…`);
    }

    this.postRpc(
      {
        type: "synthesize",
        requestId: job.requestId,
        segmentId: job.segmentId,
        text: job.text,
        language: job.settings.language,
        voice: job.settings.voice,
        steps: job.settings.steps,
        speed: job.settings.speed,
      },
      job.segmentId,
    )
      .then((msg) => {
        if (msg.type !== "synthesized") {
          throw new Error("Unexpected worker response for synthesize request.");
        }
        const entry: CachedAudioEntry = {
          key: job.key,
          segmentId: job.segmentId,
          pcm: msg.pcm,
          sampleRate: msg.sampleRate || this.getDefaultSampleRate(),
          durationMs: msg.durationMs,
          latencyMs: msg.latencyMs,
          engineId: msg.engineId,
        };
        if (this.engineState !== "ready") {
          const backendSuffix = this.backendLabel ? ` · ${this.backendLabel}` : "";
          this.setEngineState(
            "ready",
            `${this.getEngineDisplayName()} Ready${backendSuffix} (${entry.sampleRate} Hz)`,
          );
        }
        this.cache.set(job.segmentId, entry);
        this.statuses.set(job.segmentId, "ready");
        this.errors.delete(job.segmentId);
        this.callbacks.onSegmentStatus?.(job.segmentId, "ready", entry);
        job.resolve(entry);
      })
      .catch((err) => {
        const message = err instanceof Error ? err.message : String(err);
        this.statuses.set(job.segmentId, "error");
        this.errors.set(job.segmentId, message);
        this.callbacks.onSegmentStatus?.(job.segmentId, "error", undefined, message);
        job.reject(err instanceof Error ? err : new Error(message));
      })
      .finally(() => {
        this.activeJob = null;
        this.pump();
      });
  }

  prefetchAhead(
    currentIndex: number,
    items: readonly SynthItem[],
    settings: Omit<TtsSettings, "pauseMs">,
  ): void {
    const lookahead = computeLookaheadIndices(currentIndex, items.length, 2);
    for (const idx of lookahead) {
      const item = items[idx];
      if (!item) continue;
      if (this.getCachedEntry(item.segmentId, item.text, settings)) continue;
      void this.synthesizeSegment(item.segmentId, item.text, settings, "prefetch").catch(() => {
        // Error state is already recorded on the segment badge.
      });
    }
  }

  cancelPending(keepSegmentId?: string): void {
    for (let i = this.queue.length - 1; i >= 0; i -= 1) {
      const item = this.queue[i];
      if (keepSegmentId && item.segmentId === keepSegmentId) {
        continue;
      }
      this.queue.splice(i, 1);
      if (this.statuses.get(item.segmentId) === "queued") {
        this.statuses.set(item.segmentId, "idle");
        this.callbacks.onSegmentStatus?.(item.segmentId, "idle");
      }
      item.reject(new Error("Synthesis cancelled."));
    }
  }

  invalidateSegment(segmentId: string): void {
    this.cache.delete(segmentId);
    this.errors.delete(segmentId);
    this.statuses.set(segmentId, "idle");
    this.callbacks.onSegmentStatus?.(segmentId, "idle");
    for (let i = this.queue.length - 1; i >= 0; i -= 1) {
      if (this.queue[i].segmentId === segmentId) {
        const [removed] = this.queue.splice(i, 1);
        removed.reject(new Error("Segment invalidated by edit."));
      }
    }
  }

  clearCache(): void {
    const touched = new Set<string>([
      ...this.cache.keys(),
      ...this.statuses.keys(),
      ...this.errors.keys(),
    ]);
    this.cache.clear();
    this.statuses.clear();
    this.errors.clear();
    while (this.queue.length > 0) {
      const job = this.queue.shift();
      job?.reject(new Error("Cache cleared."));
    }
    for (const segmentId of touched) {
      this.callbacks.onSegmentStatus?.(segmentId, "idle");
    }
  }

  dispose(): void {
    while (this.queue.length > 0) {
      const job = this.queue.shift();
      job?.reject(new Error("TTS manager disposed."));
    }
    for (const [reqId, pending] of this.rpcRequests.entries()) {
      this.rpcRequests.delete(reqId);
      pending.reject(new Error("TTS manager disposed."));
    }
    this.worker?.terminate();
    this.worker = null;
    this.activeJob = null;
    this.backendLabel = "";
    this.setEngineState("unloaded", `${this.getEngineDisplayName()} Idle`);
  }
}
