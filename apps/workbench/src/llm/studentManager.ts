import type { ReadingMode, SegmentBlock } from "../../../../contracts/schema.ts";
import { checkStudentOutputGuardrail, type StudentGuardrailResult } from "./guardrail.ts";
import { STUDENT_QUANTIZATION, formatStudentUserPrompt, isStructuredRewriteKind } from "./prompt.ts";
import type {
  StudentMainToWorkerMessage,
  StudentProgressEvent,
  StudentRewriteDiagnostics,
  StudentWorkerToMainMessage,
} from "./protocol.ts";

export type StudentLoadState = "unloaded" | "loading" | "ready" | "error";
export type SegmentRewriteStatus = "idle" | "queued" | "rewriting" | "ready" | "fallback" | "error";

export interface CachedRewriteEntry {
  key: string;
  segmentId: string;
  spokenText: string;
  rawStudentText: string;
  usedFallback: boolean;
  guardrail: StudentGuardrailResult;
  latencyMs: number;
  inputTokens: number;
  outputTokens: number;
  backend: string;
  diagnostics?: StudentRewriteDiagnostics;
}

interface PendingRewriteJob {
  requestId: string;
  key: string;
  segment: SegmentBlock;
  readingMode: ReadingMode;
  baselineSpokenText: string;
  priority: "high" | "prefetch";
  resolve: (entry: CachedRewriteEntry) => void;
  reject: (error: Error) => void;
}

interface InFlightRpc {
  resolve: (msg: StudentWorkerToMainMessage) => void;
  reject: (error: Error) => void;
}

export interface StudentManagerCallbacks {
  onModelState?: (state: StudentLoadState, detail: string) => void;
  onProgress?: (event: StudentProgressEvent) => void;
  onSegmentStatus?: (
    segmentId: string,
    status: SegmentRewriteStatus,
    entry?: CachedRewriteEntry,
    error?: string,
  ) => void;
}

function simpleHash(text: string): string {
  let hash = 2166136261;
  for (let i = 0; i < text.length; i += 1) {
    hash ^= text.charCodeAt(i);
    hash = Math.imul(hash, 16777619);
  }
  return (hash >>> 0).toString(16);
}

export function buildRewriteCacheKey(
  modelId: string,
  segmentId: string,
  readingMode: ReadingMode,
  rawHtml: string,
): string {
  return `${modelId.trim()}|${segmentId}|${readingMode}|${simpleHash(rawHtml)}`;
}

export function computeStudentLookaheadIndices(
  currentIndex: number,
  segments: readonly SegmentBlock[],
  maxStructured = 2,
  windowSize = 6,
): number[] {
  if (segments.length === 0 || currentIndex < 0 || currentIndex >= segments.length) {
    return [];
  }
  const indices: number[] = [];
  const end = Math.min(segments.length, currentIndex + 1 + windowSize);
  for (let idx = currentIndex + 1; idx < end; idx += 1) {
    if (isStructuredRewriteKind(segments[idx].kind)) {
      indices.push(idx);
      if (indices.length >= maxStructured) break;
    }
  }
  return indices;
}

export class StudentOnnxManager {
  private worker: Worker | null = null;
  private modelId = "";
  private state: StudentLoadState = "unloaded";
  private backendLabel = "";
  private requestCounter = 0;

  private readonly cache = new Map<string, CachedRewriteEntry>();
  private readonly statuses = new Map<string, SegmentRewriteStatus>();
  private readonly errors = new Map<string, string>();
  private readonly inFlightByKey = new Map<string, Promise<CachedRewriteEntry>>();
  private readonly rpcRequests = new Map<string, InFlightRpc>();
  private readonly queue: PendingRewriteJob[] = [];
  private activeJob: PendingRewriteJob | null = null;
  private readonly callbacks: StudentManagerCallbacks;

  constructor(callbacks: StudentManagerCallbacks = {}) {
    this.callbacks = callbacks;
  }

  getModelId(): string {
    return this.modelId;
  }

  getState(): StudentLoadState {
    return this.state;
  }

  getBackendLabel(): string {
    return this.backendLabel;
  }

  getStatus(segmentId: string): SegmentRewriteStatus {
    return this.statuses.get(segmentId) ?? "idle";
  }

  getError(segmentId: string): string | undefined {
    return this.errors.get(segmentId);
  }

  getCachedEntry(
    segmentId: string,
    readingMode: ReadingMode,
    rawHtml: string,
  ): CachedRewriteEntry | null {
    if (!this.modelId) return null;
    const entry = this.cache.get(segmentId);
    if (!entry) return null;
    return entry.key === buildRewriteCacheKey(this.modelId, segmentId, readingMode, rawHtml)
      ? entry
      : null;
  }

  setModelId(nextModelId: string): void {
    const cleaned = nextModelId.trim();
    if (cleaned === this.modelId) return;
    this.abortPending("Student model changed.");
    this.worker?.terminate();
    this.worker = null;
    this.activeJob = null;
    this.clearCache();
    this.modelId = cleaned;
    this.backendLabel = "";
    this.setState("unloaded", cleaned ? "Student ONNX Idle" : "Student ONNX Unset");
  }

  private setState(state: StudentLoadState, detail: string): void {
    this.state = state;
    this.callbacks.onModelState?.(state, detail);
  }

  private nextRequestId(): string {
    this.requestCounter += 1;
    return `llm-${this.requestCounter}`;
  }

  private ensureWorker(): Worker {
    if (this.worker) return this.worker;
    const worker = new Worker(new URL("./student.worker.ts", import.meta.url), {
      type: "module",
    });

    worker.onmessage = (event: MessageEvent<StudentWorkerToMainMessage>) => {
      const msg = event.data;
      if (msg.type === "progress") {
        this.callbacks.onProgress?.(msg.event);
        if (this.state === "loading") {
          const pct =
            typeof msg.event.progress === "number" ? ` ${Math.round(msg.event.progress)}%` : "";
          const fileLabel = msg.event.file ? ` · ${msg.event.file.split("/").pop()}` : "";
          this.setState("loading", `Loading ${STUDENT_QUANTIZATION}${pct}${fileLabel}`.trim());
        }
        return;
      }

      if (msg.type === "ready") {
        this.backendLabel = msg.backend;
        this.setState("ready", `Student ONNX Ready · ${msg.backend}`);
        const pending = this.rpcRequests.get(msg.requestId);
        if (pending) {
          this.rpcRequests.delete(msg.requestId);
          pending.resolve(msg);
        }
        return;
      }

      if (msg.type === "rewritten") {
        this.backendLabel = msg.backend;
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
          this.setState("error", msg.message);
        }
      }
    };

    worker.onerror = (event) => {
      const message = event.message || "Student ONNX Web Worker crashed.";
      this.setState("error", message);
      for (const [reqId, pending] of this.rpcRequests.entries()) {
        this.rpcRequests.delete(reqId);
        pending.reject(new Error(message));
      }
    };

    this.worker = worker;
    return worker;
  }

  private postRpc(msg: StudentMainToWorkerMessage): Promise<StudentWorkerToMainMessage> {
    const worker = this.ensureWorker();
    return new Promise((resolve, reject) => {
      this.rpcRequests.set(msg.requestId, { resolve, reject });
      worker.postMessage(msg);
    });
  }

  async init(modelId?: string): Promise<void> {
    if (modelId !== undefined) {
      this.setModelId(modelId);
    }
    if (!this.modelId) {
      const err = new Error("Enter a Hugging Face model repo ID before loading Student ONNX.");
      this.setState("error", "Student ONNX Unset");
      throw err;
    }
    if (this.state === "ready") return;
    this.setState("loading", `Initializing Student ONNX ${STUDENT_QUANTIZATION}…`);
    try {
      await this.postRpc({
        type: "init",
        requestId: this.nextRequestId(),
        modelId: this.modelId,
      });
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      this.setState("error", message);
      throw err;
    }
  }

  rewriteSegment(
    segment: SegmentBlock,
    readingMode: ReadingMode,
    baselineSpokenText: string,
    priority: "high" | "prefetch" = "high",
    force = false,
  ): Promise<CachedRewriteEntry> {
    if (!this.modelId) {
      return Promise.reject(
        new Error("Enter a Hugging Face model repo ID before running Student ONNX."),
      );
    }
    const key = buildRewriteCacheKey(this.modelId, segment.segment_id, readingMode, segment.raw_html);
    if (force) {
      this.cache.delete(segment.segment_id);
    } else {
      const existing = this.cache.get(segment.segment_id);
      if (existing && existing.key === key) {
        const status: SegmentRewriteStatus = existing.usedFallback ? "fallback" : "ready";
        this.statuses.set(segment.segment_id, status);
        this.callbacks.onSegmentStatus?.(segment.segment_id, status, existing);
        return Promise.resolve(existing);
      }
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

    const promise = new Promise<CachedRewriteEntry>((resolve, reject) => {
      const job: PendingRewriteJob = {
        requestId: this.nextRequestId(),
        key,
        segment,
        readingMode,
        baselineSpokenText,
        priority,
        resolve,
        reject,
      };
      if (priority === "high") {
        const firstPrefetch = this.queue.findIndex((item) => item.priority === "prefetch");
        if (firstPrefetch === -1) this.queue.push(job);
        else this.queue.splice(firstPrefetch, 0, job);
      } else {
        this.queue.push(job);
      }
      this.statuses.set(segment.segment_id, "queued");
      this.errors.delete(segment.segment_id);
      this.callbacks.onSegmentStatus?.(segment.segment_id, "queued");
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
    this.statuses.set(job.segment.segment_id, "rewriting");
    this.callbacks.onSegmentStatus?.(job.segment.segment_id, "rewriting");
    if (this.state === "unloaded") {
      this.setState("loading", `Loading Student ONNX ${STUDENT_QUANTIZATION}…`);
    }

    const userPrompt = formatStudentUserPrompt(job.segment, job.readingMode);
    this.postRpc({
      type: "rewrite",
      requestId: job.requestId,
      segmentId: job.segment.segment_id,
      modelId: this.modelId,
      userPrompt,
      maxNewTokens: job.readingMode === "summary" ? 280 : 512,
    })
      .then((msg) => {
        if (msg.type !== "rewritten") {
          throw new Error("Unexpected worker response for rewrite request.");
        }
        const guardrail = checkStudentOutputGuardrail(
          job.segment.raw_html,
          msg.spokenText,
          job.readingMode,
          job.segment.kind,
        );
        console.info("[domvox student]", {
          segmentId: job.segment.segment_id,
          backend: msg.backend,
          latencyMs: msg.latencyMs,
          inputTokens: msg.inputTokens,
          outputTokens: msg.outputTokens,
          passed: guardrail.passed,
          reason: guardrail.reason,
          rawStudentText: msg.spokenText,
          diagnostics: msg.diagnostics,
        });
        const usedFallback = !guardrail.passed;
        const entry: CachedRewriteEntry = {
          key: job.key,
          segmentId: job.segment.segment_id,
          spokenText: usedFallback ? job.baselineSpokenText : msg.spokenText,
          rawStudentText: msg.spokenText,
          usedFallback,
          guardrail,
          latencyMs: msg.latencyMs,
          inputTokens: msg.inputTokens,
          outputTokens: msg.outputTokens,
          backend: msg.backend,
          diagnostics: msg.diagnostics,
        };
        if (this.state !== "ready") {
          this.setState("ready", `Student ONNX Ready · ${msg.backend}`);
        }
        this.cache.set(job.segment.segment_id, entry);
        const status: SegmentRewriteStatus = usedFallback ? "fallback" : "ready";
        this.statuses.set(job.segment.segment_id, status);
        this.errors.delete(job.segment.segment_id);
        this.callbacks.onSegmentStatus?.(job.segment.segment_id, status, entry);
        job.resolve(entry);
      })
      .catch((err) => {
        const message = err instanceof Error ? err.message : String(err);
        if (this.state === "loading") {
          this.setState("error", message);
        }
        this.statuses.set(job.segment.segment_id, "error");
        this.errors.set(job.segment.segment_id, message);
        this.callbacks.onSegmentStatus?.(job.segment.segment_id, "error", undefined, message);
        job.reject(err instanceof Error ? err : new Error(message));
      })
      .finally(() => {
        this.activeJob = null;
        this.pump();
      });
  }

  prefetchAhead(
    currentIndex: number,
    segments: readonly SegmentBlock[],
    readingMode: ReadingMode,
    baselineBySegId: ReadonlyMap<string, string>,
  ): void {
    if (!this.modelId) return;
    const indices = computeStudentLookaheadIndices(currentIndex, segments, 2, 6);
    for (const idx of indices) {
      const seg = segments[idx];
      if (!seg) continue;
      if (this.getCachedEntry(seg.segment_id, readingMode, seg.raw_html)) continue;
      const baseline = baselineBySegId.get(seg.segment_id) ?? seg.plain_text;
      void this.rewriteSegment(seg, readingMode, baseline, "prefetch").catch(() => {
        // Error badge is surfaced via onSegmentStatus.
      });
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
      job?.reject(new Error("Rewrite cache cleared."));
    }
    for (const segId of touched) {
      this.callbacks.onSegmentStatus?.(segId, "idle");
    }
  }

  private abortPending(reason: string): void {
    while (this.queue.length > 0) {
      const job = this.queue.shift();
      job?.reject(new Error(reason));
    }
    for (const [reqId, pending] of this.rpcRequests.entries()) {
      this.rpcRequests.delete(reqId);
      pending.reject(new Error(reason));
    }
  }

  dispose(): void {
    this.abortPending("Student ONNX manager disposed.");
    this.worker?.terminate();
    this.worker = null;
    this.activeJob = null;
    this.backendLabel = "";
    this.setState("unloaded", this.modelId ? "Student ONNX Idle" : "Student ONNX Unset");
  }
}
