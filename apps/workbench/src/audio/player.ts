import type { BlockKind } from "../../../../contracts/schema.ts";
import type { TtsManager, TtsSettings } from "../tts/ttsManager.ts";
import { computeLookaheadIndices } from "../tts/ttsManager.ts";
import { computeInterSegmentPauseMs } from "./wavEncoder.ts";

export type PlaybackState = "idle" | "loading" | "playing" | "paused";

export interface PlaybackQueueItem {
  segmentId: string;
  text: string;
  kind?: BlockKind;
}

export interface PlaybackControllerCallbacks {
  getItems: () => readonly PlaybackQueueItem[];
  getSettings: () => TtsSettings;
  prepareSegment?: (index: number, segmentId: string) => Promise<string | null>;
  canPrefetchItem?: (index: number, segmentId: string) => boolean;
  onStateChange: (state: PlaybackState, activeIndex: number, errorMessage?: string) => void;
  onActiveSegmentChange: (index: number, segmentId: string | null) => void;
  onListenedDurationChange?: (segmentId: string, totalMs: number) => void;
}

export class PlaybackQueueController {
  private readonly ttsManager: TtsManager;
  private readonly callbacks: PlaybackControllerCallbacks;

  private audioCtx: AudioContext | null = null;
  private activeSource: AudioBufferSourceNode | null = null;
  private activeBuffer: AudioBuffer | null = null;
  private gapTimer: ReturnType<typeof globalThis.setTimeout> | null = null;

  private state: PlaybackState = "idle";
  private activeIndex = -1;
  private pausedOffsetSec = 0;
  private segmentStartedAtCtxTime = 0;
  private playRunId = 0;
  private listenedMsBySegId = new Map<string, number>();

  constructor(ttsManager: TtsManager, callbacks: PlaybackControllerCallbacks) {
    this.ttsManager = ttsManager;
    this.callbacks = callbacks;
  }

  getState(): PlaybackState {
    return this.state;
  }

  getActiveIndex(): number {
    return this.activeIndex;
  }

  getListenedDurationMs(segmentId: string): number | null {
    const val = this.listenedMsBySegId.get(segmentId);
    return val !== undefined ? Math.round(val) : null;
  }

  resetTracking(): void {
    this.stop();
    this.activeIndex = -1;
    this.listenedMsBySegId.clear();
    this.callbacks.onActiveSegmentChange(-1, null);
  }

  private ensureAudioContext(): AudioContext {
    if (!this.audioCtx) {
      const AudioCtor =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      this.audioCtx = new AudioCtor();
    }
    return this.audioCtx;
  }

  private clearGapTimer(): void {
    if (this.gapTimer !== null) {
      globalThis.clearTimeout(this.gapTimer);
      this.gapTimer = null;
    }
  }

  private accumulateElapsed(segmentId: string | null, startSec: number): void {
    if (!segmentId || !this.audioCtx) return;
    const elapsedMs = Math.max(0, (this.audioCtx.currentTime - startSec) * 1000);
    if (elapsedMs > 0) {
      const next = (this.listenedMsBySegId.get(segmentId) ?? 0) + elapsedMs;
      this.listenedMsBySegId.set(segmentId, next);
      this.callbacks.onListenedDurationChange?.(segmentId, Math.round(next));
    }
  }

  private teardownSource(accumulate: boolean): void {
    this.clearGapTimer();
    if (this.activeSource) {
      const source = this.activeSource;
      source.onended = null;
      this.activeSource = null;
      const items = this.callbacks.getItems();
      const segId = items[this.activeIndex]?.segmentId ?? null;
      if (accumulate) {
        this.accumulateElapsed(segId, this.segmentStartedAtCtxTime);
      }
      try {
        source.stop();
      } catch {
        // Ignore InvalidStateError if source already ended.
      }
      try {
        source.disconnect();
      } catch {
        // Safe cleanup.
      }
    }
  }

  private setState(state: PlaybackState, errorMessage?: string): void {
    this.state = state;
    this.callbacks.onStateChange(state, this.activeIndex, errorMessage);
  }

  async play(targetIndex?: number): Promise<void> {
    const items = this.callbacks.getItems();
    if (items.length === 0) return;

    // Resume from paused offset on the same segment.
    if (
      targetIndex === undefined &&
      this.state === "paused" &&
      this.activeBuffer &&
      this.activeIndex >= 0 &&
      this.activeIndex < items.length
    ) {
      const runId = ++this.playRunId;
      const ctx = this.ensureAudioContext();
      if (ctx.state === "suspended") {
        await ctx.resume();
      }
      if (runId !== this.playRunId) return;
      this.startBufferSource(this.activeIndex, this.activeBuffer, this.pausedOffsetSec, runId);
      return;
    }

    const startIndex =
      targetIndex !== undefined
        ? Math.max(0, Math.min(items.length - 1, targetIndex))
        : this.activeIndex >= 0 && this.activeIndex < items.length
          ? this.activeIndex
          : 0;

    await this.playSegmentAt(startIndex);
  }

  private async playSegmentAt(index: number): Promise<void> {
    const items = this.callbacks.getItems();
    if (index < 0 || index >= items.length) {
      this.stop();
      return;
    }

    const runId = ++this.playRunId;
    this.teardownSource(true);
    this.activeBuffer = null;
    this.pausedOffsetSec = 0;
    this.activeIndex = index;

    const currentItem = items[index];
    this.callbacks.onActiveSegmentChange(index, currentItem.segmentId);
    this.setState("loading");

    const settings = this.callbacks.getSettings();
    const synthSettings = {
      engineId: settings.engineId,
      language: settings.language,
      voice: settings.voice,
      steps: settings.steps,
      speed: settings.speed,
    };

    const prefetchAllowed = (list: readonly PlaybackQueueItem[]): void => {
      const lookahead = computeLookaheadIndices(index, list.length, 2);
      for (const idx of lookahead) {
        if (this.callbacks.canPrefetchItem && !this.callbacks.canPrefetchItem(idx, list[idx].segmentId)) {
          continue;
        }
        const item = list[idx];
        if (!item) continue;
        if (this.ttsManager.getCachedEntry(item.segmentId, item.text, synthSettings)) continue;
        void this.ttsManager.synthesizeSegment(item.segmentId, item.text, synthSettings, "prefetch").catch(() => {
          // Error badge is surfaced via TtsManager callbacks.
        });
      }
    };

    try {
      let textToSpeak = currentItem.text;
      if (this.callbacks.prepareSegment) {
        const prepared = await this.callbacks.prepareSegment(index, currentItem.segmentId);
        if (runId !== this.playRunId) return;
        if (prepared !== null) {
          textToSpeak = prepared;
        }
      }

      prefetchAllowed(this.callbacks.getItems());

      const ctx = this.ensureAudioContext();
      if (ctx.state === "suspended") {
        await ctx.resume();
      }
      const entry = await this.ttsManager.synthesizeSegment(
        currentItem.segmentId,
        textToSpeak,
        synthSettings,
        "high",
      );
      if (runId !== this.playRunId) return;

      if (entry.pcm.length === 0) {
        this.scheduleNext(index, runId);
        return;
      }

      const audioBuffer = ctx.createBuffer(1, entry.pcm.length, entry.sampleRate);
      const copy = new Float32Array(entry.pcm);
      audioBuffer.copyToChannel(copy, 0);
      this.activeBuffer = audioBuffer;
      this.pausedOffsetSec = 0;

      // Ensure look-ahead stays primed right as playback begins.
      prefetchAllowed(this.callbacks.getItems());
      this.startBufferSource(index, audioBuffer, 0, runId);
    } catch (err) {
      if (runId !== this.playRunId) return;
      const message = err instanceof Error ? err.message : String(err);
      this.setState("idle", message);
    }
  }

  private startBufferSource(
    index: number,
    buffer: AudioBuffer,
    offsetSec: number,
    runId: number,
  ): void {
    const ctx = this.ensureAudioContext();
    const safeOffset = Math.max(0, Math.min(offsetSec, Math.max(0, buffer.duration - 0.01)));
    const source = ctx.createBufferSource();
    source.buffer = buffer;
    source.connect(ctx.destination);

    this.activeSource = source;
    this.segmentStartedAtCtxTime = ctx.currentTime;
    this.setState("playing");

    source.onended = () => {
      if (runId !== this.playRunId) return;
      const items = this.callbacks.getItems();
      const segId = items[index]?.segmentId ?? null;
      this.accumulateElapsed(segId, this.segmentStartedAtCtxTime);
      this.activeSource = null;
      this.pausedOffsetSec = 0;
      this.scheduleNext(index, runId);
    };

    source.start(0, safeOffset);
  }

  private scheduleNext(currentIndex: number, runId: number): void {
    const items = this.callbacks.getItems();
    const nextIndex = currentIndex + 1;
    if (nextIndex >= items.length) {
      this.activeBuffer = null;
      this.pausedOffsetSec = 0;
      this.setState("idle");
      return;
    }

    const pauseMs = computeInterSegmentPauseMs(
      items[currentIndex]?.kind,
      items[nextIndex]?.kind,
      this.callbacks.getSettings().pauseMs,
    );
    this.clearGapTimer();
    this.gapTimer = globalThis.setTimeout(() => {
      this.gapTimer = null;
      if (runId !== this.playRunId) return;
      void this.playSegmentAt(nextIndex);
    }, pauseMs);
  }

  pause(): void {
    if (this.state === "playing" && this.audioCtx && this.activeSource) {
      const elapsed = Math.max(0, this.audioCtx.currentTime - this.segmentStartedAtCtxTime);
      this.pausedOffsetSec += elapsed;
      this.playRunId += 1;
      this.teardownSource(true);
      this.setState("paused");
      return;
    }
    if (this.state === "loading") {
      this.playRunId += 1;
      this.clearGapTimer();
      this.setState("idle");
    }
  }

  stop(): void {
    this.playRunId += 1;
    this.teardownSource(true);
    this.activeBuffer = null;
    this.pausedOffsetSec = 0;
    this.setState("idle");
  }

  selectSegment(index: number, autoPlay = false): void {
    const items = this.callbacks.getItems();
    if (items.length === 0) return;
    const clamped = Math.max(0, Math.min(items.length - 1, index));
    if (autoPlay) {
      void this.playSegmentAt(clamped);
      return;
    }
    this.stop();
    this.activeIndex = clamped;
    this.callbacks.onActiveSegmentChange(clamped, items[clamped].segmentId);
    this.setState("idle");
  }

  prev(): void {
    const items = this.callbacks.getItems();
    if (items.length === 0) return;
    const target = this.activeIndex > 0 ? this.activeIndex - 1 : 0;
    const shouldPlay = this.state === "playing" || this.state === "loading";
    this.selectSegment(target, shouldPlay);
  }

  next(): void {
    const items = this.callbacks.getItems();
    if (items.length === 0) return;
    const target =
      this.activeIndex >= 0
        ? Math.min(items.length - 1, this.activeIndex + 1)
        : 0;
    const shouldPlay = this.state === "playing" || this.state === "loading";
    this.selectSegment(target, shouldPlay);
  }

  dispose(): void {
    this.stop();
    if (this.audioCtx) {
      void this.audioCtx.close().catch(() => {});
      this.audioCtx = null;
    }
  }
}
