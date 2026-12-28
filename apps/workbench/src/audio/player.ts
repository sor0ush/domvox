import type { BlockKind } from "../../../../contracts/schema.ts";
import { NEUTTS_ENGINE_ID, clampSpeed, clampSupertonicSpeed } from "../tts/adapter.ts";
import type { TtsManager, TtsSettings } from "../tts/ttsManager.ts";
import { computeLookaheadIndices } from "../tts/ttsManager.ts";
import { computeInterSegmentPauseMs, encodeWav16BitMono } from "./wavEncoder.ts";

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
  private activeAudioEl: HTMLAudioElement | null = null;
  private activeAudioUrl: string | null = null;
  private activeEntry: { pcm: Float32Array; sampleRate: number } | null = null;
  private gapTimer: ReturnType<typeof globalThis.setTimeout> | null = null;

  private state: PlaybackState = "idle";
  private activeIndex = -1;
  private pausedOffsetSec = 0;
  private segmentStartedAtCtxTime = 0;
  private activePlaybackRate = 1;
  private playRunId = 0;
  private listenedMsBySegId = new Map<string, number>();

  private getEffectivePlaybackRate(): number {
    const settings = this.callbacks.getSettings();
    const target = clampSpeed(settings.speed);
    const engineId = settings.engineId ?? NEUTTS_ENGINE_ID;
    if (engineId === NEUTTS_ENGINE_ID) {
      return target;
    }
    const synthRate = clampSupertonicSpeed(target);
    return Math.max(0.5, Math.min(2, target / synthRate));
  }

  applyLivePlaybackRate(): void {
    const nextRate = this.getEffectivePlaybackRate();
    if (this.activeAudioEl) {
      this.activeAudioEl.playbackRate = nextRate;
      this.activePlaybackRate = nextRate;
      return;
    }
    if (this.activeSource && this.audioCtx) {
      const elapsed =
        this.state === "playing"
          ? Math.max(0, this.audioCtx.currentTime - this.segmentStartedAtCtxTime)
          : 0;
      const offsetSec = this.pausedOffsetSec + elapsed * this.activePlaybackRate;
      // Switch smoothly to pitch-preserved HTMLAudioElement if leaving 1x speed.
      if (
        this.state === "playing" &&
        this.activeEntry &&
        Math.abs(nextRate - 1) > 0.005 &&
        typeof Audio !== "undefined"
      ) {
        const runId = ++this.playRunId;
        this.teardownSource(true);
        this.pausedOffsetSec = offsetSec;
        void this.startHtmlAudioFallback(
          this.activeIndex,
          this.activeEntry.pcm,
          this.activeEntry.sampleRate,
          offsetSec,
          runId,
        );
        return;
      }
      if (this.state === "playing") {
        this.pausedOffsetSec = offsetSec;
        this.segmentStartedAtCtxTime = this.audioCtx.currentTime;
      }
      this.activePlaybackRate = nextRate;
      this.activeSource.playbackRate.setValueAtTime(nextRate, this.audioCtx.currentTime);
    }
  }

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

  private revokeActiveAudioUrl(): void {
    if (this.activeAudioUrl) {
      try {
        URL.revokeObjectURL(this.activeAudioUrl);
      } catch {
        // Ignore URL cleanup errors.
      }
      this.activeAudioUrl = null;
    }
  }

  private async resumeContextWithTimeout(ctx: AudioContext, timeoutMs = 1200): Promise<boolean> {
    if (ctx.state === "running") return true;
    try {
      await Promise.race([
        ctx.resume(),
        new Promise<void>((resolve) => {
          globalThis.setTimeout(resolve, timeoutMs);
        }),
      ]);
    } catch {
      return false;
    }
    return (ctx as { state: AudioContextState }).state === "running";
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
    if (this.activeAudioEl) {
      const audioEl = this.activeAudioEl;
      audioEl.onended = null;
      audioEl.onerror = null;
      this.activeAudioEl = null;
      if (accumulate && Number.isFinite(audioEl.currentTime) && audioEl.currentTime > 0) {
        const items = this.callbacks.getItems();
        const segId = items[this.activeIndex]?.segmentId ?? null;
        if (segId) {
          const prevMs = this.listenedMsBySegId.get(segId) ?? 0;
          const nextMs = prevMs + Math.max(0, audioEl.currentTime * 1000);
          this.listenedMsBySegId.set(segId, nextMs);
          this.callbacks.onListenedDurationChange?.(segId, Math.round(nextMs));
        }
      }
      try {
        audioEl.pause();
      } catch {
        // Safe cleanup.
      }
    }
    this.revokeActiveAudioUrl();
  }

  private setState(state: PlaybackState, errorMessage?: string): void {
    this.state = state;
    this.callbacks.onStateChange(state, this.activeIndex, errorMessage);
  }

  async play(targetIndex?: number): Promise<void> {
    const items = this.callbacks.getItems();
    if (items.length === 0) return;

    // Resume from paused offset on the same segment (or replay segment if paused while loading/in gap).
    if (
      targetIndex === undefined &&
      this.state === "paused" &&
      this.activeIndex >= 0 &&
      this.activeIndex < items.length
    ) {
      if (this.activeBuffer || this.activeEntry) {
        const runId = ++this.playRunId;
        const ctx = this.ensureAudioContext();
        const isRunning = await this.resumeContextWithTimeout(ctx);
        if (runId !== this.playRunId) return;
        const playbackRate = this.getEffectivePlaybackRate();
        const useHtmlPitchPreserved =
          Math.abs(playbackRate - 1) > 0.005 && typeof Audio !== "undefined";
        if (isRunning && this.activeBuffer && !useHtmlPitchPreserved) {
          this.startBufferSource(this.activeIndex, this.activeBuffer, this.pausedOffsetSec, runId);
        } else if (this.activeEntry) {
          await this.startHtmlAudioFallback(
            this.activeIndex,
            this.activeEntry.pcm,
            this.activeEntry.sampleRate,
            this.pausedOffsetSec,
            runId,
          );
        }
        return;
      }
      await this.playSegmentAt(this.activeIndex);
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
    this.activeEntry = null;
    this.pausedOffsetSec = 0;
    this.activeIndex = index;

    const currentItem = items[index];
    this.ttsManager.cancelPending(currentItem.segmentId);
    this.callbacks.onActiveSegmentChange(index, currentItem.segmentId);
    this.setState("loading");

    const settings = this.callbacks.getSettings();
    const synthSettings = {
      engineId: settings.engineId,
      language: settings.language,
      voice: settings.voice,
      steps: settings.steps,
      speed:
        (settings.engineId ?? NEUTTS_ENGINE_ID) === NEUTTS_ENGINE_ID
          ? 1
          : clampSupertonicSpeed(settings.speed),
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

      this.activeEntry = { pcm: entry.pcm, sampleRate: entry.sampleRate };
      const ctx = this.ensureAudioContext();
      const isRunning = await this.resumeContextWithTimeout(ctx);
      if (runId !== this.playRunId) return;

      // Ensure look-ahead stays primed right as playback begins.
      prefetchAllowed(this.callbacks.getItems());

      const playbackRate = this.getEffectivePlaybackRate();
      // For pitch-preserved time-stretching (speed !== 1), prefer HTMLAudioElement
      // whose preservesPitch keeps voice pitch natural across 0.5x–2x.
      const useHtmlPitchPreserved =
        Math.abs(playbackRate - 1) > 0.005 && typeof Audio !== "undefined";

      if (isRunning && !useHtmlPitchPreserved) {
        const audioBuffer = ctx.createBuffer(1, entry.pcm.length, entry.sampleRate);
        const copy = new Float32Array(entry.pcm);
        audioBuffer.copyToChannel(copy, 0);
        this.activeBuffer = audioBuffer;
        this.pausedOffsetSec = 0;
        this.startBufferSource(index, audioBuffer, 0, runId);
      } else {
        this.activeBuffer = null;
        this.pausedOffsetSec = 0;
        await this.startHtmlAudioFallback(index, entry.pcm, entry.sampleRate, 0, runId);
      }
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
    const rate = this.getEffectivePlaybackRate();
    const source = ctx.createBufferSource();
    source.buffer = buffer;
    source.playbackRate.value = rate;
    source.connect(ctx.destination);

    this.activeSource = source;
    this.activePlaybackRate = rate;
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

  private async startHtmlAudioFallback(
    index: number,
    pcm: Float32Array,
    sampleRate: number,
    offsetSec: number,
    runId: number,
  ): Promise<void> {
    const wavBytes = encodeWav16BitMono(pcm, sampleRate);
    const blob = new Blob([wavBytes], { type: "audio/wav" });
    const url = URL.createObjectURL(blob);
    const rate = this.getEffectivePlaybackRate();
    const audioEl = new Audio(url);
    audioEl.preload = "auto";
    audioEl.playbackRate = rate;
    if ("preservesPitch" in audioEl) {
      (audioEl as HTMLAudioElement & { preservesPitch: boolean }).preservesPitch = true;
    }
    if (offsetSec > 0) {
      audioEl.currentTime = offsetSec;
    }

    this.activeAudioEl = audioEl;
    this.activeAudioUrl = url;
    this.activePlaybackRate = rate;

    audioEl.onended = () => {
      if (runId !== this.playRunId) return;
      const items = this.callbacks.getItems();
      const segId = items[index]?.segmentId ?? null;
      if (segId && Number.isFinite(audioEl.duration) && audioEl.duration > 0) {
        const nextMs = (this.listenedMsBySegId.get(segId) ?? 0) + audioEl.duration * 1000;
        this.listenedMsBySegId.set(segId, nextMs);
        this.callbacks.onListenedDurationChange?.(segId, Math.round(nextMs));
      }
      this.activeAudioEl = null;
      this.revokeActiveAudioUrl();
      this.pausedOffsetSec = 0;
      this.scheduleNext(index, runId);
    };

    audioEl.onerror = () => {
      if (runId !== this.playRunId) return;
      this.activeAudioEl = null;
      this.revokeActiveAudioUrl();
      this.setState("idle", "HTMLAudioElement fallback failed to play synthesized audio.");
    };

    try {
      await audioEl.play();
      if (runId !== this.playRunId) {
        audioEl.pause();
        this.revokeActiveAudioUrl();
        return;
      }
      this.setState("playing");
    } catch (err) {
      if (runId !== this.playRunId) return;
      this.activeAudioEl = null;
      this.revokeActiveAudioUrl();
      const message = err instanceof Error ? err.message : String(err);
      this.setState("idle", message);
    }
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
      this.pausedOffsetSec += elapsed * this.activePlaybackRate;
      this.playRunId += 1;
      this.teardownSource(true);
      this.setState("paused");
      return;
    }
    if (this.state === "playing" && this.activeAudioEl) {
      this.pausedOffsetSec = Math.max(0, this.activeAudioEl.currentTime || 0);
      this.playRunId += 1;
      this.teardownSource(true);
      this.setState("paused");
      return;
    }
    if (this.state === "playing") {
      // Paused during inter-segment gapTimer.
      this.playRunId += 1;
      this.clearGapTimer();
      this.ttsManager.cancelPending();
      this.setState("paused");
      return;
    }
    if (this.state === "loading") {
      this.playRunId += 1;
      this.clearGapTimer();
      this.ttsManager.cancelPending();
      this.setState(this.activeIndex >= 0 ? "paused" : "idle");
    }
  }

  rewind(seconds = 5): void {
    const items = this.callbacks.getItems();
    if (items.length === 0 || this.activeIndex < 0) return;

    let currentOffsetSec = this.pausedOffsetSec;
    if (this.state === "playing" && this.audioCtx && this.activeSource) {
      currentOffsetSec =
        this.pausedOffsetSec +
        Math.max(0, this.audioCtx.currentTime - this.segmentStartedAtCtxTime) * this.activePlaybackRate;
    } else if (this.activeAudioEl && Number.isFinite(this.activeAudioEl.currentTime)) {
      currentOffsetSec = Math.max(0, this.activeAudioEl.currentTime);
    }

    if (currentOffsetSec <= 1.5 && this.activeIndex > 0) {
      const shouldPlay = this.state === "playing" || this.state === "loading";
      this.selectSegment(this.activeIndex - 1, shouldPlay);
      return;
    }

    const targetSec = Math.max(0, currentOffsetSec - seconds);
    if (this.state === "playing") {
      const runId = ++this.playRunId;
      this.teardownSource(true);
      this.pausedOffsetSec = targetSec;
      const playbackRate = this.getEffectivePlaybackRate();
      const useHtmlPitchPreserved =
        Math.abs(playbackRate - 1) > 0.005 && typeof Audio !== "undefined";
      if (this.activeBuffer && this.audioCtx && this.audioCtx.state === "running" && !useHtmlPitchPreserved) {
        this.startBufferSource(this.activeIndex, this.activeBuffer, targetSec, runId);
      } else if (this.activeEntry) {
        void this.startHtmlAudioFallback(
          this.activeIndex,
          this.activeEntry.pcm,
          this.activeEntry.sampleRate,
          targetSec,
          runId,
        );
      } else {
        void this.playSegmentAt(this.activeIndex);
      }
      return;
    }

    this.pausedOffsetSec = targetSec;
    if (this.activeAudioEl) {
      try {
        this.activeAudioEl.currentTime = targetSec;
      } catch {
        // Ignore seek errors on inactive audio element.
      }
    }
  }

  stop(): void {
    this.playRunId += 1;
    this.ttsManager.cancelPending();
    this.teardownSource(true);
    this.activeBuffer = null;
    this.activeEntry = null;
    this.pausedOffsetSec = 0;
    this.setState("idle");
  }

  selectSegment(index: number, autoPlay = false): void {
    const items = this.callbacks.getItems();
    if (items.length === 0) return;
    const clamped = Math.max(0, Math.min(items.length - 1, index));
    this.ttsManager.cancelPending(items[clamped].segmentId);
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
