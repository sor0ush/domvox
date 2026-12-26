import type { BlockKind } from "../../../../contracts/schema.ts";

export const DEFAULT_WAV_SAMPLE_RATE = 44100;
export const DEFAULT_BASE_PAUSE_MS = 350;

const PAUSE_BEFORE_MS: Readonly<Record<BlockKind, number>> = {
  heading: 750,
  prose: 450,
  table: 500,
  math: 500,
  code: 500,
  list: 350,
  caption: 350,
};

const PAUSE_AFTER_MS: Readonly<Record<BlockKind, number>> = {
  heading: 450,
  prose: 450,
  table: 500,
  math: 500,
  code: 500,
  list: 350,
  caption: 350,
};

/**
 * Deterministic Track-1 structural pause policy (TTS-agnostic zero-PCM gap).
 * Scales proportionally to the user's base `pauseMs` setting (0 disables pauses)
 * and keeps live playback identical to merged WAV exports.
 */
export function computeInterSegmentPauseMs(
  prevKind: BlockKind | undefined,
  nextKind: BlockKind | undefined,
  basePauseMs: number,
): number {
  const safeBase = Number.isFinite(basePauseMs) ? Math.max(0, basePauseMs) : DEFAULT_BASE_PAUSE_MS;
  if (safeBase === 0) return 0;
  if (!prevKind && !nextKind) return Math.round(safeBase);

  const afterMs = prevKind ? PAUSE_AFTER_MS[prevKind] : DEFAULT_BASE_PAUSE_MS;
  const beforeMs = nextKind ? PAUSE_BEFORE_MS[nextKind] : DEFAULT_BASE_PAUSE_MS;
  const structuralMs = Math.max(afterMs, beforeMs);
  return Math.round(structuralMs * (safeBase / DEFAULT_BASE_PAUSE_MS));
}

export function mergePcmBuffers(
  buffers: readonly Float32Array[],
  pauseMs: number | readonly number[],
  sampleRate: number = DEFAULT_WAV_SAMPLE_RATE,
): Float32Array {
  const nonEmpty: Float32Array[] = [];
  const gapDurationsMs: number[] = [];

  for (let i = 0; i < buffers.length; i += 1) {
    const buf = buffers[i];
    if (buf.length === 0) continue;
    if (nonEmpty.length > 0) {
      const gapMs = Array.isArray(pauseMs)
        ? (pauseMs[i - 1] ?? pauseMs[pauseMs.length - 1] ?? 0)
        : (pauseMs as number);
      gapDurationsMs.push(Math.max(0, gapMs));
    }
    nonEmpty.push(buf);
  }

  if (nonEmpty.length === 0) {
    return new Float32Array(0);
  }

  const silenceSampleCounts = gapDurationsMs.map((ms) =>
    Math.max(0, Math.round((ms / 1000) * sampleRate)),
  );
  let totalSamples = 0;
  for (let i = 0; i < nonEmpty.length; i += 1) {
    totalSamples += nonEmpty[i].length;
    if (i < silenceSampleCounts.length) {
      totalSamples += silenceSampleCounts[i];
    }
  }

  const merged = new Float32Array(totalSamples);
  let offset = 0;
  for (let i = 0; i < nonEmpty.length; i += 1) {
    const buf = nonEmpty[i];
    merged.set(buf, offset);
    offset += buf.length;
    if (i < silenceSampleCounts.length) {
      // Float32Array is zero-initialized, so advancing offset inserts silence padding.
      offset += silenceSampleCounts[i];
    }
  }
  return merged;
}

function writeAscii(view: DataView, offset: number, text: string): void {
  for (let i = 0; i < text.length; i += 1) {
    view.setUint8(offset + i, text.charCodeAt(i));
  }
}

export function encodeWav16BitMono(
  pcm: Float32Array,
  sampleRate: number = DEFAULT_WAV_SAMPLE_RATE,
): ArrayBuffer {
  const numChannels = 1;
  const bitsPerSample = 16;
  const blockAlign = (numChannels * bitsPerSample) / 8;
  const byteRate = sampleRate * blockAlign;
  const dataByteLength = pcm.length * blockAlign;
  const buffer = new ArrayBuffer(44 + dataByteLength);
  const view = new DataView(buffer);

  // Exact 44-byte RIFF/WAVE PCM header.
  writeAscii(view, 0, "RIFF");
  view.setUint32(4, 36 + dataByteLength, true);
  writeAscii(view, 8, "WAVE");
  writeAscii(view, 12, "fmt ");
  view.setUint32(16, 16, true); // PCM subchunk size
  view.setUint16(20, 1, true); // Audio format = PCM (1)
  view.setUint16(22, numChannels, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, byteRate, true);
  view.setUint16(32, blockAlign, true);
  view.setUint16(34, bitsPerSample, true);
  writeAscii(view, 36, "data");
  view.setUint32(40, dataByteLength, true);

  let offset = 44;
  for (let i = 0; i < pcm.length; i += 1) {
    const raw = pcm[i];
    const clamped = Number.isFinite(raw) ? Math.max(-1, Math.min(1, raw)) : 0;
    const sample = clamped < 0 ? Math.round(clamped * 0x8000) : Math.round(clamped * 0x7fff);
    view.setInt16(offset, sample, true);
    offset += 2;
  }

  return buffer;
}

export function createMergedWavBlob(
  buffers: readonly Float32Array[],
  pauseMs: number | readonly number[],
  sampleRate: number = DEFAULT_WAV_SAMPLE_RATE,
): Blob {
  const merged = mergePcmBuffers(buffers, pauseMs, sampleRate);
  const wavBuffer = encodeWav16BitMono(merged, sampleRate);
  return new Blob([wavBuffer], { type: "audio/wav" });
}
