import * as ort from "onnxruntime-web/webgpu";
import {
  SUPERTONIC_ENGINE_ID,
  SUPERTONIC_LANGUAGES,
  SUPERTONIC_MODEL_ID,
  SUPERTONIC_SAMPLE_RATE,
  SUPERTONIC_VOICES,
  chunkTextForTts,
  clampDenoisingSteps,
  clampSupertonicSpeed,
  encodeSupertonic3Text,
  getMaxChunkCharsForLanguage,
  getModelAssetUrl,
  getVoiceStyleUrl,
  type SupertonicLanguage,
  type SupertonicVoice,
  type TtsEngineAdapter,
  type TtsProgressEvent,
  type TtsSynthesisParams,
  type TtsSynthesisResult,
} from "./adapter.ts";
import type { MainToWorkerMessage, WorkerToMainMessage } from "./protocol.ts";

// Running inside a dedicated Web Worker; nested ORT proxy workers hang in Vite.
ort.env.wasm.proxy = false;
if (typeof self !== "undefined" && self.location?.protocol === "chrome-extension:") {
  // MV3 CSP forbids loading ORT WASM/JSEP loaders from remote CDNs.
  const ortBase = new URL("/ort/", self.location.origin).href;
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmPaths = {
    mjs: `${ortBase}ort-wasm-simd-threaded.asyncify.mjs`,
    wasm: `${ortBase}ort-wasm-simd-threaded.asyncify.wasm`,
  };
}

const ASSET_CACHE_NAME = "domvox-supertonic-3-v1";

interface WorkerGlobalLike {
  postMessage(message: WorkerToMainMessage, transfer?: Transferable[]): void;
  onmessage: ((event: MessageEvent<MainToWorkerMessage>) => void) | null;
}

interface Supertonic3Config {
  ae: {
    sample_rate: number;
    base_chunk_size: number;
  };
  ttl: {
    latent_dim: number;
    chunk_compress_factor: number;
  };
}

interface VoiceStyleTensorJson {
  data: unknown;
  dims: number[];
  type?: string;
}

interface VoiceStyleJson {
  style_ttl: VoiceStyleTensorJson;
  style_dp: VoiceStyleTensorJson;
}

interface LoadedVoiceStyle {
  ttl: ort.Tensor;
  dp: ort.Tensor;
}

interface LoadedSessions {
  dpSession: ort.InferenceSession;
  textEncSession: ort.InferenceSession;
  vectorEstSession: ort.InferenceSession;
  vocoderSession: ort.InferenceSession;
}

const workerSelf = self as unknown as WorkerGlobalLike;

function concatPcmChunks(
  chunks: readonly Float32Array[],
  gapMs: number,
  sampleRate: number,
): Float32Array {
  if (chunks.length === 0) return new Float32Array(0);
  if (chunks.length === 1) {
    const single = chunks[0];
    if (single.byteOffset === 0 && single.buffer.byteLength === single.byteLength) {
      return single;
    }
    return new Float32Array(single);
  }

  const gapSamples = Math.max(0, Math.round((gapMs / 1000) * sampleRate));
  let total = 0;
  for (let i = 0; i < chunks.length; i += 1) {
    total += chunks[i].length;
    if (i < chunks.length - 1) total += gapSamples;
  }

  const merged = new Float32Array(total);
  let offset = 0;
  for (let i = 0; i < chunks.length; i += 1) {
    merged.set(chunks[i], offset);
    offset += chunks[i].length;
    if (i < chunks.length - 1) offset += gapSamples;
  }
  return merged;
}

function flattenNumbers(value: unknown, out: number[] = []): number[] {
  if (typeof value === "number") {
    out.push(value);
  } else if (Array.isArray(value)) {
    for (let i = 0; i < value.length; i += 1) {
      flattenNumbers(value[i], out);
    }
  }
  return out;
}

async function openAssetCache(): Promise<Cache | null> {
  if (typeof caches === "undefined") return null;
  try {
    return await caches.open(ASSET_CACHE_NAME);
  } catch {
    return null;
  }
}

async function fetchAssetBytes(
  url: string,
  fileLabel: string,
  onProgress?: (event: TtsProgressEvent) => void,
): Promise<Uint8Array> {
  const cache = await openAssetCache();
  if (cache) {
    try {
      const cached = await cache.match(url);
      if (cached) {
        const buffer = await cached.arrayBuffer();
        const bytes = new Uint8Array(buffer);
        onProgress?.({
          status: "progress",
          file: fileLabel,
          progress: 100,
          loaded: bytes.byteLength,
          total: bytes.byteLength,
        });
        return bytes;
      }
    } catch {
      // Fall through to network fetch if cache read fails.
    }
  }

  const response = await fetch(url);
  if (!response.ok) {
    throw new Error(`Failed to fetch ${fileLabel}: HTTP ${response.status}`);
  }

  const contentType = response.headers.get("content-type") ?? "application/octet-stream";
  const totalHeader = response.headers.get("content-length");
  const total = totalHeader ? Number.parseInt(totalHeader, 10) : 0;

  let bytes: Uint8Array;
  if (response.body) {
    const reader = response.body.getReader();
    const parts: Uint8Array[] = [];
    let loaded = 0;
    let lastEmitMs = 0;

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      if (value) {
        parts.push(value);
        loaded += value.byteLength;
        const now = performance.now();
        if (total > 0 && now - lastEmitMs >= 80) {
          lastEmitMs = now;
          onProgress?.({
            status: "progress",
            file: fileLabel,
            progress: Math.min(100, (loaded / total) * 100),
            loaded,
            total,
          });
        }
      }
    }

    bytes = new Uint8Array(loaded);
    let offset = 0;
    for (const part of parts) {
      bytes.set(part, offset);
      offset += part.byteLength;
    }
  } else {
    const buffer = await response.arrayBuffer();
    bytes = new Uint8Array(buffer);
  }

  onProgress?.({
    status: "progress",
    file: fileLabel,
    progress: 100,
    loaded: bytes.byteLength,
    total: total > 0 ? total : bytes.byteLength,
  });

  if (cache) {
    try {
      const cacheBytes = bytes.slice().buffer;
      await cache.put(url, new Response(cacheBytes, { headers: { "content-type": contentType } }));
    } catch {
      // Ignore Cache Storage quota errors so inference still succeeds.
    }
  }

  return bytes;
}

async function fetchAssetJson<T>(
  url: string,
  fileLabel: string,
  onProgress?: (event: TtsProgressEvent) => void,
): Promise<T> {
  const bytes = await fetchAssetBytes(url, fileLabel, onProgress);
  const text = new TextDecoder("utf-8").decode(bytes);
  return JSON.parse(text) as T;
}

async function detectWebGpuAvailable(): Promise<boolean> {
  if (typeof navigator === "undefined" || !("gpu" in navigator)) {
    return false;
  }
  try {
    const gpu = (navigator as { gpu?: { requestAdapter?: () => Promise<unknown> } }).gpu;
    if (!gpu?.requestAdapter) return false;
    const adapter = await gpu.requestAdapter();
    return adapter != null;
  } catch {
    return false;
  }
}

class Supertonic3WorkerAdapter implements TtsEngineAdapter {
  readonly engineId = SUPERTONIC_ENGINE_ID;
  readonly modelId = SUPERTONIC_MODEL_ID;
  sampleRate = SUPERTONIC_SAMPLE_RATE;
  backend = "WASM";

  private cfgs: Supertonic3Config | null = null;
  private indexer: number[] | null = null;
  private sessions: LoadedSessions | null = null;
  private voiceStyleCache = new Map<SupertonicVoice, LoadedVoiceStyle>();
  private initPromise: Promise<void> | null = null;

  private async createAllSessions(
    ep: "webgpu" | "wasm",
    modelBytes: {
      dp: Uint8Array;
      textEnc: Uint8Array;
      vectorEst: Uint8Array;
      vocoder: Uint8Array;
    },
  ): Promise<LoadedSessions> {
    const created: ort.InferenceSession[] = [];
    const options: ort.InferenceSession.SessionOptions = {
      executionProviders: [ep],
      graphOptimizationLevel: "all",
    };

    try {
      const dpSession = await ort.InferenceSession.create(modelBytes.dp, options);
      created.push(dpSession);
      const textEncSession = await ort.InferenceSession.create(modelBytes.textEnc, options);
      created.push(textEncSession);
      const vectorEstSession = await ort.InferenceSession.create(modelBytes.vectorEst, options);
      created.push(vectorEstSession);
      const vocoderSession = await ort.InferenceSession.create(modelBytes.vocoder, options);
      created.push(vocoderSession);
      return { dpSession, textEncSession, vectorEstSession, vocoderSession };
    } catch (err) {
      for (const session of created) {
        await session.release().catch(() => {});
      }
      throw err;
    }
  }

  async init(onProgress?: (event: TtsProgressEvent) => void): Promise<void> {
    if (this.sessions && this.cfgs && this.indexer) return;
    if (this.initPromise) return this.initPromise;

    this.initPromise = (async () => {
      try {
        const cfgs = await fetchAssetJson<Supertonic3Config>(
          getModelAssetUrl("onnx/tts.json", this.modelId),
          "tts.json",
          onProgress,
        );
        const indexer = await fetchAssetJson<number[]>(
          getModelAssetUrl("onnx/unicode_indexer.json", this.modelId),
          "unicode_indexer.json",
          onProgress,
        );

        const dpBytes = await fetchAssetBytes(
          getModelAssetUrl("onnx/duration_predictor.onnx", this.modelId),
          "duration_predictor.onnx",
          onProgress,
        );
        const textEncBytes = await fetchAssetBytes(
          getModelAssetUrl("onnx/text_encoder.onnx", this.modelId),
          "text_encoder.onnx",
          onProgress,
        );
        const vectorEstBytes = await fetchAssetBytes(
          getModelAssetUrl("onnx/vector_estimator.onnx", this.modelId),
          "vector_estimator.onnx",
          onProgress,
        );
        const vocoderBytes = await fetchAssetBytes(
          getModelAssetUrl("onnx/vocoder.onnx", this.modelId),
          "vocoder.onnx",
          onProgress,
        );

        this.sampleRate = cfgs.ae?.sample_rate || SUPERTONIC_SAMPLE_RATE;
        const modelBytes = {
          dp: dpBytes,
          textEnc: textEncBytes,
          vectorEst: vectorEstBytes,
          vocoder: vocoderBytes,
        };

        const hasWebGpu = await detectWebGpuAvailable();
        let sessions: LoadedSessions;
        if (hasWebGpu) {
          onProgress?.({ status: "loading", file: "WebGPU session init" });
          try {
            sessions = await this.createAllSessions("webgpu", modelBytes);
            this.backend = "WebGPU";
          } catch {
            onProgress?.({ status: "loading", file: "WASM session fallback" });
            sessions = await this.createAllSessions("wasm", modelBytes);
            this.backend = "WASM";
          }
        } else {
          onProgress?.({ status: "loading", file: "WASM session init" });
          sessions = await this.createAllSessions("wasm", modelBytes);
          this.backend = "WASM";
        }

        this.cfgs = cfgs;
        this.indexer = indexer;
        this.sessions = sessions;
      } catch (err) {
        this.initPromise = null;
        throw err;
      }
    })();

    return this.initPromise;
  }

  private async getVoiceStyle(voice: SupertonicVoice): Promise<LoadedVoiceStyle> {
    const cached = this.voiceStyleCache.get(voice);
    if (cached) return cached;

    const json = await fetchAssetJson<VoiceStyleJson>(
      getVoiceStyleUrl(voice, this.modelId),
      `voice_styles/${voice}.json`,
    );
    const ttlFlat = new Float32Array(flattenNumbers(json.style_ttl.data));
    const dpFlat = new Float32Array(flattenNumbers(json.style_dp.data));
    const style: LoadedVoiceStyle = {
      ttl: new ort.Tensor("float32", ttlFlat, json.style_ttl.dims),
      dp: new ort.Tensor("float32", dpFlat, json.style_dp.dims),
    };
    this.voiceStyleCache.set(voice, style);
    return style;
  }

  private async inferChunk(
    chunk: string,
    language: SupertonicLanguage,
    style: LoadedVoiceStyle,
    numInferenceSteps: number,
    speed: number,
  ): Promise<Float32Array> {
    if (!this.cfgs || !this.indexer || !this.sessions) {
      throw new Error("Supertonic-3 ONNX sessions are not initialized.");
    }

    const { dpSession, textEncSession, vectorEstSession, vocoderSession } = this.sessions;
    const { textIds, textMask, length } = encodeSupertonic3Text(chunk, language, this.indexer);

    const textIdsTensor = new ort.Tensor("int64", textIds, [1, length]);
    const textMaskTensor = new ort.Tensor("float32", textMask, [1, 1, length]);

    const dpOut = await dpSession.run({
      text_ids: textIdsTensor,
      style_dp: style.dp,
      text_mask: textMaskTensor,
    });
    const rawDur = Number((dpOut.duration.data as Float32Array)[0]);
    const durSec = Math.max(0.05, (Number.isFinite(rawDur) && rawDur > 0 ? rawDur : 0.5) / speed);

    const encOut = await textEncSession.run({
      text_ids: textIdsTensor,
      style_ttl: style.ttl,
      text_mask: textMaskTensor,
    });
    const textEmb = encOut.text_emb;

    const chunkSize = this.cfgs.ae.base_chunk_size * this.cfgs.ttl.chunk_compress_factor;
    const wavLen = Math.max(1, Math.floor(durSec * this.sampleRate));
    const latentLen = Math.max(1, Math.floor((wavLen + chunkSize - 1) / chunkSize));
    const latentChannels = this.cfgs.ttl.latent_dim * this.cfgs.ttl.chunk_compress_factor;

    const xtData = new Float32Array(latentChannels * latentLen);
    for (let i = 0; i < xtData.length; i += 1) {
      const u1 = Math.max(1e-7, Math.random());
      const u2 = Math.random();
      xtData[i] = Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
    }

    let xtTensor = new ort.Tensor("float32", xtData, [1, latentChannels, latentLen]);
    const latentMaskTensor = new ort.Tensor("float32", new Float32Array(latentLen).fill(1.0), [
      1,
      1,
      latentLen,
    ]);
    const totalStepTensor = new ort.Tensor("float32", new Float32Array([numInferenceSteps]), [1]);

    for (let step = 0; step < numInferenceSteps; step += 1) {
      const currentStepTensor = new ort.Tensor("float32", new Float32Array([step]), [1]);
      const vecOut = await vectorEstSession.run({
        noisy_latent: xtTensor,
        text_emb: textEmb,
        style_ttl: style.ttl,
        latent_mask: latentMaskTensor,
        text_mask: textMaskTensor,
        current_step: currentStepTensor,
        total_step: totalStepTensor,
      });
      const denoised = vecOut.denoised_latent.data as Float32Array;
      xtTensor = new ort.Tensor("float32", new Float32Array(denoised), [
        1,
        latentChannels,
        latentLen,
      ]);
    }

    const vocOut = await vocoderSession.run({ latent: xtTensor });
    const rawWav = vocOut.wav_tts.data as Float32Array;
    const trimLen = Math.min(rawWav.length, Math.max(1, Math.round(durSec * this.sampleRate)));
    return rawWav.slice(0, trimLen);
  }

  async synthesize(params: TtsSynthesisParams): Promise<TtsSynthesisResult> {
    await this.init();
    if (!this.sessions) {
      throw new Error("Supertonic-3 ONNX pipeline failed to initialize.");
    }

    const started = performance.now();
    const language: SupertonicLanguage = (SUPERTONIC_LANGUAGES as readonly string[]).includes(
      params.language,
    )
      ? (params.language as SupertonicLanguage)
      : "en";
    const voice: SupertonicVoice = (SUPERTONIC_VOICES as readonly string[]).includes(params.voice)
      ? (params.voice as SupertonicVoice)
      : "F1";
    const maxChars = getMaxChunkCharsForLanguage(language);
    const chunks = chunkTextForTts(params.text, maxChars);
    if (chunks.length === 0) {
      return {
        pcm: new Float32Array(0),
        sampleRate: this.sampleRate,
        durationMs: 0,
        latencyMs: 0,
        engineId: this.engineId,
      };
    }

    const style = await this.getVoiceStyle(voice);
    const numInferenceSteps = clampDenoisingSteps(params.steps);
    const speed = clampSupertonicSpeed(params.speed);

    const pcmChunks: Float32Array[] = [];
    for (const chunk of chunks) {
      const pcm = await this.inferChunk(chunk, language, style, numInferenceSteps, speed);
      pcmChunks.push(pcm);
    }

    const merged = concatPcmChunks(pcmChunks, 120, this.sampleRate);
    const durationMs =
      this.sampleRate > 0 ? Math.round((merged.length / this.sampleRate) * 1000) : 0;
    const latencyMs = Math.round(performance.now() - started);

    return {
      pcm: merged,
      sampleRate: this.sampleRate,
      durationMs,
      latencyMs,
      engineId: this.engineId,
    };
  }

  async dispose(): Promise<void> {
    if (this.sessions) {
      const { dpSession, textEncSession, vectorEstSession, vocoderSession } = this.sessions;
      await Promise.allSettled([
        dpSession.release(),
        textEncSession.release(),
        vectorEstSession.release(),
        vocoderSession.release(),
      ]);
    }
    this.sessions = null;
    this.cfgs = null;
    this.indexer = null;
    this.voiceStyleCache.clear();
    this.initPromise = null;
  }
}

const adapter = new Supertonic3WorkerAdapter();
let chain: Promise<void> = Promise.resolve();

function enqueue(task: () => Promise<void>): void {
  chain = chain.then(task, task);
}

workerSelf.onmessage = (event: MessageEvent<MainToWorkerMessage>) => {
  const msg = event.data;
  if (msg.type === "init") {
    enqueue(async () => {
      try {
        await adapter.init((progressEvent) => {
          workerSelf.postMessage({ type: "progress", event: progressEvent });
        });
        workerSelf.postMessage({
          type: "ready",
          requestId: msg.requestId,
          engineId: adapter.engineId,
          sampleRate: adapter.sampleRate,
          backend: adapter.backend,
        });
      } catch (err) {
        workerSelf.postMessage({
          type: "error",
          requestId: msg.requestId,
          message: err instanceof Error ? err.message : String(err),
        });
      }
    });
    return;
  }

  if (msg.type === "synthesize") {
    enqueue(async () => {
      try {
        const result = await adapter.synthesize({
          text: msg.text,
          language: msg.language,
          voice: msg.voice,
          steps: msg.steps,
          speed: msg.speed,
        });
        const transferableBuffer =
          result.pcm.byteOffset === 0 && result.pcm.buffer.byteLength === result.pcm.byteLength
            ? result.pcm
            : new Float32Array(result.pcm);

        workerSelf.postMessage(
          {
            type: "synthesized",
            requestId: msg.requestId,
            segmentId: msg.segmentId,
            pcm: transferableBuffer,
            sampleRate: result.sampleRate,
            durationMs: result.durationMs,
            latencyMs: result.latencyMs,
            engineId: result.engineId,
          },
          [transferableBuffer.buffer],
        );
      } catch (err) {
        workerSelf.postMessage({
          type: "error",
          requestId: msg.requestId,
          segmentId: msg.segmentId,
          message: err instanceof Error ? err.message : String(err),
        });
      }
    });
    return;
  }

  if (msg.type === "dispose") {
    enqueue(async () => {
      try {
        await adapter.dispose();
        workerSelf.postMessage({
          type: "ready",
          requestId: msg.requestId,
          engineId: adapter.engineId,
          sampleRate: adapter.sampleRate,
          backend: adapter.backend,
        });
      } catch (err) {
        workerSelf.postMessage({
          type: "error",
          requestId: msg.requestId,
          message: err instanceof Error ? err.message : String(err),
        });
      }
    });
  }
};
