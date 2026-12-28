import {
  NEUTTS_ENGINE_ID,
  NEUTTS_ENGINE_MODULE_URL,
  NEUTTS_ENGINE_WASM_URL,
  NEUTTS_LANGUAGES,
  NEUTTS_MODEL_ID,
  NEUTTS_SAMPLE_RATE,
  NEUTTS_VOICE_MAP,
  chunkTextForTts,
  getNeuTtsAssetUrl,
  getNeuTtsMaxChunkChars,
  stripAnyLanguageTag,
  type NeuTtsLanguage,
  type TtsEngineAdapter,
  type TtsProgressEvent,
  type TtsSynthesisParams,
  type TtsSynthesisResult,
} from "./adapter.ts";
import type { MainToWorkerMessage, WorkerToMainMessage } from "./protocol.ts";

const ASSET_CACHE_NAME = "domvox-neutts-mini-1-v1";
const NEUTTS_SEED = 42;

interface WorkerGlobalLike {
  postMessage(message: WorkerToMainMessage, transfer?: Transferable[]): void;
  onmessage: ((event: MessageEvent<MainToWorkerMessage>) => void) | null;
}

interface NeuTtsWasmModule {
  FS: {
    writeFile(path: string, data: Uint8Array, opts?: { canOwn?: boolean }): void;
    unlink(path: string): void;
    mkdir(path: string): void;
  };
  ccall(
    ident: string,
    returnType: "number" | "string" | null,
    argTypes: string[],
    args: unknown[],
  ): unknown;
}

interface NeuTtsFactoryModule {
  default: (options: {
    instantiateWasm?: (
      imports: WebAssembly.Imports,
      successCallback: (instance: WebAssembly.Instance, module?: WebAssembly.Module) => void,
    ) => WebAssembly.Exports;
    locateFile: (file: string) => string;
    onAudio: (pcm: Float32Array) => void;
  }) => Promise<NeuTtsWasmModule>;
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

async function openAssetCache(): Promise<Cache | null> {
  if (typeof caches === "undefined") return null;
  try {
    return await caches.open(ASSET_CACHE_NAME);
  } catch {
    return null;
  }
}

async function fetchCachedBytes(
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

function safeUnlink(engine: NeuTtsWasmModule, path: string): void {
  try {
    engine.FS.unlink(path);
  } catch {
    // File may not exist if an earlier step failed.
  }
}

class NeuTtsWorkerAdapter implements TtsEngineAdapter {
  readonly engineId = NEUTTS_ENGINE_ID;
  readonly modelId = NEUTTS_MODEL_ID;
  readonly sampleRate = NEUTTS_SAMPLE_RATE;
  readonly backend = "WASM";

  private engine: NeuTtsWasmModule | null = null;
  private initPromise: Promise<void> | null = null;
  private loadedVoices = new Set<string>();
  private activeVoice: string | null = null;
  private zhLoaded = false;
  private currentChunkAudio: Float32Array[] = [];

  private engineError(engine: NeuTtsWasmModule): Error {
    const msg = engine.ccall("w_error", "string", [], []);
    return new Error(typeof msg === "string" && msg ? msg : "NeuTTS WASM engine error.");
  }

  async init(onProgress?: (event: TtsProgressEvent) => void): Promise<void> {
    if (this.engine) return;
    if (this.initPromise) return this.initPromise;

    this.initPromise = (async () => {
      try {
        const isExtensionContext =
          typeof self !== "undefined" && self.location?.protocol === "chrome-extension:";
        let wasmBytes: Uint8Array;
        if (isExtensionContext) {
          // MV3 Chrome Web Store policy requires all executable .wasm binaries to be bundled locally.
          const localWasmUrl = new URL("/vendor/neutts/neutts-web.wasm", self.location.origin).href;
          onProgress?.({ status: "loading", file: "neutts-web.wasm" });
          const res = await fetch(localWasmUrl);
          if (!res.ok) {
            throw new Error(`Failed to load bundled neutts-web.wasm: HTTP ${res.status}`);
          }
          wasmBytes = new Uint8Array(await res.arrayBuffer());
        } else {
          wasmBytes = await fetchCachedBytes(
            NEUTTS_ENGINE_WASM_URL,
            "neutts-web.wasm",
            onProgress,
          );
        }
        const wasmModule = await WebAssembly.compile(wasmBytes.slice().buffer);
        const moduleUrl = isExtensionContext
          ? new URL("/vendor/neutts/neutts-web.mjs", self.location.origin).href
          : NEUTTS_ENGINE_MODULE_URL;
        const mod = (await import(/* @vite-ignore */ moduleUrl)) as NeuTtsFactoryModule;
        const createEngine = mod.default;

        const engine = await createEngine({
          instantiateWasm: (imports, successCallback) => {
            void WebAssembly.instantiate(wasmModule, imports).then((instance) => {
              successCallback(instance, wasmModule);
            });
            return {};
          },
          locateFile: (file: string) => new URL(file, moduleUrl).href,
          onAudio: (pcm: Float32Array) => {
            this.currentChunkAudio.push(pcm.slice());
          },
        });

        try {
          const backboneBytes = await fetchCachedBytes(
            getNeuTtsAssetUrl("neutts-backbone-q8_0.gguf", this.modelId),
            "neutts-backbone-q8_0.gguf",
            onProgress,
          );
          const decoderBytes = await fetchCachedBytes(
            getNeuTtsAssetUrl("neutts-decoder-q8_0.gguf", this.modelId),
            "neutts-decoder-q8_0.gguf",
            onProgress,
          );

          engine.FS.writeFile("/b.gguf", backboneBytes, { canOwn: true });
          engine.FS.writeFile("/d.gguf", decoderBytes, { canOwn: true });
          onProgress?.({ status: "loading", file: "Opening NeuTTS engine" });
          const openCode = Number(
            engine.ccall("w_open", "number", ["string", "string"], ["/b.gguf", "/d.gguf"]),
          );
          if (openCode !== 0) {
            throw this.engineError(engine);
          }
        } finally {
          safeUnlink(engine, "/b.gguf");
          safeUnlink(engine, "/d.gguf");
        }

        this.engine = engine;
      } catch (err) {
        this.engine = null;
        this.initPromise = null;
        throw err;
      }
    })();

    return this.initPromise;
  }

  private async ensureZhG2p(
    language: string,
    onProgress?: (event: TtsProgressEvent) => void,
  ): Promise<void> {
    if (!this.engine || this.zhLoaded || language.split("-")[0] !== "zh") return;
    const gzBytes = await fetchCachedBytes(
      getNeuTtsAssetUrl("zh_g2p.bin.gz", this.modelId),
      "zh_g2p.bin.gz",
      onProgress,
    );
    const stream = new Blob([gzBytes.slice().buffer])
      .stream()
      .pipeThrough(new DecompressionStream("gzip"));
    const decompressed = new Uint8Array(await new Response(stream).arrayBuffer());
    try {
      this.engine.FS.mkdir("/data");
    } catch {
      // Directory already exists.
    }
    this.engine.FS.writeFile("/data/zh_g2p.bin", decompressed, { canOwn: true });
    this.zhLoaded = true;
  }

  private async ensureVoice(voiceId: string): Promise<void> {
    if (!this.engine) {
      throw new Error("NeuTTS WASM engine is not initialized.");
    }
    const preset = NEUTTS_VOICE_MAP[voiceId] ?? NEUTTS_VOICE_MAP.amelia;
    await this.ensureZhG2p(preset.language);

    const mtvPath = `/${preset.id}.mtv`;
    if (!this.loadedVoices.has(preset.id)) {
      const mtvBytes = await fetchCachedBytes(
        getNeuTtsAssetUrl(`voices/${preset.id}.mtv`, this.modelId),
        `voices/${preset.id}.mtv`,
      );
      this.engine.FS.writeFile(mtvPath, mtvBytes, { canOwn: true });
      this.loadedVoices.add(preset.id);
    }

    if (this.activeVoice !== preset.id) {
      const code = Number(
        this.engine.ccall(
          "w_voice",
          "number",
          ["string", "string", "string"],
          [mtvPath, preset.transcript, preset.language],
        ),
      );
      if (code !== 0) {
        throw this.engineError(this.engine);
      }
      this.activeVoice = preset.id;
    }
  }

  async synthesize(params: TtsSynthesisParams): Promise<TtsSynthesisResult> {
    await this.init();
    if (!this.engine) {
      throw new Error("NeuTTS WASM engine failed to initialize.");
    }

    const started = performance.now();
    const language: NeuTtsLanguage = (NEUTTS_LANGUAGES as readonly string[]).includes(
      params.language,
    )
      ? (params.language as NeuTtsLanguage)
      : "en";

    const clean = stripAnyLanguageTag(params.text);
    const chunks = chunkTextForTts(clean, getNeuTtsMaxChunkChars(language));
    if (chunks.length === 0) {
      return {
        pcm: new Float32Array(0),
        sampleRate: this.sampleRate,
        durationMs: 0,
        latencyMs: 0,
        engineId: this.engineId,
      };
    }

    await this.ensureZhG2p(language);
    await this.ensureVoice(params.voice);

    const pcmChunks: Float32Array[] = [];
    for (const chunk of chunks) {
      this.currentChunkAudio = [];
      const code = Number(
        this.engine.ccall("w_speak", "number", ["string", "string", "number"], [
          chunk,
          language,
          NEUTTS_SEED,
        ]),
      );
      if (code < 0) {
        throw this.engineError(this.engine);
      }
      if (this.currentChunkAudio.length > 0) {
        pcmChunks.push(concatPcmChunks(this.currentChunkAudio, 0, this.sampleRate));
      }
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
    this.engine = null;
    this.initPromise = null;
    this.loadedVoices.clear();
    this.activeVoice = null;
    this.zhLoaded = false;
    this.currentChunkAudio = [];
  }
}

const adapter = new NeuTtsWorkerAdapter();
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
