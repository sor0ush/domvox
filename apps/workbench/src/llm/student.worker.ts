import { AutoModelForCausalLM, AutoTokenizer, Tensor, env } from "@huggingface/transformers";
import {
  STUDENT_EOS_TOKEN_IDS,
  STUDENT_QUANTIZATION,
  STUDENT_SYSTEM_PROMPT,
  cleanStudentOutput,
  renderQwen35ChatPrompt,
} from "./prompt.ts";
import type {
  StudentMainToWorkerMessage,
  StudentProgressEvent,
  StudentRewriteDiagnostics,
  StudentWorkerToMainMessage,
} from "./protocol.ts";
import {
  evictStaleModelCacheEntries,
  patchQwen35Runtime,
  type BrowserCacheLike,
  type PatchableQwen35Model,
} from "./runtimePatch.ts";

env.allowLocalModels = false;
env.useBrowserCache = true;
const isExtensionContext =
  typeof self !== "undefined" && self.location?.protocol === "chrome-extension:";
const onnxEnv = env.backends?.onnx as
  | { wasm?: { proxy?: boolean; numThreads?: number; wasmPaths?: string | { mjs?: string; wasm?: string } } }
  | undefined;
if (onnxEnv?.wasm) {
  onnxEnv.wasm.proxy = false;
  if (isExtensionContext) {
    // MV3 CSP disallows remote CDN scripts and blob: JS dynamic imports.
    const ortBase = new URL("/ort/", self.location.origin).href;
    (env as { useWasmCache?: boolean }).useWasmCache = false;
    onnxEnv.wasm.numThreads = 1;
    onnxEnv.wasm.wasmPaths = {
      mjs: `${ortBase}ort-wasm-simd-threaded.asyncify.mjs`,
      wasm: `${ortBase}ort-wasm-simd-threaded.asyncify.wasm`,
    };
  }
}

interface WorkerGlobalLike {
  postMessage(message: StudentWorkerToMainMessage): void;
  onmessage: ((event: MessageEvent<StudentMainToWorkerMessage>) => void) | null;
}

interface TokenizerLike {
  chat_template?: unknown;
  apply_chat_template(
    messages: Array<{ role: string; content: string }>,
    options: Record<string, unknown>,
  ): string;
  (text: string, options?: Record<string, unknown>): {
    input_ids: { dims: number[]; data?: ArrayLike<bigint | number> };
    [key: string]: unknown;
  };
  decode(ids: unknown, options?: Record<string, unknown>): string;
}

interface TensorLike {
  dims: number[];
  slice(dim0: null, dim1: [number, null]): TensorLike;
  tolist(): unknown;
}

interface CausalLmLike extends PatchableQwen35Model {
  generate(options: Record<string, unknown>): Promise<TensorLike>;
  forward?: (inputs: Record<string, unknown>) => Promise<Record<string, unknown>>;
  prepare_inputs_for_generation?: (
    allIds: unknown,
    modelInputs: Record<string, unknown>,
    genCfg: Record<string, unknown>,
  ) => Record<string, unknown>;
  dispose?: () => Promise<void>;
}

const workerSelf = self as unknown as WorkerGlobalLike;

let activeModelId: string | null = null;
let activeBackend = "WASM";
let tokenizer: TokenizerLike | null = null;
let model: CausalLmLike | null = null;
let initPromise: Promise<void> | null = null;
let chain: Promise<void> = Promise.resolve();

function enqueue(task: () => Promise<void>): void {
  chain = chain.then(task, task);
}

async function detectWebGpuAvailable(): Promise<boolean> {
  if (typeof navigator === "undefined" || !("gpu" in navigator)) {
    return false;
  }
  try {
    const gpu = (navigator as {
      gpu?: {
        requestAdapter?: () => Promise<unknown | null>;
      };
    }).gpu;
    if (!gpu?.requestAdapter) return false;
    // q4 uses FP32 activations with 4-bit weights and does not require shader-f16.
    const adapter = await gpu.requestAdapter();
    return Boolean(adapter);
  } catch {
    return false;
  }
}

async function disposeActive(): Promise<void> {
  if (model?.dispose) {
    await model.dispose().catch(() => {});
  }
  model = null;
  tokenizer = null;
  activeModelId = null;
  initPromise = null;
}

async function purgeStaleBrowserCache(modelId: string, forceAll = false): Promise<number> {
  if (typeof caches === "undefined") {
    return 0;
  }
  try {
    const cacheName = (env as { cacheKey?: string }).cacheKey ?? "transformers-cache";
    const cache = await caches.open(cacheName);
    return await evictStaleModelCacheEntries(cache as unknown as BrowserCacheLike, modelId, {
      forceAll,
    });
  } catch {
    return 0;
  }
}

function isMissingRemoteFileError(err: unknown): boolean {
  const msg = err instanceof Error ? err.message : String(err);
  return (
    msg.includes("Could not locate file") ||
    msg.includes("404") ||
    msg.includes("Unsupported model type")
  );
}

async function ensureLoaded(modelId: string): Promise<void> {
  const trimmed = modelId.trim();
  if (!trimmed) {
    throw new Error("Student model ID is empty.");
  }
  if (model && tokenizer && activeModelId === trimmed) {
    return;
  }
  if (initPromise && activeModelId === trimmed) {
    return initPromise;
  }
  if (activeModelId && activeModelId !== trimmed) {
    await disposeActive();
  }

  activeModelId = trimmed;
  initPromise = (async () => {
    const onProgress = (event: unknown): void => {
      if (event && typeof event === "object") {
        const rec = event as Record<string, unknown>;
        const mapped: StudentProgressEvent = {
          status: typeof rec.status === "string" ? rec.status : "loading",
          file: typeof rec.file === "string" ? rec.file : undefined,
          progress: typeof rec.progress === "number" ? rec.progress : undefined,
          loaded: typeof rec.loaded === "number" ? rec.loaded : undefined,
          total: typeof rec.total === "number" ? rec.total : undefined,
        };
        workerSelf.postMessage({ type: "progress", event: mapped });
      }
    };

    const loadOnce = async (): Promise<void> => {
      const tok = (await AutoTokenizer.from_pretrained(trimmed, {
        progress_callback: onProgress,
      })) as unknown as TokenizerLike;

      const hasWebGpu = await detectWebGpuAvailable();
      let loadedModel: CausalLmLike;
      if (hasWebGpu) {
        onProgress({ status: "loading", file: `WebGPU ${STUDENT_QUANTIZATION} init` });
        try {
          loadedModel = (await AutoModelForCausalLM.from_pretrained(trimmed, {
            dtype: STUDENT_QUANTIZATION,
            device: "webgpu",
            progress_callback: onProgress,
          })) as unknown as CausalLmLike;
          activeBackend = "WebGPU";
        } catch {
          onProgress({ status: "loading", file: `WASM ${STUDENT_QUANTIZATION} fallback` });
          loadedModel = (await AutoModelForCausalLM.from_pretrained(trimmed, {
            dtype: STUDENT_QUANTIZATION,
            device: "wasm",
            progress_callback: onProgress,
          })) as unknown as CausalLmLike;
          activeBackend = "WASM";
        }
      } else {
        onProgress({ status: "loading", file: `WASM ${STUDENT_QUANTIZATION} init` });
        loadedModel = (await AutoModelForCausalLM.from_pretrained(trimmed, {
          dtype: STUDENT_QUANTIZATION,
          device: "wasm",
          progress_callback: onProgress,
        })) as unknown as CausalLmLike;
        activeBackend = "WASM";
      }

      patchQwen35Runtime(
        loadedModel,
        (dtype, data, dims) => new Tensor(dtype, data, dims),
      );
      tokenizer = tok;
      model = loadedModel;
    };

    try {
      const evicted = await purgeStaleBrowserCache(trimmed, false);
      if (evicted > 0) {
        onProgress({ status: "loading", file: `Cleared ${evicted} stale cached file(s)` });
      }
      try {
        await loadOnce();
      } catch (firstErr) {
        if (!isMissingRemoteFileError(firstErr)) {
          throw firstErr;
        }
        const cleared = await purgeStaleBrowserCache(trimmed, true);
        if (cleared <= 0) {
          throw firstErr;
        }
        onProgress({ status: "loading", file: "Refreshing model cache…" });
        await loadOnce();
      }
    } catch (err) {
      await disposeActive();
      throw err;
    }
  })();

  return initPromise;
}

workerSelf.onmessage = (event: MessageEvent<StudentMainToWorkerMessage>) => {
  const msg = event.data;

  if (msg.type === "init") {
    enqueue(async () => {
      try {
        await ensureLoaded(msg.modelId);
        workerSelf.postMessage({
          type: "ready",
          requestId: msg.requestId,
          modelId: msg.modelId,
          backend: activeBackend,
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

  if (msg.type === "rewrite") {
    enqueue(async () => {
      try {
        await ensureLoaded(msg.modelId);
        if (!model || !tokenizer) {
          throw new Error("Student ONNX model failed to initialize.");
        }
        const started = performance.now();
        const messages = [
          { role: "system", content: STUDENT_SYSTEM_PROMPT },
          { role: "user", content: msg.userPrompt },
        ];
        const promptText = tokenizer.chat_template
          ? tokenizer.apply_chat_template(messages, {
              tokenize: false,
              add_generation_prompt: true,
              enable_thinking: false,
            })
          : renderQwen35ChatPrompt(STUDENT_SYSTEM_PROMPT, msg.userPrompt);

        const encoded = tokenizer(promptText, { add_special_tokens: false });
        const inputDims = encoded.input_ids.dims;
        const inputTokens = inputDims[inputDims.length - 1] ?? 0;

        const outputSequences = await model.generate({
          ...encoded,
          max_new_tokens: msg.maxNewTokens ?? 512,
          do_sample: false,
          eos_token_id: [...STUDENT_EOS_TOKEN_IDS],
        });
        const generated = outputSequences.slice(null, [inputTokens, null]);
        const outDims = generated.dims;
        const outputTokens = outDims[outDims.length - 1] ?? 0;
        const rawList = generated.tolist();
        const firstRow = Array.isArray(rawList) && Array.isArray(rawList[0]) ? rawList[0] : rawList;
        const decoded = tokenizer.decode(firstRow, { skip_special_tokens: true });
        const spokenText = cleanStudentOutput(decoded);
        const latencyMs = Math.round(performance.now() - started);

        const tokenIds = Array.isArray(firstRow) ? firstRow.map((x) => Number(x)) : [];
        const promptData = encoded.input_ids.data;
        const promptTailIds: number[] = [];
        if (promptData && promptData.length > 0) {
          const start = Math.max(0, promptData.length - 8);
          for (let i = start; i < promptData.length; i += 1) {
            promptTailIds.push(Number(promptData[i]));
          }
        }
        let rawWithSpecial = "";
        if (tokenIds.length > 0) {
          try {
            rawWithSpecial = tokenizer.decode(tokenIds.slice(0, 60), {
              skip_special_tokens: false,
            });
          } catch (decodeErr) {
            rawWithSpecial = `(decode error: ${decodeErr instanceof Error ? decodeErr.message : String(decodeErr)})`;
          }
        }

        const diagnostics: StudentRewriteDiagnostics = {
          firstTokenIds: tokenIds.slice(0, 24),
          uniqueTokenCount: new Set(tokenIds).size,
          rawWithSpecial,
          promptTailIds,
        };

        if (!spokenText && typeof model.forward === "function") {
          try {
            const probeInputs: Record<string, unknown> = { ...encoded };
            const allIds = promptData ? [Array.from(promptData)] : [[]];
            const prepared =
              typeof model.prepare_inputs_for_generation === "function"
                ? model.prepare_inputs_for_generation(allIds, probeInputs, {})
                : probeInputs;
            const out = await model.forward(prepared);
            const rawLogits = out.logits as
              | {
                  slice?: (a: null, b: number, c: null) => {
                    to: (dtype: string) => { data?: ArrayLike<number> };
                  };
                }
              | undefined;
            if (rawLogits && typeof rawLogits.slice === "function") {
              const lastLogits = rawLogits.slice(null, -1, null).to("float32");
              const data = lastLogits.data;
              if (data && data.length > 0) {
                let nanCount = 0;
                let infCount = 0;
                let zeroCount = 0;
                let minVal = Infinity;
                let maxVal = -Infinity;
                const top5: Array<{ id: number; score: number }> = [];
                for (let i = 0; i < data.length; i += 1) {
                  const v = Number(data[i]);
                  if (Number.isNaN(v)) {
                    nanCount += 1;
                    continue;
                  }
                  if (!Number.isFinite(v)) {
                    infCount += 1;
                    continue;
                  }
                  if (v === 0) zeroCount += 1;
                  if (v < minVal) minVal = v;
                  if (v > maxVal) maxVal = v;
                  if (top5.length < 5 || v > top5[top5.length - 1].score) {
                    top5.push({ id: i, score: v });
                    top5.sort((a, b) => b.score - a.score);
                    if (top5.length > 5) top5.pop();
                  }
                }
                const fmtNum = (n: number): string =>
                  Number.isFinite(n) ? n.toFixed(3) : String(n);
                const topStr = top5
                  .map(({ id, score }) => {
                    let tokText = "?";
                    try {
                      tokText = tokenizer!.decode([id], { skip_special_tokens: false });
                    } catch {
                      tokText = "?";
                    }
                    return `${id}=${JSON.stringify(tokText)}:${fmtNum(score)}`;
                  })
                  .join(", ");
                diagnostics.prefillLogitSummary =
                  `logits(len=${data.length}, nan=${nanCount}, inf=${infCount}, zero=${zeroCount}, ` +
                  `min=${fmtNum(minVal)}, max=${fmtNum(maxVal)}) top5: [${topStr}]`;
              } else {
                diagnostics.prefillLogitSummary = "logits data empty";
              }
            } else {
              diagnostics.prefillLogitSummary = "forward() returned no sliceable logits";
            }
            for (const val of Object.values(out)) {
              const maybeTensor = val as { location?: string; dispose?: () => void } | undefined;
              if (maybeTensor?.location === "gpu-buffer" && typeof maybeTensor.dispose === "function") {
                try {
                  maybeTensor.dispose();
                } catch {
                  // Best-effort cleanup for probe tensors.
                }
              }
            }
          } catch (probeErr) {
            diagnostics.prefillLogitSummary = `probe error: ${probeErr instanceof Error ? probeErr.message : String(probeErr)}`;
          }
        }

        workerSelf.postMessage({
          type: "rewritten",
          requestId: msg.requestId,
          segmentId: msg.segmentId,
          spokenText,
          latencyMs,
          inputTokens,
          outputTokens,
          backend: activeBackend,
          diagnostics,
        });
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
      await disposeActive();
      workerSelf.postMessage({
        type: "ready",
        requestId: msg.requestId,
        modelId: "",
        backend: "idle",
      });
    });
  }
};
