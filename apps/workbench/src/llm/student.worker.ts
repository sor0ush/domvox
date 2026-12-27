import { AutoModelForCausalLM, AutoTokenizer, env } from "@huggingface/transformers";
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
  StudentWorkerToMainMessage,
} from "./protocol.ts";

env.allowLocalModels = false;
env.useBrowserCache = true;
const onnxEnv = env.backends?.onnx as { wasm?: { proxy?: boolean } } | undefined;
if (onnxEnv?.wasm) {
  onnxEnv.wasm.proxy = false;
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
    input_ids: { dims: number[] };
    [key: string]: unknown;
  };
  decode(ids: unknown, options?: Record<string, unknown>): string;
}

interface TensorLike {
  dims: number[];
  slice(dim0: null, dim1: [number, null]): TensorLike;
  tolist(): unknown;
}

interface CausalLmLike {
  config?: { vision_config?: { spatial_merge_size?: number } };
  generate(options: Record<string, unknown>): Promise<TensorLike>;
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

async function detectWebGpuF16Available(): Promise<boolean> {
  if (typeof navigator === "undefined" || !("gpu" in navigator)) {
    return false;
  }
  try {
    const gpu = (navigator as {
      gpu?: {
        requestAdapter?: () => Promise<{ features?: { has?: (feature: string) => boolean } } | null>;
      };
    }).gpu;
    if (!gpu?.requestAdapter) return false;
    const adapter = await gpu.requestAdapter();
    // q4f16 graphs require WebGPU shader-f16 (e.g. GatherBlockQuantized); fall back to WASM otherwise.
    return Boolean(adapter && adapter.features?.has?.("shader-f16"));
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

    try {
      const tok = (await AutoTokenizer.from_pretrained(trimmed, {
        progress_callback: onProgress,
      })) as unknown as TokenizerLike;

      const hasWebGpuF16 = await detectWebGpuF16Available();
      let loadedModel: CausalLmLike;
      if (hasWebGpuF16) {
        onProgress({ status: "loading", file: "WebGPU q4f16 init" });
        try {
          loadedModel = (await AutoModelForCausalLM.from_pretrained(trimmed, {
            dtype: STUDENT_QUANTIZATION,
            device: "webgpu",
            progress_callback: onProgress,
          })) as unknown as CausalLmLike;
          activeBackend = "WebGPU";
        } catch {
          onProgress({ status: "loading", file: "WASM q4f16 fallback" });
          loadedModel = (await AutoModelForCausalLM.from_pretrained(trimmed, {
            dtype: STUDENT_QUANTIZATION,
            device: "wasm",
            progress_callback: onProgress,
          })) as unknown as CausalLmLike;
          activeBackend = "WASM";
        }
      } else {
        onProgress({ status: "loading", file: "WASM q4f16 init" });
        loadedModel = (await AutoModelForCausalLM.from_pretrained(trimmed, {
          dtype: STUDENT_QUANTIZATION,
          device: "wasm",
          progress_callback: onProgress,
        })) as unknown as CausalLmLike;
        activeBackend = "WASM";
      }

      // Workaround: @huggingface/transformers@4.3.2 reads config.vision_config.spatial_merge_size
      // unconditionally inside Qwen3_5 get_rope_index() even for text-only qwen3_5_text models.
      if (loadedModel.config && !loadedModel.config.vision_config) {
        loadedModel.config.vision_config = { spatial_merge_size: 2 };
      }
      tokenizer = tok;
      model = loadedModel;
    } catch (err) {
      await disposeActive();
      const rawMsg = err instanceof Error ? err.message : String(err);
      if (rawMsg.includes("GatherBlockQuantized")) {
        throw new Error(
          `q4f16 ONNX requires a WebGPU GPU with shader-f16 support in Chrome (not available in SwiftShader/WASM): ${rawMsg}`,
        );
      }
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

        workerSelf.postMessage({
          type: "rewritten",
          requestId: msg.requestId,
          segmentId: msg.segmentId,
          spokenText,
          latencyMs,
          inputTokens,
          outputTokens,
          backend: activeBackend,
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
