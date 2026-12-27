export interface TensorLikeWithData {
  dims: readonly number[];
  data?: ArrayLike<bigint | number>;
}

export interface OrtInputMetaLike {
  name: string;
  shape?: Array<number | string>;
}

export interface OrtSessionLike {
  inputMetadata?: OrtInputMetaLike[];
}

export interface PatchableQwen35Model {
  config?: {
    head_dim?: number;
    num_key_value_heads?: number;
    text_config?: {
      head_dim?: number;
      num_key_value_heads?: number;
    };
    vision_config?: { spatial_merge_size?: number };
  };
  sessions?: Record<string, OrtSessionLike | undefined>;
  _get_text_only_rope_index?: (
    inputIds: TensorLikeWithData,
    attentionMask?: TensorLikeWithData | null,
  ) => [unknown, unknown];
}

export interface Qwen35RuntimePatchSummary {
  patchedInputs: number;
  headDim: number;
  numKvHeads: number;
}

export type Int64TensorFactory<TTensor = unknown> = (
  dtype: "int64",
  data: BigInt64Array,
  dims: number[],
) => TTensor;

/**
 * Apply runtime compatibility patches for `@huggingface/transformers@4.3.2`
 * running text-only `qwen3_5` / `qwen3_5_text` `q4` ONNX graphs in WebGPU/WASM:
 * 1. Populate `config.vision_config.spatial_merge_size` (read unconditionally by `get_rope_index()`).
 * 2. Resolve symbolic `kv_cache_dim` / `head_dim` (and missing `num_key_value_heads`)
 *    in-place on `session.inputMetadata` for `past_key_values.*` tensors so stale
 *    Browser Cache copies never pass dim=0 into `GroupQueryAttention`.
 * 3. Fix `Qwen2VLForConditionalGeneration._get_text_only_rope_index()`, which adds
 *    `+ BigInt(dims[1])` instead of subtracting `- BigInt(dims[1])` when computing
 *    `mrope_position_deltas` (silently shifting decode-step `position_ids` by `2 * promptLen`).
 */
export function patchQwen35Runtime<TTensor>(
  loadedModel: PatchableQwen35Model,
  createTensor: Int64TensorFactory<TTensor>,
): Qwen35RuntimePatchSummary {
  const cfg = loadedModel.config;
  if (cfg && !cfg.vision_config) {
    cfg.vision_config = { spatial_merge_size: 2 };
  }

  const rawHeadDim = Number(cfg?.text_config?.head_dim ?? cfg?.head_dim);
  const headDim = rawHeadDim > 0 ? rawHeadDim : 256;
  const rawKvHeads = Number(cfg?.text_config?.num_key_value_heads ?? cfg?.num_key_value_heads);
  const numKvHeads = rawKvHeads > 0 ? rawKvHeads : 2;

  let patchedInputs = 0;
  for (const session of Object.values(loadedModel.sessions ?? {})) {
    for (const meta of session?.inputMetadata ?? []) {
      if (!meta.name.startsWith("past_key_values.") || !Array.isArray(meta.shape)) {
        continue;
      }
      let touched = false;
      for (let i = 0; i < meta.shape.length; i += 1) {
        const dim = meta.shape[i];
        if (dim === "kv_cache_dim" || dim === "head_dim") {
          meta.shape[i] = headDim;
          touched = true;
        }
      }
      if (meta.shape.length >= 2) {
        const headsDim = meta.shape[1];
        if (typeof headsDim !== "number" || headsDim <= 0) {
          meta.shape[1] = numKvHeads;
          touched = true;
        }
      }
      if (meta.shape.length >= 4) {
        const kvDim = meta.shape[3];
        if (typeof kvDim !== "number" || kvDim <= 0) {
          meta.shape[3] = headDim;
          touched = true;
        }
      }
      if (touched) {
        patchedInputs += 1;
      }
    }
  }

  loadedModel._get_text_only_rope_index = (
    inputIds: TensorLikeWithData,
    attentionMask?: TensorLikeWithData | null,
  ): [TTensor, TTensor] => {
    if (attentionMask?.data && attentionMask.dims.length >= 2) {
      const batchSize = attentionMask.dims[0] ?? 1;
      const seqLen = attentionMask.dims[1] ?? 0;
      const totalLen = batchSize * seqLen;
      const flat1d = new BigInt64Array(totalLen);
      const deltas = new BigInt64Array(batchSize);
      const maskData = attentionMask.data;

      for (let b = 0; b < batchSize; b += 1) {
        const rowOffset = b * seqLen;
        let sum = 0n;
        let maxPos = 0n;
        for (let j = 0; j < seqLen; j += 1) {
          const idx = rowOffset + j;
          const raw = maskData[idx] ?? 0;
          const val = typeof raw === "bigint" ? raw : BigInt(raw);
          if (val === 0n) {
            flat1d[idx] = 1n;
          } else {
            flat1d[idx] = sum;
            if (sum > maxPos) {
              maxPos = sum;
            }
            sum += val;
          }
        }
        deltas[b] = sum > 0n ? maxPos + 1n - BigInt(seqLen) : 0n;
      }

      const pos3d = new BigInt64Array(3 * totalLen);
      for (let d = 0; d < 3; d += 1) {
        pos3d.set(flat1d, d * totalLen);
      }
      return [
        createTensor("int64", pos3d, [3, batchSize, seqLen]),
        createTensor("int64", deltas, [batchSize, 1]),
      ];
    }

    const batchSize = inputIds.dims[0] ?? 1;
    const seqLen = inputIds.dims[1] ?? 0;
    const totalLen = batchSize * seqLen;
    const flat1d = new BigInt64Array(totalLen);
    for (let b = 0; b < batchSize; b += 1) {
      const rowOffset = b * seqLen;
      for (let j = 0; j < seqLen; j += 1) {
        flat1d[rowOffset + j] = BigInt(j);
      }
    }
    const pos3d = new BigInt64Array(3 * totalLen);
    for (let d = 0; d < 3; d += 1) {
      pos3d.set(flat1d, d * totalLen);
    }
    const deltas = new BigInt64Array(batchSize);
    return [
      createTensor("int64", pos3d, [3, batchSize, seqLen]),
      createTensor("int64", deltas, [batchSize, 1]),
    ];
  };

  return { patchedInputs, headDim, numKvHeads };
}

export interface CacheRequestLike {
  url: string;
}

export interface CacheResponseLike {
  clone(): {
    json(): Promise<unknown>;
  };
}

export interface BrowserCacheLike {
  keys(): Promise<readonly CacheRequestLike[]>;
  match(request: CacheRequestLike | string): Promise<CacheResponseLike | undefined>;
  delete(request: CacheRequestLike | string): Promise<boolean>;
}

const OBSOLETE_SINGLE_GRAPH_SUFFIXES = [
  "/onnx/model_q4f16.onnx",
  "/onnx/model_q4f16.onnx_data",
  "/onnx/model_q4.onnx",
  "/onnx/model_q4.onnx_data",
];

/**
 * Evict stale `qwen3_5_text` / single-graph `model_q4f16` entries from
 * Browser Cache Storage (`transformers-cache`) so migrated split `q4` repos
 * (`embed_tokens_q4` + `decoder_model_merged_q4`) reload cleanly without
 * requiring manual site-data clearing.
 */
export async function evictStaleModelCacheEntries(
  cache: BrowserCacheLike,
  modelId: string,
  options?: { forceAll?: boolean },
): Promise<number> {
  const trimmed = modelId.trim().replace(/^\/+|\/+$/g, "");
  if (!trimmed) return 0;

  const marker = `/${trimmed}/resolve/`;
  const allKeys = await cache.keys();
  const matching = allKeys.filter((req) => req.url.includes(marker));
  if (matching.length === 0) return 0;

  if (options?.forceAll) {
    let deleted = 0;
    for (const req of matching) {
      if (await cache.delete(req)) deleted += 1;
    }
    return deleted;
  }

  let purgeAllForModel = false;
  const obsoleteEntries: CacheRequestLike[] = [];

  for (const req of matching) {
    if (OBSOLETE_SINGLE_GRAPH_SUFFIXES.some((suffix) => req.url.endsWith(suffix))) {
      obsoleteEntries.push(req);
    }
    if (req.url.endsWith("/config.json")) {
      try {
        const res = await cache.match(req);
        if (res) {
          const cfg = (await res.clone().json()) as Record<string, unknown>;
          const tjsCfg = cfg["transformers.js_config"] as Record<string, unknown> | undefined;
          const extFmt = tjsCfg?.use_external_data_format as Record<string, unknown> | undefined;
          if (
            cfg.model_type === "qwen3_5_text" ||
            (extFmt && "model" in extFmt && !("decoder_model_merged" in extFmt))
          ) {
            purgeAllForModel = true;
          }
        }
      } catch {
        purgeAllForModel = true;
      }
    }
  }

  const targets = purgeAllForModel ? matching : obsoleteEntries;
  let deleted = 0;
  for (const req of targets) {
    if (await cache.delete(req)) deleted += 1;
  }
  return deleted;
}
