import type {
  AgentTrace,
  FailureTag,
  HumanReview,
  LineageFields,
  QualityFlag,
  ReviewVerdict,
  SegmentBlock,
} from "../../../../contracts/schema.ts";
import { MODEL_ARTIFACT_ID, PARSER_VERSION, PROMPT_URI } from "../dom/speechBaseline.ts";
import { BRIDGE_BASE_URL } from "./samples.ts";

export const LOCAL_REVIEWS_STORAGE_KEY = "domvox.reviews.v1";

export interface BuildHumanReviewInput {
  trace: AgentTrace;
  verdict: ReviewVerdict;
  script_listenability: QualityFlag;
  voice_delivery: QualityFlag;
  edited_spoken_text: string | null;
  failure_tags: FailureTag[];
  notes: string;
  tts_engine: string;
  listened_duration_ms: number | null;
  recorded_at_iso?: string;
}

export interface ReviewPostResult {
  ok: boolean;
  mlflowLogged: boolean;
  error?: string;
}

function makeShortId(prefix: string): string {
  const rand =
    typeof globalThis.crypto?.randomUUID === "function"
      ? globalThis.crypto.randomUUID().slice(0, 12)
      : Math.random().toString(16).slice(2, 14).padEnd(12, "0");
  return `${prefix}-${rand}`;
}

export function createInitialTrace(
  segment: SegmentBlock,
  spokenText: string,
  corpusVersion: string,
  runNonce: string,
): AgentTrace {
  const traceId = `tr-${segment.doc_id}-${segment.segment_id}-${runNonce}`;
  const lineage: LineageFields = {
    corpus_version: corpusVersion,
    parser_version: PARSER_VERSION,
    prompt_uri: PROMPT_URI,
    trace_id: traceId,
    label_source: "baseline_naive",
    model_artifact_id: MODEL_ARTIFACT_ID,
    provider_base_url: null,
  };

  return {
    segment,
    spoken_text: spokenText,
    reading_mode: segment.reading_mode,
    lineage,
    deterministic_checks: null,
    judge_review: null,
    human_review: null,
    latency_ms: null,
    input_tokens: null,
    output_tokens: null,
    estimated_cost_usd: null,
    created_at_iso: new Date().toISOString(),
  };
}

export function buildHumanReview(input: BuildHumanReviewInput): HumanReview {
  const edited =
    input.verdict === "edit" ? (input.edited_spoken_text ?? "").trim() : null;
  if (input.verdict === "edit" && !edited) {
    throw new Error("edited_spoken_text must be non-empty when verdict is 'edit'.");
  }

  const uniqueTags = Array.from(new Set(input.failure_tags));
  const lineage: LineageFields = {
    corpus_version: input.trace.lineage.corpus_version,
    parser_version: input.trace.lineage.parser_version,
    prompt_uri: input.trace.lineage.prompt_uri,
    trace_id: input.trace.lineage.trace_id,
    label_source: "human_audio_verified",
    model_artifact_id: input.trace.lineage.model_artifact_id,
    provider_base_url: input.trace.lineage.provider_base_url,
  };

  return {
    review_id: makeShortId("rev"),
    trace_id: input.trace.lineage.trace_id,
    doc_id: input.trace.segment.doc_id,
    segment_id: input.trace.segment.segment_id,
    verdict: input.verdict,
    script_listenability: input.script_listenability,
    voice_delivery: input.voice_delivery,
    edited_spoken_text: edited,
    failure_tags: uniqueTags,
    notes: input.notes.trim(),
    tts_engine: input.tts_engine,
    listened_duration_ms:
      input.listened_duration_ms !== null && Number.isFinite(input.listened_duration_ms)
        ? Math.max(0, Math.round(input.listened_duration_ms))
        : null,
    recorded_at_iso: input.recorded_at_iso ?? new Date().toISOString(),
    mlflow_logged: false,
    lineage,
  };
}

export async function postHumanReview(
  review: HumanReview,
  bridgeBaseUrl: string = BRIDGE_BASE_URL,
): Promise<ReviewPostResult> {
  const controller = new AbortController();
  const timer = globalThis.setTimeout(() => controller.abort(), 4000);
  try {
    const res = await fetch(`${bridgeBaseUrl}/reviews`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(review),
      signal: controller.signal,
    });
    if (!res.ok) {
      return {
        ok: false,
        mlflowLogged: false,
        error: `HTTP ${res.status}`,
      };
    }
    let mlflowLogged = true;
    try {
      const data = (await res.json()) as { mlflow_logged?: unknown };
      if (typeof data.mlflow_logged === "boolean") {
        mlflowLogged = data.mlflow_logged;
      }
    } catch {
      // Allow empty 200/204 response body.
    }
    return { ok: true, mlflowLogged };
  } catch (err) {
    return {
      ok: false,
      mlflowLogged: false,
      error: err instanceof Error ? err.message : "Network error",
    };
  } finally {
    globalThis.clearTimeout(timer);
  }
}

export function serializeTracesToJsonl(traces: readonly AgentTrace[]): string {
  if (traces.length === 0) return "";
  return `${traces.map((trace) => JSON.stringify(trace)).join("\n")}\n`;
}

export function triggerBlobDownload(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  globalThis.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export interface StoredReviewRecord {
  review: HumanReview;
  synced: boolean;
  lastError: string | null;
}

export function loadLocalReviews(): Record<string, StoredReviewRecord> {
  if (typeof globalThis.localStorage === "undefined") return {};
  try {
    const raw = globalThis.localStorage.getItem(LOCAL_REVIEWS_STORAGE_KEY);
    if (!raw) return {};
    const parsed = JSON.parse(raw) as Record<string, StoredReviewRecord>;
    return typeof parsed === "object" && parsed !== null ? parsed : {};
  } catch {
    return {};
  }
}

export function saveLocalReview(record: StoredReviewRecord): void {
  if (typeof globalThis.localStorage === "undefined") return;
  try {
    const all = loadLocalReviews();
    const key = `${record.review.doc_id}:${record.review.segment_id}`;
    all[key] = record;
    globalThis.localStorage.setItem(LOCAL_REVIEWS_STORAGE_KEY, JSON.stringify(all));
  } catch {
    // Ignore storage quota errors in restricted browsing contexts.
  }
}
