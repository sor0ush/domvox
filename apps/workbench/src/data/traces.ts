import type { AgentTrace, ReadingMode, SegmentBlock } from "../../../../contracts/schema.ts";
import { STUDENT_QUANTIZATION } from "../llm/prompt.ts";
import { BRIDGE_BASE_URL } from "./samples.ts";

export type ScriptSource = "student" | "teacher" | "baseline";

export function normalizeTextFingerprint(text: string): string {
  return text.toLowerCase().replace(/[^a-z0-9]+/g, "").slice(0, 64);
}

export async function fetchTracesForDocument(
  docId: string,
  bridgeBaseUrl: string = BRIDGE_BASE_URL,
): Promise<AgentTrace[]> {
  if (!docId) return [];
  const controller = new AbortController();
  const timer = globalThis.setTimeout(() => controller.abort(), 2000);
  try {
    const url = `${bridgeBaseUrl}/traces?doc_id=${encodeURIComponent(docId)}&limit=100`;
    const res = await fetch(url, { signal: controller.signal });
    if (!res.ok) return [];
    const data: unknown = await res.json();
    if (!Array.isArray(data)) return [];
    return data as AgentTrace[];
  } catch {
    return [];
  } finally {
    globalThis.clearTimeout(timer);
  }
}

export function matchBridgeTraceToSegment(
  segment: SegmentBlock,
  docTraces: readonly AgentTrace[],
  preferredMode: ReadingMode,
): AgentTrace | null {
  if (docTraces.length === 0) return null;

  const segFingerprint = normalizeTextFingerprint(segment.plain_text);
  const candidates: AgentTrace[] = [];
  for (let i = docTraces.length - 1; i >= 0; i -= 1) {
    const trace = docTraces[i];
    if (trace.segment?.doc_id !== segment.doc_id) continue;
    if (trace.segment?.kind !== segment.kind) continue;
    if (trace.lineage?.label_source === "baseline_naive") continue;
    candidates.push(trace);
  }

  if (candidates.length === 0) return null;

  const pickByMode = (matches: readonly AgentTrace[]): AgentTrace | null => {
    if (matches.length === 0) return null;
    const modeMatch = matches.find((trace) => trace.reading_mode === preferredMode);
    return modeMatch ?? matches[0];
  };

  const bySegmentId = candidates.filter(
    (trace) => trace.segment.segment_id === segment.segment_id,
  );
  if (bySegmentId.length > 0) return pickByMode(bySegmentId);

  const byOrderIndex = candidates.filter(
    (trace) => trace.segment.order_index === segment.order_index,
  );
  if (byOrderIndex.length > 0) return pickByMode(byOrderIndex);

  if (segFingerprint) {
    const byFingerprint = candidates.filter(
      (trace) => normalizeTextFingerprint(trace.segment.plain_text) === segFingerprint,
    );
    if (byFingerprint.length > 0) return pickByMode(byFingerprint);
  }

  return null;
}

export function formatTraceSourceBadge(
  trace: AgentTrace | undefined,
  options?: { usedFallback?: boolean },
): {
  label: string;
  isTeacher: boolean;
  isStudent: boolean;
} {
  if (options?.usedFallback) {
    return { label: "Fallback · JS", isTeacher: false, isStudent: false };
  }
  if (!trace || trace.lineage.label_source === "baseline_naive") {
    return { label: "JS Baseline", isTeacher: false, isStudent: false };
  }
  if (trace.lineage.label_source === "student_onnx") {
    const label =
      trace.reading_mode === "summary"
        ? `Student ONNX · ${STUDENT_QUANTIZATION} · summary`
        : `Student ONNX · ${STUDENT_QUANTIZATION}`;
    return { label, isTeacher: false, isStudent: true };
  }
  const versionMatch = trace.lineage.prompt_uri.match(/\/(\d+)$/);
  const versionTag = versionMatch ? `v${versionMatch[1]}` : "";
  const parts = ["Teacher"];
  if (versionTag) parts.push(versionTag);
  if (trace.reading_mode === "summary") parts.push("summary");
  return { label: parts.join(" · "), isTeacher: true, isStudent: false };
}
