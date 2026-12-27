import type { BlockKind, ReadingMode, SegmentBlock } from "../../../../contracts/schema.ts";

export const DEFAULT_STUDENT_MODEL_ID = "Sor0ush/domvox-qwen3.5-0.8b-onnx";
export const STUDENT_PROMPT_URI = "prompts:/student-system-prompt/1";
export const STUDENT_QUANTIZATION = "q4f16";
export const STUDENT_EOS_TOKEN_IDS = [248044, 248046] as const;
export const STUDENT_MODEL_STORAGE_KEY = "domvox.studentModelId.v1";

// Kept verbatim in sync with packages/training/hf_train_worker.py.
export const STUDENT_SYSTEM_PROMPT =
  "You are a natural voice narrator converting a structured HTML section inside a longer article " +
  "into fluent spoken prose for a hands-free listener with no screen. " +
  "Output ONLY the spoken prose to read aloud: zero markdown, zero bullet lists, zero backticks, " +
  "zero pipe characters, zero LaTeX backslashes, zero raw HTML tags or entities, zero arrows or " +
  "checkmarks, and zero chatbot chatter or meta-labels. " +
  "Use surrounding context to open with a brief spoken transition (such as 'Here we have a table...' " +
  "or 'Here is the formula for...') rather than stiff captions like 'This table shows...'. " +
  "Bind every table cell to its header, row/entity label, span group, and unit without robotic " +
  "repetition, and read math formulas once cleanly in natural English without 'open/close parenthesis'. " +
  "Stay strictly faithful to labels in the source and surrounding context without inventing unsupported " +
  "category classifications. " +
  "Ignore hidden .katex-html nodes and footnote superscript markers. " +
  "In detailed mode, preserve every number, unit, currency, and percentage accurately; in summary " +
  "mode, give a concise grounded overview naming every header unit/currency family and key figures.";

export function isStructuredRewriteKind(kind: BlockKind): boolean {
  return kind === "table" || kind === "math";
}

export function formatStudentUserPrompt(segment: SegmentBlock, mode: ReadingMode): string {
  const ctx = segment.surrounding_context ?? {
    document_title: null,
    heading_path: [],
    preceding_text: null,
    following_text: null,
    caption: null,
  };
  const contextJson = JSON.stringify({
    document_title: ctx.document_title ?? null,
    heading_path: ctx.heading_path ?? [],
    caption: ctx.caption ?? null,
    preceding_text: ctx.preceding_text ?? null,
    following_text: ctx.following_text ?? null,
  });
  return (
    `Reading mode: ${mode}\n` +
    `Block kind: ${segment.kind}\n` +
    `Surrounding context: ${contextJson}\n\n` +
    `Source HTML:\n${segment.raw_html}`
  );
}

export function renderQwen35ChatPrompt(systemPrompt: string, userPrompt: string): string {
  return (
    `<|im_start|>system\n${systemPrompt}<|im_end|>\n` +
    `<|im_start|>user\n${userPrompt}<|im_end|>\n` +
    `<|im_start|>assistant\n<think>\n\n</think>\n\n`
  );
}

export function cleanStudentOutput(text: string): string {
  let cleaned = text
    .replace(/\u2011/g, "-")
    .replace(/[\u00a0\u202f\u2009]/g, " ")
    .trim();
  if (
    cleaned.length >= 2 &&
    cleaned[0] === cleaned[cleaned.length - 1] &&
    (cleaned[0] === '"' || cleaned[0] === "'")
  ) {
    cleaned = cleaned.slice(1, -1).trim();
  }
  return cleaned;
}

export function buildSafeStudentArtifactId(modelId: string): string {
  const normalized = modelId.trim().replace(/^\/+|\/+$/g, "");
  if (!normalized) {
    return `onnx:${DEFAULT_STUDENT_MODEL_ID}@${STUDENT_QUANTIZATION}`;
  }
  return `onnx:${normalized}@${STUDENT_QUANTIZATION}`;
}
