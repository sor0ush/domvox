/**
 * Frozen shared contracts for domvox (mirrored 1:1 with contracts/schema.py).
 * Uses erasable TypeScript syntax (`as const` + union types, no `enum`).
 */

export const BLOCK_KINDS = [
  "prose",
  "table",
  "math",
  "heading",
  "list",
  "code",
  "caption",
] as const;
export type BlockKind = (typeof BLOCK_KINDS)[number];

export const LABEL_SOURCES = [
  "manual_html_curated",
  "teacher_agent",
  "human_audio_verified",
  "calibrated_judge_v1",
  "verifiers_and_judge",
  "student_onnx",
  "baseline_naive",
] as const;
export type LabelSource = (typeof LABEL_SOURCES)[number];

export const REVIEW_VERDICTS = ["approve", "reject", "edit"] as const;
export type ReviewVerdict = (typeof REVIEW_VERDICTS)[number];

export const FAILURE_TAGS = [
  "wrong_number",
  "missing_unit",
  "misaligned_cell",
  "markdown_or_html_leak",
  "filler_phrase",
  "too_long",
  "unnatural_prosody",
  "math_misread",
  "truncated",
  "other",
] as const;
export type FailureTag = (typeof FAILURE_TAGS)[number];

export const DATASET_SPLITS = ["train", "val", "test"] as const;
export type DatasetSplit = (typeof DATASET_SPLITS)[number];

export const MODEL_BACKENDS = [
  "naive_js",
  "base_qwen3_0.6b",
  "finetuned_onnx",
  "teacher_frontier",
] as const;
export type ModelBackend = (typeof MODEL_BACKENDS)[number];

export interface LineageFields {
  corpus_version: string;
  parser_version: string;
  prompt_uri: string;
  trace_id: string;
  label_source: LabelSource;
  model_artifact_id: string;
  provider_base_url: string | null;
}

export interface DomSegment {
  segment_id: string;
  doc_id: string;
  order_index: number;
  kind: BlockKind;
  raw_html: string;
  plain_text: string;
  context_heading: string | null;
  char_count: number;
}

export interface VerifierCheckResult {
  name: string;
  passed: boolean;
  score: number;
  details: string;
}

export interface DeterministicVerification {
  all_passed: boolean;
  numeric_parity: number;
  tts_hygiene: number;
  length_budget: number;
  checks: VerifierCheckResult[];
}

export interface SpokenRewriteTrace {
  segment: DomSegment;
  spoken_text: string;
  lineage: LineageFields;
  verification: DeterministicVerification | null;
  latency_ms: number | null;
  input_tokens: number | null;
  output_tokens: number | null;
  estimated_cost_usd: number | null;
  created_at_iso: string;
}

export interface HumanReviewSubmission {
  trace_id: string;
  doc_id: string;
  segment_id: string;
  verdict: ReviewVerdict;
  edited_spoken_text: string | null;
  failure_tags: FailureTag[];
  notes: string;
  tts_engine: string;
  listened_duration_ms: number | null;
  lineage: LineageFields;
}

export interface HumanReviewRecord extends HumanReviewSubmission {
  review_id: string;
  recorded_at_iso: string;
  mlflow_logged: boolean;
}

export interface JudgeAssessment {
  trace_id: string;
  scorer_name: string;
  passed: boolean;
  score: number | null;
  rationale: string;
  judge_model: string;
  judge_input_tokens: number | null;
  judge_output_tokens: number | null;
}

export interface DatasetExportRow {
  row_id: string;
  split: DatasetSplit;
  doc_id: string;
  segment_id: string;
  block_kind: BlockKind;
  context_heading: string | null;
  raw_html: string;
  plain_text: string;
  chosen_spoken_text: string;
  rejected_spoken_text: string | null;
  failure_tags: FailureTag[];
  verification: DeterministicVerification;
  judge_passed: boolean | null;
  judge_rationale: string | null;
  corpus_version: string;
  parser_version: string;
  prompt_uri: string;
  trace_id: string;
  label_source: LabelSource;
  model_artifact_id: string;
  provider_base_url: string | null;
}

export interface EvalBenchmarkSummary {
  backend: ModelBackend;
  corpus_version: string;
  parser_version: string;
  prompt_uri: string;
  model_artifact_id: string;
  sample_count: number;
  numeric_parity_rate: number;
  tts_hygiene_rate: number;
  judge_pass_rate: number;
  p50_latency_ms: number;
  p95_latency_ms: number;
  total_estimated_cost_usd: number;
}
