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

export const READING_MODES = ["detailed", "summary"] as const;
export type ReadingMode = (typeof READING_MODES)[number];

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

export const QUALITY_FLAGS = ["pass", "fail"] as const;
export type QualityFlag = (typeof QUALITY_FLAGS)[number];

export const FAILURE_TAGS = [
  "dropped_number",
  "robotic_repetition",
  "hallucinated_fact",
  "bad_prosody",
  "raw_syntax",
  "tts_mispronunciation",
] as const;
export type FailureTag = (typeof FAILURE_TAGS)[number];

export const DATASET_SPLITS = ["train", "val", "test"] as const;
export type DatasetSplit = (typeof DATASET_SPLITS)[number];

export const MODEL_BACKENDS = [
  "naive_js",
  "base_qwen3.5_0.8b",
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

export interface SurroundingContext {
  document_title: string | null;
  heading_path: string[];
  preceding_text: string | null;
  following_text: string | null;
  caption: string | null;
}

export interface SegmentBlock {
  segment_id: string;
  doc_id: string;
  order_index: number;
  kind: BlockKind;
  raw_html: string;
  plain_text: string;
  surrounding_context: SurroundingContext;
  reading_mode: ReadingMode;
  char_count: number;
  row_count: number | null;
}

export interface VerifierCheckResult {
  name: string;
  passed: boolean;
  score: number;
  details: string;
}

export interface DeterministicChecks {
  all_passed: boolean;
  numeric_parity: number;
  tts_hygiene: number;
  length_budget: number;
  checks: VerifierCheckResult[];
}

export interface HumanReview {
  review_id: string;
  trace_id: string;
  doc_id: string;
  segment_id: string;
  verdict: ReviewVerdict;
  script_listenability: QualityFlag;
  voice_delivery: QualityFlag;
  edited_spoken_text: string | null;
  failure_tags: FailureTag[];
  notes: string;
  tts_engine: string;
  listened_duration_ms: number | null;
  recorded_at_iso: string;
  mlflow_logged: boolean;
  lineage: LineageFields;
}

export interface JudgeReview {
  trace_id: string;
  scorer_name: string;
  passed: boolean;
  score: number | null;
  rationale: string;
  failure_tags: FailureTag[];
  judge_model: string;
  judge_input_tokens: number | null;
  judge_output_tokens: number | null;
  aligned_version: string | null;
  lineage: LineageFields;
}

export interface AgentTrace {
  segment: SegmentBlock;
  spoken_text: string;
  reading_mode: ReadingMode;
  lineage: LineageFields;
  deterministic_checks: DeterministicChecks | null;
  judge_review: JudgeReview | null;
  human_review: HumanReview | null;
  latency_ms: number | null;
  input_tokens: number | null;
  output_tokens: number | null;
  estimated_cost_usd: number | null;
  created_at_iso: string;
}

export interface DatasetExportRow {
  row_id: string;
  split: DatasetSplit;
  doc_id: string;
  segment_id: string;
  block_kind: BlockKind;
  reading_mode: ReadingMode;
  surrounding_context: SurroundingContext;
  raw_html: string;
  plain_text: string;
  chosen_spoken_text: string;
  rejected_spoken_text: string | null;
  script_listenability: QualityFlag | null;
  voice_delivery: QualityFlag | null;
  failure_tags: FailureTag[];
  deterministic_checks: DeterministicChecks;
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
