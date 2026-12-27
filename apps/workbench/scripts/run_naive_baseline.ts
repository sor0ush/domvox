import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { Window } from "happy-dom";
import type {
  BlockKind,
  ModelBackend,
  ReadingMode,
  SegmentBlock,
  SurroundingContext,
} from "../../../contracts/schema.ts";
import {
  MODEL_ARTIFACT_ID,
  PARSER_VERSION,
  PROMPT_URI,
  generateBaselineSpokenText,
} from "../src/dom/speechBaseline.ts";

interface ExportRow {
  row_id: string;
  doc_id: string;
  segment_id: string;
  block_kind: BlockKind;
  reading_mode: ReadingMode;
  surrounding_context: SurroundingContext;
  raw_html: string;
  plain_text: string;
  corpus_version: string;
}

interface PredictionRow {
  row_id: string;
  doc_id: string;
  segment_id: string;
  block_kind: BlockKind;
  reading_mode: ReadingMode;
  backend: ModelBackend;
  spoken_text: string;
  latency_ms: number;
  input_tokens: number;
  output_tokens: number;
  estimated_cost_usd: number;
  corpus_version: string;
  parser_version: string;
  prompt_uri: string;
  model_artifact_id: string;
  provider_base_url: string | null;
}

function parseArgs(argv: string[]): {
  input: string;
  output: string;
  maxItems: number | null;
} {
  let input = "";
  let output = "";
  let maxItems: number | null = null;

  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg === "--input" && argv[i + 1]) {
      input = argv[i + 1];
      i += 1;
    } else if (arg === "--output" && argv[i + 1]) {
      output = argv[i + 1];
      i += 1;
    } else if (arg === "--max-items" && argv[i + 1]) {
      const parsed = Number.parseInt(argv[i + 1], 10);
      if (!Number.isFinite(parsed) || parsed < 1) {
        throw new Error(`Invalid --max-items value: ${argv[i + 1]}`);
      }
      maxItems = parsed;
      i += 1;
    } else {
      throw new Error(`Unknown or incomplete argument: ${arg}`);
    }
  }

  if (!input || !output) {
    throw new Error(
      "Usage: bun run scripts/run_naive_baseline.ts --input <test.jsonl> --output <preds.jsonl> [--max-items N]",
    );
  }
  return { input, output, maxItems };
}

function selectRootElement(container: Element, kind: BlockKind): Element | null {
  if (kind === "table") {
    return container.querySelector("table") ?? container.firstElementChild;
  }
  if (kind === "math") {
    return container.querySelector(".katex-display, math") ?? container.firstElementChild;
  }
  return container.firstElementChild;
}

function runForRow(win: Window, row: ExportRow, orderIndex: number): string {
  const container = win.document.createElement("div");
  container.innerHTML = row.raw_html;
  const el = selectRootElement(container as unknown as Element, row.block_kind);
  if (!el) {
    return "";
  }
  const seg: SegmentBlock = {
    segment_id: row.segment_id,
    doc_id: row.doc_id,
    order_index: orderIndex,
    kind: row.block_kind,
    raw_html: row.raw_html,
    plain_text: row.plain_text,
    surrounding_context: row.surrounding_context,
    reading_mode: row.reading_mode,
    char_count: row.plain_text.length,
    row_count: null,
  };
  return generateBaselineSpokenText(seg, el, row.reading_mode);
}

function main(): void {
  const { input, output, maxItems } = parseArgs(process.argv.slice(2));
  const inputPath = resolve(input);
  const outputPath = resolve(output);

  const lines = readFileSync(inputPath, "utf8")
    .split("\n")
    .map((line) => line.trim())
    .filter((line) => line.length > 0);
  const allRows: ExportRow[] = lines.map((line) => JSON.parse(line) as ExportRow);
  const rows = maxItems !== null ? allRows.slice(0, maxItems) : allRows;

  if (rows.length === 0) {
    throw new Error(`No rows found in ${inputPath}`);
  }

  const win = new Window();
  // speechBaseline.ts references global Node.TEXT_NODE / Node.ELEMENT_NODE.
  (globalThis as unknown as { Node: typeof win.Node }).Node = win.Node;

  // One untimed warmup pass.
  runForRow(win, rows[0], 0);

  const predictions: PredictionRow[] = [];
  for (let i = 0; i < rows.length; i += 1) {
    const row = rows[i];
    const start = performance.now();
    const spokenText = runForRow(win, row, i);
    const latencyMs = Math.round((performance.now() - start) * 1000) / 1000;
    predictions.push({
      row_id: row.row_id,
      doc_id: row.doc_id,
      segment_id: row.segment_id,
      block_kind: row.block_kind,
      reading_mode: row.reading_mode,
      backend: "naive_js",
      spoken_text: spokenText,
      latency_ms: latencyMs,
      input_tokens: 0,
      output_tokens: 0,
      estimated_cost_usd: 0.0,
      corpus_version: row.corpus_version,
      parser_version: PARSER_VERSION,
      prompt_uri: PROMPT_URI,
      model_artifact_id: MODEL_ARTIFACT_ID,
      provider_base_url: null,
    });
  }

  mkdirSync(dirname(outputPath), { recursive: true });
  writeFileSync(
    outputPath,
    `${predictions.map((p) => JSON.stringify(p)).join("\n")}\n`,
    "utf8",
  );

  const emptyCount = predictions.filter((p) => p.spoken_text.trim().length === 0).length;
  const latencies = predictions.map((p) => p.latency_ms).sort((a, b) => a - b);
  const p50 = latencies[Math.floor((latencies.length - 1) * 0.5)] ?? 0;
  const p95 = latencies[Math.floor((latencies.length - 1) * 0.95)] ?? 0;
  console.log(
    JSON.stringify(
      {
        backend: "naive_js",
        count: predictions.length,
        empty_count: emptyCount,
        p50_latency_ms: p50,
        p95_latency_ms: p95,
        output: outputPath,
      },
      null,
      2,
    ),
  );
}

main();
