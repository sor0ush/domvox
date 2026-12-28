import { describe, expect, test } from "bun:test";
import type { AgentTrace, SegmentBlock } from "../../../contracts/schema.ts";
import {
  DEFAULT_BASE_PAUSE_MS,
  DEFAULT_WAV_SAMPLE_RATE,
  computeInterSegmentPauseMs,
  encodeWav16BitMono,
  mergePcmBuffers,
} from "../src/audio/wavEncoder.ts";
import { PlaybackQueueController } from "../src/audio/player.ts";
import {
  ensureTerminalPunctuation,
  stripArticleNoise,
} from "../src/dom/speechBaseline.ts";
import {
  buildHumanReview,
  createInitialTrace,
  serializeTracesToJsonl,
} from "../src/data/reviews.ts";
import { preparePastedHtml, sanitizeHtmlForSrcdoc } from "../src/data/samples.ts";
import {
  formatTraceSourceBadge,
  matchBridgeTraceToSegment,
} from "../src/data/traces.ts";
import {
  checkStudentOutputGuardrail,
  extractVisibleTextForGuardrail,
} from "../src/llm/guardrail.ts";
import {
  DEFAULT_STUDENT_MODEL_ID,
  STUDENT_SYSTEM_PROMPT,
  buildSafeStudentArtifactId,
  cleanStudentOutput,
  formatStudentUserPrompt,
  renderQwen35ChatPrompt,
} from "../src/llm/prompt.ts";
import {
  evictStaleModelCacheEntries,
  patchQwen35Runtime,
  type BrowserCacheLike,
  type PatchableQwen35Model,
} from "../src/llm/runtimePatch.ts";
import {
  buildRewriteCacheKey,
  computeStudentLookaheadIndices,
} from "../src/llm/studentManager.ts";
import {
  DEFAULT_TTS_ENGINE_ID,
  NEUTTS_ENGINE_ID,
  NEUTTS_VOICE_PRESETS,
  SUPERTONIC_ENGINE_ID,
  SUPERTONIC_LANGUAGES,
  SUPERTONIC_MODEL_ID,
  TTS_ENGINE_IDS,
  chunkTextForTts,
  clampDenoisingSteps,
  clampSpeed,
  clampSupertonicSpeed,
  encodeSupertonic3Text,
  getDefaultVoiceForEngine,
  getMaxChunkCharsForLanguage,
  getNeuTtsAssetUrl,
  getNeuTtsMaxChunkChars,
  getVoiceStyleUrl,
  preprocessSupertonic3Text,
  stripAnyLanguageTag,
  wrapWithLanguageTag,
} from "../src/tts/adapter.ts";
import {
  TtsManager,
  buildSynthesisCacheKey,
  computeLookaheadIndices,
} from "../src/tts/ttsManager.ts";

function asciiSlice(view: DataView, start: number, len: number): string {
  let out = "";
  for (let i = 0; i < len; i += 1) {
    out += String.fromCharCode(view.getUint8(start + i));
  }
  return out;
}

describe("WAV encoder and PCM merger", () => {
  test("merges Float32Array buffers with exact zero-filled silence padding at 44.1 kHz", () => {
    const a = new Float32Array([0.25, -0.25, 0.5]);
    const b = new Float32Array([0.75, -0.5]);
    const merged = mergePcmBuffers([a, b], 500, DEFAULT_WAV_SAMPLE_RATE);
    const expectedSilence = 22050;
    expect(merged.length).toBe(a.length + expectedSilence + b.length);
    expect(Array.from(merged.slice(0, 3))).toEqual([0.25, -0.25, 0.5]);
    expect(Array.from(merged.slice(3, 3 + 10))).toEqual(new Array(10).fill(0));
    expect(merged[3 + expectedSilence - 1]).toBe(0);
    expect(Array.from(merged.slice(3 + expectedSilence))).toEqual([0.75, -0.5]);
  });

  test("writes exact 44-byte RIFF WAVE PCM header and clamps samples", () => {
    const pcm = new Float32Array([0, 1.5, -1.5, 0.5]);
    const wav = encodeWav16BitMono(pcm, 44100);
    expect(wav.byteLength).toBe(44 + pcm.length * 2);

    const view = new DataView(wav);
    expect(asciiSlice(view, 0, 4)).toBe("RIFF");
    expect(view.getUint32(4, true)).toBe(36 + pcm.length * 2);
    expect(asciiSlice(view, 8, 4)).toBe("WAVE");
    expect(asciiSlice(view, 12, 4)).toBe("fmt ");
    expect(view.getUint32(16, true)).toBe(16);
    expect(view.getUint16(20, true)).toBe(1);
    expect(view.getUint16(22, true)).toBe(1);
    expect(view.getUint32(24, true)).toBe(44100);
    expect(view.getUint32(28, true)).toBe(88200);
    expect(view.getUint16(32, true)).toBe(2);
    expect(view.getUint16(34, true)).toBe(16);
    expect(asciiSlice(view, 36, 4)).toBe("data");
    expect(view.getUint32(40, true)).toBe(pcm.length * 2);

    expect(view.getInt16(44, true)).toBe(0);
    expect(view.getInt16(46, true)).toBe(32767);
    expect(view.getInt16(48, true)).toBe(-32768);
  });

  test("computes kind-aware structural pauses and merges per-boundary gaps", () => {
    expect(computeInterSegmentPauseMs("prose", "heading", 0)).toBe(0);
    const beforeHeading = computeInterSegmentPauseMs("prose", "heading", DEFAULT_BASE_PAUSE_MS);
    const betweenProse = computeInterSegmentPauseMs("prose", "prose", DEFAULT_BASE_PAUSE_MS);
    const beforeTable = computeInterSegmentPauseMs("prose", "table", DEFAULT_BASE_PAUSE_MS);
    expect(beforeHeading).toBeGreaterThan(beforeTable);
    expect(beforeTable).toBeGreaterThan(betweenProse);
    expect(computeInterSegmentPauseMs("prose", "heading", DEFAULT_BASE_PAUSE_MS * 2)).toBe(
      beforeHeading * 2,
    );

    const a = new Float32Array([0.1, 0.2]);
    const b = new Float32Array([0.3]);
    const c = new Float32Array([0.4, 0.5]);
    const merged = mergePcmBuffers([a, b, c], [100, 500], 1000);
    expect(merged.length).toBe(2 + 100 + 1 + 500 + 2);
    expect(merged[2 + 100]).toBeCloseTo(0.3, 5);
    expect(merged[2 + 100 + 1 + 500]).toBeCloseTo(0.4, 5);
  });
});

describe("Track 1 deterministic article hygiene helpers", () => {
  test("ensures terminal punctuation on headings without duplicating punctuation", () => {
    expect(ensureTerminalPunctuation("Hourly GPU Pricing")).toBe("Hourly GPU Pricing.");
    expect(ensureTerminalPunctuation("Why does latency spike?")).toBe("Why does latency spike?");
    expect(ensureTerminalPunctuation("Summary.")).toBe("Summary.");
  });

  test("strips bracketed citations and collapses bare URLs to domain name", () => {
    expect(stripArticleNoise("Throughput doubled[12][edit] in Q4.")).toBe(
      "Throughput doubled in Q4.",
    );
    expect(
      stripArticleNoise("See https://www.docs.example.com/v2/guide?ref=1 for details."),
    ).toBe("See docs.example.com for details.");
  });
});

describe("Supertonic adapter and look-ahead helpers", () => {
  test("wraps text with language tags without double-wrapping", () => {
    expect(wrapWithLanguageTag("Hello world.", "en")).toBe("<en>Hello world.</en>");
    expect(wrapWithLanguageTag("<en>Already tagged.</en>", "fr")).toBe("<fr>Already tagged.</fr>");
    expect(wrapWithLanguageTag("<es>Hola mundo", "es")).toBe("<es>Hola mundo</es>");
  });

  test("clamps steps and speed and resolves voice style URL and language limits", () => {
    expect(SUPERTONIC_ENGINE_ID).toBe("supertonic-3-onnx");
    expect(SUPERTONIC_MODEL_ID).toBe("Supertone/supertonic-3");
    expect(SUPERTONIC_LANGUAGES.length).toBe(32);
    expect(getMaxChunkCharsForLanguage("ja")).toBe(120);
    expect(getMaxChunkCharsForLanguage("ko")).toBe(120);
    expect(getMaxChunkCharsForLanguage("en")).toBe(280);
    expect(clampDenoisingSteps(1)).toBe(2);
    expect(clampDenoisingSteps(15)).toBe(10);
    expect(clampDenoisingSteps(5.4)).toBe(5);
    expect(clampSpeed(0.2)).toBe(0.5);
    expect(clampSpeed(2.4)).toBe(2);
    expect(clampSupertonicSpeed(0.2)).toBe(0.7);
    expect(clampSupertonicSpeed(2.0)).toBe(1.5);
    expect(getVoiceStyleUrl("M3")).toBe(
      "https://huggingface.co/Supertone/supertonic-3/resolve/main/voice_styles/M3.json",
    );
  });

  test("preprocesses and encodes Supertonic-3 text cleanly while skipping -1 code points", () => {
    const cleaned = preprocessSupertonic3Text(
      "<en>“Hi” — e.g., test@example.com 😀</en>",
      "en",
    );
    expect(cleaned).toBe('<en>"Hi" - for example, test at example.com.</en>');
    expect(preprocessSupertonic3Text("Already punctuated!", "de")).toBe(
      "<de>Already punctuated!</de>",
    );

    const indexer = new Array<number>(200).fill(-1);
    indexer["<".charCodeAt(0)] = 10;
    indexer[">".charCodeAt(0)] = 11;
    indexer["/".charCodeAt(0)] = 12;
    indexer["e".charCodeAt(0)] = 20;
    indexer["n".charCodeAt(0)] = 21;
    indexer["H".charCodeAt(0)] = 30;
    indexer["i".charCodeAt(0)] = 31;
    indexer[".".charCodeAt(0)] = 40;
    const encoded = encodeSupertonic3Text("Hi Ω", "en", indexer);
    expect(encoded.length).toBe(encoded.textIds.length);
    expect(encoded.textMask.length).toBe(encoded.length);
    expect(Array.from(encoded.textIds)).toEqual([
      10n,
      20n,
      21n,
      11n,
      30n,
      31n,
      40n,
      10n,
      12n,
      20n,
      21n,
      11n,
    ]);
  });

  test("chunks long spoken prose cleanly within maxChars", () => {
    const long = Array.from({ length: 12 }, (_, i) => `Row ${i + 1} has value ${i * 10} ms.`).join(
      " ",
    );
    const chunks = chunkTextForTts(long, 90);
    expect(chunks.length).toBeGreaterThan(2);
    for (const chunk of chunks) {
      expect(chunk.length).toBeLessThanOrEqual(90);
    }
  });

  test("computes 2-segment look-ahead indices and distinct cache keys", () => {
    expect(computeLookaheadIndices(0, 5, 2)).toEqual([1, 2]);
    expect(computeLookaheadIndices(3, 5, 2)).toEqual([4]);
    expect(computeLookaheadIndices(4, 5, 2)).toEqual([]);

    const k1 = buildSynthesisCacheKey("seg-001", "Hello", {
      language: "en",
      voice: "F1",
      steps: 5,
      speed: 1.05,
    });
    const k2 = buildSynthesisCacheKey("seg-001", "Hello", {
      language: "en",
      voice: "M1",
      steps: 5,
      speed: 1.05,
    });
    expect(k1).not.toBe(k2);

    const kSup = buildSynthesisCacheKey("seg-001", "Hello", {
      engineId: SUPERTONIC_ENGINE_ID,
      language: "en",
      voice: "M1",
      steps: 5,
      speed: 1.05,
    });
    expect(kSup).not.toBe(k2);
  });

  test("exposes NeuTTS Mini 1 voice presets, chunk limits, and asset URLs", () => {
    expect(DEFAULT_TTS_ENGINE_ID).toBe(NEUTTS_ENGINE_ID);
    expect(TTS_ENGINE_IDS).toEqual([NEUTTS_ENGINE_ID, SUPERTONIC_ENGINE_ID]);
    expect(NEUTTS_VOICE_PRESETS.length).toBe(20);
    for (const preset of NEUTTS_VOICE_PRESETS) {
      expect(preset.transcript.trim().length).toBeGreaterThan(0);
    }
    const amelia = NEUTTS_VOICE_PRESETS.find((v) => v.id === "amelia");
    expect(amelia?.transcript).toBe("It is part of the National Underground Railroad Network");
    expect(getNeuTtsAssetUrl("voices/amelia.mtv")).toBe(
      "https://huggingface.co/brevitech/neutts-mini-1-web/resolve/main/voices/amelia.mtv",
    );
    expect(getNeuTtsMaxChunkChars("zh")).toBe(50);
    expect(getNeuTtsMaxChunkChars("ko")).toBe(90);
    expect(getNeuTtsMaxChunkChars("en")).toBe(220);
    expect(getDefaultVoiceForEngine(SUPERTONIC_ENGINE_ID, "fr")).toBe("F1");
    expect(getDefaultVoiceForEngine(NEUTTS_ENGINE_ID, "fr")).toBe("camille");
    expect(getDefaultVoiceForEngine(NEUTTS_ENGINE_ID, "en-GB")).toBe("amelia");
    expect(stripAnyLanguageTag("<en>Hello world.</en>")).toBe("Hello world.");
    expect(stripAnyLanguageTag("Plain text.")).toBe("Plain text.");
  });
});

describe("Sample sanitization and trace/review contracts", () => {
  test("strips scripts and inline event handlers from pasted HTML", () => {
    const dirty = `<p onclick="alert(1)">Hello</p><script>alert(2)</script>`;
    const clean = sanitizeHtmlForSrcdoc(dirty);
    expect(clean).not.toContain("<script");
    expect(clean).not.toContain("onclick");
    expect(clean).toContain("<p>Hello</p>");

    const doc = preparePastedHtml("<h1>Title</h1><p>Body</p>");
    expect(doc.source).toBe("pasted");
    expect(doc.html).toContain("<!DOCTYPE html>");
    expect(doc.html).toContain("<h1>Title</h1>");
  });

  test("builds contract-valid AgentTrace and HumanReview payloads", () => {
    const seg: SegmentBlock = {
      segment_id: "seg-001",
      doc_id: "01_saas_pricing_grid",
      order_index: 0,
      kind: "prose",
      raw_html: "<p>Annual billing saves 18%.</p>",
      plain_text: "Annual billing saves 18%.",
      surrounding_context: {
        document_title: "Northstar Cloud — Platform Pricing",
        heading_path: ["Platform Pricing Plans"],
        preceding_text: null,
        following_text: null,
        caption: null,
      },
      reading_mode: "detailed",
      char_count: 25,
      row_count: null,
    };

    const trace = createInitialTrace(seg, seg.plain_text, "corpus-v1", "abc12345");
    expect(trace.lineage.trace_id).toBe("tr-01_saas_pricing_grid-seg-001-abc12345");
    expect(trace.lineage.corpus_version).toBe("corpus-v1");
    expect(trace.lineage.parser_version).toBe("dom-walker-v1");
    expect(trace.lineage.prompt_uri).toBe("prompts:/domvox-baseline-js/1");
    expect(trace.lineage.label_source).toBe("baseline_naive");
    expect(trace.lineage.model_artifact_id).toBe("naive-js-baseline-v1");

    expect(() =>
      buildHumanReview({
        trace,
        verdict: "edit",
        script_listenability: "fail",
        voice_delivery: "pass",
        edited_spoken_text: "   ",
        failure_tags: ["raw_syntax"],
        notes: "",
        tts_engine: NEUTTS_ENGINE_ID,
        listened_duration_ms: 1200,
      }),
    ).toThrow();

    const review = buildHumanReview({
      trace,
      verdict: "edit",
      script_listenability: "fail",
      voice_delivery: "pass",
      edited_spoken_text: "Annual billing saves eighteen percent.",
      failure_tags: ["tts_mispronunciation", "tts_mispronunciation"],
      notes: "Spelled out percentage for clearer prosody.",
      tts_engine: NEUTTS_ENGINE_ID,
      listened_duration_ms: 1450.7,
    });
    expect(review.trace_id).toBe(trace.lineage.trace_id);
    expect(review.lineage.trace_id).toBe(trace.lineage.trace_id);
    expect(review.lineage.label_source).toBe("human_audio_verified");
    expect(review.failure_tags).toEqual(["tts_mispronunciation"]);
    expect(review.listened_duration_ms).toBe(1451);

    trace.human_review = review;
    const jsonl = serializeTracesToJsonl([trace]);
    expect(jsonl.endsWith("\n")).toBe(true);
    const parsed = JSON.parse(jsonl.trim());
    expect(parsed.human_review.review_id).toBe(review.review_id);
  });
});

describe("Bridge trace overlay matcher", () => {
  function makeSegment(overrides: Partial<SegmentBlock>): SegmentBlock {
    return {
      segment_id: "seg-003",
      doc_id: "01_saas_pricing_grid",
      order_index: 2,
      kind: "table",
      raw_html: "<table></table>",
      plain_text: "Monthly subscription tiers Starter Growth Scale Enterprise",
      surrounding_context: {
        document_title: "Northstar Cloud",
        heading_path: ["Pricing"],
        preceding_text: null,
        following_text: null,
        caption: "Monthly subscription tiers",
      },
      reading_mode: "detailed",
      char_count: 58,
      row_count: 6,
      ...overrides,
    };
  }

  function makeTeacherTrace(
    segment: SegmentBlock,
    promptUri: string,
    mode: "detailed" | "summary",
    spokenText: string,
    labelSource: AgentTrace["lineage"]["label_source"] = "teacher_agent",
  ): AgentTrace {
    const traceId = `tr-${promptUri.replace(/\W+/g, "")}-${mode}`;
    return {
      segment,
      spoken_text: spokenText,
      reading_mode: mode,
      lineage: {
        corpus_version: "corpus-v1",
        parser_version: "py-html-v1.0",
        prompt_uri: promptUri,
        trace_id: traceId,
        label_source: labelSource,
        model_artifact_id: "teacher:demo",
        provider_base_url: "https://api.example-provider.com/v1",
      },
      deterministic_checks: null,
      judge_review: null,
      human_review: null,
      latency_ms: 900,
      input_tokens: 100,
      output_tokens: 50,
      estimated_cost_usd: 0,
      created_at_iso: "2026-12-26T17:00:00Z",
    };
  }

  test("aligns Python seg ID onto JS walker order_index and prefers newest prompt version", () => {
    const jsSeg = makeSegment({ segment_id: "seg-003", order_index: 2, kind: "table" });
    const pySeg = makeSegment({
      segment_id: "01_saas_pricing_grid-seg-002",
      order_index: 2,
      kind: "table",
    });

    const older = makeTeacherTrace(pySeg, "prompts:/table-to-speech/1", "detailed", "Old v1.");
    const newer = makeTeacherTrace(pySeg, "prompts:/table-to-speech/2", "detailed", "New v2.");
    const naive = makeTeacherTrace(
      pySeg,
      "prompts:/domvox-baseline-js/1",
      "detailed",
      "Naive.",
      "baseline_naive",
    );

    const matched = matchBridgeTraceToSegment(jsSeg, [older, newer, naive], "detailed");
    expect(matched?.spoken_text).toBe("New v2.");
    expect(matched?.lineage.prompt_uri).toBe("prompts:/table-to-speech/2");
    expect(formatTraceSourceBadge(matched ?? undefined)).toEqual({
      label: "Teacher · v2",
      isTeacher: true,
      isStudent: false,
    });
    expect(formatTraceSourceBadge(naive)).toEqual({
      label: "JS Baseline",
      isTeacher: false,
      isStudent: false,
    });
  });

  test("falls back to summary trace when detailed is requested and ignores wrong doc or kind", () => {
    const jsSeg = makeSegment({
      doc_id: "06_large_28row_benchmark_table",
      segment_id: "seg-003",
      order_index: 2,
      kind: "table",
    });
    const pySeg = makeSegment({
      doc_id: "06_large_28row_benchmark_table",
      segment_id: "06_large_28row_benchmark_table-seg-002",
      order_index: 2,
      kind: "table",
    });

    const summaryTrace = makeTeacherTrace(
      pySeg,
      "prompts:/table-to-speech/2",
      "summary",
      "Next up is the benchmark sweep.",
    );
    const matched = matchBridgeTraceToSegment(jsSeg, [summaryTrace], "detailed");
    expect(matched?.spoken_text).toBe("Next up is the benchmark sweep.");
    expect(formatTraceSourceBadge(matched ?? undefined)).toEqual({
      label: "Teacher · v2 · summary",
      isTeacher: true,
      isStudent: false,
    });

    expect(
      matchBridgeTraceToSegment(makeSegment({ doc_id: "other_doc" }), [summaryTrace], "detailed"),
    ).toBeNull();
    expect(
      matchBridgeTraceToSegment(
        makeSegment({ doc_id: "06_large_28row_benchmark_table", kind: "prose" }),
        [summaryTrace],
        "detailed",
      ),
    ).toBeNull();
  });

  test("formats badges for student_onnx and guardrail fallback", () => {
    const seg = makeSegment({});
    const studentTrace = makeTeacherTrace(
      seg,
      "prompts:/student-system-prompt/1",
      "detailed",
      "Here is the monthly table.",
      "student_onnx",
    );
    expect(formatTraceSourceBadge(studentTrace)).toEqual({
      label: "Student ONNX · q4",
      isTeacher: false,
      isStudent: true,
    });
    expect(formatTraceSourceBadge(studentTrace, { usedFallback: true })).toEqual({
      label: "Fallback · JS",
      isTeacher: false,
      isStudent: false,
    });
  });
});

describe("Student ONNX prompt, guardrail, and look-ahead helpers", () => {
  test("renders Qwen3.5 non-thinking chat prompt and strips namespace from artifact ID", () => {
    expect(STUDENT_SYSTEM_PROMPT).toContain("hands-free listener");
    const seg: SegmentBlock = {
      segment_id: "seg-002",
      doc_id: "doc_1",
      order_index: 1,
      kind: "table",
      raw_html: "<table><tr><td>$29</td></tr></table>",
      plain_text: "$29",
      surrounding_context: {
        document_title: "Pricing",
        heading_path: ["Plans"],
        preceding_text: null,
        following_text: null,
        caption: "Monthly USD",
      },
      reading_mode: "detailed",
      char_count: 3,
      row_count: 1,
    };
    const userPrompt = formatStudentUserPrompt(seg, "detailed");
    expect(userPrompt).toContain("Reading mode: detailed");
    expect(userPrompt).toContain("Source HTML:\n<table><tr><td>$29</td></tr></table>");
    const chat = renderQwen35ChatPrompt("SYS", "USR");
    expect(chat).toBe(
      "<|im_start|>system\nSYS<|im_end|>\n<|im_start|>user\nUSR<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
    );
    expect(cleanStudentOutput('  "Tier\u2011one costs\u00a0$29."  ')).toBe("Tier-one costs $29.");
    expect(DEFAULT_STUDENT_MODEL_ID).toBe("Sor0ush/domvox-qwen3.5-0.8b-onnx");
    expect(buildSafeStudentArtifactId("Sor0ush/domvox-qwen3.5-0.8b-onnx")).toBe(
      "onnx:Sor0ush/domvox-qwen3.5-0.8b-onnx@q4",
    );
    expect(buildSafeStudentArtifactId("")).toBe(
      "onnx:Sor0ush/domvox-qwen3.5-0.8b-onnx@q4",
    );
    expect(buildSafeStudentArtifactId("/Sor0ush/domvox-qwen3.5-0.8b-onnx/")).toBe(
      "onnx:Sor0ush/domvox-qwen3.5-0.8b-onnx@q4",
    );
  });

  test("strips nested katex-html and footnote superscripts before checking parity", () => {
    const html =
      '<span class="katex-display"><span class="katex">' +
      '<span class="katex-mathml"><math><mrow><mi>x</mi><mo>=</mo><mn>42</mn></mrow></math></span>' +
      '<span class="katex-html" aria-hidden="true"><span><span>9999</span></span></span>' +
      "</span></span>";
    expect(extractVisibleTextForGuardrail(html)).toBe("x = 42");

    const pass = checkStudentOutputGuardrail(html, "Here is the equation: x equals forty-two.", "detailed", "math");
    expect(pass.passed).toBe(true);
    expect(pass.numericParityScore).toBe(1);

    const drop = checkStudentOutputGuardrail(html, "Here is the equation for x.", "detailed", "math");
    expect(drop.passed).toBe(false);
    expect(drop.missingNumbers).toContain("42");

    const dirty = checkStudentOutputGuardrail(
      html,
      "<think>hmm</think> **x** = 42 \\frac{1}{2}",
      "detailed",
      "math",
    );
    expect(dirty.passed).toBe(false);
    expect(dirty.hygienePassed).toBe(false);
    expect(dirty.hygieneViolations).toContain("think_tag");
    expect(dirty.hygieneViolations).toContain("markdown_emphasis");
    expect(dirty.hygieneViolations).toContain("latex_delimiter");
  });

  test("enforces summary anchors and unit families in guardrail", () => {
    const tableHtml =
      "<table><thead><tr><th>Plan</th><th>Price</th><th>Uptime</th></tr></thead>" +
      "<tbody><tr><td>A</td><td>$10</td><td>99.1%</td></tr>" +
      "<tr><td>B</td><td>$20</td><td>99.5%</td></tr>" +
      "<tr><td>C</td><td>$30</td><td>99.9%</td></tr></tbody></table>";
    const ok = checkStudentOutputGuardrail(
      tableHtml,
      "Here is a summary of three plans priced from 10 to 30 dollars with uptime up to 99.9 percent.",
      "summary",
      "table",
    );
    expect(ok.passed).toBe(true);

    const badUnit = checkStudentOutputGuardrail(
      tableHtml,
      "Here is a summary covering 10, 20, and 30 across plans.",
      "summary",
      "table",
    );
    expect(badUnit.passed).toBe(false);
    expect(badUnit.missingUnits).toContain("currency:USD");
    expect(badUnit.missingUnits).toContain("percent");
  });

  test("parses multi-digit decimal words and 'a <scale>' phrases in guardrail", () => {
    const html =
      "<table><tr><td>Uptime</td><td>99.95%</td></tr>" +
      "<tr><td>Calls</td><td>1,000,000</td></tr>" +
      "<tr><td>Cap</td><td>1,000</td></tr>" +
      "<tr><td>Price</td><td>$149</td></tr></table>";
    const res = checkStudentOutputGuardrail(
      html,
      "Here is the table: uptime is ninety-nine point ninety-five percent, calls are a million, cap is a thousand, and price is a hundred forty-nine dollars.",
      "detailed",
      "table",
    );
    expect(res.passed).toBe(true);
    expect(res.missingNumbers).toEqual([]);
  });

  test("computes structured look-ahead indices and rewrite cache keys", () => {
    const makeSeg = (id: string, kind: SegmentBlock["kind"]): SegmentBlock => ({
      segment_id: id,
      doc_id: "doc",
      order_index: 0,
      kind,
      raw_html: `<p>${id}</p>`,
      plain_text: id,
      surrounding_context: {
        document_title: null,
        heading_path: [],
        preceding_text: null,
        following_text: null,
        caption: null,
      },
      reading_mode: "detailed",
      char_count: id.length,
      row_count: null,
    });
    const list = [
      makeSeg("s0", "prose"),
      makeSeg("s1", "prose"),
      makeSeg("s2", "table"),
      makeSeg("s3", "prose"),
      makeSeg("s4", "math"),
      makeSeg("s5", "table"),
    ];
    expect(computeStudentLookaheadIndices(0, list, 2, 6)).toEqual([2, 4]);
    const k1 = buildRewriteCacheKey("repo/m", "s2", "detailed", "<table>1</table>");
    const k2 = buildRewriteCacheKey("repo/m", "s2", "summary", "<table>1</table>");
    const k3 = buildRewriteCacheKey("repo/other", "s2", "detailed", "<table>1</table>");
    expect(k1).not.toBe(k2);
    expect(k1).not.toBe(k3);
  });

  test("patches Qwen3.5 runtime metadata, vision_config, and RoPE deltas", () => {
    const model = {
      config: { head_dim: 256, num_key_value_heads: 2 } as {
        head_dim: number;
        num_key_value_heads: number;
        vision_config?: { spatial_merge_size?: number };
      },
      sessions: {
        model: {
          inputMetadata: [
            {
              name: "past_key_values.3.key",
              shape: ["batch_size", 2, "past_sequence_length", "kv_cache_dim"],
            },
            {
              name: "past_key_values.3.value",
              shape: ["batch_size", "num_kv_heads", "past_sequence_length", 0],
            },
            {
              name: "past_conv.0",
              shape: ["batch_size", 6144, 3],
            },
            {
              name: "past_recurrent.0",
              shape: ["batch_size", 16, 128, 128],
            },
          ],
        },
      },
      _get_text_only_rope_index: undefined as
        | ((
            inputIds: { dims: readonly number[]; data?: ArrayLike<bigint | number> },
            attentionMask?: { dims: readonly number[]; data?: ArrayLike<bigint | number> } | null,
          ) => [unknown, unknown])
        | undefined,
    };

    const summary = patchQwen35Runtime(model, (dtype, data, dims) => ({ dtype, data, dims }));
    expect(summary).toEqual({ patchedInputs: 2, headDim: 256, numKvHeads: 2 });
    expect(model.config.vision_config?.spatial_merge_size).toBe(2);
    expect(model.sessions.model.inputMetadata[0].shape).toEqual([
      "batch_size",
      2,
      "past_sequence_length",
      256,
    ]);
    expect(model.sessions.model.inputMetadata[1].shape).toEqual([
      "batch_size",
      2,
      "past_sequence_length",
      256,
    ]);
    expect(model.sessions.model.inputMetadata[2].shape).toEqual(["batch_size", 6144, 3]);
    expect(model.sessions.model.inputMetadata[3].shape).toEqual(["batch_size", 16, 128, 128]);

    // 1. Unpadded attention mask [1, 1, 1, 1, 1] -> deltas = [[0n]]
    const [posUnpadded, deltasUnpadded] = model._get_text_only_rope_index!(
      { dims: [1, 5] },
      { dims: [1, 5], data: new BigInt64Array([1n, 1n, 1n, 1n, 1n]) },
    ) as [
      { dtype: string; data: BigInt64Array; dims: number[] },
      { dtype: string; data: BigInt64Array; dims: number[] },
    ];
    expect(posUnpadded.dims).toEqual([3, 1, 5]);
    expect(Array.from(posUnpadded.data)).toEqual([
      0n, 1n, 2n, 3n, 4n,
      0n, 1n, 2n, 3n, 4n,
      0n, 1n, 2n, 3n, 4n,
    ]);
    expect(deltasUnpadded.dims).toEqual([1, 1]);
    expect(Array.from(deltasUnpadded.data)).toEqual([0n]);

    // 2. Left-padded attention mask [0, 0, 1, 1, 1] -> positions [1, 1, 0, 1, 2], deltas = [[-2n]]
    const [posPadded, deltasPadded] = model._get_text_only_rope_index!(
      { dims: [1, 5] },
      { dims: [1, 5], data: new BigInt64Array([0n, 0n, 1n, 1n, 1n]) },
    ) as [
      { dtype: string; data: BigInt64Array; dims: number[] },
      { dtype: string; data: BigInt64Array; dims: number[] },
    ];
    expect(posPadded.dims).toEqual([3, 1, 5]);
    expect(Array.from(posPadded.data)).toEqual([
      1n, 1n, 0n, 1n, 2n,
      1n, 1n, 0n, 1n, 2n,
      1n, 1n, 0n, 1n, 2n,
    ]);
    expect(deltasPadded.dims).toEqual([1, 1]);
    expect(Array.from(deltasPadded.data)).toEqual([-2n]);

    // 3. Missing attention mask with batchSize=2 -> [0, 1, 2] per row, deltas = [[0n], [0n]]
    const [posNoMask, deltasNoMask] = model._get_text_only_rope_index!(
      { dims: [2, 3] },
      null,
    ) as [
      { dtype: string; data: BigInt64Array; dims: number[] },
      { dtype: string; data: BigInt64Array; dims: number[] },
    ];
    expect(posNoMask.dims).toEqual([3, 2, 3]);
    expect(Array.from(posNoMask.data)).toEqual([
      0n, 1n, 2n, 0n, 1n, 2n,
      0n, 1n, 2n, 0n, 1n, 2n,
      0n, 1n, 2n, 0n, 1n, 2n,
    ]);
    expect(deltasNoMask.dims).toEqual([2, 1]);
    expect(Array.from(deltasNoMask.data)).toEqual([0n, 0n]);

    // 4. Nested text_config (qwen3_5 OPT config.json layout) resolves headDim & numKvHeads
    const optModel: PatchableQwen35Model = {
      config: {
        text_config: { head_dim: 256, num_key_value_heads: 2 },
        vision_config: { spatial_merge_size: 2 },
      },
      sessions: {
        decoder_model_merged: {
          inputMetadata: [
            { name: "past_key_values.3.key", shape: ["batch_size", 2, "past_seq", "kv_cache_dim"] },
          ],
        },
      },
    };
    const optSummary = patchQwen35Runtime(optModel, (dtype, data, dims) => ({ dtype, data, dims }));
    expect(optSummary).toEqual({ patchedInputs: 1, headDim: 256, numKvHeads: 2 });
    expect(optModel.sessions?.decoder_model_merged?.inputMetadata?.[0]?.shape).toEqual([
      "batch_size",
      2,
      "past_seq",
      256,
    ]);
  });

  test("evicts stale qwen3_5_text / model_q4f16 browser cache entries without touching other models", async () => {
    const makeMockCache = (entries: Record<string, unknown>): { cache: BrowserCacheLike; keys: () => string[] } => {
      const store = new Map<string, unknown>(Object.entries(entries));
      return {
        cache: {
          async keys() {
            return Array.from(store.keys()).map((url) => ({ url }));
          },
          async match(req) {
            const url = typeof req === "string" ? req : req.url;
            if (!store.has(url)) return undefined;
            const val = store.get(url);
            return {
              clone() {
                return {
                  async json() {
                    if (val instanceof Error) throw val;
                    return val;
                  },
                };
              },
            };
          },
          async delete(req) {
            const url = typeof req === "string" ? req : req.url;
            return store.delete(url);
          },
        },
        keys: () => Array.from(store.keys()),
      };
    };

    const stale = makeMockCache({
      "https://huggingface.co/Sor0ush/domvox-qwen3.5-0.8b-onnx/resolve/main/config.json": {
        model_type: "qwen3_5_text",
        "transformers.js_config": { use_external_data_format: { model: 1 } },
      },
      "https://huggingface.co/Sor0ush/domvox-qwen3.5-0.8b-onnx/resolve/main/onnx/model_q4f16.onnx_data": {},
      "https://huggingface.co/Supertone/supertonic-3/resolve/main/config.json": { model_type: "supertonic" },
    });
    expect(await evictStaleModelCacheEntries(stale.cache, "Sor0ush/domvox-qwen3.5-0.8b-onnx")).toBe(2);
    expect(stale.keys()).toEqual([
      "https://huggingface.co/Supertone/supertonic-3/resolve/main/config.json",
    ]);

    const fresh = makeMockCache({
      "https://huggingface.co/Sor0ush/domvox-qwen3.5-0.8b-onnx/resolve/main/config.json": {
        model_type: "qwen3_5",
        "transformers.js_config": { use_external_data_format: { embed_tokens: 1, decoder_model_merged: 1 } },
      },
      "https://huggingface.co/Sor0ush/domvox-qwen3.5-0.8b-onnx/resolve/main/onnx/embed_tokens_q4.onnx_data": {},
      "https://huggingface.co/Supertone/supertonic-3/resolve/main/config.json": { model_type: "supertonic" },
    });
    expect(await evictStaleModelCacheEntries(fresh.cache, "Sor0ush/domvox-qwen3.5-0.8b-onnx")).toBe(0);
    expect(fresh.keys().length).toBe(3);

    expect(
      await evictStaleModelCacheEntries(fresh.cache, "Sor0ush/domvox-qwen3.5-0.8b-onnx", {
        forceAll: true,
      }),
    ).toBe(2);
    expect(fresh.keys()).toEqual([
      "https://huggingface.co/Supertone/supertonic-3/resolve/main/config.json",
    ]);
  });

  test("TtsManager.cancelPending drops stale queued items while preserving keepSegmentId", async () => {
    const statuses: Array<[string, string]> = [];
    const manager = new TtsManager({
      onSegmentStatus: (segmentId, status) => {
        statuses.push([segmentId, status]);
      },
    });
    const priv = manager as unknown as {
      queue: Array<{ segmentId: string; reject: (err: Error) => void }>;
      statuses: Map<string, string>;
    };
    const rejected: string[] = [];
    priv.queue.push(
      { segmentId: "seg-002", reject: () => rejected.push("seg-002") },
      { segmentId: "seg-010", reject: () => rejected.push("seg-010") },
      { segmentId: "seg-003", reject: () => rejected.push("seg-003") },
    );
    priv.statuses.set("seg-002", "queued");
    priv.statuses.set("seg-010", "queued");
    priv.statuses.set("seg-003", "queued");

    manager.cancelPending("seg-010");
    expect(rejected).toEqual(["seg-003", "seg-002"]);
    expect(priv.queue.map((item) => item.segmentId)).toEqual(["seg-010"]);
    expect(manager.getStatus("seg-002")).toBe("idle");
    expect(manager.getStatus("seg-003")).toBe("idle");
    expect(manager.getStatus("seg-010")).toBe("queued");
    expect(statuses.some(([id, st]) => id === "seg-002" && st === "idle")).toBe(true);
  });

  test("PlaybackQueueController pauses cleanly during gapTimer and loading, and rewinds", async () => {
    const states: string[] = [];
    const manager = new TtsManager();
    let cancelled = 0;
    const origCancel = manager.cancelPending.bind(manager);
    manager.cancelPending = (keepId?: string) => {
      cancelled += 1;
      origCancel(keepId);
    };

    const items = [
      { segmentId: "seg-001", text: "First segment.", kind: "prose" as const },
      { segmentId: "seg-002", text: "Second segment.", kind: "prose" as const },
    ];
    const controller = new PlaybackQueueController(manager, {
      getItems: () => items,
      getSettings: () => ({
        language: "en",
        voice: "amelia",
        steps: 5,
        speed: 1,
        pauseMs: 200,
      }),
      onStateChange: (st) => {
        states.push(st);
      },
      onActiveSegmentChange: () => {},
    });

    const priv = controller as unknown as {
      state: string;
      activeIndex: number;
      pausedOffsetSec: number;
      gapTimer: ReturnType<typeof setTimeout> | null;
      activeSource: object | null;
      activeAudioEl: { currentTime: number } | null;
      playSegmentAt: (idx: number) => Promise<void>;
    };

    // 1. Pause during inter-segment gapTimer transitions straight to paused and clears timer.
    let gapFired = false;
    priv.state = "playing";
    priv.activeIndex = 0;
    priv.activeSource = null;
    priv.activeAudioEl = null;
    priv.gapTimer = setTimeout(() => {
      gapFired = true;
    }, 50);
    controller.pause();
    expect(controller.getState()).toBe("paused");
    expect(priv.gapTimer).toBeNull();
    expect(cancelled).toBeGreaterThanOrEqual(1);
    await new Promise((resolve) => setTimeout(resolve, 70));
    expect(gapFired).toBe(false);

    // 2. Pause during loading transitions to paused and play() replays the active segment.
    priv.state = "loading";
    priv.activeIndex = 1;
    controller.pause();
    expect(controller.getState()).toBe("paused");

    let replayedIdx = -1;
    priv.playSegmentAt = async (idx: number) => {
      replayedIdx = idx;
    };
    await controller.play();
    expect(replayedIdx).toBe(1);

    // 3. Rewind(5) subtracts 5s within segment when paused past 1.5s, and jumps back near 0s.
    priv.state = "paused";
    priv.activeIndex = 1;
    priv.pausedOffsetSec = 8;
    controller.rewind(5);
    expect(priv.pausedOffsetSec).toBe(3);

    priv.pausedOffsetSec = 0.5;
    controller.rewind(5);
    expect(controller.getActiveIndex()).toBe(0);
  });
});
