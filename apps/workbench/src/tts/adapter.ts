export const SUPERTONIC_VOICES = [
  "F1",
  "F2",
  "F3",
  "F4",
  "F5",
  "M1",
  "M2",
  "M3",
  "M4",
  "M5",
] as const;
export type SupertonicVoice = (typeof SUPERTONIC_VOICES)[number];

export const SUPERTONIC_LANGUAGES = [
  "en",
  "ko",
  "ja",
  "ar",
  "bg",
  "cs",
  "da",
  "de",
  "el",
  "es",
  "et",
  "fi",
  "fr",
  "hi",
  "hr",
  "hu",
  "id",
  "it",
  "lt",
  "lv",
  "nl",
  "pl",
  "pt",
  "ro",
  "ru",
  "sk",
  "sl",
  "sv",
  "tr",
  "uk",
  "vi",
  "na",
] as const;
export type SupertonicLanguage = (typeof SUPERTONIC_LANGUAGES)[number];

export const SUPERTONIC_LANGUAGE_LABELS: Readonly<Record<SupertonicLanguage, string>> = {
  en: "English (<en>)",
  ko: "Korean (<ko>)",
  ja: "Japanese (<ja>)",
  ar: "Arabic (<ar>)",
  bg: "Bulgarian (<bg>)",
  cs: "Czech (<cs>)",
  da: "Danish (<da>)",
  de: "German (<de>)",
  el: "Greek (<el>)",
  es: "Spanish (<es>)",
  et: "Estonian (<et>)",
  fi: "Finnish (<fi>)",
  fr: "French (<fr>)",
  hi: "Hindi (<hi>)",
  hr: "Croatian (<hr>)",
  hu: "Hungarian (<hu>)",
  id: "Indonesian (<id>)",
  it: "Italian (<it>)",
  lt: "Lithuanian (<lt>)",
  lv: "Latvian (<lv>)",
  nl: "Dutch (<nl>)",
  pl: "Polish (<pl>)",
  pt: "Portuguese (<pt>)",
  ro: "Romanian (<ro>)",
  ru: "Russian (<ru>)",
  sk: "Slovak (<sk>)",
  sl: "Slovenian (<sl>)",
  sv: "Swedish (<sv>)",
  tr: "Turkish (<tr>)",
  uk: "Ukrainian (<uk>)",
  vi: "Vietnamese (<vi>)",
  na: "Auto (<na>)",
};

export const SUPERTONIC_SAMPLE_RATE = 44100;
export const SUPERTONIC_ENGINE_ID = "supertonic-3-onnx";
export const SUPERTONIC_MODEL_ID = "Supertone/supertonic-3";

export interface TtsSynthesisParams {
  text: string;
  language: SupertonicLanguage;
  voice: SupertonicVoice;
  steps: number;
  speed: number;
}

export interface TtsSynthesisResult {
  pcm: Float32Array;
  sampleRate: number;
  durationMs: number;
  latencyMs: number;
  engineId: string;
}

export interface TtsProgressEvent {
  status: string;
  file?: string;
  progress?: number;
  loaded?: number;
  total?: number;
  message?: string;
}

export interface TtsEngineAdapter {
  readonly engineId: string;
  readonly modelId: string;
  readonly sampleRate: number;
  readonly backend?: string;
  init(onProgress?: (event: TtsProgressEvent) => void): Promise<void>;
  synthesize(params: TtsSynthesisParams): Promise<TtsSynthesisResult>;
  dispose(): Promise<void>;
}

const OUTER_LANG_TAG_RE = new RegExp(
  `^\\s*<(${SUPERTONIC_LANGUAGES.join("|")})>([\\s\\S]*?)</\\1>\\s*$`,
  "i",
);

const LEADING_LANG_TAG_RE = new RegExp(
  `^\\s*<(${SUPERTONIC_LANGUAGES.join("|")})>\\s*`,
  "i",
);

const EMOJI_PATTERN =
  /[\u{1F600}-\u{1F64F}\u{1F300}-\u{1F5FF}\u{1F680}-\u{1F6FF}\u{1F700}-\u{1F77F}\u{1F780}-\u{1F7FF}\u{1F800}-\u{1F8FF}\u{1F900}-\u{1F9FF}\u{1FA00}-\u{1FA6F}\u{1FA70}-\u{1FAFF}\u{2600}-\u{26FF}\u{2700}-\u{27BF}\u{1F1E6}-\u{1F1FF}]+/gu;

const SYMBOL_REPLACEMENTS: ReadonlyArray<readonly [string, string]> = [
  ["–", "-"],
  ["‑", "-"],
  ["—", "-"],
  ["_", " "],
  ["\u201C", '"'],
  ["\u201D", '"'],
  ["\u2018", "'"],
  ["\u2019", "'"],
  ["´", "'"],
  ["`", "'"],
  ["[", " "],
  ["]", " "],
  ["|", " "],
  ["/", " "],
  ["#", " "],
  ["→", " "],
  ["←", " "],
];

const EXPR_REPLACEMENTS: ReadonlyArray<readonly [string, string]> = [
  ["@", " at "],
  ["e.g.,", "for example, "],
  ["i.e.,", "that is, "],
];

const TERMINAL_PUNCT_RE = /[.!?;:,'")\]}…。」』】〉》›»]$/;

function stripOuterLanguageTag(text: string): string {
  const trimmed = text.trim();
  const outerMatch = trimmed.match(OUTER_LANG_TAG_RE);
  let clean = outerMatch ? outerMatch[2].trim() : trimmed;
  clean = clean.replace(LEADING_LANG_TAG_RE, "").trim();
  return clean;
}

export function wrapWithLanguageTag(text: string, language: SupertonicLanguage): string {
  const clean = stripOuterLanguageTag(text);
  return `<${language}>${clean}</${language}>`;
}

export function getVoiceStyleUrl(
  voice: SupertonicVoice,
  modelId: string = SUPERTONIC_MODEL_ID,
): string {
  return `https://huggingface.co/${modelId}/resolve/main/voice_styles/${voice}.json`;
}

export function getModelAssetUrl(
  relativePath: string,
  modelId: string = SUPERTONIC_MODEL_ID,
): string {
  const normalized = relativePath.replace(/^\/+/, "");
  return `https://huggingface.co/${modelId}/resolve/main/${normalized}`;
}

export function getMaxChunkCharsForLanguage(language: SupertonicLanguage): number {
  return language === "ko" || language === "ja" ? 120 : 280;
}

export function preprocessSupertonic3Text(
  text: string,
  language: SupertonicLanguage,
): string {
  let clean = stripOuterLanguageTag(text).normalize("NFKD");
  clean = clean.replace(EMOJI_PATTERN, "");

  for (const [source, replacement] of SYMBOL_REPLACEMENTS) {
    clean = clean.replaceAll(source, replacement);
  }

  clean = clean.replace(/[♥☆♡©\\]/g, "");

  for (const [source, replacement] of EXPR_REPLACEMENTS) {
    clean = clean.replaceAll(source, replacement);
  }

  clean = clean
    .replace(/ ,/g, ",")
    .replace(/ \./g, ".")
    .replace(/ !/g, "!")
    .replace(/ \?/g, "?")
    .replace(/ ;/g, ";")
    .replace(/ :/g, ":")
    .replace(/ '/g, "'");

  while (clean.includes('""')) clean = clean.replace('""', '"');
  while (clean.includes("''")) clean = clean.replace("''", "'");
  while (clean.includes("``")) clean = clean.replace("``", "`");

  clean = clean.replace(/\s+/g, " ").trim();
  if (clean && !TERMINAL_PUNCT_RE.test(clean)) {
    clean = `${clean}.`;
  }

  return `<${language}>${clean}</${language}>`;
}

export interface EncodedSupertonic3Text {
  textIds: BigInt64Array;
  textMask: Float32Array;
  length: number;
}

export function encodeSupertonic3Text(
  text: string,
  language: SupertonicLanguage,
  indexer: readonly number[],
): EncodedSupertonic3Text {
  const processed = preprocessSupertonic3Text(text, language);
  const ids: bigint[] = [];

  for (const ch of processed) {
    const cp = ch.codePointAt(0);
    const id = cp !== undefined && cp < indexer.length ? indexer[cp] : -1;
    if (id !== undefined && id >= 0) {
      ids.push(BigInt(id));
    }
  }

  if (ids.length === 0) {
    const fallback = indexer[46] !== undefined && indexer[46] >= 0 ? indexer[46] : 0;
    ids.push(BigInt(fallback));
  }

  return {
    textIds: BigInt64Array.from(ids),
    textMask: new Float32Array(ids.length).fill(1.0),
    length: ids.length,
  };
}

export function clampDenoisingSteps(steps: number): number {
  if (!Number.isFinite(steps)) return 5;
  return Math.max(2, Math.min(10, Math.round(steps)));
}

export function clampSpeed(speed: number): number {
  if (!Number.isFinite(speed)) return 1.05;
  return Math.max(0.7, Math.min(1.5, Math.round(speed * 100) / 100));
}

export function chunkTextForTts(text: string, maxChars = 280): string[] {
  const normalized = text.replace(/\s+/g, " ").trim();
  if (!normalized) return [];
  if (normalized.length <= maxChars) return [normalized];

  const sentences = normalized.match(/[^.!?]+[.!?]*\s*/g) ?? [normalized];
  const chunks: string[] = [];
  let current = "";

  const pushSplitLong = (segment: string): void => {
    const clauses = segment.split(/(?<=[,;:])\s+/);
    let buf = "";
    for (const clause of clauses) {
      const candidate = buf ? `${buf} ${clause}` : clause;
      if (candidate.length <= maxChars) {
        buf = candidate;
        continue;
      }
      if (buf) {
        chunks.push(buf.trim());
        buf = "";
      }
      if (clause.length <= maxChars) {
        buf = clause;
        continue;
      }
      const words = clause.split(/\s+/);
      let wordBuf = "";
      for (const word of words) {
        const next = wordBuf ? `${wordBuf} ${word}` : word;
        if (next.length <= maxChars) {
          wordBuf = next;
        } else {
          if (wordBuf) chunks.push(wordBuf.trim());
          wordBuf = word;
        }
      }
      if (wordBuf) buf = wordBuf;
    }
    if (buf.trim()) chunks.push(buf.trim());
  };

  for (const rawSentence of sentences) {
    const sentence = rawSentence.trim();
    if (!sentence) continue;
    const candidate = current ? `${current} ${sentence}` : sentence;
    if (candidate.length <= maxChars) {
      current = candidate;
    } else {
      if (current) {
        chunks.push(current.trim());
        current = "";
      }
      if (sentence.length <= maxChars) {
        current = sentence;
      } else {
        pushSplitLong(sentence);
      }
    }
  }
  if (current.trim()) {
    chunks.push(current.trim());
  }
  return chunks;
}
