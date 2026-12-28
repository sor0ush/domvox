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

export const NEUTTS_ENGINE_ID = "neutts-mini-1-wasm" as const;
export const NEUTTS_MODEL_ID = "brevitech/neutts-mini-1-web";
export const NEUTTS_ENGINE_MODULE_URL =
  "https://brevitech-tools.static.hf.space/vendor/neutts/neutts-web.mjs";
export const NEUTTS_ENGINE_WASM_URL =
  "https://brevitech-tools.static.hf.space/vendor/neutts/neutts-web.wasm";
export const NEUTTS_SAMPLE_RATE = 24000;

export const TTS_ENGINE_IDS = [NEUTTS_ENGINE_ID, SUPERTONIC_ENGINE_ID] as const;
export type TtsEngineId = (typeof TTS_ENGINE_IDS)[number];
export const DEFAULT_TTS_ENGINE_ID: TtsEngineId = NEUTTS_ENGINE_ID;

export const TTS_ENGINE_LABELS: Readonly<Record<TtsEngineId, string>> = {
  [SUPERTONIC_ENGINE_ID]: "Supertonic 3 (ONNX · 44.1 kHz)",
  [NEUTTS_ENGINE_ID]: "NeuTTS Mini 1 (WASM · 24 kHz)",
};

export const NEUTTS_LANGUAGES = [
  "en",
  "en-GB",
  "de",
  "es",
  "fr",
  "it",
  "pt",
  "ko",
  "zh",
] as const;
export type NeuTtsLanguage = (typeof NEUTTS_LANGUAGES)[number];

export const NEUTTS_LANGUAGE_LABELS: Readonly<Record<NeuTtsLanguage, string>> = {
  en: "English (US)",
  "en-GB": "English (UK)",
  de: "German",
  es: "Spanish",
  fr: "French",
  it: "Italian",
  pt: "Portuguese",
  ko: "Korean",
  zh: "Chinese",
};

export const NEUTTS_VOICES = [
  "amelia",
  "oscar",
  "jonas",
  "lena",
  "felix",
  "lucia",
  "carmen",
  "diego",
  "camille",
  "chloe",
  "louis",
  "giulia",
  "marco",
  "minji",
  "junho",
  "rafael",
  "beatriz",
  "wei",
  "mei",
  "hao",
] as const;
export type NeuTtsVoice = (typeof NEUTTS_VOICES)[number];

export interface NeuTtsVoicePreset {
  id: NeuTtsVoice;
  label: string;
  language: NeuTtsLanguage;
  gender: "F" | "M";
  transcript: string;
}

export const NEUTTS_VOICE_PRESETS: readonly NeuTtsVoicePreset[] = [
  {
    id: "amelia",
    label: "amelia (en · F)",
    language: "en",
    gender: "F",
    transcript: "It is part of the National Underground Railroad Network",
  },
  {
    id: "oscar",
    label: "oscar (en · M)",
    language: "en",
    gender: "M",
    transcript: "Bitcoin mining can be done with graphics cards",
  },
  {
    id: "jonas",
    label: "jonas (de · M)",
    language: "de",
    gender: "M",
    transcript: "jeden, vom König bis zum einfachen Bürger.",
  },
  {
    id: "lena",
    label: "lena (de · F)",
    language: "de",
    gender: "F",
    transcript: "Partikeln – Neutronen und Protonen.",
  },
  {
    id: "felix",
    label: "felix (de · M)",
    language: "de",
    gender: "M",
    transcript: "Man darf gespannt sein, was aus der Tastatur werden wird, wenn etwas",
  },
  {
    id: "lucia",
    label: "lucia (es · F)",
    language: "es",
    gender: "F",
    transcript: "en las aves que todavía las asemejan a los dinosaurios.",
  },
  {
    id: "carmen",
    label: "carmen (es · F)",
    language: "es",
    gender: "F",
    transcript: "Un ejemplo es visitar, tomar fotografías",
  },
  {
    id: "diego",
    label: "diego (es · M)",
    language: "es",
    gender: "M",
    transcript: "Sus adeptos se proponen adoptar ciertas formas de vida",
  },
  {
    id: "camille",
    label: "camille (fr · F)",
    language: "fr",
    gender: "F",
    transcript: "Il peut être tiré en fil fin, qui peut être tordu",
  },
  {
    id: "chloe",
    label: "chloe (fr · F)",
    language: "fr",
    gender: "F",
    transcript: "Il peut être tiré en fil fin, qui peut être tordu et tressé.",
  },
  {
    id: "louis",
    label: "louis (fr · M)",
    language: "fr",
    gender: "M",
    transcript: "très vivante des penchants spirituels de Muhammad.",
  },
  {
    id: "giulia",
    label: "giulia (it · F)",
    language: "it",
    gender: "F",
    transcript: "Il termine acaro è usato formalmente dagli entomologi",
  },
  {
    id: "marco",
    label: "marco (it · M)",
    language: "it",
    gender: "M",
    transcript: "gli studenti possono accedere alle informazioni in qualsiasi momento.",
  },
  {
    id: "minji",
    label: "minji (ko · F)",
    language: "ko",
    gender: "F",
    transcript: "잠수함은 물밑에서 움직이도록 설계된 배이며,",
  },
  {
    id: "junho",
    label: "junho (ko · M)",
    language: "ko",
    gender: "M",
    transcript: "이십 세기의 연구에 따르면 숨겨지거나 나타나는 두 가지 유전적",
  },
  {
    id: "rafael",
    label: "rafael (pt · M)",
    language: "pt",
    gender: "M",
    transcript: "quilômetros de espessura no lado visível",
  },
  {
    id: "beatriz",
    label: "beatriz (pt · F)",
    language: "pt",
    gender: "F",
    transcript: "pode decidir que criar um bebê não é do interesse deles,",
  },
  {
    id: "wei",
    label: "wei (zh · M)",
    language: "zh",
    gender: "M",
    transcript: "原子如此微小,以至于这句话末尾的句号处可以",
  },
  {
    id: "mei",
    label: "mei (zh · F)",
    language: "zh",
    gender: "F",
    transcript: "薄墙不可能长时间抵抗得住一次坚决的",
  },
  {
    id: "hao",
    label: "hao (zh · M)",
    language: "zh",
    gender: "M",
    transcript: "土耳其三面环海：西面是爱琴海，北面是黑海",
  },
];

export const NEUTTS_VOICE_MAP: Readonly<Record<string, NeuTtsVoicePreset>> = Object.fromEntries(
  NEUTTS_VOICE_PRESETS.map((preset) => [preset.id, preset]),
);

export function getNeuTtsAssetUrl(
  relativePath: string,
  modelId: string = NEUTTS_MODEL_ID,
): string {
  const normalized = relativePath.replace(/^\/+/, "");
  return `https://huggingface.co/${modelId}/resolve/main/${normalized}`;
}

export function getNeuTtsMaxChunkChars(language: string): number {
  const base = language.split("-")[0];
  if (base === "zh") return 50;
  if (base === "ko") return 90;
  return 220;
}

export function getDefaultVoiceForEngine(engineId: TtsEngineId, language: string): string {
  if (engineId === SUPERTONIC_ENGINE_ID) return "F1";
  const base = language.split("-")[0];
  const match = NEUTTS_VOICE_PRESETS.find((preset) => preset.language === base);
  return match?.id ?? "amelia";
}

export function stripAnyLanguageTag(text: string): string {
  const trimmed = text.trim();
  const outer = trimmed.match(/^<([a-z]{2}(?:-[A-Z]{2})?)>([\s\S]*?)<\/\1>$/i);
  const clean = outer ? outer[2].trim() : trimmed;
  return clean.replace(/^<([a-z]{2}(?:-[A-Z]{2})?)>\s*/i, "").trim();
}

export interface TtsSynthesisParams {
  text: string;
  language: string;
  voice: string;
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
  if (!Number.isFinite(speed)) return 1;
  return Math.max(0.5, Math.min(2, Math.round(speed * 100) / 100));
}

export function clampSupertonicSpeed(speed: number): number {
  if (!Number.isFinite(speed)) return 1;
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
