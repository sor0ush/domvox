import type { BlockKind, ReadingMode } from "../../../../contracts/schema.ts";

export interface StudentGuardrailResult {
  passed: boolean;
  numericParityScore: number;
  hygienePassed: boolean;
  missingNumbers: string[];
  missingUnits: string[];
  hygieneViolations: string[];
  reason: string;
}

const ENTITY_MAP: Readonly<Record<string, string>> = {
  nbsp: " ",
  amp: "&",
  lt: "<",
  gt: ">",
  quot: '"',
  apos: "'",
  middot: " ",
  ndash: "–",
  mdash: "—",
  minus: "-",
  times: "×",
  euro: "€",
  pound: "£",
  yen: "¥",
  plusmn: "±",
  ge: "≥",
  le: "≤",
  check: "✓",
};

const WORD_ONES: Readonly<Record<string, number>> = {
  zero: 0,
  one: 1,
  two: 2,
  three: 3,
  four: 4,
  five: 5,
  six: 6,
  seven: 7,
  eight: 8,
  nine: 9,
  ten: 10,
  eleven: 11,
  twelve: 12,
  thirteen: 13,
  fourteen: 14,
  fifteen: 15,
  sixteen: 16,
  seventeen: 17,
  eighteen: 18,
  nineteen: 19,
};

const WORD_TENS: Readonly<Record<string, number>> = {
  twenty: 20,
  thirty: 30,
  forty: 40,
  fifty: 50,
  sixty: 60,
  seventy: 70,
  eighty: 80,
  ninety: 90,
};

const WORD_SCALES: Readonly<Record<string, number>> = {
  thousand: 1_000,
  million: 1_000_000,
  billion: 1_000_000_000,
};

const WORD_ORDINALS: Readonly<Record<string, number>> = {
  first: 1,
  second: 2,
  third: 3,
  fourth: 4,
  fifth: 5,
  sixth: 6,
  seventh: 7,
  eighth: 8,
  ninth: 9,
  tenth: 10,
  eleventh: 11,
  twelfth: 12,
  thirteenth: 13,
  fourteenth: 14,
  fifteenth: 15,
  sixteenth: 16,
  seventeenth: 17,
  eighteenth: 18,
  nineteenth: 19,
  twentieth: 20,
  thirtieth: 30,
};

const VOID_TAGS = new Set([
  "area",
  "base",
  "br",
  "col",
  "embed",
  "hr",
  "img",
  "input",
  "link",
  "meta",
  "param",
  "source",
  "track",
  "wbr",
]);

const HARD_SKIP_TAGS = new Set(["script", "style", "head", "title", "noscript"]);

const UNIT_CHECKS: ReadonlyArray<readonly [string, RegExp, RegExp]> = [
  ["currency:USD", /\$|\bUSD\b/, /\$|dollars?|usd|u\.s\.\s+dollars?|cents?/i],
  ["currency:EUR", /€|\bEUR\b/, /€|euros?|eur/i],
  ["currency:GBP", /£|\bGBP\b/, /£|pounds?|gbp|sterling/i],
  ["percent", /%|\bpercent(?:age)?\b/i, /%|percent|percentage|per\s+cent/i],
];

const HYGIENE_RULES: ReadonlyArray<readonly [string, RegExp]> = [
  ["think_tag", /<\/?think\b/i],
  ["markdown_emphasis", /\*\*|__|~~/],
  ["markdown_code", /`/],
  ["markdown_heading", /^\s*#{1,6}\s+/m],
  ["markdown_pipe", /\|/],
  ["latex_delimiter", /\$\$|\\[a-zA-Z]+|\\[\[\]()]/],
  ["raw_html_tag", /<[a-zA-Z/][^>]*>/],
  ["unpronounced_glyph", /[✓✗↑↓±≥≤∑∞√∈×→]/],
];

function decodeHtmlEntities(input: string): string {
  return input.replace(/&(#x[0-9a-fA-F]+|#\d+|[a-zA-Z]+);/g, (full, entity: string) => {
    const low = entity.toLowerCase();
    if (low in ENTITY_MAP) return ENTITY_MAP[low];
    if (low.startsWith("#x")) {
      const code = Number.parseInt(low.slice(2), 16);
      return Number.isFinite(code) ? String.fromCodePoint(code) : full;
    }
    if (low.startsWith("#")) {
      const code = Number.parseInt(low.slice(1), 10);
      return Number.isFinite(code) ? String.fromCodePoint(code) : full;
    }
    return full;
  });
}

function extractAttr(attrs: string, name: string): string {
  const re = new RegExp(`\\b${name}\\s*=\\s*(?:"([^"]*)"|'([^']*)'|([^\\s>]+))`, "i");
  const match = attrs.match(re);
  return match ? (match[1] ?? match[2] ?? match[3] ?? "") : "";
}

/**
 * Pure tag-depth HTML visible text extractor (works in browser + Bun without DOM).
 * Properly skips nested .katex-html, aria-hidden="true", <script>/<style>, and numeric footnote <sup>.
 */
export function extractVisibleTextForGuardrail(rawHtml: string): string {
  const tagRe = /<!--[\s\S]*?-->|<\/?([a-zA-Z][a-zA-Z0-9-]*)((?:\s+[^<>]*)?)\s*(\/?)>/g;
  const stack: Array<{ tag: string; skipped: boolean; isSup: boolean; supBuf: string }> = [];
  let skipDepth = 0;
  let mathDepth = 0;
  let out = "";
  let lastIndex = 0;

  const pushText = (text: string): void => {
    if (!text || skipDepth > 0) return;
    const topSup = stack.findLast((item) => item.isSup);
    if (topSup) {
      topSup.supBuf += text;
    } else {
      out += text;
    }
  };

  let match: RegExpExecArray | null;
  while ((match = tagRe.exec(rawHtml)) !== null) {
    if (match.index > lastIndex) {
      pushText(rawHtml.slice(lastIndex, match.index));
    }
    lastIndex = tagRe.lastIndex;

    const full = match[0];
    if (full.startsWith("<!--")) continue;
    const isClose = full.startsWith("</");
    const tag = match[1].toLowerCase();
    const attrs = match[2] ?? "";
    const selfClosing = match[3] === "/" || VOID_TAGS.has(tag);

    if (!isClose) {
      pushText(" ");
      if (selfClosing) continue;
      const cls = extractAttr(attrs, "class").toLowerCase().split(/\s+/);
      const ariaHidden = extractAttr(attrs, "aria-hidden").trim().toLowerCase() === "true";
      const shouldSkip = HARD_SKIP_TAGS.has(tag) || ariaHidden || cls.includes("katex-html");
      const isSup = tag === "sup" && skipDepth === 0 && mathDepth === 0;
      if (shouldSkip) skipDepth += 1;
      if (tag === "math" && skipDepth === 0) mathDepth += 1;
      stack.push({ tag, skipped: shouldSkip, isSup, supBuf: "" });
    } else {
      while (stack.length > 0) {
        const frame = stack.pop()!;
        if (frame.isSup) {
          const supText = decodeHtmlEntities(frame.supBuf).trim();
          if (supText && !/^\d{1,2}$/.test(supText)) {
            out += ` ${supText} `;
          }
        }
        if (frame.tag === "math" && mathDepth > 0 && skipDepth === 0) mathDepth -= 1;
        if (frame.skipped && skipDepth > 0) skipDepth -= 1;
        if (frame.tag === tag) break;
      }
      pushText(" ");
    }
  }
  if (lastIndex < rawHtml.length) {
    pushText(rawHtml.slice(lastIndex));
  }

  return decodeHtmlEntities(out).replace(/\s+/g, " ").trim();
}

function canonicalNumber(raw: string): number | null {
  const num = Number(raw.replace(/,/g, "").trim());
  if (!Number.isFinite(num)) return null;
  return Math.round(num * 1_000_000) / 1_000_000;
}

function parseWordNumbers(text: string): number[] {
  const out: number[] = [];
  const normalized = text
    .toLowerCase()
    .replace(/\b([a-z]+)-([a-z]+)\b/g, (full, a: string, b: string) =>
      a in WORD_TENS && (b in WORD_ONES || b in WORD_ORDINALS) ? `${a} ${b}` : full,
    );
  const tokens = normalized.match(/[a-z]+|\d+(?:\.\d+)?|[.,;!?()]/g) ?? [];

  const flush = (total: number, current: number, decDigits: string[] | null, nextTok: string): void => {
    let val = total + current;
    if (decDigits && decDigits.length > 0) {
      val = Number(`${Math.trunc(val)}.${decDigits.join("")}`);
    }
    if (Number.isFinite(val)) {
      const rounded = Math.round(val * 1_000_000) / 1_000_000;
      out.push(rounded);
      if (nextTok === "cent" || nextTok === "cents") {
        out.push(Math.round((rounded / 100) * 1_000_000) / 1_000_000);
      }
    }
  };

  let idx = 0;
  while (idx < tokens.length) {
    const tok = tokens[idx];
    if (tok in WORD_ORDINALS) {
      if (tok === "second" && idx > 0 && ["per", "a", "every", "each"].includes(tokens[idx - 1])) {
        idx += 1;
        continue;
      }
      flush(0, WORD_ORDINALS[tok], null, tokens[idx + 1] ?? "");
      idx += 1;
      continue;
    }
    const isAUnitScale =
      tok === "a" &&
      idx + 1 < tokens.length &&
      (tokens[idx + 1] === "hundred" || tokens[idx + 1] in WORD_SCALES);
    if (tok in WORD_ONES || tok in WORD_TENS || tok === "hundred" || isAUnitScale) {
      let total = 0;
      let current = 0;
      let saw = false;
      let decDigits: string[] | null = null;
      let j = idx;
      if (isAUnitScale) {
        current = 1;
        saw = true;
        j += 1;
      }
      while (j < tokens.length) {
        const t = tokens[j];
        if (decDigits !== null) {
          if (t in WORD_TENS) {
            const nextTok = tokens[j + 1];
            if (nextTok && nextTok in WORD_ONES && WORD_ONES[nextTok] >= 1 && WORD_ONES[nextTok] <= 9) {
              decDigits.push(String(WORD_TENS[t] + WORD_ONES[nextTok]));
              j += 2;
              continue;
            }
            decDigits.push(String(WORD_TENS[t]));
            j += 1;
            continue;
          }
          if (t in WORD_ONES) {
            decDigits.push(String(WORD_ONES[t]));
            j += 1;
            continue;
          }
          if (/^\d+$/.test(t)) {
            decDigits.push(t);
            j += 1;
            continue;
          }
          break;
        }
        if (t in WORD_ORDINALS) {
          const v = WORD_ORDINALS[t];
          if ((current >= 20 && current % 10 === 0 && v < 10) || (current > 0 && current % 100 === 0) || (total > 0 && current === 0)) {
            current += v;
            j += 1;
          }
          break;
        }
        if (t in WORD_ONES) {
          const v = WORD_ONES[t];
          if (!saw || (total > 0 && current === 0) || (current > 0 && current % 100 === 0) || (v >= 1 && v <= 9 && current % 100 >= 20 && current % 10 === 0)) {
            current += v;
            saw = true;
          } else {
            break;
          }
        } else if (t in WORD_TENS) {
          if (!saw || (total > 0 && current === 0) || (current > 0 && current % 100 === 0)) {
            current += WORD_TENS[t];
            saw = true;
          } else if (total === 0 && (current === 19 || current === 20)) {
            current = current * 100 + WORD_TENS[t];
            saw = true;
          } else {
            break;
          }
        } else if (t === "hundred") {
          if (current < 100) {
            current = (current > 0 ? current : 1) * 100;
            saw = true;
          } else {
            break;
          }
        } else if (t in WORD_SCALES) {
          total += (current > 0 ? current : 1) * WORD_SCALES[t];
          current = 0;
          saw = true;
        } else if (t === "point" && saw) {
          decDigits = [];
        } else if (t === "and" && saw && j + 1 < tokens.length) {
          const nxt = tokens[j + 1];
          if (((current > 0 && current % 100 === 0) || (total > 0 && current === 0)) && (nxt in WORD_ONES || nxt in WORD_TENS)) {
            j += 1;
            continue;
          }
          break;
        } else {
          break;
        }
        j += 1;
      }
      if (saw) {
        flush(total, current, decDigits, tokens[j] ?? "");
      }
      idx = Math.max(j, idx + 1);
      continue;
    }
    idx += 1;
  }
  return out;
}

function extractNumbers(text: string, includeWords: boolean): Set<number> {
  const nums = new Set<number>();
  for (const m of text.matchAll(/(?<![A-Za-z0-9_])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?![A-Za-z0-9_])/g)) {
    const val = canonicalNumber(m[0]);
    if (val !== null) nums.add(val);
  }
  for (const m of text.matchAll(/(?<![A-Za-z0-9_])(\d+(?:\.\d+)?)([kKmMbB])\b/g)) {
    const base = canonicalNumber(m[1]);
    const mult = m[2].toLowerCase() === "k" ? 1_000 : m[2].toLowerCase() === "m" ? 1_000_000 : 1_000_000_000;
    if (base !== null) {
      nums.add(base);
      nums.add(Math.round(base * mult * 1_000_000) / 1_000_000);
    }
  }
  for (const m of text.matchAll(/\bp(\d{1,2})\b/gi)) {
    const val = canonicalNumber(m[1]);
    if (val !== null) nums.add(val);
  }
  if (includeWords) {
    for (const m of text.matchAll(/(?<![A-Za-z0-9_])(\d+(?:\.\d+)?)\s*(thousand|million|billion)\b/gi)) {
      const base = canonicalNumber(m[1]);
      const mult = m[2].toLowerCase() === "thousand" ? 1_000 : m[2].toLowerCase() === "million" ? 1_000_000 : 1_000_000_000;
      if (base !== null) {
        nums.add(base);
        nums.add(Math.round(base * mult * 1_000_000) / 1_000_000);
      }
    }
    for (const m of text.matchAll(/(?<![A-Za-z0-9_])(\d+(?:\.\d+)?)\s*cents?\b/gi)) {
      const val = canonicalNumber(m[1]);
      if (val !== null) {
        nums.add(val);
        nums.add(Math.round((val / 100) * 1_000_000) / 1_000_000);
      }
    }
    for (const m of text.matchAll(/(?<![A-Za-z0-9_])(\d+)(?:st|nd|rd|th)\b/gi)) {
      const val = canonicalNumber(m[1]);
      if (val !== null) nums.add(val);
    }
    for (const val of parseWordNumbers(text)) {
      nums.add(val);
    }
    const low = text.toLowerCase();
    if (/\b(?:one\s+half|a\s+half|half)\b/.test(low)) {
      nums.add(0.5);
      nums.add(1);
      nums.add(2);
    }
    if (/\bsquared\b/.test(low)) nums.add(2);
    if (/\bcubed\b/.test(low)) nums.add(3);
  }
  return nums;
}

export function checkStudentOutputGuardrail(
  rawHtml: string,
  spokenText: string,
  readingMode: ReadingMode,
  _kind: BlockKind = "table",
): StudentGuardrailResult {
  const cleaned = spokenText.trim();
  const words = cleaned ? cleaned.split(/\s+/).length : 0;
  const hygieneViolations: string[] = [];

  if (!cleaned || words < 3) {
    hygieneViolations.push("too_short_or_empty");
  }
  for (const [name, re] of HYGIENE_RULES) {
    if (re.test(cleaned)) hygieneViolations.push(name);
  }
  const hygienePassed = hygieneViolations.length === 0;

  const visibleSource = extractVisibleTextForGuardrail(rawHtml);
  const sourceNums = Array.from(extractNumbers(visibleSource, false));
  const spokenNums = extractNumbers(cleaned, true);
  const hasZeroDollar = /\$\s*0(?:\.00?)?\b/.test(visibleSource);
  const saysFree = /\b(?:free|no\s+cost|zero\s+dollars?)\b/i.test(cleaned);
  const hasCents = /\bcents?\b/i.test(cleaned);
  const fyYears = new Set<number>();
  for (const m of visibleSource.matchAll(/\bFY\s*(\d{2})\b/gi)) {
    const yy = Number.parseInt(m[1], 10);
    if (Number.isFinite(yy)) fyYears.add(yy);
  }

  const matchesSource = (target: number): boolean => {
    if (spokenNums.has(target)) return true;
    if (target === 0 && hasZeroDollar && saysFree) return true;
    if (fyYears.has(target) && spokenNums.has(2000 + target)) return true;
    if (target > 0 && target < 1 && hasCents && spokenNums.has(Math.round(target * 100 * 1000) / 1000)) {
      return true;
    }
    return false;
  };

  const missingNums: string[] = [];
  let matchedCount = 0;
  for (const num of sourceNums) {
    if (matchesSource(num)) matchedCount += 1;
    else missingNums.push(String(num));
  }

  const missingUnits: string[] = [];
  for (const [unitName, srcRe, outRe] of UNIT_CHECKS) {
    if (srcRe.test(visibleSource) && !outRe.test(cleaned)) {
      missingUnits.push(unitName);
    }
  }

  let numericParityScore = 1.0;
  let parityPassed = true;
  if (readingMode === "summary") {
    const minAnchors = Math.min(3, sourceNums.length);
    const anchorRatio = minAnchors > 0 ? Math.min(1, matchedCount / minAnchors) : 1;
    numericParityScore = Math.round(anchorRatio * (missingUnits.length === 0 ? 1 : 0.7) * 1000) / 1000;
    parityPassed = matchedCount >= minAnchors && missingUnits.length === 0;
  } else {
    numericParityScore =
      sourceNums.length > 0 ? Math.round((matchedCount / sourceNums.length) * 1000) / 1000 : 1.0;
    const recallThreshold = sourceNums.length <= 8 ? 1.0 : 0.85;
    parityPassed = numericParityScore >= recallThreshold && missingUnits.length === 0;
  }

  const passed = hygienePassed && parityPassed;
  const reasons: string[] = [];
  if (!hygienePassed) reasons.push(`hygiene: ${hygieneViolations.join(", ")}`);
  if (!parityPassed) {
    if (missingNums.length > 0 && numericParityScore < 1) {
      reasons.push(`missing numbers (${missingNums.slice(0, 6).join(", ")})`);
    }
    if (missingUnits.length > 0) {
      reasons.push(`missing units (${missingUnits.join(", ")})`);
    }
  }

  return {
    passed,
    numericParityScore,
    hygienePassed,
    missingNumbers: missingNums,
    missingUnits,
    hygieneViolations,
    reason: passed ? "OK" : reasons.join("; "),
  };
}
