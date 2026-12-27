export interface SampleDocument {
  doc_id: string;
  title: string;
  filename: string;
  html: string;
  source: "bridge" | "bundled" | "pasted";
  corpus_version: string;
}

export interface LoadSamplesResult {
  samples: SampleDocument[];
  bridgeOnline: boolean;
  sourceLabel: string;
}

export const BRIDGE_BASE_URL = "http://127.0.0.1:8000";
export const BUNDLED_CORPUS_VERSION = "corpus-v1";
export const PASTED_CORPUS_VERSION = "pasted-html-v1";

function loadBundledHtmlMap(): Record<string, string> {
  try {
    return import.meta.glob<string>("../../../../corpus/samples/*.html", {
      query: "?raw",
      import: "default",
      eager: true,
    });
  } catch {
    return {};
  }
}

const BUNDLED_HTML: Record<string, string> = loadBundledHtmlMap();

function extractBasename(path: string): string {
  const parts = path.split("/");
  return parts[parts.length - 1] ?? path;
}

function stemFromFilename(filename: string): string {
  return filename.replace(/\.html?$/i, "");
}

function extractTitle(html: string, fallback: string): string {
  const match = html.match(/<title[^>]*>([\s\S]*?)<\/title>/i);
  if (!match) return fallback;
  const decoded = match[1]
    .replace(/&amp;/g, "&")
    .replace(/&lt;/g, "<")
    .replace(/&gt;/g, ">")
    .replace(/&quot;/g, '"')
    .replace(/&#39;/g, "'")
    .replace(/&mdash;/g, "—")
    .replace(/&ndash;/g, "–")
    .replace(/&nbsp;/g, " ")
    .replace(/\s+/g, " ")
    .trim();
  return decoded || fallback;
}

function humanizeDocId(docId: string): string {
  return docId
    .replace(/^\d+_/, "")
    .replace(/[_-]+/g, " ")
    .replace(/\b\w/g, (ch) => ch.toUpperCase());
}

function getBundledSamples(): SampleDocument[] {
  return Object.entries(BUNDLED_HTML)
    .map(([path, html]) => {
      const filename = extractBasename(path);
      const docId = stemFromFilename(filename);
      return {
        doc_id: docId,
        title: extractTitle(html, humanizeDocId(docId)),
        filename,
        html,
        source: "bundled" as const,
        corpus_version: BUNDLED_CORPUS_VERSION,
      };
    })
    .sort((a, b) => a.filename.localeCompare(b.filename));
}

export const BUNDLED_SAMPLES: readonly SampleDocument[] = getBundledSamples();

interface RawBridgeSample {
  doc_id?: string;
  id?: string;
  title?: string;
  filename?: string;
  name?: string;
  html?: string;
  corpus_version?: string;
}

async function fetchWithTimeout(
  url: string,
  timeoutMs: number,
  init?: RequestInit,
): Promise<Response> {
  const controller = new AbortController();
  const timer = globalThis.setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetch(url, { ...init, signal: controller.signal });
  } finally {
    globalThis.clearTimeout(timer);
  }
}

export async function fetchSampleHtml(
  sample: SampleDocument,
  bridgeBaseUrl: string = BRIDGE_BASE_URL,
): Promise<string> {
  if (sample.html) return sample.html;
  const res = await fetchWithTimeout(
    `${bridgeBaseUrl}/samples/${encodeURIComponent(sample.doc_id)}`,
    3000,
  );
  if (!res.ok) {
    throw new Error(`Failed to fetch sample ${sample.doc_id}: HTTP ${res.status}`);
  }
  const contentType = res.headers.get("content-type") ?? "";
  if (contentType.includes("application/json")) {
    const data = (await res.json()) as { html?: string };
    if (typeof data.html !== "string") {
      throw new Error(`Sample ${sample.doc_id} JSON payload missing html string.`);
    }
    return sanitizeHtmlForSrcdoc(data.html);
  }
  return sanitizeHtmlForSrcdoc(await res.text());
}

export async function loadSamples(
  bridgeBaseUrl: string = BRIDGE_BASE_URL,
): Promise<LoadSamplesResult> {
  try {
    const res = await fetchWithTimeout(`${bridgeBaseUrl}/samples`, 1500);
    if (!res.ok) {
      throw new Error(`HTTP ${res.status}`);
    }
    const payload: unknown = await res.json();
    const rawList: RawBridgeSample[] = Array.isArray(payload)
      ? (payload as RawBridgeSample[])
      : typeof payload === "object" &&
          payload !== null &&
          Array.isArray((payload as { samples?: unknown }).samples)
        ? ((payload as { samples: RawBridgeSample[] }).samples)
        : [];

    const normalized: SampleDocument[] = rawList
      .map((item, idx): SampleDocument | null => {
        const filename = item.filename ?? item.name ?? `${item.doc_id ?? item.id ?? `sample_${idx + 1}`}.html`;
        const docId = item.doc_id ?? item.id ?? stemFromFilename(filename);
        if (!docId) return null;
        const html = typeof item.html === "string" ? sanitizeHtmlForSrcdoc(item.html) : "";
        return {
          doc_id: docId,
          title: item.title ?? (html ? extractTitle(html, humanizeDocId(docId)) : humanizeDocId(docId)),
          filename,
          html,
          source: "bridge",
          corpus_version: item.corpus_version ?? BUNDLED_CORPUS_VERSION,
        };
      })
      .filter((item): item is SampleDocument => item !== null)
      .sort((a, b) => a.filename.localeCompare(b.filename));

    if (normalized.length > 0) {
      return {
        samples: normalized,
        bridgeOnline: true,
        sourceLabel: `Bridge (${normalized.length})`,
      };
    }
  } catch {
    // Graceful fallback to local bundled samples when bridge is offline.
  }

  return {
    samples: [...BUNDLED_SAMPLES],
    bridgeOnline: false,
    sourceLabel: `Local Bundled (${BUNDLED_SAMPLES.length})`,
  };
}

export function sanitizeHtmlForSrcdoc(raw: string): string {
  return raw
    .replace(/<script\b[^>]*>[\s\S]*?<\/script>/gi, "")
    .replace(/<script\b[^>]*\/>/gi, "")
    .replace(/\s+on[a-z]+\s*=\s*"[^"]*"/gi, "")
    .replace(/\s+on[a-z]+\s*=\s*'[^']*'/gi, "")
    .replace(/\s+on[a-z]+\s*=\s*[^\s>]+/gi, "");
}

function shortFnv1aHash(input: string): string {
  let hash = 0x811c9dc5;
  for (let i = 0; i < input.length; i += 1) {
    hash ^= input.charCodeAt(i);
    hash = Math.imul(hash, 0x01000193);
  }
  return (hash >>> 0).toString(16).padStart(8, "0");
}

export function preparePastedHtml(raw: string): SampleDocument {
  const cleaned = sanitizeHtmlForSrcdoc(raw).trim();
  const hasBody = /<body\b/i.test(cleaned);
  const html = hasBody
    ? cleaned
    : `<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>Pasted HTML Snippet</title>
  <style>
    body { font-family: system-ui, sans-serif; max-width: 820px; margin: 20px auto; padding: 0 16px; color: #1e293b; line-height: 1.55; }
    table { width: 100%; border-collapse: collapse; margin: 14px 0; font-size: 14px; }
    th, td { border: 1px solid #cbd5e1; padding: 6px 9px; text-align: left; }
    thead th { background: #f1f5f9; }
    pre { background: #0f172a; color: #e2e8f0; padding: 12px; border-radius: 6px; overflow-x: auto; font-size: 13px; }
    code { font-family: ui-monospace, monospace; background: #f1f5f9; padding: 1px 4px; border-radius: 3px; }
    pre code { background: transparent; padding: 0; }
    .katex-html { display: none; }
  </style>
</head>
<body>
${cleaned || "<p>Empty HTML input.</p>"}
</body>
</html>`;

  const hash = shortFnv1aHash(cleaned || "empty");
  const docId = `pasted-${hash}`;
  return {
    doc_id: docId,
    title: extractTitle(html, `Pasted HTML (${hash})`),
    filename: `${docId}.html`,
    html,
    source: "pasted",
    corpus_version: PASTED_CORPUS_VERSION,
  };
}
