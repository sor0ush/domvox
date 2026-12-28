import {
  copyFileSync,
  existsSync,
  mkdirSync,
  readdirSync,
  readFileSync,
  rmSync,
  statSync,
  writeFileSync,
} from "node:fs";
import { resolve, join } from "node:path";
import { deflateSync } from "node:zlib";

const extRoot = resolve(import.meta.dirname, "..");
const distDir = join(extRoot, "dist");
const cacheDir = join(extRoot, ".cache");
const NEUTTS_ENGINE_MODULE_URL =
  "https://brevitech-tools.static.hf.space/vendor/neutts/neutts-web.mjs";
const NEUTTS_ENGINE_WASM_URL =
  "https://brevitech-tools.static.hf.space/vendor/neutts/neutts-web.wasm";

const ORT_FILES = [
  "ort-wasm-simd-threaded.asyncify.mjs",
  "ort-wasm-simd-threaded.asyncify.wasm",
] as const;

function crc32(buf: Uint8Array): number {
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i += 1) {
    c ^= buf[i];
    for (let k = 0; k < 8; k += 1) {
      c = (c >>> 1) ^ (0xedb88320 & -(c & 1));
    }
  }
  return (c ^ 0xffffffff) >>> 0;
}

function pngChunk(type: string, data: Uint8Array): Buffer {
  const typeBuf = Buffer.from(type, "ascii");
  const lenBuf = Buffer.alloc(4);
  lenBuf.writeUInt32BE(data.length, 0);
  const crcInput = Buffer.concat([typeBuf, Buffer.from(data)]);
  const crcBuf = Buffer.alloc(4);
  crcBuf.writeUInt32BE(crc32(crcInput), 0);
  return Buffer.concat([lenBuf, typeBuf, Buffer.from(data), crcBuf]);
}

function generateIconPng(size: number): Buffer {
  const raw = Buffer.alloc(size * (1 + size * 4));
  const cx = size / 2;
  const cy = size / 2;
  const r = size * 0.44;
  const radius = size * 0.22;

  function insideRoundedRect(x: number, y: number): boolean {
    const dx = Math.max(Math.abs(x - cx) - (r - radius), 0);
    const dy = Math.max(Math.abs(y - cy) - (r - radius), 0);
    return dx * dx + dy * dy <= radius * radius;
  }

  for (let y = 0; y < size; y += 1) {
    const rowStart = y * (1 + size * 4);
    raw[rowStart] = 0;
    for (let x = 0; x < size; x += 1) {
      const idx = rowStart + 1 + x * 4;
      const px = x + 0.5;
      const py = y + 0.5;
      if (!insideRoundedRect(px, py)) {
        raw[idx] = 0;
        raw[idx + 1] = 0;
        raw[idx + 2] = 0;
        raw[idx + 3] = 0;
        continue;
      }

      // Indigo-to-teal subtle vertical gradient background.
      const t = y / Math.max(1, size - 1);
      let cr = Math.round(37 + (15 - 37) * t);
      let cg = Math.round(99 + (118 - 99) * t);
      let cb = Math.round(235 + (110 - 235) * t);

      // Three crisp audio waveform bars centered in the icon.
      const nx = (px - cx) / size;
      const ny = (py - cy) / size;
      const inBar =
        (Math.abs(nx + 0.19) < 0.055 && Math.abs(ny) < 0.15) ||
        (Math.abs(nx) < 0.055 && Math.abs(ny) < 0.25) ||
        (Math.abs(nx - 0.19) < 0.055 && Math.abs(ny) < 0.18);
      if (inBar) {
        cr = 255;
        cg = 255;
        cb = 255;
      }

      raw[idx] = cr;
      raw[idx + 1] = cg;
      raw[idx + 2] = cb;
      raw[idx + 3] = 255;
    }
  }

  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(size, 0);
  ihdr.writeUInt32BE(size, 4);
  ihdr[8] = 8; // bit depth
  ihdr[9] = 6; // RGBA
  ihdr[10] = 0;
  ihdr[11] = 0;
  ihdr[12] = 0;

  const sig = Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]);
  const compressed = deflateSync(raw, { level: 9 });
  return Buffer.concat([
    sig,
    pngChunk("IHDR", ihdr),
    pngChunk("IDAT", compressed),
    pngChunk("IEND", new Uint8Array(0)),
  ]);
}

async function runCmd(args: string[], cwd: string): Promise<void> {
  const proc = Bun.spawn(args, {
    cwd,
    stdout: "inherit",
    stderr: "inherit",
  });
  const code = await proc.exited;
  if (code !== 0) {
    throw new Error(`Command failed (${code}): ${args.join(" ")}`);
  }
}

async function ensureCachedFile(
  url: string,
  filename: string,
  minBytes: number,
): Promise<string> {
  mkdirSync(cacheDir, { recursive: true });
  const cachedPath = join(cacheDir, filename);
  if (existsSync(cachedPath)) {
    const size = statSync(cachedPath).size;
    if (size >= minBytes) {
      return cachedPath;
    }
  }
  const res = await fetch(url);
  if (!res.ok) {
    throw new Error(`Failed to fetch ${filename}: HTTP ${res.status}`);
  }
  const bytes = new Uint8Array(await res.arrayBuffer());
  if (bytes.byteLength < minBytes) {
    throw new Error(`Downloaded ${filename} unexpectedly small: ${bytes.byteLength} bytes`);
  }
  writeFileSync(cachedPath, bytes);
  return cachedPath;
}

function getDirSizeBytes(dir: string): number {
  let total = 0;
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const full = join(dir, entry.name);
    if (entry.isDirectory()) {
      total += getDirSizeBytes(full);
    } else if (entry.isFile()) {
      total += statSync(full).size;
    }
  }
  return total;
}

function formatMiB(bytes: number): string {
  return `${(bytes / (1024 * 1024)).toFixed(2)} MiB`;
}

function findOrtDistDir(): string {
  const candidates = [
    join(extRoot, "node_modules/onnxruntime-web/dist"),
    join(extRoot, "../workbench/node_modules/onnxruntime-web/dist"),
  ];
  for (const dir of candidates) {
    if (existsSync(join(dir, ORT_FILES[0]))) {
      return dir;
    }
  }
  throw new Error("Could not locate onnxruntime-web/dist containing ORT WASM/JSEP runtime files.");
}

function findPdfWorkerPath(): string {
  const candidates = [
    join(extRoot, "node_modules/pdfjs-dist/build/pdf.worker.min.mjs"),
    join(extRoot, "node_modules/pdfjs-dist/legacy/build/pdf.worker.min.mjs"),
  ];
  for (const candidate of candidates) {
    if (existsSync(candidate)) {
      return candidate;
    }
  }
  throw new Error("Could not locate pdfjs-dist pdf.worker.min.mjs.");
}

async function main(): Promise<void> {
  // 1. Run Vite multi-entry build (popup, offscreen, reader, background, workers).
  await runCmd(["bunx", "vite", "build"], extRoot);

  // 2. Build self-contained IIFE content script for chrome.scripting.executeScript.
  const contentResult = await Bun.build({
    entrypoints: [join(extRoot, "src/content/content.ts")],
    outdir: distDir,
    format: "iife",
    target: "browser",
    naming: "content.js",
    minify: false,
  });
  if (!contentResult.success) {
    for (const log of contentResult.logs) {
      console.error(log);
    }
    throw new Error("Failed to bundle content.js IIFE.");
  }

  // 3. Copy MV3 manifest.
  copyFileSync(join(extRoot, "public/manifest.json"), join(distDir, "manifest.json"));

  // 4. Generate crisp extension PNG icons.
  const iconsDir = join(distDir, "icons");
  mkdirSync(iconsDir, { recursive: true });
  for (const size of [16, 48, 128]) {
    writeFileSync(join(iconsDir, `icon${size}.png`), generateIconPng(size));
  }

  // 5. Prune duplicate Vite-emitted ORT wasm assets; both workers load from /ort/.
  const assetsDir = join(distDir, "assets");
  if (existsSync(assetsDir)) {
    for (const file of readdirSync(assetsDir)) {
      if (file.startsWith("ort-wasm-") && file.endsWith(".wasm")) {
        rmSync(join(assetsDir, file), { force: true });
      }
    }
  }

  // 6. Copy local ORT asyncify runtime files for MV3 CSP compliance.
  const ortSrc = findOrtDistDir();
  const ortDst = join(distDir, "ort");
  mkdirSync(ortDst, { recursive: true });
  for (const file of ORT_FILES) {
    copyFileSync(join(ortSrc, file), join(ortDst, file));
  }

  // 7. Copy PDF.js worker locally for MV3 CSP compliance.
  const pdfWorkerSrc = findPdfWorkerPath();
  const pdfDst = join(distDir, "vendor/pdfjs");
  mkdirSync(pdfDst, { recursive: true });
  copyFileSync(pdfWorkerSrc, join(pdfDst, "pdf.worker.min.mjs"));

  // 8. Cache & copy neutts-web.mjs + neutts-web.wasm locally (CWS MV3 bans remote JS & WASM).
  const neuttsModuleCached = await ensureCachedFile(NEUTTS_ENGINE_MODULE_URL, "neutts-web.mjs", 1_000);
  const neuttsWasmCached = await ensureCachedFile(
    NEUTTS_ENGINE_WASM_URL,
    "neutts-web.wasm",
    1_000_000,
  );
  const neuttsDst = join(distDir, "vendor/neutts");
  mkdirSync(neuttsDst, { recursive: true });
  copyFileSync(neuttsModuleCached, join(neuttsDst, "neutts-web.mjs"));
  copyFileSync(neuttsWasmCached, join(neuttsDst, "neutts-web.wasm"));

  const distBytes = getDirSizeBytes(distDir);
  console.log(`DomVox MV3 extension built cleanly -> apps/extension/dist/ (${formatMiB(distBytes)})`);

  // 9. Optional Chrome Web Store / Edge Add-ons ZIP archive (--zip).
  if (process.argv.includes("--zip")) {
    const manifest = JSON.parse(readFileSync(join(distDir, "manifest.json"), "utf-8")) as {
      version?: string;
    };
    const version = manifest.version ?? "0.1.0";
    const zipName = `domvox-extension-v${version}.zip`;
    const zipPath = join(extRoot, zipName);
    if (existsSync(zipPath)) {
      rmSync(zipPath, { force: true });
    }
    await runCmd(["zip", "-q", "-r", `../${zipName}`, "."], distDir);
    const zipBytes = statSync(zipPath).size;
    console.log(
      `Packaged CWS archive -> apps/extension/${zipName} (${formatMiB(zipBytes)}, unpacked ${formatMiB(distBytes)})`,
    );
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
