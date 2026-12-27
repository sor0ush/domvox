import { resolve } from "node:path";
import { defineConfig } from "vite";

const rootDir = import.meta.dirname;

export default defineConfig({
  base: "./",
  server: {
    fs: {
      allow: ["../.."],
    },
  },
  resolve: {
    dedupe: ["@huggingface/transformers", "onnxruntime-web"],
  },
  worker: {
    format: "es",
  },
  optimizeDeps: {
    exclude: ["@huggingface/transformers", "onnxruntime-web", "onnxruntime-web/webgpu"],
  },
  build: {
    outDir: "dist",
    emptyOutDir: true,
    target: "es2022",
    rollupOptions: {
      input: {
        popup: resolve(rootDir, "popup.html"),
        offscreen: resolve(rootDir, "offscreen.html"),
        reader: resolve(rootDir, "reader.html"),
        background: resolve(rootDir, "src/background/background.ts"),
      },
      output: {
        entryFileNames: (chunkInfo) =>
          chunkInfo.name === "background" ? "background.js" : "assets/[name]-[hash].js",
        chunkFileNames: "assets/[name]-[hash].js",
        assetFileNames: "assets/[name]-[hash][extname]",
      },
    },
  },
});
