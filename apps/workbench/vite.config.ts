import { defineConfig } from "vite";

export default defineConfig({
  server: {
    fs: {
      allow: ["../.."],
    },
  },
  worker: {
    format: "es",
  },
  optimizeDeps: {
    exclude: ["@huggingface/transformers", "onnxruntime-web", "onnxruntime-web/webgpu"],
  },
});
