# DomVox Chrome Extension — Privacy Policy

**Last updated:** 2026-12-28

DomVox ("Layout-Aware Read Aloud") is designed to run **100% locally in your browser**.

## Data Collection & Transmission
- **No personal data or telemetry is collected.** DomVox does not operate any backend server, analytics service, or crash reporter.
- **No webpage content leaves your device.** Article text, HTML tables, math formulas, highlighted selections, Markdown files, PDFs, and synthesized audio are processed strictly inside your browser using local WebGPU / WebAssembly runtimes.

## Network Requests
DomVox only connects to the following public origins:
- **`https://huggingface.co` / `https://*.huggingface.co` / `https://*.hf.co`:** To download open-source model weight data files (e.g., `Qwen3.5-0.8B` ONNX weights, `NeuTTS Mini 1` GGUF/voice files, or `Supertonic-3` ONNX weights) once into your browser's local Cache Storage. All executable JavaScript and WebAssembly runtimes are bundled inside the extension package itself.
- **User-requested PDF origins (optional):** Only if you open a remote PDF in the DomVox Document Reader and explicitly click *"Grant site permission & load PDF"*, Chrome requests temporary access to fetch that PDF file directly into local memory.

## Local Storage
- `chrome.storage.local` stores only your local preferences (reading mode, selected TTS engine, voice, language, pause/speed values, and Student ONNX model repo ID).
- Browser Cache Storage stores downloaded model weight files locally so they work offline on repeat visits. You can clear them at any time via Chrome site data / extension removal.

## Permissions Rationale
- `activeTab` & `scripting`: Injects the DOM extractor only when you click the toolbar icon, press the shortcut (`Alt+Shift+R`), or pick a DomVox context menu item.
- `offscreen`: Runs local WebGPU/WASM inference workers and Web Audio playback cleanly across tab switches.
- `storage`: Saves your local playback settings.
- `contextMenus`: Adds *Read article*, *Read selection*, *Read from here*, and *Read this element only* to the right-click menu.
- `optional_host_permissions`: Requested only on demand when fetching a cross-origin PDF in the built-in Reader tab.

## Third-Party Software & Model Licenses
- **Qwen3.5-0.8B** (`Qwen/Qwen3.5-0.8B`, fine-tuned weights): Apache License 2.0.
- **NeuTTS Mini 1** (`brevitech/neutts-mini-1-web`): NeuTTS Open License 1.1.
- **Supertonic-3** (`Supertone/supertonic-3`): Model weights fetched directly from Hugging Face Hub under their upstream license.
- **ONNX Runtime Web**, **Transformers.js**, and **PDF.js**: MIT / Apache License 2.0.

## Contact
For questions or issues, please open an issue in the DomVox project repository.
