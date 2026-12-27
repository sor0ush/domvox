import type { PlaybackSnapshot } from "../shared/protocol.ts";

export interface FloatingPlayerCallbacks {
  onPlayPause: () => void;
  onRewind: () => void;
  onPrev: () => void;
  onNext: () => void;
  onStop: () => void;
  onToggleMode: () => void;
}

const HOST_ID = "domvox-shadow-host";

const SOURCE_BADGE_LABELS: Record<PlaybackSnapshot["activeRewriteSource"], string> = {
  student_onnx: "Student ONNX",
  fallback_js: "Fallback · JS",
  baseline_js: "JS Baseline",
  rewriting: "Rewriting…",
  direct: "Direct",
};

export class FloatingPlayerOverlay {
  private host: HTMLDivElement | null = null;
  private els: {
    progress: HTMLSpanElement;
    kind: HTMLSpanElement;
    source: HTMLSpanElement;
    modeBtn: HTMLButtonElement;
    playBtn: HTMLButtonElement;
    status: HTMLDivElement;
  } | null = null;
  private readonly callbacks: FloatingPlayerCallbacks;

  constructor(callbacks: FloatingPlayerCallbacks) {
    this.callbacks = callbacks;
  }

  private ensureMounted(): void {
    if (this.host && this.host.isConnected && this.els) return;
    const existing = document.getElementById(HOST_ID);
    if (existing) existing.remove();

    const host = document.createElement("div");
    host.id = HOST_ID;
    host.setAttribute("data-domvox-ui", "true");
    host.style.cssText =
      "position:fixed;right:20px;bottom:20px;z-index:2147483647;font-family:system-ui,-apple-system,Segoe UI,sans-serif;";
    const shadow = host.attachShadow({ mode: "open" });

    shadow.innerHTML = `
      <style>
        .bar {
          display: flex;
          flex-direction: column;
          gap: 8px;
          min-width: 280px;
          max-width: 360px;
          padding: 12px 14px;
          border-radius: 14px;
          background: rgba(15, 23, 42, 0.94);
          color: #f8fafc;
          box-shadow: 0 12px 32px rgba(2, 6, 23, 0.45);
          border: 1px solid rgba(148, 163, 184, 0.25);
          backdrop-filter: blur(10px);
          font-size: 12px;
          line-height: 1.35;
        }
        .top {
          display: flex;
          align-items: center;
          justify-content: space-between;
          gap: 8px;
        }
        .brand {
          font-weight: 700;
          letter-spacing: 0.01em;
          color: #e2e8f0;
        }
        .badges {
          display: flex;
          gap: 4px;
          flex-wrap: wrap;
          justify-content: flex-end;
        }
        .badge {
          padding: 2px 6px;
          border-radius: 999px;
          background: rgba(59, 130, 246, 0.22);
          color: #bfdbfe;
          font-size: 10px;
          font-weight: 600;
        }
        .badge.source {
          background: rgba(20, 184, 166, 0.22);
          color: #99f6e4;
        }
        .status {
          font-size: 11px;
          color: #cbd5e1;
          white-space: nowrap;
          overflow: hidden;
          text-overflow: ellipsis;
        }
        .controls {
          display: flex;
          align-items: center;
          gap: 6px;
        }
        button {
          appearance: none;
          border: 1px solid rgba(148, 163, 184, 0.3);
          background: rgba(30, 41, 59, 0.9);
          color: #f8fafc;
          border-radius: 8px;
          padding: 5px 9px;
          font-size: 12px;
          cursor: pointer;
          font-weight: 600;
        }
        button:hover {
          background: rgba(51, 65, 85, 0.95);
        }
        button.primary {
          background: #2563eb;
          border-color: #3b82f6;
        }
        button.primary:hover {
          background: #1d4ed8;
        }
        button.spacer {
          margin-left: auto;
        }
      </style>
      <div class="bar" role="region" aria-label="DomVox player">
        <div class="top">
          <span class="brand">DomVox <span data-el="progress">0 / 0</span></span>
          <div class="badges">
            <span class="badge" data-el="kind">prose</span>
            <span class="badge source" data-el="source">Direct</span>
          </div>
        </div>
        <div class="status" data-el="status">Ready</div>
        <div class="controls">
          <button type="button" data-action="prev" title="Previous segment">Prev</button>
          <button type="button" data-action="rewind" title="Rewind 5 seconds">-5s</button>
          <button type="button" class="primary" data-el="play" data-action="play">Pause</button>
          <button type="button" data-action="next" title="Next segment">Next</button>
          <button type="button" class="spacer" data-el="mode" data-action="mode" title="Toggle detailed / summary mode">Detailed</button>
          <button type="button" data-action="stop" title="Stop and close">×</button>
        </div>
      </div>
    `;

    shadow.querySelector('[data-action="prev"]')?.addEventListener("click", () => this.callbacks.onPrev());
    shadow.querySelector('[data-action="rewind"]')?.addEventListener("click", () => this.callbacks.onRewind());
    shadow.querySelector('[data-action="play"]')?.addEventListener("click", () => this.callbacks.onPlayPause());
    shadow.querySelector('[data-action="next"]')?.addEventListener("click", () => this.callbacks.onNext());
    shadow.querySelector('[data-action="mode"]')?.addEventListener("click", () => this.callbacks.onToggleMode());
    shadow.querySelector('[data-action="stop"]')?.addEventListener("click", () => this.callbacks.onStop());

    (document.documentElement ?? document.body).appendChild(host);
    this.host = host;
    this.els = {
      progress: shadow.querySelector('[data-el="progress"]') as HTMLSpanElement,
      kind: shadow.querySelector('[data-el="kind"]') as HTMLSpanElement,
      source: shadow.querySelector('[data-el="source"]') as HTMLSpanElement,
      modeBtn: shadow.querySelector('[data-el="mode"]') as HTMLButtonElement,
      playBtn: shadow.querySelector('[data-el="play"]') as HTMLButtonElement,
      status: shadow.querySelector('[data-el="status"]') as HTMLDivElement,
    };
  }

  update(snapshot: PlaybackSnapshot): void {
    this.ensureMounted();
    if (!this.els) return;
    const currentNum = snapshot.activeIndex >= 0 ? snapshot.activeIndex + 1 : 0;
    this.els.progress.textContent = `${currentNum} / ${snapshot.totalSegments}`;
    this.els.kind.textContent = snapshot.activeKind ?? "—";
    this.els.source.textContent =
      snapshot.activeRewriteSource === "student_onnx" && snapshot.activeStudentBackend
        ? `Student ONNX · ${snapshot.activeStudentBackend}`
        : (SOURCE_BADGE_LABELS[snapshot.activeRewriteSource] ?? "Direct");
    this.els.modeBtn.textContent = snapshot.readingMode === "summary" ? "Summary" : "Detailed";
    this.els.playBtn.textContent =
      snapshot.playbackState === "playing" || snapshot.playbackState === "loading"
        ? "Pause"
        : snapshot.playbackState === "paused"
          ? "Resume"
          : "Play";

    if (snapshot.errorMessage) {
      this.els.status.textContent = snapshot.errorMessage;
    } else if (snapshot.ttsState === "loading") {
      this.els.status.textContent = snapshot.ttsDetail;
    } else if (snapshot.playbackState === "loading") {
      this.els.status.textContent = snapshot.activeSpokenText
        ? `Loading… ${snapshot.activeSpokenText.slice(0, 100)}`
        : "Loading audio…";
    } else if (snapshot.activeSpokenText) {
      this.els.status.textContent = snapshot.activeSpokenText.slice(0, 120);
    } else {
      this.els.status.textContent = snapshot.studentDetail || snapshot.ttsDetail;
    }
    this.els.status.title = this.els.status.textContent ?? "";
  }

  destroy(): void {
    this.host?.remove();
    this.host = null;
    this.els = null;
  }
}
