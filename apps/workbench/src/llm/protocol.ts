export interface StudentProgressEvent {
  status: string;
  file?: string;
  progress?: number;
  loaded?: number;
  total?: number;
}

export type StudentMainToWorkerMessage =
  | {
      type: "init";
      requestId: string;
      modelId: string;
    }
  | {
      type: "rewrite";
      requestId: string;
      segmentId: string;
      modelId: string;
      userPrompt: string;
      maxNewTokens?: number;
    }
  | {
      type: "dispose";
      requestId: string;
    };

export type StudentWorkerToMainMessage =
  | {
      type: "progress";
      event: StudentProgressEvent;
    }
  | {
      type: "ready";
      requestId: string;
      modelId: string;
      backend: string;
    }
  | {
      type: "rewritten";
      requestId: string;
      segmentId: string;
      spokenText: string;
      latencyMs: number;
      inputTokens: number;
      outputTokens: number;
      backend: string;
    }
  | {
      type: "error";
      requestId: string;
      segmentId?: string;
      message: string;
    };
