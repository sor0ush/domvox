# domvox

100% browser-runnable layout-aware Read-Aloud workbench (HTML tables & KaTeX math -> natural spoken prose -> Supertonic ONNX TTS), backed by local SQLite MLflow 3 evals, human-audio labeling, and Modal LoRA -> 4-bit ONNX training.

See [AGENTS.md](AGENTS.md) for shared agent rules and [HANDOFF.md](HANDOFF.md) for live task state.

## Handoff Prompts

Copy-paste these when switching between `agy` (Antigravity) and Cursor or hitting a quota wall.

### Closing prompt (before quota hits)

```text
Stop new edits. Run the verification commands for the current task (including the credential isolation check in HANDOFF.md), update HANDOFF.md with exact completed files, remaining edge cases, and the exact next step, and prepare a clean git commit ([T-XX] ...) after confirming .env is not staged.
```

### Opening prompt (Cursor or fresh `agy` thread)

```text
Read AGENTS.md, HANDOFF.md, git status, and git log -n 5 --oneline. Continue directly from the Exact Next Step in HANDOFF.md without redoing completed tasks. Route all Teacher, Judge, and Hub calls through packages/eval_pipeline/clients.py, and never use HF_HUB_TOKEN for inference.
```

### First build prompt (starting `T-02` / `T-03`)

```text
Read AGENTS.md, HANDOFF.md, and git status. First create the initial [T-01] commit (verifying .env is ignored). Then complete T-02 (contracts/schema.py + contracts/schema.ts with all 6 lineage fields, plus uv add --dev pytest and cd apps/workbench && npm install) and T-03 (20 starter messy .html files in corpus/samples/), verify both compile/parse cleanly, update HANDOFF.md, and stop for my review before starting T-04/T-07/T-10.
```
