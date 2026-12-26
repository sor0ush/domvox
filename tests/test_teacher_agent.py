from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import mlflow
import pytest

from packages.eval_pipeline.html_parser import parse_html_segments
from packages.eval_pipeline.mlflow_tracking import configure_mlflow
from packages.eval_pipeline.privacy import assert_file_is_pii_safe
from packages.eval_pipeline.teacher_agent import (
    MAX_BATCH_SIZE,
    PROMPT_ALIAS,
    PROMPT_NAME,
    _clean_llm_output,
    build_spoken_clarity_judge,
    ensure_table_to_speech_prompt,
    run_batch_generation,
    run_smoke_test,
    run_teacher_agent,
    save_agent_traces_jsonl,
    select_batch_segments,
    select_smoke_segments,
)

SAMPLES_DIR = Path(__file__).resolve().parents[1] / "corpus" / "samples"


class _FakeCompletions:
    def __init__(self, replies: list[str]) -> None:
        self._replies = list(replies)
        self.calls: list[dict[str, object]] = []

    def create(self, **kwargs: object) -> SimpleNamespace:
        self.calls.append(kwargs)
        content = self._replies.pop(0)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
            usage=SimpleNamespace(prompt_tokens=120, completion_tokens=45),
        )


class _FakeOpenAIClient:
    def __init__(self, replies: list[str]) -> None:
        self.completions = _FakeCompletions(replies)
        self.chat = SimpleNamespace(completions=self.completions)


def _saas_table_segment():
    html = (SAMPLES_DIR / "01_saas_pricing_grid.html").read_text(encoding="utf-8")
    return next(s for s in parse_html_segments(html, "01_saas_pricing_grid") if s.kind == "table")


def _clean_saas_spoken() -> str:
    return (
        "Monthly subscription tiers in US dollars, billed annually. "
        "Monthly base price is free for Starter, twenty-nine dollars per month for Growth, "
        "one hundred forty-nine dollars per month for Scale, and custom for Enterprise. "
        "Included seats are 2 for Starter, 10 for Growth, 50 for Scale, and unlimited for Enterprise. "
        "Monthly API calls are 50,000 for Starter, 1,000,000 for Growth, 15,000,000 for Scale, and dedicated for Enterprise. "
        "Audit log retention is not included for Starter, 30 days for Growth, 1 year for Scale, and 7 years for Enterprise. "
        "SSO and SAML 2.0 are included on Scale and Enterprise only. "
        "The 99.95 percent uptime SLA is included on Enterprise only."
    )


def test_prompt_registry_is_idempotent(tmp_path: Path) -> None:
    configure_mlflow(
        tracking_uri=f"sqlite:///{(tmp_path / 'mlruns.db').as_posix()}",
        experiment_name="test-teacher",
    )
    pv1 = ensure_table_to_speech_prompt()
    pv2 = ensure_table_to_speech_prompt()
    assert pv1.name == PROMPT_NAME
    assert pv1.version == pv2.version
    loaded = mlflow.genai.load_prompt(f"prompts:/{PROMPT_NAME}@{PROMPT_ALIAS}")
    assert loaded.uri == pv1.uri


def test_teacher_agent_happy_path_and_lineage(tmp_path: Path) -> None:
    configure_mlflow(
        tracking_uri=f"sqlite:///{(tmp_path / 'mlruns.db').as_posix()}",
        experiment_name="test-teacher",
    )
    pv = ensure_table_to_speech_prompt()
    fake = _FakeOpenAIClient([_clean_saas_spoken()])
    segment = _saas_table_segment()

    trace = run_teacher_agent(
        segment,
        prompt_uri=pv.uri,
        corpus_version="deadbee",
        client_override=(fake, "fake-teacher"),
        provider_base_url_override="https://api.example-provider.com/v1",
    )
    assert len(fake.completions.calls) == 1
    assert trace.deterministic_checks is not None
    assert trace.deterministic_checks.all_passed is True
    assert trace.lineage.corpus_version == "deadbee"
    assert trace.lineage.prompt_uri == pv.uri
    assert trace.lineage.label_source == "teacher_agent"
    assert trace.lineage.model_artifact_id == "teacher:fake-teacher"
    assert trace.lineage.provider_base_url == "https://api.example-provider.com/v1"
    assert trace.input_tokens == 120
    assert trace.output_tokens == 45

    mlflow_trace = mlflow.get_trace(trace.lineage.trace_id, flush=True)
    assert mlflow_trace is not None
    assert mlflow_trace.info.trace_metadata["mlflow.user"] == "domvox"
    assert mlflow_trace.info.trace_metadata["corpus_version"] == "deadbee"
    assert mlflow_trace.info.trace_metadata["provider_base_url"] == "https://api.example-provider.com/v1"
    assert "table-to-speech" in mlflow_trace.info.tags.get("mlflow.linkedPrompts", "")

    out_path = save_agent_traces_jsonl([trace], tmp_path / "artifacts" / "traces.jsonl")
    assert out_path.is_file()
    assert_file_is_pii_safe(out_path)


def test_teacher_agent_repairs_once_and_never_loops(tmp_path: Path) -> None:
    configure_mlflow(
        tracking_uri=f"sqlite:///{(tmp_path / 'mlruns.db').as_posix()}",
        experiment_name="test-teacher",
    )
    pv = ensure_table_to_speech_prompt()
    segment = _saas_table_segment()

    bad_first = "Sure, here is the **pricing table** with $29 only."
    fake_recover = _FakeOpenAIClient([bad_first, _clean_saas_spoken()])
    repaired = run_teacher_agent(
        segment,
        prompt_uri=pv.uri,
        corpus_version="deadbee",
        client_override=(fake_recover, "fake-teacher"),
        provider_base_url_override="https://api.example-provider.com/v1",
    )
    assert len(fake_recover.completions.calls) == 2
    assert repaired.deterministic_checks is not None and repaired.deterministic_checks.all_passed
    assert repaired.input_tokens == 240
    assert repaired.output_tokens == 90

    # Even if repair still fails, agent MUST stop after 1 repair attempt (2 total calls).
    fake_still_bad = _FakeOpenAIClient([bad_first, "**Still bad** output."])
    stopped = run_teacher_agent(
        segment,
        prompt_uri=pv.uri,
        corpus_version="deadbee",
        client_override=(fake_still_bad, "fake-teacher"),
        provider_base_url_override="https://api.example-provider.com/v1",
    )
    assert len(fake_still_bad.completions.calls) == 2
    assert stopped.deterministic_checks is not None and not stopped.deterministic_checks.all_passed


def test_think_stripping_summary_selection_budget_guard_and_judge_isolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert _clean_llm_output("<think>reasoning</think>\n  Clean spoken output. ") == "Clean spoken output."
    with pytest.raises(ValueError):
        _clean_llm_output("<think>only reasoning</think>")

    smoke_segs = select_smoke_segments(SAMPLES_DIR, max_samples=3)
    assert len(smoke_segs) == 3
    assert [s.reading_mode for s in smoke_segs] == ["detailed", "detailed", "summary"]
    assert smoke_segs[0].kind == "table"
    assert smoke_segs[1].kind == "math"
    assert smoke_segs[2].doc_id == "06_large_28row_benchmark_table"

    with pytest.raises(ValueError, match="Budget guard"):
        select_smoke_segments(SAMPLES_DIR, max_samples=6)

    hub_tok = "hub_synthetic_token_xyz"
    monkeypatch.setenv("HF_HUB_TOKEN", hub_tok)
    monkeypatch.setenv("OPENAI_API_KEY", hub_tok)
    monkeypatch.setenv("JUDGE_MODEL", "openai:/fake-judge")
    with pytest.raises(RuntimeError, match="Credential isolation violation"):
        build_spoken_clarity_judge()


def test_select_batch_segments_and_resumable_batch_generation(tmp_path: Path) -> None:
    batch = select_batch_segments(SAMPLES_DIR, max_samples=48)
    assert len(batch) == 48
    assert len({s.doc_id for s in batch}) == 20
    assert sum(1 for s in batch if s.kind == "table" and s.reading_mode == "detailed") == 18
    assert sum(1 for s in batch if s.kind == "table" and s.reading_mode == "summary") == 19
    assert sum(1 for s in batch if s.kind == "math" and s.reading_mode == "detailed") == 11

    primary_only = select_batch_segments(SAMPLES_DIR, max_samples=48, include_both_table_modes=False)
    assert len(primary_only) == 30

    with pytest.raises(ValueError, match="Budget guard"):
        select_batch_segments(SAMPLES_DIR, max_samples=MAX_BATCH_SIZE + 1)

    tracking_uri = f"sqlite:///{(tmp_path / 'mlruns.db').as_posix()}"
    artifacts_dir = tmp_path / "artifacts"

    fake_first = _FakeOpenAIClient(
        [
            _clean_saas_spoken(),
            "Revenue rose ten percent in Q4.",
            "Revenue rose ten percent in Q4 repaired.",
        ]
    )
    traces1, errors1 = run_batch_generation(
        max_samples=2,
        samples_dir=SAMPLES_DIR,
        artifacts_dir=artifacts_dir,
        tracking_uri=tracking_uri,
        experiment_name="test-batch",
        client_override=(fake_first, "fake-teacher"),
        provider_base_url_override="https://api.example-provider.com/v1",
    )
    assert errors1 == []
    assert len(traces1) == 2
    assert len(fake_first.completions.calls) >= 2
    assert (artifacts_dir / "traces.jsonl").is_file()
    assert_file_is_pii_safe(artifacts_dir / "traces.jsonl")

    fake_resume = _FakeOpenAIClient(["Third block spoken cleanly.", "Third block repaired."])
    traces2, errors2 = run_batch_generation(
        max_samples=3,
        resume=True,
        samples_dir=SAMPLES_DIR,
        artifacts_dir=artifacts_dir,
        tracking_uri=tracking_uri,
        experiment_name="test-batch",
        client_override=(fake_resume, "fake-teacher"),
        provider_base_url_override="https://api.example-provider.com/v1",
    )
    assert errors2 == []
    assert len(traces2) == 3
    # First 2 segments were skipped; only the 3rd segment invoked the client (at most 2 calls with repair).
    assert 1 <= len(fake_resume.completions.calls) <= 2
    assert_file_is_pii_safe(artifacts_dir / "traces.jsonl")


def test_batch_workers_and_smoke_default_output_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tracking_uri = f"sqlite:///{(tmp_path / 'mlruns.db').as_posix()}"
    custom_out = tmp_path / "custom" / "batch.jsonl"
    fake_parallel = _FakeOpenAIClient(
        [
            _clean_saas_spoken(),
            "Clean reply two.",
            "Clean reply two repaired.",
            "Clean reply three.",
            "Clean reply three repaired.",
        ]
    )
    traces, errors = run_batch_generation(
        max_samples=2,
        samples_dir=SAMPLES_DIR,
        output_path=custom_out,
        workers=2,
        checkpoint_every=1,
        tracking_uri=tracking_uri,
        experiment_name="test-batch-workers",
        client_override=(fake_parallel, "fake-teacher"),
        provider_base_url_override="https://api.example-provider.com/v1",
    )
    assert errors == []
    assert len(traces) == 2
    assert custom_out.is_file()
    assert_file_is_pii_safe(custom_out)

    # Verify run_smoke_test writes to smoke_traces.jsonl and does not touch traces.jsonl.
    artifacts_dir = tmp_path / "smoke_artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    sentinel = artifacts_dir / "traces.jsonl"
    sentinel.write_text("SENTINEL\n", encoding="utf-8")

    fake_smoke = _FakeOpenAIClient([_clean_saas_spoken(), _clean_saas_spoken()])
    import packages.eval_pipeline.teacher_agent as ta

    monkeypatch.setattr(ta, "load_project_env", lambda: None)
    monkeypatch.setattr(ta, "get_teacher_client", lambda: (fake_smoke, "fake-teacher"))
    monkeypatch.setattr(ta, "get_teacher_base_url", lambda: "https://api.example-provider.com/v1")

    run_smoke_test(
        max_samples=1,
        run_judge_on_first=False,
        samples_dir=SAMPLES_DIR,
        artifacts_dir=artifacts_dir,
        tracking_uri=tracking_uri,
        experiment_name="test-smoke-safe",
    )
    assert sentinel.read_text(encoding="utf-8") == "SENTINEL\n"
    assert (artifacts_dir / "smoke_traces.jsonl").is_file()


def test_multiteacher_assignment_think_truncation_and_resume(tmp_path: Path) -> None:
    from packages.eval_pipeline.teacher_agent import (
        assign_teachers_to_segments,
        parse_teacher_models_arg,
    )

    assert parse_teacher_models_arg(None) is None
    assert parse_teacher_models_arg(" , ") is None
    assert parse_teacher_models_arg("m1, m2, m1") == ["m1", "m2"]

    with pytest.raises(ValueError, match="unclosed <think>"):
        _clean_llm_output(
            "<think>still thinking forever",
            model="fake/model",
            finish_reason="length",
            has_reasoning=True,
        )
    with pytest.raises(ValueError, match="finish_reason=length"):
        _clean_llm_output("", model="fake/model", finish_reason="length", has_reasoning=True)
    assert (
        _clean_llm_output("twenty\u2011nine dollars and fifty\u202fthousand")
        == "twenty-nine dollars and fifty thousand"
    )

    segments = select_batch_segments(SAMPLES_DIR, max_samples=48)
    models = ["org/model-a", "org/model-b", "org/model-c"]
    strat = assign_teachers_to_segments(segments, models, assignment="stratified")
    assert len(strat) == len(segments)
    for bucket in (("table", "detailed"), ("table", "summary"), ("math", "detailed")):
        counts = {m: 0 for m in models}
        for seg, m in strat:
            if (seg.kind, seg.reading_mode) == bucket:
                counts[m] += 1
        assert max(counts.values()) - min(counts.values()) <= 1

    overlap = assign_teachers_to_segments(segments[:2], models[:2], assignment="all")
    assert len(overlap) == 4
    assert {m for _, m in overlap} == set(models[:2])

    tracking_uri = f"sqlite:///{(tmp_path / 'mlruns_mt.db').as_posix()}"
    strat_out = tmp_path / "artifacts" / "strat.jsonl"
    fake_strat = _FakeOpenAIClient([_clean_saas_spoken()] * 12)
    t_strat, e_strat = run_batch_generation(
        max_samples=4,
        samples_dir=SAMPLES_DIR,
        output_path=strat_out,
        teacher_models=["org/model-a", "org/model-b"],
        assignment="stratified",
        tracking_uri=tracking_uri,
        experiment_name="test-mt-strat",
        client_override=(fake_strat, "org/model-a"),
        provider_base_url_override="https://api.example-provider.com/v1",
    )
    assert e_strat == []
    assert len(t_strat) == 4
    assert {t.lineage.model_artifact_id for t in t_strat} == {
        "teacher:org/model-a",
        "teacher:org/model-b",
    }

    calls_before = len(fake_strat.completions.calls)
    t_strat_resume, _ = run_batch_generation(
        max_samples=4,
        resume=True,
        samples_dir=SAMPLES_DIR,
        output_path=strat_out,
        teacher_models=["org/model-a", "org/model-b"],
        assignment="stratified",
        tracking_uri=tracking_uri,
        experiment_name="test-mt-strat",
        client_override=(fake_strat, "org/model-a"),
        provider_base_url_override="https://api.example-provider.com/v1",
    )
    assert len(t_strat_resume) == 4
    assert len(fake_strat.completions.calls) == calls_before

    # Overlap ("all") mode deduplicates per (segment, model_artifact_id).
    all_out = tmp_path / "artifacts" / "all.jsonl"
    fake_all = _FakeOpenAIClient([_clean_saas_spoken()] * 12)
    t_all, e_all = run_batch_generation(
        max_samples=2,
        samples_dir=SAMPLES_DIR,
        output_path=all_out,
        teacher_models=["org/model-a", "org/model-b"],
        assignment="all",
        tracking_uri=tracking_uri,
        experiment_name="test-mt-all",
        client_override=(fake_all, "org/model-a"),
        provider_base_url_override="https://api.example-provider.com/v1",
    )
    assert e_all == []
    assert len(t_all) == 4
    assert sum(1 for t in t_all if t.lineage.model_artifact_id == "teacher:org/model-a") == 2
    assert sum(1 for t in t_all if t.lineage.model_artifact_id == "teacher:org/model-b") == 2

    calls_all_before = len(fake_all.completions.calls)
    t_all_resume, _ = run_batch_generation(
        max_samples=2,
        resume=True,
        samples_dir=SAMPLES_DIR,
        output_path=all_out,
        teacher_models=["org/model-a", "org/model-b"],
        assignment="all",
        tracking_uri=tracking_uri,
        experiment_name="test-mt-all",
        client_override=(fake_all, "org/model-a"),
        provider_base_url_override="https://api.example-provider.com/v1",
    )
    assert len(t_all_resume) == 4
    assert len(fake_all.completions.calls) == calls_all_before
