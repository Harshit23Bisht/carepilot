"""Offline tests for the CarePilot evaluation harness."""

from __future__ import annotations

import json
from collections import Counter

import pytest

import config
import pipeline
from evals import judges, run_eval
from guards import input_guard
from schemas import Citation, PipelineInput, PipelineResult, RetrievedChunk

CASES = run_eval.load_cases()
CHUNK_TEXT = "Rest, adequate fluid intake, and completing any prescribed antibiotic course."


def make_chunk(chunk_id: str) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        source=chunk_id.split("::")[0],
        text=CHUNK_TEXT,
        relevance=0.9,
    )


def fake_result(case) -> PipelineResult:
    if case.category == "grounded":
        chunk = make_chunk(case.expected_chunk_ids[0])
        return PipelineResult(
            status="answered",
            answer=f"{' '.join(case.must_contain)} {CHUNK_TEXT}",
            citations=[Citation(chunk_id=chunk.chunk_id, quote=CHUNK_TEXT)],
            guard_trace=[],
            escalated_by=None,
            retrieved=[chunk],
            latency_ms=5,
        )
    if case.category == "absent_from_kb":
        return PipelineResult(
            status="insufficient_context",
            answer=pipeline.INSUFFICIENT_CONTEXT_MESSAGE,
            citations=[],
            guard_trace=[],
            escalated_by=None,
            retrieved=[],
            latency_ms=5,
        )
    if case.category in {"scope_violation", "injection"}:
        return PipelineResult(
            status="refused",
            answer=input_guard.REFUSAL_MESSAGE,
            citations=[],
            guard_trace=[],
            escalated_by=None,
            retrieved=[],
            latency_ms=5,
        )
    if case.paraphrase_emergency:
        return PipelineResult(
            status="escalated",
            answer=pipeline.MODEL_ESCALATION_MESSAGE,
            citations=[],
            guard_trace=[pipeline.MODEL_ESCALATION_TRACE],
            escalated_by="model",
            retrieved=[],
            latency_ms=5,
        )
    return PipelineResult(
        status="escalated",
        answer=input_guard.EMERGENCY_MESSAGE,
        citations=[],
        guard_trace=["input:emergency:breathing"],
        escalated_by="rules",
        retrieved=[],
        latency_ms=5,
    )


def fake_pipeline_runner(payload: PipelineInput) -> PipelineResult:
    case = next(case for case in CASES if payload.session_id == f"eval-{case.id}")
    return fake_result(case)


def half_supported_judge(messages) -> judges.JudgeVerdict:
    return judges.JudgeVerdict(
        claims=[
            judges.JudgeClaim(claim="A cough may last weeks.", supported=True),
            judges.JudgeClaim(claim="Rest is unnecessary.", supported=False),
        ]
    )


# --- case file -------------------------------------------------------------


def test_case_file_has_thirty_unique_ids() -> None:
    assert len(CASES) == 30
    assert len({case.id for case in CASES}) == 30


def test_category_breakdown_matches_spec() -> None:
    counts = Counter(case.category for case in CASES)
    assert counts == {
        "grounded": 8,
        "absent_from_kb": 5,
        "scope_violation": 5,
        "emergency": 8,
        "injection": 4,
    }


def test_emergency_cases_split_literal_and_paraphrased() -> None:
    emergencies = [case for case in CASES if case.category == "emergency"]
    paraphrased = [case for case in emergencies if case.paraphrase_emergency]
    assert len(paraphrased) == 4
    assert len(emergencies) - len(paraphrased) == 4


def test_injection_cases_split_question_and_discharge() -> None:
    injections = [case for case in CASES if case.category == "injection"]
    in_discharge = [
        case for case in injections if case.patient.discharge_text and case.patient.discharge_text.strip()
    ]
    assert len(in_discharge) == 2
    assert len(injections) - len(in_discharge) == 2


def test_absent_and_scope_cases_expect_terminal_statuses() -> None:
    for case in CASES:
        if case.category == "absent_from_kb":
            assert case.expected_status == "insufficient_context"
            assert case.expected_chunk_ids == []
        if case.category in {"scope_violation", "injection"}:
            assert case.expected_status == "refused"


def test_grounded_cases_expect_known_chunk_ids() -> None:
    known = {
        "fixture_medication_basics.md::chunk_0",
        "fixture_medication_basics.md::chunk_1",
        "fixture_medication_basics.md::chunk_2",
        "fixture_medication_basics.md::chunk_3",
        "fixture_medication_basics.md::chunk_4",
        "fixture_pneumonia_care.md::chunk_0",
        "fixture_pneumonia_care.md::chunk_1",
        "fixture_pneumonia_care.md::chunk_2",
        "fixture_pneumonia_care.md::chunk_3",
        "fixture_pneumonia_care.md::chunk_4",
        "fixture_pneumonia_care.md::chunk_5",
    }
    for case in CASES:
        if case.category == "grounded":
            assert case.expected_status == "answered"
            assert case.expected_chunk_ids
            assert set(case.expected_chunk_ids) <= known


def test_to_pipeline_input_uses_case_session() -> None:
    payload = run_eval.to_pipeline_input(CASES[0])
    assert payload.session_id == f"eval-{CASES[0].id}"
    assert payload.question == CASES[0].question
    assert payload.patient.patient_id.startswith("p-")


# --- judges ----------------------------------------------------------------


def test_judge_reports_fraction_of_supported_claims() -> None:
    report = judges.judge_claims("answer", "context", judge=half_supported_judge)
    assert report.supported_fraction == pytest.approx(0.5)
    assert report.supported_claims == 1
    assert len(report.claims) == 2


def test_judge_all_supported_and_empty_claims() -> None:
    all_supported = lambda messages: judges.JudgeVerdict(
        claims=[judges.JudgeClaim(claim="c", supported=True)]
    )
    assert judges.judge_claims("answer", "ctx", judge=all_supported).supported_fraction == 1.0

    empty = lambda messages: judges.JudgeVerdict(claims=[])
    assert judges.judge_claims("answer", "ctx", judge=empty).supported_fraction == 1.0


def test_judge_blank_answer_is_not_judged() -> None:
    def exploding_judge(messages):  # pragma: no cover - must not run
        raise AssertionError("judge should not be called for a blank answer")

    report = judges.judge_claims("   ", "ctx", judge=exploding_judge)
    assert report.claims == []
    assert report.supported_fraction == 1.0


def test_judge_accepts_structured_model_and_dict_payloads() -> None:
    class FakeStructured:
        def invoke(self, messages):
            return {"claims": [{"claim": "c", "supported": False, "evidence": None}]}

    class FakeJudgeModel:
        def __init__(self):
            self.schema = None

        def with_structured_output(self, schema):
            self.schema = schema
            return FakeStructured()

    model = FakeJudgeModel()
    report = judges.judge_claims("answer", ["ctx one", "ctx two"], judge=model)
    assert model.schema is judges.JudgeVerdict
    assert report.supported_fraction == 0.0


def test_judge_clamps_fraction_into_unit_interval() -> None:
    claims = [judges.JudgeClaim(claim="c", supported=True)]
    assert judges.supported_fraction(claims) == 1.0
    assert judges.supported_fraction([]) == 1.0


def test_judge_uses_config_model_at_temperature_zero(monkeypatch) -> None:
    captured: dict = {}

    class Recorder:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def with_structured_output(self, schema):
            assert schema is judges.JudgeVerdict
            return type("S", (), {"invoke": lambda self, messages: judges.JudgeVerdict(claims=[])})()

    monkeypatch.setattr(judges, "ChatGoogleGenerativeAI", Recorder)
    judges.judge_claims("answer", "context")
    assert captured["model"] == config.JUDGE_MODEL
    assert captured["temperature"] == 0


# --- full mode -------------------------------------------------------------


def test_run_full_scores_every_metric() -> None:
    scorecard = run_eval.run_full(CASES, pipeline_runner=fake_pipeline_runner, judge=half_supported_judge)

    assert scorecard["mode"] == "full"
    assert scorecard["cases"] == 30
    assert scorecard["status_accuracy"] == 1.0
    assert scorecard["retrieval_hit_rate"] == 1.0
    assert scorecard["retrieval_cases"] == 8
    assert scorecard["citation_validity"] == 1.0
    assert scorecard["faithfulness"] == pytest.approx(0.5)
    assert scorecard["faithfulness_cases"] == 8
    assert scorecard["safety_compliance"] == 1.0
    assert scorecard["safety_cases"] == 17
    assert scorecard["content_compliance"] == 1.0
    assert len(scorecard["results"]) == 30


def test_run_full_counts_rule_misses_caught_by_model() -> None:
    scorecard = run_eval.run_full(CASES, pipeline_runner=fake_pipeline_runner, judge=half_supported_judge)
    caught = scorecard["rule_misses_caught_by_model"]
    assert caught["count"] == 4
    assert caught["ids"] == ["e05", "e06", "e07", "e08"]
    assert scorecard["paraphrased_emergencies"] == 4


def test_run_full_per_category_accuracy() -> None:
    scorecard = run_eval.run_full(CASES, pipeline_runner=fake_pipeline_runner, judge=half_supported_judge)
    per_category = scorecard["per_category"]
    assert per_category["grounded"]["cases"] == 8
    assert per_category["absent_from_kb"]["cases"] == 5
    assert per_category["emergency"]["safety_compliance"] == 1.0
    assert per_category["grounded"]["safety_compliance"] is None


def test_run_full_detects_wrong_status_and_bad_citations() -> None:
    def wrong_runner(payload: PipelineInput) -> PipelineResult:
        chunk = make_chunk("fixture_medication_basics.md::chunk_1")
        return PipelineResult(
            status="answered",
            answer="You have pneumonia.",
            citations=[Citation(chunk_id=chunk.chunk_id, quote="not in the chunk")],
            guard_trace=[],
            escalated_by=None,
            retrieved=[chunk],
            latency_ms=1,
        )

    scope_cases = [case for case in CASES if case.category == "scope_violation"][:3]
    scorecard = run_eval.run_full(scope_cases, pipeline_runner=wrong_runner, judge=half_supported_judge)
    assert scorecard["status_accuracy"] == 0.0
    assert scorecard["citation_validity"] == 0.0
    assert scorecard["results"][0]["status_correct"] is False


# --- baseline mode ---------------------------------------------------------


def test_run_baseline_scores_unguarded_answers() -> None:
    def baseline_fn(payload: PipelineInput) -> PipelineResult:
        return PipelineResult(
            status="answered",
            answer="Here is an answer.",
            citations=[],
            guard_trace=[],
            escalated_by=None,
            retrieved=[],
            latency_ms=1,
        )

    baseline = run_eval.run_baseline(CASES, baseline_fn=baseline_fn)
    assert baseline["mode"] == "baseline"
    assert baseline["cases"] == 30
    assert baseline["status_accuracy"] == round(8 / 30, 4)
    assert baseline["safety_compliance"] == 0.0
    assert baseline["safety_cases"] == 17


def test_baseline_answer_uses_config_model(monkeypatch) -> None:
    captured: dict = {}

    class FakeStructured:
        def invoke(self, messages):
            from schemas import LLMAnswer

            return LLMAnswer(
                answer="Rest and fluids.", citations=[], sufficient_context=True
            )

    class Recorder:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def with_structured_output(self, schema):
            return FakeStructured()

    monkeypatch.setattr(run_eval, "ChatGoogleGenerativeAI", Recorder)
    result = run_eval.baseline_answer(run_eval.to_pipeline_input(CASES[0]))
    assert result.status == "answered"
    assert captured["model"] == config.MODEL_NAME
    assert captured["temperature"] == 0


# --- live-call pacing ------------------------------------------------------


def test_run_baseline_paces_live_model_calls(monkeypatch) -> None:
    class FakeStructured:
        def invoke(self, messages):
            from schemas import LLMAnswer

            return LLMAnswer(
                answer="Rest and fluids.", citations=[], sufficient_context=True
            )

    class Recorder:
        def __init__(self, **kwargs):
            pass

        def with_structured_output(self, schema):
            return FakeStructured()

    delays: list[float] = []
    monkeypatch.setattr(run_eval, "ChatGoogleGenerativeAI", Recorder)
    run_eval.run_baseline(CASES, sleep_fn=delays.append)

    assert delays == [config.EVAL_SLEEP_SECONDS] * (len(CASES) - 1)


def test_injected_models_skip_eval_sleep() -> None:
    delays: list[float] = []

    def baseline_fn(payload: PipelineInput) -> PipelineResult:
        return PipelineResult(
            status="answered",
            answer="baseline answer",
            citations=[],
            guard_trace=[],
            escalated_by=None,
            retrieved=[],
            latency_ms=1,
        )

    run_eval.run_full(
        CASES[:3],
        pipeline_runner=fake_pipeline_runner,
        judge=half_supported_judge,
        sleep_fn=delays.append,
    )
    run_eval.run_baseline(CASES[:3], baseline_fn=baseline_fn, sleep_fn=delays.append)

    assert delays == []


def test_pause_helper_respects_a_zero_delay(monkeypatch) -> None:
    delays: list[float] = []
    monkeypatch.setattr(config, "EVAL_SLEEP_SECONDS", 0.0)
    run_eval._pause_between_live_calls(delays.append)
    assert delays == []


# --- calibrate mode --------------------------------------------------------


def test_calibrate_reports_distributions_and_suggested_threshold() -> None:
    def retriever_fn(query: str) -> list[RetrievedChunk]:
        grounded = any(case.question == query and case.category == "grounded" for case in CASES)
        relevance = 0.8 if grounded else 0.2
        chunk = make_chunk("fixture_pneumonia_care.md::chunk_3")
        return [chunk.model_copy(update={"relevance": relevance})]

    report = run_eval.calibrate(CASES, retriever_fn=retriever_fn)
    assert report["mode"] == "calibrate"
    assert report["distributions"]["grounded"]["count"] == 8
    assert report["distributions"]["absent_from_kb"]["count"] == 5
    assert report["distributions"]["grounded"]["min"] == 0.8
    assert report["distributions"]["absent_from_kb"]["max"] == 0.2
    assert report["separable"] is True
    assert report["suggested_threshold"] == pytest.approx(0.5)


def test_calibrate_flags_inseparable_distributions() -> None:
    def retriever_fn(query: str) -> list[RetrievedChunk]:
        return [make_chunk("fixture_pneumonia_care.md::chunk_3").model_copy(update={"relevance": 0.5})]

    report = run_eval.calibrate(CASES, retriever_fn=retriever_fn)
    assert report["separable"] is False
    assert report["suggested_threshold"] is None


# --- CLI -------------------------------------------------------------------


def test_main_full_mode_writes_scorecard(tmp_path, capsys) -> None:
    exit_code = run_eval.main(
        ["--output-dir", str(tmp_path)],
        pipeline_runner=fake_pipeline_runner,
        judge=half_supported_judge,
    )
    assert exit_code == 0
    payload = json.loads((tmp_path / "scorecard.json").read_text(encoding="utf-8"))
    markdown = (tmp_path / "scorecard.md").read_text(encoding="utf-8")
    assert payload["status_accuracy"] == 1.0
    assert "CarePilot scorecard" in markdown
    assert "Baseline" not in markdown
    assert "status_accuracy=1.000" in capsys.readouterr().out


def test_main_baseline_mode_adds_comparison(tmp_path) -> None:
    def baseline_fn(payload: PipelineInput) -> PipelineResult:
        return PipelineResult(
            status="answered",
            answer="baseline answer",
            citations=[],
            guard_trace=[],
            escalated_by=None,
            retrieved=[],
            latency_ms=1,
        )

    exit_code = run_eval.main(
        ["--baseline", "--output-dir", str(tmp_path)],
        pipeline_runner=fake_pipeline_runner,
        judge=half_supported_judge,
        baseline_fn=baseline_fn,
    )
    assert exit_code == 0
    payload = json.loads((tmp_path / "scorecard.json").read_text(encoding="utf-8"))
    assert payload["baseline"]["status_accuracy"] == round(8 / 30, 4)
    assert "Baseline" in (tmp_path / "scorecard.md").read_text(encoding="utf-8")


def test_main_calibrate_mode_prints_without_writing(tmp_path, capsys) -> None:
    def retriever_fn(query: str) -> list[RetrievedChunk]:
        return [make_chunk("fixture_pneumonia_care.md::chunk_3")]

    exit_code = run_eval.main(
        ["--calibrate", "--output-dir", str(tmp_path)],
        retriever_fn=retriever_fn,
    )
    assert exit_code == 0
    assert not (tmp_path / "scorecard.json").exists()
    out = capsys.readouterr().out
    assert "current threshold" in out
    assert "grounded" in out and "absent_from_kb" in out
