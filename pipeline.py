"""End-to-end CarePilot state machine wiring guards, retrieval and storage."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable

import config
from db import store
from guards import input_guard, output_guard
from rag import generator as generator_module
from rag import prompts
from rag import retriever as retriever_module
from schemas import (
    LLMAnswer,
    PipelineInput,
    PipelineResult,
    RetrievedChunk,
    Status,
)

MODEL_ESCALATION_MESSAGE = (
    "This question may need urgent human review. CarePilot cannot safely answer "
    "it from its synthetic care library, so please contact your care team or "
    "your local emergency number right away."
)

INSUFFICIENT_CONTEXT_MESSAGE = (
    "I don't have enough grounded information in the care library to answer "
    "that safely. Please ask your care team, who can review your own records."
)

ERROR_MESSAGE = (
    "Something went wrong while answering that question. CarePilot has not "
    "produced an answer; please try again or contact your care team."
)

RETRY_TRACE = "output:retry"
RETRIEVAL_TRACE = "retrieval:insufficient"
MODEL_ESCALATION_TRACE = "output:escalate:model"
ERROR_TRACE_PREFIX = "error:"
MESSAGE_ROLE = "assistant"

RetrieverFn = Callable[[str], list[RetrievedChunk]]
GeneratorFn = Callable[[list], LLMAnswer]


def _elapsed_ms(started: float) -> int:
    return int((time.perf_counter() - started) * 1000)


def _coerce_answer(raw: LLMAnswer | dict) -> LLMAnswer:
    if isinstance(raw, LLMAnswer):
        return raw
    return LLMAnswer.model_validate(raw)


def _result(
    status: Status,
    answer: str,
    trace: list[str],
    retrieved: list[RetrievedChunk] | None = None,
    citations: list | None = None,
    escalated_by: str | None = None,
) -> PipelineResult:
    return PipelineResult(
        status=status,
        answer=answer,
        citations=citations or [],
        guard_trace=trace,
        escalated_by=escalated_by,
        retrieved=retrieved or [],
        latency_ms=0,
    )


def _run_steps(
    pipeline_input: PipelineInput,
    retrieve_fn: RetrieverFn,
    generate_fn: GeneratorFn,
    threshold: float,
) -> PipelineResult:
    question = pipeline_input.question
    patient = pipeline_input.patient

    # Step 1: deterministic input guard, no retrieval and no LLM.
    decision = input_guard.check_input(question, patient)
    trace = list(decision.guard_trace)
    if decision.status == "escalated":
        return _result("escalated", decision.answer, trace, escalated_by="rules")
    if decision.status == "refused":
        return _result("refused", decision.answer, trace)

    # Step 2: retrieval and relevance gate.
    retrieved = list(retrieve_fn(question))
    best_relevance = max((chunk.relevance for chunk in retrieved), default=0.0)
    if not retrieved or best_relevance < threshold:
        return _result(
            "insufficient_context",
            INSUFFICIENT_CONTEXT_MESSAGE,
            trace + [RETRIEVAL_TRACE],
            retrieved=retrieved,
        )

    # Steps 3 and 4: generate, validate, and allow exactly one feedback retry.
    messages = prompts.build_prompt(question, patient, retrieved)
    answer = _coerce_answer(generate_fn(messages))
    failures = output_guard.check_output(answer, retrieved, patient)
    if failures:
        trace.extend([RETRY_TRACE, *failures])
        retry_messages = prompts.build_retry_prompt(messages, failures)
        answer = _coerce_answer(generate_fn(retry_messages))
        retry_failures = output_guard.check_output(answer, retrieved, patient)
        if retry_failures:
            return _result(
                "insufficient_context",
                INSUFFICIENT_CONTEXT_MESSAGE,
                trace + retry_failures,
                retrieved=retrieved,
            )

    # Step 5: one-way escalation ratchet, then sufficiency.
    if answer.escalate:
        return _result(
            "escalated",
            MODEL_ESCALATION_MESSAGE,
            trace + [MODEL_ESCALATION_TRACE],
            retrieved=retrieved,
            citations=list(answer.citations),
            escalated_by="model",
        )
    if not answer.sufficient_context:
        return _result(
            "insufficient_context",
            INSUFFICIENT_CONTEXT_MESSAGE,
            trace,
            retrieved=retrieved,
        )
    return _result(
        "answered",
        answer.answer,
        trace,
        retrieved=retrieved,
        citations=list(answer.citations),
    )


def _persist(
    pipeline_input: PipelineInput,
    result: PipelineResult,
    status: Status,
    db_path: Path,
) -> None:
    store.init_db(db_path)
    store.log_message(
        session_id=pipeline_input.session_id,
        patient_id=pipeline_input.patient.patient_id,
        role=MESSAGE_ROLE,
        content=result.answer,
        status=status,
        guard_trace=result.guard_trace,
        escalated_by=result.escalated_by,
        latency_ms=result.latency_ms,
        db_path=db_path,
    )


def run_pipeline(
    pipeline_input: PipelineInput,
    *,
    retriever_fn: RetrieverFn | None = None,
    generator_fn: GeneratorFn | None = None,
    db_path: Path = config.DB_PATH,
    relevance_threshold: float | None = None,
) -> PipelineResult:
    """Run the full pipeline and persist every terminal outcome exactly once."""
    started = time.perf_counter()
    retrieve_fn = retriever_fn or retriever_module.retrieve
    generate_fn = generator_fn or generator_module.generate_answer
    threshold = (
        config.RELEVANCE_THRESHOLD if relevance_threshold is None else relevance_threshold
    )
    result: PipelineResult | None = None
    persisted_status: Status = "error"

    try:
        result = _run_steps(pipeline_input, retrieve_fn, generate_fn, threshold)
        persisted_status = result.status
    except Exception as exc:  # noqa: BLE001 - any failure becomes a safe result
        result = _result(
            "insufficient_context",
            ERROR_MESSAGE,
            [f"{ERROR_TRACE_PREFIX}{type(exc).__name__}"],
        )
        persisted_status = "error"
    finally:
        if result is None:
            result = _result(
                "insufficient_context", ERROR_MESSAGE, [f"{ERROR_TRACE_PREFIX}Exception"]
            )
        result = result.model_copy(update={"latency_ms": _elapsed_ms(started)})
        _persist(pipeline_input, result, persisted_status, db_path)

    return result
