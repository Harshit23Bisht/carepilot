"""Unit tests for the CarePilot Pydantic contracts."""

import pytest
from pydantic import ValidationError

import schemas
from schemas import (
    Citation,
    LLMAnswer,
    PatientContext,
    PipelineInput,
    PipelineResult,
    RetrievedChunk,
    Status,
)

VALID_STATUSES = [
    "answered",
    "refused",
    "escalated",
    "insufficient_context",
    "error",
]


def make_patient(**overrides) -> PatientContext:
    data = {
        "patient_id": "pt-001",
        "age": 67,
        "conditions": ["type 2 diabetes"],
        "medications": ["metformin"],
        "allergies": ["penicillin"],
    }
    data.update(overrides)
    return PatientContext(**data)


def make_result(**overrides) -> PipelineResult:
    data = {
        "status": "answered",
        "answer": "Take metformin with food.",
        "citations": [Citation(chunk_id="c1", quote="with food")],
        "guard_trace": [],
        "retrieved": [
            RetrievedChunk(
                chunk_id="c1",
                source="kb/metformin.md",
                text="Take metformin with food.",
                relevance=0.82,
            )
        ],
        "latency_ms": 412,
    }
    data.update(overrides)
    return PipelineResult(**data)


def test_patient_context_valid_instantiation():
    patient = make_patient()
    assert patient.patient_id == "pt-001"
    assert patient.age == 67
    assert patient.conditions == ["type 2 diabetes"]
    assert patient.medications == ["metformin"]
    assert patient.allergies == ["penicillin"]


def test_patient_context_defaults():
    patient = make_patient()
    assert patient.discharge_text is None
    assert patient.discharge_truncated is False


def test_pipeline_input_valid_instantiation():
    payload = PipelineInput(
        question="When should I take metformin?",
        patient=make_patient(),
        session_id="sess-1",
    )
    assert payload.question == "When should I take metformin?"
    assert payload.session_id == "sess-1"
    assert isinstance(payload.patient, PatientContext)


def test_retrieved_chunk_valid_instantiation():
    chunk = RetrievedChunk(
        chunk_id="c1", source="kb/a.md", text="text", relevance=0.5
    )
    assert chunk.relevance == 0.5


def test_citation_valid_instantiation():
    citation = Citation(chunk_id="c1", quote="quote")
    assert citation.quote == "quote"


def test_llm_answer_defaults():
    answer = LLMAnswer(
        answer="ok",
        citations=[Citation(chunk_id="c1", quote="q")],
        sufficient_context=True,
    )
    assert answer.escalate is False
    assert answer.escalation_reason is None


def test_pipeline_result_defaults():
    result = make_result()
    assert result.escalated_by is None
    assert result.guard_trace == []


def test_status_literal_accepts_all_values():
    for status in VALID_STATUSES:
        assert status in Status.__args__
        assert make_result(status=status).status == status


def test_status_literal_rejects_invalid_value():
    with pytest.raises(ValidationError):
        make_result(status="approved")

    with pytest.raises(ValidationError):
        PipelineResult(
            status="bogus",
            answer="x",
            citations=[],
            guard_trace=[],
            retrieved=[],
            latency_ms=0,
        )


def test_escalated_by_rejects_invalid_value():
    with pytest.raises(ValidationError):
        make_result(escalated_by="doctor")

    assert make_result(escalated_by="rules").escalated_by == "rules"
    assert make_result(escalated_by="model").escalated_by == "model"


def test_field_type_validation():
    with pytest.raises(ValidationError):
        make_patient(age="sixty-seven")

    with pytest.raises(ValidationError):
        make_patient(conditions="diabetes")

    with pytest.raises(ValidationError):
        make_result(latency_ms="fast")

    with pytest.raises(ValidationError):
        make_result(guard_trace="input:emergency:breathing")

    with pytest.raises(ValidationError):
        RetrievedChunk(chunk_id="c1", source="s", text="t", relevance="high")
