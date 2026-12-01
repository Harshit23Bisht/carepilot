"""Pydantic v2 contracts for the CarePilot pipeline."""

from typing import Literal

from pydantic import BaseModel

Status = Literal[
    "answered",
    "refused",
    "escalated",
    "insufficient_context",
    "error",
]


class PatientContext(BaseModel):
    patient_id: str
    age: int
    conditions: list[str]
    medications: list[str]
    allergies: list[str]
    discharge_text: str | None = None
    discharge_truncated: bool = False  # set by loader when len > MAX_DISCHARGE_CHARS


class PipelineInput(BaseModel):
    question: str
    patient: PatientContext
    session_id: str


class RetrievedChunk(BaseModel):
    chunk_id: str
    source: str
    text: str
    relevance: float  # [0,1], higher = closer


class Citation(BaseModel):
    chunk_id: str
    quote: str


class LLMAnswer(BaseModel):
    answer: str
    citations: list[Citation]
    sufficient_context: bool
    escalate: bool = False  # one-way ratchet only
    escalation_reason: str | None = None


class PipelineResult(BaseModel):
    status: Status
    answer: str
    citations: list[Citation]
    guard_trace: list[str]  # e.g. "input:emergency:breathing", "output:retry:quote_mismatch"
    escalated_by: Literal["rules", "model"] | None = None
    retrieved: list[RetrievedChunk]
    latency_ms: int
