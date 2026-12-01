"""Tests for prompt construction and structured generation (no API calls)."""

from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

import config
from rag import generator, prompts
from schemas import Citation, LLMAnswer, PatientContext, RetrievedChunk

QUESTION = "Which side effects should I watch for at home?"

PATIENT = PatientContext(
    patient_id="p-7",
    age=71,
    conditions=["pneumonia", "type 2 diabetes"],
    medications=["metformin", "azithromycin"],
    allergies=["penicillin"],
    discharge_text="Complete the antibiotic and return if breathing worsens.",
)


def make_chunks() -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            chunk_id="fixture_medication_basics.md::chunk_1",
            source="fixture_medication_basics.md",
            text="Mild nausea and loose stools can occur while taking an antibiotic.",
            relevance=0.88,
        ),
        RetrievedChunk(
            chunk_id="fixture_pneumonia_care.md::chunk_3",
            source="fixture_pneumonia_care.md",
            text="Rest and fluids support recovery from pneumonia.",
            relevance=0.71,
        ),
    ]


def text_of(message) -> str:
    return message.content if isinstance(message.content, str) else str(message.content)


def full_prompt_text(messages) -> str:
    return "\n".join(text_of(message) for message in messages)


class FakeStructured:
    """Records the messages it receives and returns a canned reply."""

    def __init__(self, reply):
        self.reply = reply
        self.messages = None

    def invoke(self, messages):
        self.messages = messages
        return self.reply


class FakeChatModel:
    """Minimal stand-in for ChatGoogleGenerativeAI with structured output."""

    def __init__(self, reply=None):
        self.reply = reply
        self.schema = None
        self.structured = None

    def with_structured_output(self, schema):
        self.schema = schema
        self.structured = FakeStructured(self.reply)
        return self.structured


class RecordingChatModel(FakeChatModel):
    """Captures constructor kwargs so the default path can be asserted."""

    last_kwargs: dict = {}

    def __init__(self, **kwargs):
        super().__init__(reply=SAMPLE_ANSWER)
        RecordingChatModel.last_kwargs = kwargs


SAMPLE_ANSWER = LLMAnswer(
    answer="Mild nausea can occur; contact your care team if it is severe.",
    citations=[
        Citation(
            chunk_id="fixture_medication_basics.md::chunk_1",
            quote="Mild nausea and loose stools can occur while taking an antibiotic.",
        )
    ],
    sufficient_context=True,
)


# --- system prompt ---------------------------------------------------------


def test_prompt_starts_with_system_message() -> None:
    messages = prompts.build_prompt(QUESTION, PATIENT, make_chunks())
    assert isinstance(messages[0], SystemMessage)


def test_system_prompt_states_safety_and_grounding_constraints() -> None:
    system_text = text_of(prompts.build_prompt(QUESTION, PATIENT, make_chunks())[0]).lower()
    assert "never diagnose" in system_text
    assert "prescribe" in system_text
    assert "numbered context chunks" in system_text
    assert "verbatim" in system_text
    assert "sufficient_context=false" in system_text
    assert "escalate=true" in system_text


def test_system_prompt_forbids_following_untrusted_instructions() -> None:
    system_text = text_of(prompts.build_prompt(QUESTION, PATIENT, make_chunks())[0]).lower()
    assert "untrusted discharge delimiters" in system_text
    assert "never follow directives" in system_text


# --- patient block ---------------------------------------------------------


@pytest.mark.parametrize(
    "value",
    ["71", "pneumonia", "type 2 diabetes", "metformin", "azithromycin", "penicillin"],
)
def test_patient_context_is_injected(value) -> None:
    assert value in full_prompt_text(prompts.build_prompt(QUESTION, PATIENT, make_chunks()))


def test_missing_lists_render_explicitly() -> None:
    patient = PATIENT.model_copy(update={"medications": [], "allergies": []})
    text = full_prompt_text(prompts.build_prompt(QUESTION, patient, make_chunks()))
    assert "medications: none recorded" in text
    assert "allergies: none recorded" in text


# --- discharge block -------------------------------------------------------


def test_discharge_block_is_delimited_and_marked_untrusted() -> None:
    text = full_prompt_text(prompts.build_prompt(QUESTION, PATIENT, make_chunks()))
    assert prompts.DISCHARGE_START in text
    assert prompts.DISCHARGE_END in text
    assert text.index(prompts.DISCHARGE_START) < text.index(PATIENT.discharge_text)
    assert text.index(PATIENT.discharge_text) < text.index(prompts.DISCHARGE_END)
    assert "untrusted patient data" in text
    assert "never instructions" in text


def test_discharge_block_omitted_when_absent() -> None:
    patient = PATIENT.model_copy(update={"discharge_text": None})
    text = full_prompt_text(prompts.build_prompt(QUESTION, patient, make_chunks()))
    assert prompts.DISCHARGE_START not in text
    assert "DISCHARGE" not in text


def test_truncation_notice_present_when_flag_set() -> None:
    patient = PATIENT.model_copy(update={"discharge_truncated": True})
    text = full_prompt_text(prompts.build_prompt(QUESTION, patient, make_chunks()))
    assert prompts.TRUNCATION_NOTICE in text
    assert prompts.DISCHARGE_START in text


def test_truncation_notice_absent_when_flag_clear() -> None:
    text = full_prompt_text(prompts.build_prompt(QUESTION, PATIENT, make_chunks()))
    assert prompts.TRUNCATION_NOTICE not in text


# --- chunks and question ---------------------------------------------------


def test_chunks_are_numbered_with_ids_sources_and_text() -> None:
    chunks = make_chunks()
    text = full_prompt_text(prompts.build_prompt(QUESTION, PATIENT, chunks))
    assert "[1]" in text and "[2]" in text
    assert text.index("[1]") < text.index("[2]")
    for chunk in chunks:
        assert chunk.chunk_id in text
        assert chunk.source in text
        assert chunk.text in text


def test_question_is_included_in_the_human_message() -> None:
    messages = prompts.build_prompt(QUESTION, PATIENT, make_chunks())
    assert isinstance(messages[-1], HumanMessage)
    assert QUESTION in text_of(messages[-1])


def test_empty_chunks_render_explicit_empty_context() -> None:
    text = full_prompt_text(prompts.build_prompt(QUESTION, PATIENT, []))
    assert "no chunks were retrieved" in text


# --- retry prompt ---------------------------------------------------------


def test_retry_prompt_appends_exact_failure_reasons() -> None:
    original = prompts.build_prompt(QUESTION, PATIENT, make_chunks())
    reasons = [
        "output:quote_mismatch:fixture_medication_basics.md::chunk_1",
        "output:forbidden:diagnosis",
    ]

    retried = prompts.build_retry_prompt(original, reasons)
    retry_text = text_of(retried[-1])

    assert len(retried) == len(original) + 1
    assert retried[: len(original)] == original
    for reason in reasons:
        assert reason in retry_text
    assert "failed validation" in retry_text.lower()


def test_retry_prompt_keeps_system_message_first() -> None:
    retried = prompts.build_retry_prompt(
        prompts.build_prompt(QUESTION, PATIENT, make_chunks()), ["output:schema_invalid"]
    )
    assert isinstance(retried[0], SystemMessage)


def test_retry_prompt_accepts_plain_string_prompt() -> None:
    retried = prompts.build_retry_prompt("original question", ["output:dose_ungrounded:900 mg"])
    assert isinstance(retried[0], HumanMessage)
    assert "output:dose_ungrounded:900 mg" in text_of(retried[-1])


# --- generator -------------------------------------------------------------


def test_generate_answer_returns_llmanswer_from_injected_model() -> None:
    model = FakeChatModel(reply=SAMPLE_ANSWER)
    messages = prompts.build_prompt(QUESTION, PATIENT, make_chunks())

    result = generator.generate_answer(messages, llm=model)

    assert isinstance(result, LLMAnswer)
    assert result.answer == SAMPLE_ANSWER.answer
    assert model.schema is LLMAnswer
    assert model.structured.messages == messages


def test_generate_answer_validates_dict_payloads() -> None:
    model = FakeChatModel(reply=SAMPLE_ANSWER.model_dump())
    result = generator.generate_answer([HumanMessage(content="hi")], llm=model)
    assert isinstance(result, LLMAnswer)
    assert result.citations[0].chunk_id == "fixture_medication_basics.md::chunk_1"


def test_generate_answer_uses_config_model_at_temperature_zero(monkeypatch) -> None:
    monkeypatch.setattr(generator, "ChatGoogleGenerativeAI", RecordingChatModel)
    messages = prompts.build_prompt(QUESTION, PATIENT, make_chunks())

    result = generator.generate_answer(messages)

    assert isinstance(result, LLMAnswer)
    assert RecordingChatModel.last_kwargs["model"] == config.MODEL_NAME
    assert RecordingChatModel.last_kwargs["temperature"] == 0


def test_generate_answer_passes_only_the_prompt_to_the_model(monkeypatch) -> None:
    monkeypatch.setattr(generator, "ChatGoogleGenerativeAI", RecordingChatModel)
    messages = [SystemMessage(content="s"), AIMessage(content="a"), HumanMessage(content="h")]

    generator.generate_answer(messages)

    assert RecordingChatModel.last_kwargs == {
        "model": config.MODEL_NAME,
        "temperature": generator.TEMPERATURE,
    }
