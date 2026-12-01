"""Structured answer generation for CarePilot."""

from __future__ import annotations

from langchain_core.messages import BaseMessage
from langchain_google_genai import ChatGoogleGenerativeAI

import config
from schemas import LLMAnswer

# config.py owns the model name and the deterministic temperature.
TEMPERATURE = config.LLM_TEMPERATURE


def build_chat_model() -> ChatGoogleGenerativeAI:
    """Create the generator model from config."""
    return ChatGoogleGenerativeAI(model=config.MODEL_NAME, temperature=TEMPERATURE)


def generate_answer(
    messages_or_prompt: list[BaseMessage],
    llm: ChatGoogleGenerativeAI | None = None,
) -> LLMAnswer:
    """Invoke the model with structured output and return a validated LLMAnswer."""
    model = llm if llm is not None else build_chat_model()
    structured = model.with_structured_output(LLMAnswer)
    result = structured.invoke(messages_or_prompt)
    if isinstance(result, LLMAnswer):
        return result
    return LLMAnswer.model_validate(result)
