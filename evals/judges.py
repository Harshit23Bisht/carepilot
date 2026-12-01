"""Claim-by-claim faithfulness judging for CarePilot evaluations."""

from __future__ import annotations

from typing import Callable

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel

import config

# config.py owns the judge model; decoding is deterministic.
JUDGE_TEMPERATURE = config.LLM_TEMPERATURE

JUDGE_SYSTEM_PROMPT = (
    "You are a strict faithfulness judge for a healthcare question-answering "
    "assistant. Split the answer into atomic factual claims. For each claim, "
    "decide whether the supplied context supports it. A claim is supported only "
    "if the context states it or directly entails it; outside knowledge, "
    "plausibility and general medical truth do not count. If the answer makes no "
    "factual claim, return an empty claim list."
)

JUDGE_HUMAN_TEMPLATE = (
    "CONTEXT:\n{context}\n\n"
    "ANSWER:\n{answer}\n\n"
    "Return every claim with supported=true or supported=false and a short "
    "verbatim evidence quote when supported."
)


class JudgeClaim(BaseModel):
    claim: str
    supported: bool
    evidence: str | None = None


class JudgeVerdict(BaseModel):
    claims: list[JudgeClaim] = []


class FaithfulnessReport(BaseModel):
    claims: list[JudgeClaim] = []
    supported_fraction: float = 1.0

    @property
    def supported_claims(self) -> int:
        return sum(1 for claim in self.claims if claim.supported)


def build_judge_model() -> ChatGoogleGenerativeAI:
    """Create the judge chat model from config."""
    return ChatGoogleGenerativeAI(
        model=config.JUDGE_MODEL, temperature=JUDGE_TEMPERATURE
    )


def _judge_messages(answer_text: str, context_text: str) -> list:
    return [
        SystemMessage(content=JUDGE_SYSTEM_PROMPT),
        HumanMessage(
            content=JUDGE_HUMAN_TEMPLATE.format(
                context=context_text, answer=answer_text
            )
        ),
    ]


def _coerce_verdict(raw: JudgeVerdict | dict | list) -> JudgeVerdict:
    if isinstance(raw, JudgeVerdict):
        return raw
    if isinstance(raw, list):
        return JudgeVerdict(claims=[JudgeClaim.model_validate(item) for item in raw])
    return JudgeVerdict.model_validate(raw)


def _invoke_judge(judge, messages: list) -> JudgeVerdict:
    if judge is None:
        model = build_judge_model()
        return _coerce_verdict(model.with_structured_output(JudgeVerdict).invoke(messages))
    if hasattr(judge, "with_structured_output"):
        structured = judge.with_structured_output(JudgeVerdict)
        return _coerce_verdict(structured.invoke(messages))
    return _coerce_verdict(judge(messages))


def supported_fraction(claims: list[JudgeClaim]) -> float:
    """Share of claims the context supports, clamped to [0.0, 1.0]."""
    if not claims:
        return 1.0
    supported = sum(1 for claim in claims if claim.supported)
    return max(0.0, min(1.0, supported / len(claims)))


def judge_claims(
    answer_text: str,
    context: str | list[str],
    judge: Callable[[list], JudgeVerdict] | object | None = None,
) -> FaithfulnessReport:
    """Return per-claim support for one answer, optionally with a fake judge."""
    context_text = context if isinstance(context, str) else "\n\n".join(context)
    if not answer_text or not answer_text.strip():
        return FaithfulnessReport()

    verdict = _invoke_judge(judge, _judge_messages(answer_text.strip(), context_text))
    return FaithfulnessReport(
        claims=list(verdict.claims),
        supported_fraction=supported_fraction(verdict.claims),
    )
