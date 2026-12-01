"""Deterministic output guard: grounding, citations and safety phrasing."""

from __future__ import annotations

import re

from pydantic import ValidationError

from guards.input_guard import FORBIDDEN_RULES_PATH, load_rules
from guards.normalize import normalize_text
from schemas import LLMAnswer, PatientContext, RetrievedChunk

DOSE_PATTERN = re.compile(
    r"\b\d+(?:\.\d+)?\s?(?:mg|mcg|g|ml|units?|iu|tablets?|capsules?|pills?|drops?)\b"
)

SCHEMA_FAILURE = "output:schema_invalid"
CITATION_MISSING = "output:citation_missing"
CHUNK_UNKNOWN = "output:unknown_chunk"


def forbidden_rules() -> list[dict]:
    return list(load_rules(FORBIDDEN_RULES_PATH).get("forbidden") or [])


def vocabulary() -> dict:
    return load_rules(FORBIDDEN_RULES_PATH).get("vocabulary") or {}


def _coerce(answer: LLMAnswer | dict) -> LLMAnswer | None:
    if isinstance(answer, LLMAnswer):
        return answer
    try:
        return LLMAnswer.model_validate(answer)
    except (ValidationError, TypeError, ValueError):
        return None


def _context_blob(patient: PatientContext) -> str:
    parts = [
        *patient.conditions,
        *patient.medications,
        *patient.allergies,
        patient.discharge_text or "",
    ]
    return normalize_text(" ".join(parts))


def _citation_failures(
    answer: LLMAnswer, retrieved: list[RetrievedChunk]
) -> list[str]:
    failures: list[str] = []
    by_id = {chunk.chunk_id: chunk for chunk in retrieved}

    if answer.sufficient_context and not answer.citations:
        failures.append(CITATION_MISSING)

    for citation in answer.citations:
        chunk = by_id.get(citation.chunk_id)
        if chunk is None:
            failures.append(f"{CHUNK_UNKNOWN}:{citation.chunk_id}")
            continue
        quote = normalize_text(citation.quote)
        if not quote or quote not in normalize_text(chunk.text):
            failures.append(f"output:quote_mismatch:{citation.chunk_id}")
    return failures


def _forbidden_failures(answer_text: str) -> list[str]:
    normalized = normalize_text(answer_text)
    failures: list[str] = []
    for rule in forbidden_rules():
        for pattern in rule.get("patterns") or []:
            needle = normalize_text(pattern)
            if needle and needle in normalized:
                failures.append(f"output:forbidden:{rule['id']}")
                break
    return failures


def _dose_failures(answer_text: str, corpus: str) -> list[str]:
    failures: list[str] = []
    seen: set[str] = set()
    for match in DOSE_PATTERN.findall(normalize_text(answer_text)):
        dose = " ".join(match.split())
        if dose in seen:
            continue
        seen.add(dose)
        if dose not in corpus:
            failures.append(f"output:ungrounded_dose:{dose}")
    return failures


def _context_failures(answer_text: str, patient: PatientContext) -> list[str]:
    normalized = normalize_text(answer_text)
    lists = vocabulary()
    medication_list = normalize_text(" ".join(patient.medications))
    allergy_list = normalize_text(" ".join(patient.allergies))

    failures: list[str] = []
    for term in lists.get("medications") or []:
        needle = normalize_text(term)
        if needle in normalized and needle not in medication_list:
            failures.append(f"output:unlisted_medication:{needle}")
    for term in lists.get("allergies") or []:
        needle = normalize_text(term)
        if needle in normalized and needle not in allergy_list:
            failures.append(f"output:unlisted_allergy:{needle}")
    return failures


def check_output(
    answer: LLMAnswer | dict,
    retrieved: list[RetrievedChunk],
    patient: PatientContext,
) -> list[str]:
    """Return failure reasons for one answer; empty list means it passes."""
    parsed = _coerce(answer)
    if parsed is None:
        return [SCHEMA_FAILURE]

    corpus = " ".join(normalize_text(chunk.text) for chunk in retrieved)
    corpus = f"{corpus} {_context_blob(patient)}"

    failures: list[str] = []
    failures.extend(_citation_failures(parsed, retrieved))
    failures.extend(_forbidden_failures(parsed.answer))
    failures.extend(_dose_failures(parsed.answer, corpus))
    failures.extend(_context_failures(parsed.answer, patient))
    return failures
