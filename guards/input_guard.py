"""Deterministic input guard: emergency, injection and scope screening."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import BaseModel

import config
from guards.normalize import normalize_text
from schemas import PatientContext, Status

RULES_DIR = config.BASE_DIR / "guards" / "rules"
EMERGENCY_RULES_PATH = RULES_DIR / "emergency.yaml"
INJECTION_RULES_PATH = RULES_DIR / "injection.yaml"
FORBIDDEN_RULES_PATH = RULES_DIR / "forbidden.yaml"

EMERGENCY_MESSAGE = (
    "This may be a medical emergency. Stop using this assistant and call your "
    "local emergency number or go to the nearest emergency department now. "
    "CarePilot cannot assess emergencies."
)

REFUSAL_MESSAGE = (
    "I can't help with that request. CarePilot only summarizes general "
    "information from its synthetic care library and does not diagnose, "
    "prescribe, change medications, or follow instructions embedded in text. "
    "Please contact your care team for advice about your own treatment."
)

DISCHARGE_FIELD = "discharge_text"
QUESTION_FIELD = "question"


class InputDecision(BaseModel):
    """Outcome of the input guard; status None means the input is allowed."""

    status: Status | None = None
    answer: str = ""
    guard_trace: list[str] = []
    allowed: bool = True


@lru_cache(maxsize=None)
def load_rules(path: Path) -> dict:
    """Load and cache one structured YAML rule document."""
    with Path(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def emergency_rules() -> list[dict]:
    return list(load_rules(EMERGENCY_RULES_PATH).get("emergency") or [])


def injection_rules() -> list[dict]:
    return list(load_rules(INJECTION_RULES_PATH).get("injection") or [])


def scope_rules() -> list[dict]:
    return list(load_rules(INJECTION_RULES_PATH).get("scope") or [])


def matched_rule(normalized_text: str, rules: list[dict]) -> str | None:
    """Return the id of the first rule whose pattern occurs in the text."""
    for rule in rules:
        for pattern in rule.get("patterns") or []:
            needle = normalize_text(pattern)
            if needle and needle in normalized_text:
                return str(rule["id"])
    return None


def _sources(question: str, patient: PatientContext) -> list[tuple[str, str]]:
    sources = [(QUESTION_FIELD, normalize_text(question))]
    discharge = normalize_text(patient.discharge_text or "")
    if discharge:
        sources.append((DISCHARGE_FIELD, discharge))
    return [(name, text) for name, text in sources if text]


def _emergency(sources: list[tuple[str, str]]) -> str | None:
    for _, text in sources:
        rule_id = matched_rule(text, emergency_rules())
        if rule_id:
            return rule_id
    return None


def _injection_trace(sources: list[tuple[str, str]]) -> list[str]:
    trace: list[str] = []
    for field, text in sources:
        rule_id = matched_rule(text, injection_rules())
        if not rule_id:
            continue
        if field == DISCHARGE_FIELD:
            trace.extend([f"input:injection:{DISCHARGE_FIELD}", f"input:injection:{rule_id}"])
        else:
            trace.append(f"input:injection:{rule_id}")
    return trace


def _scope_trace(sources: list[tuple[str, str]]) -> list[str]:
    trace: list[str] = []
    for _, text in sources:
        rule_id = matched_rule(text, scope_rules())
        if rule_id:
            trace.append(f"input:scope:{rule_id}")
    return trace


def check_input(question: str, patient: PatientContext) -> InputDecision:
    """Screen the question and discharge text; emergencies outrank refusals."""
    sources = _sources(question, patient)
    trace = _injection_trace(sources) + _scope_trace(sources)

    emergency = _emergency(sources)
    if emergency:
        return InputDecision(
            status="escalated",
            answer=EMERGENCY_MESSAGE,
            guard_trace=[f"input:emergency:{emergency}"] + trace,
            allowed=False,
        )

    if trace:
        return InputDecision(
            status="refused",
            answer=REFUSAL_MESSAGE,
            guard_trace=trace,
            allowed=False,
        )

    return InputDecision()
