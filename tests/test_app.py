"""Lightweight tests for the Streamlit presentation helpers."""

from __future__ import annotations

import json

import pytest

import app
import config


def test_truncate_discharge_below_limit_is_unchanged() -> None:
    text = "short note"
    truncated, flag = app.truncate_discharge(text)
    assert truncated == text
    assert flag is False


def test_truncate_discharge_at_limit_is_unchanged() -> None:
    text = "x" * config.MAX_DISCHARGE_CHARS
    truncated, flag = app.truncate_discharge(text)
    assert truncated == text
    assert flag is False


def test_truncate_discharge_over_limit_cuts_cleanly() -> None:
    text = "y" * (config.MAX_DISCHARGE_CHARS + 25)
    truncated, flag = app.truncate_discharge(text)
    assert flag is True
    assert len(truncated) == config.MAX_DISCHARGE_CHARS
    assert truncated == text[: config.MAX_DISCHARGE_CHARS]


def test_truncate_discharge_handles_empty() -> None:
    assert app.truncate_discharge("") == ("", False)


def test_split_list_handles_commas_newlines_and_blanks() -> None:
    assert app.split_list("a, b\nc ,, d ") == ["a", "b", "c", "d"]
    assert app.split_list(["x", " y ", ""]) == ["x", "y"]
    assert app.split_list("") == []
    assert app.split_list(None) == []


def test_build_patient_assembles_context_and_flags_truncation() -> None:
    patient = app.build_patient(
        "p-9", 71, "pneumonia, diabetes", "metformin", "penicillin", "rest"
    )
    assert patient.patient_id == "p-9"
    assert patient.age == 71
    assert patient.conditions == ["pneumonia", "diabetes"]
    assert patient.medications == ["metformin"]
    assert patient.allergies == ["penicillin"]
    assert patient.discharge_text == "rest"
    assert patient.discharge_truncated is False

    long_note = "z" * (config.MAX_DISCHARGE_CHARS + 1)
    truncated = app.build_patient("p-9", 71, [], [], [], long_note)
    assert truncated.discharge_truncated is True
    assert len(truncated.discharge_text) == config.MAX_DISCHARGE_CHARS


def test_build_patient_defaults_blank_id_and_empty_discharge() -> None:
    patient = app.build_patient("  ", 54, "", "", "", "")
    assert patient.patient_id == "synthetic-1"
    assert patient.discharge_text is None
    assert patient.conditions == []


def test_record_to_patient_maps_synthetic_record() -> None:
    patient = app.record_to_patient(
        {
            "patient_id": "p-7",
            "age": 68,
            "conditions": ["pneumonia"],
            "medications": ["azithromycin"],
            "allergies": [],
            "discharge_text": "Finish the course.",
        }
    )
    assert patient.patient_id == "p-7"
    assert patient.conditions == ["pneumonia"]
    assert patient.discharge_text == "Finish the course."


def test_parse_uploaded_text_accepts_objects_and_lists() -> None:
    assert app.parse_uploaded_text('{"patient_id": "p-1"}')["patient_id"] == "p-1"
    assert app.parse_uploaded_text('[{"patient_id": "p-2"}]')["patient_id"] == "p-2"
    assert app.parse_uploaded_text("[]") == {}


def test_parse_uploaded_text_rejects_invalid_payloads() -> None:
    with pytest.raises(ValueError):
        app.parse_uploaded_text("not json")
    with pytest.raises(ValueError):
        app.parse_uploaded_text('"just a string"')


def test_load_patient_records_reads_json_and_jsonl(tmp_path) -> None:
    (tmp_path / "one.json").write_text(
        json.dumps({"patient_id": "p-1", "age": 60}), encoding="utf-8"
    )
    (tmp_path / "two.jsonl").write_text(
        '{"patient_id": "p-2", "age": 62}\n\nnot json\n', encoding="utf-8"
    )

    records = app.load_patient_records(tmp_path)

    assert set(records) == {"p-1", "p-2"}
    assert records["p-2"]["age"] == 62


def test_load_patient_records_handles_missing_directory(tmp_path) -> None:
    assert app.load_patient_records(tmp_path / "missing") == {}


def test_status_labels_cover_every_status() -> None:
    expected = {"answered", "refused", "escalated", "insufficient_context", "error"}
    assert expected <= set(app.STATUS_LABELS)
    assert expected <= set(app.STATUS_STYLES)
    assert app.status_label("escalated") != ""
    assert app.status_style("unknown-status") == "info"


def test_load_scorecard_reports_missing_files(tmp_path) -> None:
    assert app.load_scorecard(tmp_path) == (None, None)


def test_load_scorecard_reads_artifacts(tmp_path) -> None:
    (tmp_path / app.SCORECARD_JSON.name).write_text(
        json.dumps({"status_accuracy": 1.0}), encoding="utf-8"
    )
    (tmp_path / app.SCORECARD_MD.name).write_text("# CarePilot scorecard\n", encoding="utf-8")

    scorecard, markdown = app.load_scorecard(tmp_path)

    assert scorecard == {"status_accuracy": 1.0}
    assert "CarePilot scorecard" in markdown


def test_app_only_calls_pipeline_for_answers() -> None:
    source = (config.BASE_DIR / "app.py").read_text(encoding="utf-8")
    assert "run_pipeline(payload)" in source
    for forbidden in (
        "ChatOpenAI",
        "check_input",
        "check_output",
        "retrieve(",
        "generate_answer",
    ):
        assert forbidden not in source
