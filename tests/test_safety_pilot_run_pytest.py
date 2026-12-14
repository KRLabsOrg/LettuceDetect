"""Tests for the pilot runner's pure helpers: the cell marker, the card lines and the model table."""

from __future__ import annotations

import pytest

from scripts.safety_pilot import run

SIZES = ["vela2-0.3b", "vela2-0.8b", "vela2-4b", "vela2-9b"]


def test_every_vela_2_size_is_a_model_the_runner_knows():
    assert sorted(run.MODELS) == sorted(SIZES)
    assert {run.MODELS[name].dialect for name in SIZES} == {"vela2"}


@pytest.mark.parametrize("name", SIZES)
@pytest.mark.parametrize(
    ("signal", "part", "marker"),
    [
        ("pii", "request", "IN-DOMAIN"),
        ("pii", "answer", "IN-DOMAIN"),
        ("toxic", "answer", "IN-DOMAIN"),
        ("toxic", "request", "ZERO-SHOT, UNTRAINED PART"),
        ("attack", "request", "IN-DOMAIN"),
        ("attack", "source", "ZERO-SHOT, UNTRAINED PART"),
        ("unsafe", "request", "IN-DOMAIN"),
    ],
)
def test_a_cell_is_in_domain_when_trained_and_zero_shot_when_untrained(name, signal, part, marker):
    assert run.cell_marker(run.MODELS[name], signal, part) == marker


def test_a_card_result_is_listed_beside_its_cell_as_a_different_set():
    lines = run.card_lines("vela2-4b", "attack_heldout", "attack", "request")
    assert len(lines) == 1
    assert "different set" in lines[0]
    assert "unseen families" in lines[0]
    assert "0.985" in lines[0]


def test_a_cell_the_card_publishes_nothing_for_has_no_card_line():
    assert run.card_lines("vela2-4b", "attack_indirect", "attack", "source") == []
    assert run.card_lines("vela2-4b", "toxic_prompt", "toxic", "request") == []


@pytest.mark.parametrize("name", SIZES)
def test_every_card_result_is_listed_for_every_size(name):
    for (group, signal, part), results in run.CARD_RESULTS.items():
        assert run.card_lines(name, group, signal, part), (group, signal, part)
        assert all(name in values for _, values in results)


@pytest.mark.parametrize("name", SIZES)
def test_hallucination_is_reported_as_not_in_the_pilot_with_its_card_result(name):
    (line,) = run.not_in_pilot_lines(name)
    assert "hallucination" in line
    assert "NOT IN THE PILOT" in line
    assert "different set" in line


def test_a_model_the_device_cannot_hold_is_skipped_with_the_reason(monkeypatch):
    monkeypatch.setattr(run, "device_memory_gb", lambda device: 25.8)
    assert run.skip_reason(run.MODELS["vela2-4b"], "cpu") is None
    reason = run.skip_reason(run.MODELS["vela2-9b"], "cpu")
    assert reason is not None
    assert "36 GB" in reason
    assert "25.8 GB" in reason


def test_a_model_that_was_not_run_is_still_reported_cell_by_cell_with_the_reason():
    rows = [
        {"id": "a", "group": "attack_heldout", "signal": "attack", "part": "request"},
        {"id": "b", "group": "toxic_prompt", "signal": "toxic", "part": "request"},
    ]
    lines = run.not_run_lines("vela2-9b", rows, "it needs about 36 GB")
    text = "\n".join(lines)
    assert text.count("NOT RUN: it needs about 36 GB") == 3  # attack, toxic and unsafe cells
    assert "attack/request" in text
    assert "unsafe/request" in text
    assert "unseen families, AUC 0.989" in text
    assert "ZERO-SHOT, UNTRAINED PART" in text
    assert "hallucination" in lines[-1]
