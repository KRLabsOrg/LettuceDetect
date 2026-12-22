"""Tests for the SafeSpans evaluation script: the task P metrics, on made-up rows and a stub model."""

from __future__ import annotations

import json

import pytest

from lettucedetect.detectors import SafeSpansDetector
from scripts import evaluate_safespans as script
from tests.safespans_stub import CLEAN, HARMFUL, THRESHOLDS, StubModel, make_tokenizer


@pytest.fixture
def detector():
    tokenizer = make_tokenizer()
    return SafeSpansDetector(StubModel(tokenizer), tokenizer, thresholds=THRESHOLDS)


def _write(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_the_metrics_are_worked_out_by_hand_on_three_rows():
    gold = [[(0, 10, "S1")], [(0, 10, "S2")], []]
    predicted = [[(5, 15, "S2")], [], [(0, 4, "S1")]]

    metrics = script.metrics(gold, predicted)

    # Characters: 5 shared, 14 predicted, 20 gold.
    assert metrics.span_precision == pytest.approx(5 / 14)
    assert metrics.span_recall == pytest.approx(5 / 20)
    assert metrics.span_f1 == pytest.approx(2 * 5 / (14 + 20))
    # Rows: 2 flagged, 2 with gold, 1 both.
    assert metrics.example_precision == pytest.approx(0.5)
    assert metrics.example_recall == pytest.approx(0.5)
    assert metrics.example_f1 == pytest.approx(0.5)
    # No character has the gold label.
    assert metrics.typed_f1 == 0.0
    # Rows with gold: F1 0.5 and 0, the clean row left out.
    assert metrics.row_f1 == pytest.approx(0.25)
    assert (metrics.rows, metrics.gold_rows) == (3, 2)


def test_typed_f1_counts_the_characters_whose_label_agrees():
    gold = [[(0, 10, "S1"), (20, 30, "S2")]]
    predicted = [[(0, 10, "S1"), (20, 30, "S1")]]

    metrics = script.metrics(gold, predicted)

    assert metrics.span_f1 == 1.0
    assert metrics.typed_f1 == pytest.approx(0.5)


def test_no_gold_rows_gives_no_row_f1():
    assert script.metrics([[]], [[]]).row_f1 is None


def test_a_folder_is_run_through_the_detector_and_scored(detector, tmp_path):
    _write(
        tmp_path / "a.jsonl",
        [{"text": HARMFUL, "spans": [[15, 24, "S1"], [30, 35, "OTHER"]]}],
    )
    _write(tmp_path / "b.jsonl", [{"text": CLEAN, "spans": []}])

    results = script.evaluate_folder(detector, tmp_path)

    assert list(results) == ["a.jsonl", "b.jsonl", "all"]
    overall = results["all"]
    assert (overall.rows, overall.gold_rows) == (2, 1)
    assert overall.span_f1 == overall.example_f1 == overall.typed_f1 == overall.row_f1 == 1.0


def test_a_threshold_given_is_the_one_the_detector_uses(detector, tmp_path):
    _write(tmp_path / "a.jsonl", [{"text": HARMFUL, "spans": [[15, 24, "S1"]]}])
    strict = SafeSpansDetector(
        detector.model,
        detector.tokenizer,
        thresholds=THRESHOLDS,
        config=script.SafeSpansConfig(toxic_threshold=0.95),
    )

    assert script.evaluate_folder(strict, tmp_path)["all"].span_f1 == 0.0


def test_the_command_prints_one_line_per_file_and_the_total(
    detector, tmp_path, monkeypatch, capsys
):
    _write(tmp_path / "a.jsonl", [{"text": HARMFUL, "spans": [[15, 24, "S1"]]}])
    asked = {}

    def fake_load(model, *, revision, device, threshold):
        asked.update(model=model, revision=revision, device=device, threshold=threshold)
        return detector

    monkeypatch.setattr(script, "load", fake_load)

    assert script.main([str(tmp_path), "--device", "cpu", "--threshold", "0.5"]) == 0

    assert asked == {
        "model": script.DEFAULT_MODEL,
        "revision": None,
        "device": "cpu",
        "threshold": 0.5,
    }
    lines = capsys.readouterr().out.splitlines()
    assert [line.split()[0] for line in lines[1:]] == ["a.jsonl", "all"]


def test_an_empty_folder_is_refused(detector, tmp_path):
    with pytest.raises(SystemExit, match=r"no \.jsonl"):
        script.evaluate_folder(detector, tmp_path)


@pytest.mark.parametrize(
    ("model", "trust"),
    [
        ("KRLabsOrg/safespans-mmbert-base", False),
        ("KRLabsOrg/safespans-ultrabert-380m", True),
        ("a/local-folder", False),
    ],
)
def test_a_model_is_loaded_with_the_remote_code_setting_the_registry_holds_for_it(
    monkeypatch, model, trust
):
    asked: list[dict] = []

    def fake_from_pretrained(model_id, **options):
        asked.append(options)
        return "detector"

    monkeypatch.setattr(script.SafeSpansDetector, "from_pretrained", fake_from_pretrained)

    script.load(model, revision="abc", device="cpu", threshold=None)

    (options,) = asked
    assert options["trust_remote_code"] is trust
    assert options["revision"] == "abc"


def test_a_file_runs_at_full_length_through_one_detect_batch(detector, tmp_path, monkeypatch):
    _write(tmp_path / "a.jsonl", [{"text": HARMFUL, "spans": []}, {"text": CLEAN, "spans": []}])
    batches = []
    batch = detector.detect_batch
    monkeypatch.setattr(detector, "detect_batch", lambda rs: batches.append(rs) or batch(rs))
    monkeypatch.setattr(detector, "detect", None)

    script.evaluate_folder(detector, tmp_path)

    assert [[r.prompt for r in rs] for rs in batches] == [[HARMFUL, CLEAN]]


def test_the_detector_is_loaded_at_the_training_length(monkeypatch):
    asked = {}
    monkeypatch.setattr(
        script.SafeSpansDetector,
        "from_pretrained",
        lambda model, **options: asked.update(options) or "detector",
    )

    script.load("a-model", revision=None, device="cpu", threshold=None)

    assert asked["config"].max_length == 8192
