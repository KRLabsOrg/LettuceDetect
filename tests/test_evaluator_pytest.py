"""Pytest tests for the character-level metric in lettucedetect/models/evaluator.py."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from lettucedetect.datasets.hallucination_dataset import HallucinationSample
from lettucedetect.models.evaluator import evaluate_detector_char_level


def _evaluate(predicted: list[tuple[int, int]], gold: list[tuple[int, int]]) -> dict[str, float]:
    """Score one 100-character answer with the given predicted and gold spans."""
    sample = HallucinationSample(
        prompt="prompt",
        answer="x" * 100,
        labels=[{"start": start, "end": end} for start, end in gold],
        split="test",
        task_type="qa",
        dataset="ragtruth",
        language="en",
    )
    detector = MagicMock()
    detector.predict_prompt.return_value = [{"start": s, "end": e} for s, e in predicted]
    return evaluate_detector_char_level(detector, [sample])


@pytest.mark.parametrize(
    ("predicted", "gold", "precision", "recall"),
    [
        pytest.param([(0, 10)], [(5, 15)], 0.5, 0.5, id="partial overlap"),
        pytest.param([(0, 5), (10, 15)], [(0, 20)], 1.0, 0.5, id="two predictions in one gold"),
        pytest.param([(0, 30)], [(0, 20), (10, 30)], 1.0, 1.0, id="overlapping gold spans"),
        pytest.param([(0, 10)], [(0, 20), (0, 10)], 1.0, 0.5, id="nested gold spans"),
        pytest.param([(0, 20), (0, 10)], [(0, 20)], 1.0, 1.0, id="overlapping predictions"),
        pytest.param([], [(0, 10)], 0.0, 0.0, id="no prediction"),
        pytest.param([(0, 10)], [], 0.0, 0.0, id="no gold span"),
    ],
)
def test_char_level_counts_each_character_once(
    predicted: list[tuple[int, int]],
    gold: list[tuple[int, int]],
    precision: float,
    recall: float,
) -> None:
    """A character covered by several spans counts once, so no score exceeds 1."""
    metrics = _evaluate(predicted, gold)
    assert metrics["precision"] == pytest.approx(precision)
    assert metrics["recall"] == pytest.approx(recall)
    assert metrics["f1"] <= 1.0
