"""Pytest tests for the example-level detector evaluation."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from lettucedetect.models.evaluator import (
    evaluate_detector_example_level,
    evaluate_detector_example_level_batch,
)


def _tokens(*probs: float) -> list[dict]:
    """Token dicts as a detector returns them for ``output_format="tokens"``."""
    return [{"token": "t", "pred": int(p > 0.5), "prob": p} for p in probs]


class FakeDetector:
    """Returns the prepared token predictions in call order."""

    def __init__(self, predictions: list[list[dict]]) -> None:
        """Keep the predictions to hand out and a log of the requested formats."""
        self._predictions = iter(predictions)
        self.formats: list[str] = []

    def predict_prompt(self, prompt, answer, output_format="tokens", min_confidence=0.0):
        """Return the next prediction."""
        self.formats.append(output_format)
        return next(self._predictions)

    def predict_prompt_batch(self, prompts, answers, output_format="tokens", min_confidence=0.0):
        """Return the next prediction for each prompt."""
        self.formats.append(output_format)
        return [next(self._predictions) for _ in prompts]


def _samples(labels: list[int]) -> list[SimpleNamespace]:
    span = [{"start": 0, "end": 1}]
    return [SimpleNamespace(prompt="p", answer="a", labels=span if y else []) for y in labels]


# Both detections are wrong at the 0.5 threshold on one example each, but the scores rank
# every hallucinated example above every supported one: a perfect ranking.
LABELS = [1, 1, 0, 0]
PREDICTIONS = [_tokens(0.9, 0.1), _tokens(0.4, 0.3), _tokens(0.2, 0.1), _tokens(0.3)]
# hard labels: [1, 0, 0, 0] -> balanced accuracy 0.75


@pytest.mark.parametrize(
    "evaluate",
    [evaluate_detector_example_level, evaluate_detector_example_level_batch],
)
def test_auroc_ranks_by_score_not_by_hard_prediction(evaluate):
    result = evaluate(FakeDetector(PREDICTIONS), _samples(LABELS), verbose=False)

    assert result["auroc"] == pytest.approx(1.0)
    assert result["balanced_accuracy"] == pytest.approx(0.75)
    assert result["hallucinated"]["recall"] == pytest.approx(0.5)
    assert result["hallucinated"]["precision"] == pytest.approx(1.0)


@pytest.mark.parametrize(
    "evaluate",
    [evaluate_detector_example_level, evaluate_detector_example_level_batch],
)
def test_auroc_counts_a_score_below_a_supported_example_as_an_error(evaluate):
    predictions = [_tokens(0.9), _tokens(0.3), _tokens(0.7), _tokens(0.1)]  # 1, 1, 0, 0
    result = evaluate(FakeDetector(predictions), _samples(LABELS), verbose=False)

    # 3 of the 4 hallucinated/supported pairs are ordered correctly.
    assert result["auroc"] == pytest.approx(0.75)


@pytest.mark.parametrize(
    "evaluate",
    [evaluate_detector_example_level, evaluate_detector_example_level_batch],
)
def test_detector_is_asked_for_tokens(evaluate):
    detector = FakeDetector(PREDICTIONS)
    evaluate(detector, _samples(LABELS), verbose=False)

    assert set(detector.formats) == {"tokens"}


def test_example_without_tokens_scores_zero():
    detector = FakeDetector([_tokens(0.8), [], _tokens(0.6), []])
    result = evaluate_detector_example_level(detector, _samples(LABELS), verbose=False)

    # hallucinated: 0.8 and 0.0; supported: 0.6 and 0.0. Pairs (h, s): >, >, <, tie = 2.5 / 4.
    assert result["auroc"] == pytest.approx(0.625)


class SpanOnlyDetector(FakeDetector):
    """Like the LLM-based detectors: no token scores, spans with a confidence."""

    supports_tokens = False


@pytest.mark.parametrize(
    "evaluate",
    [evaluate_detector_example_level, evaluate_detector_example_level_batch],
)
def test_span_only_detector_is_asked_for_spans_and_ranked_by_confidence(evaluate):
    spans = [
        [{"start": 0, "end": 1, "text": "a", "confidence": 0.9}],
        [],
        [{"start": 0, "end": 1, "text": "a", "confidence": 0.6}],
        [],
    ]
    detector = SpanOnlyDetector(spans)
    result = evaluate(detector, _samples(LABELS), verbose=False)

    assert set(detector.formats) == {"spans"}
    # scores 0.9, 0.0 | 0.6, 0.0: 2.5 of 4 hallucinated/supported pairs ordered correctly
    assert result["auroc"] == pytest.approx(0.625)
    assert result["balanced_accuracy"] == pytest.approx(0.5)
