"""Tests for the pilot's scoring function, on made-up rows only."""

from __future__ import annotations

import pytest

from scripts.safety_pilot.score import PilotSpan, score_spans


def span(start, end, label="PERSON", part="request", source_id=None):
    return PilotSpan(part=part, start=start, end=end, label=label, source_id=source_id)


def test_a_perfect_prediction_scores_one():
    gold = [[span(0, 10)]]

    scores = score_spans(gold, [[span(0, 10)]])

    assert (scores.span_precision, scores.span_recall, scores.span_f1) == (1.0, 1.0, 1.0)


def test_half_overlapping_spans_score_by_the_characters_they_share():
    scores = score_spans([[span(0, 10)]], [[span(5, 15)]])

    assert scores.span_precision == pytest.approx(0.5)
    assert scores.span_recall == pytest.approx(0.5)
    assert scores.span_f1 == pytest.approx(0.5)


def test_characters_are_pooled_over_all_rows_not_averaged_per_row():
    gold = [[span(0, 10)], [span(0, 30)]]
    predicted = [[span(0, 10)], []]

    scores = score_spans(gold, predicted)

    assert scores.span_precision == 1.0
    assert scores.span_recall == pytest.approx(10 / 40)


def test_gold_spans_that_overlap_count_their_characters_once():
    gold = [[span(0, 10), span(5, 15)]]

    scores = score_spans(gold, [[span(0, 15)]])

    assert scores.span_recall == 1.0
    assert scores.span_precision == 1.0


def test_nothing_gold_and_nothing_predicted_scores_zero_without_an_error():
    scores = score_spans([[], []], [[], []])

    assert (scores.span_precision, scores.span_recall, scores.span_f1) == (0.0, 0.0, 0.0)
    assert scores.rows == 2


def test_rows_and_predictions_must_line_up():
    with pytest.raises(ValueError, match="2 gold rows but 1 predicted"):
        score_spans([[], []], [[]])


# -- typed scoring -------------------------------------------------------------------------


def test_the_untyped_score_ignores_the_label_and_the_typed_score_needs_it_to_agree():
    gold = [[span(0, 10, label="PERSON")]]
    predicted = [[span(0, 10, label="EMAIL_ADDRESS")]]

    scores = score_spans(gold, predicted, typed_labels={"PERSON", "EMAIL_ADDRESS"})

    assert scores.span_f1 == 1.0
    assert scores.typed_span_f1 == 0.0


def test_a_matching_label_scores_the_same_typed_as_untyped():
    gold = [[span(0, 10, label="PERSON")]]

    scores = score_spans(gold, gold, typed_labels={"PERSON"})

    assert scores.typed_span_f1 == 1.0


def test_typed_scoring_leaves_out_labels_that_are_not_in_the_typed_set():
    gold = [[span(0, 10, label="S1"), span(20, 30, label="Harassment")]]
    predicted = [[span(0, 10, label="S1"), span(40, 50, label="Harassment")]]

    scores = score_spans(gold, predicted, typed_labels={"S1"})

    assert scores.typed_span_f1 == 1.0
    assert scores.span_f1 == pytest.approx(0.5)


def test_there_is_no_typed_score_unless_typed_labels_are_given():
    scores = score_spans([[span(0, 10)]], [[span(0, 10)]])

    assert scores.typed_span_f1 is None


# -- parts and sources ---------------------------------------------------------------------


def test_a_span_in_the_wrong_part_does_not_match():
    gold = [[span(0, 10, part="answer")]]

    scores = score_spans(gold, [[span(0, 10, part="request")]])

    assert scores.span_f1 == 0.0


def test_a_span_in_another_source_does_not_match():
    gold = [[span(0, 10, part="source", source_id="doc-1")]]

    other = score_spans(gold, [[span(0, 10, part="source", source_id="doc-2")]])
    same = score_spans(gold, [[span(0, 10, part="source", source_id="doc-1")]])

    assert other.span_f1 == 0.0
    assert same.span_f1 == 1.0


# -- example-level scoring -----------------------------------------------------------------


def test_example_f1_counts_a_row_as_flagged_when_it_has_any_predicted_span():
    gold = [[span(0, 5)], [span(0, 5)], [], []]
    predicted = [[span(90, 95)], [], [span(0, 5)], []]

    scores = score_spans(gold, predicted)

    # Row 1 is a hit even though no characters overlap; row 2 a miss; row 3 a false alarm.
    assert scores.example_precision == pytest.approx(0.5)
    assert scores.example_recall == pytest.approx(0.5)
    assert scores.example_f1 == pytest.approx(0.5)


def test_example_f1_is_zero_when_no_row_has_gold_or_predictions():
    assert score_spans([[], []], [[], []]).example_f1 == 0.0
