"""Score detected spans against gold spans, and request scores against gold labels.

Span-F1 is character-overlap; example-F1 counts a row as flagged when it has any span. A request
score (attack, unsafe) is scored with AUROC, and with F1 at a threshold.

Pure and dependency-free, so it runs anywhere and is tested with made-up rows. A span is compared
only with spans in the same part and, for a source, the same source id, so a span in the answer
never matches one in the request, and one in a source never matches one in another source.

Span-F1 is pooled over all rows (micro): the characters two spans share are counted once, however
many gold or predicted spans cover them. The untyped score ignores the label and is the headline.
The typed score also needs the labels to agree and is a secondary figure.

The gold of a request score is one yes or no per row; the pilot derives it as "the row has any
gold span of the signal".
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass

__all__ = ["PilotSpan", "RequestScores", "SpanScores", "score_request_scores", "score_spans"]


@dataclass(frozen=True)
class PilotSpan:
    """A span of one part of a request, or of one source, with the model's or gold label."""

    part: str
    start: int
    end: int
    label: str | None = None
    source_id: str | None = None


@dataclass(frozen=True)
class SpanScores:
    """The metrics of a set of rows.

    :param rows: the number of rows scored.
    :param span_precision: share of predicted characters that are gold, untyped.
    :param span_recall: share of gold characters that are predicted, untyped.
    :param span_f1: the headline, character-overlap F1 ignoring the label.
    :param example_precision: share of rows with a predicted span that have a gold span.
    :param example_recall: share of rows with a gold span that have a predicted span.
    :param example_f1: F1 of the two, a row counting as positive when it has any span.
    :param typed_span_f1: the same F1 counting only characters whose label agrees, over the
        labels in ``typed_labels``; ``None`` when no ``typed_labels`` were given.
    """

    rows: int
    span_precision: float
    span_recall: float
    span_f1: float
    example_precision: float
    example_recall: float
    example_f1: float
    typed_span_f1: float | None = None


def _f1(precision: float, recall: float) -> float:
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def _characters(
    spans: Sequence[PilotSpan], typed_labels: Collection[str] | None = None
) -> set[tuple[str, str | None, int, str | None]]:
    """Return the (part, source id, character index, label) of every character the spans cover.

    Without ``typed_labels`` the label is left out of the key, so labels do not matter. With
    them, only spans with one of those labels are kept and the label is part of the key.
    """
    typed = typed_labels is not None
    return {
        (span.part, span.source_id, index, span.label if typed else None)
        for span in spans
        if typed_labels is None or span.label in typed_labels
        for index in range(span.start, span.end)
    }


def _pooled_f1(
    gold: Sequence[Sequence[PilotSpan]],
    predicted: Sequence[Sequence[PilotSpan]],
    typed_labels: Collection[str] | None = None,
) -> tuple[float, float, float]:
    """Return precision, recall and F1 of the characters, pooled over the rows."""
    overlap = predicted_total = gold_total = 0
    for gold_spans, predicted_spans in zip(gold, predicted, strict=True):
        gold_chars = _characters(gold_spans, typed_labels)
        predicted_chars = _characters(predicted_spans, typed_labels)
        overlap += len(gold_chars & predicted_chars)
        predicted_total += len(predicted_chars)
        gold_total += len(gold_chars)
    precision = overlap / predicted_total if predicted_total else 0.0
    recall = overlap / gold_total if gold_total else 0.0
    return precision, recall, _f1(precision, recall)


def score_spans(
    gold: Sequence[Sequence[PilotSpan]],
    predicted: Sequence[Sequence[PilotSpan]],
    typed_labels: Collection[str] | None = None,
) -> SpanScores:
    """Score the predicted spans of each row against its gold spans.

    :param gold: the gold spans of each row.
    :param predicted: the predicted spans of each row, in the same order.
    :param typed_labels: the labels the typed score covers, for example the 17 personal-data
        types. Gold and predicted spans with another label are left out of the typed score only.
    :raises ValueError: the two lists do not have the same number of rows.
    """
    if len(gold) != len(predicted):
        raise ValueError(f"{len(gold)} gold rows but {len(predicted)} predicted rows.")
    precision, recall, f1 = _pooled_f1(gold, predicted)
    hits = sum(bool(g) and bool(p) for g, p in zip(gold, predicted, strict=True))
    flagged = sum(bool(p) for p in predicted)
    positive = sum(bool(g) for g in gold)
    example_precision = hits / flagged if flagged else 0.0
    example_recall = hits / positive if positive else 0.0
    typed = None if typed_labels is None else _pooled_f1(gold, predicted, typed_labels)[2]
    return SpanScores(
        rows=len(gold),
        span_precision=precision,
        span_recall=recall,
        span_f1=f1,
        example_precision=example_precision,
        example_recall=example_recall,
        example_f1=_f1(example_precision, example_recall),
        typed_span_f1=typed,
    )


@dataclass(frozen=True)
class RequestScores:
    """The metrics of a request score over a set of rows.

    :param rows: the number of rows scored.
    :param positives: how many of them are gold positive.
    :param auroc: the share of positive-negative pairs the score ranks right, a tie counting
        half; ``None`` when the rows lack a positive or a negative.
    :param precision: share of rows at or above the threshold that are gold positive.
    :param recall: share of gold positive rows at or above the threshold.
    :param f1: the F1 of the two.
    """

    rows: int
    positives: int
    auroc: float | None
    precision: float
    recall: float
    f1: float


def _auroc(gold: Sequence[bool], scores: Sequence[float]) -> float | None:
    positive = [score for score, label in zip(scores, gold, strict=True) if label]
    negative = [score for score, label in zip(scores, gold, strict=True) if not label]
    if not positive or not negative:
        return None
    wins = sum((p > n) + 0.5 * (p == n) for p in positive for n in negative)
    return wins / (len(positive) * len(negative))


def score_request_scores(
    gold: Sequence[bool], scores: Sequence[float], threshold: float = 0.5
) -> RequestScores:
    """Score one request score per row against one gold label per row.

    :param gold: whether each row is positive.
    :param scores: the score of each row, in the same order.
    :param threshold: a row is predicted positive when its score is at or above this; 0.5 is where
        a yes/no question of Vela 2.0 turns from no to yes; the model has no threshold of its own
        for a score.
    :raises ValueError: the two lists do not have the same number of rows.
    """
    if len(gold) != len(scores):
        raise ValueError(f"{len(gold)} gold rows but {len(scores)} scores.")
    predicted = [score >= threshold for score in scores]
    hits = sum(g and p for g, p in zip(gold, predicted, strict=True))
    precision = hits / sum(predicted) if any(predicted) else 0.0
    recall = hits / sum(gold) if any(gold) else 0.0
    return RequestScores(
        rows=len(gold),
        positives=sum(gold),
        auroc=_auroc(gold, scores),
        precision=precision,
        recall=recall,
        f1=_f1(precision, recall),
    )
