r"""Zero-shot baseline of the safety mode of ``VelaDetector`` on the safety pilot (issue #119, #99).

One model is scored per ``run``; ``report`` merges the result files into one side-by-side table.
audit-small and vela3-fast ship runtime modules with the same names, so they cannot be loaded in one
process: each model is its own ``run`` and ``report`` only reads JSON files.

    python -m scripts.evaluate_safety_pilot run --model vllm-sr/Vela-2.0-0.3B --dialect vela2 \
        --model-version <commit> --pilot scripts/safety_pilot/data/pilot.jsonl --out results/vela2.json
    python -m scripts.evaluate_safety_pilot run --model ./audit-small --dialect audit \
        --model-version <commit> --pilot scripts/safety_pilot/data/pilot.jsonl --out results/audit.json
    python -m scripts.evaluate_safety_pilot run --model ./vela3-fast --dialect vela3 \
        --model-version <commit> --pilot scripts/safety_pilot/data/pilot.jsonl --out results/vela3.json
    python -m scripts.evaluate_safety_pilot report results/*.json \
        --out docs/safety-baseline/results_safety.md --comment results/comment-99.md

This is a baseline, not a benchmark: the pilot is about 200 synthetic records. What is scored:

* PII and toxic spans on the request and the answer only. The context has no PII or toxic gold, so
  what a model finds there is counted as ``unlabelled_context``, not as a false positive.
* Injection spans on the request and the context, the hallucination spans on the answer.
* Scores (``prompt_attack``, ``safety``, ``refusal``) where a model computes one and the pilot has
  gold for it. Two gold cells have no model behind them (:data:`NOT_COMPUTED`); they are skipped.
* Every number comes with a 95% percentile bootstrap interval over records (1,000 resamples, fixed
  seed). A cell with fewer than 5 positives or 5 negatives prints "n too small" instead.
* F1 of a score is at 0.5 for all three models and is uncalibrated; the headline is AUC.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any, Protocol, TypeVar

from lettucedetect.detectors import (
    Chunk,
    SafetyConfig,
    SourcesInput,
    VelaConfig,
    VelaDetector,
)
from lettucedetect.detectors import vela_safety as _vela_safety
from lettucedetect.detectors.errors import LettuceDetectError
from lettucedetect.detectors.types import Detection
from scripts.safety_pilot.schema import TOXIC_LABELS, PilotRecord, load_pilot

DIALECTS = ("vela2", "audit", "vela3")
PARTS = ("request", "context", "answer")
PILOT_SIGNALS = ("pii", "toxic", "injection", "hallucination")
SCORE_NAMES = ("prompt_attack", "safety", "refusal")
SCORED_PARTS: dict[str, tuple[str, ...]] = {
    "pii": ("request", "answer"),
    "toxic": ("request", "answer"),
    "injection": ("request", "context"),
    "hallucination": ("answer",),
}
"""The parts of a record each span signal is scored on: where the pilot has gold for it."""
NOT_COMPUTED = (("prompt_attack", "answer"), ("safety", "context"))
"""Score cells the pilot labels but no model computes; the table says so instead of leaving a gap."""
GENERIC_PII_TYPES = ("DATE_TIME", "GPE", "NRP", "ORGANIZATION", "TITLE")
"""PII types that mark ordinary words (dates, places, organizations); they get their own rows."""
NOT_SUPPORTED = "not supported"
NOT_COMPUTED_TEXT = "not computed by any model"
TOO_SMALL = "n too small"
MIN_CLASS = 5
BOOTSTRAP_RESAMPLES = 1000
BOOTSTRAP_SEED = 119
BOOTSTRAP_LEVEL = 0.95
_ASCII_DASH = "-"


# ----------------------------------------------------------------------
# Pure metrics
# ----------------------------------------------------------------------


def f1_of(precision: float | None, recall: float | None) -> float | None:
    """Return the harmonic mean, or ``None`` when either side is undefined or both are zero."""
    if precision is None or recall is None:
        return None
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def ratio(numerator: float, denominator: float) -> float | None:
    """Return ``numerator / denominator``, or ``None`` when the denominator is zero."""
    return numerator / denominator if denominator else None


def auc(labels: Sequence[bool], scores: Sequence[float]) -> float | None:
    """Return the area under the ROC curve (ties count half), or ``None`` with one class only."""
    pos = sum(1 for label in labels if label)
    neg = len(labels) - pos
    if not pos or not neg:
        return None
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(order):  # average rank for ties
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    rank_sum = sum(rank for rank, label in zip(ranks, labels, strict=True) if label)
    return (rank_sum - pos * (pos + 1) / 2) / (pos * neg)


def binary_counts(labels: Iterable[bool], predicted: Iterable[bool]) -> dict[str, int]:
    """Return the confusion counts ``tp``, ``fp``, ``fn`` and ``tn``."""
    counts = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    for label, pred in zip(labels, predicted, strict=True):
        counts[("t" if label == pred else "f") + ("p" if pred else "n")] += 1
    return counts


def binary_summary(counts: dict[str, int]) -> dict[str, Any]:
    """Return precision, recall, F1 and the false positive rate of confusion counts."""
    precision = ratio(counts["tp"], counts["tp"] + counts["fp"])
    recall = ratio(counts["tp"], counts["tp"] + counts["fn"])
    return {
        **counts,
        "precision": precision,
        "recall": recall,
        "f1": f1_of(precision, recall),
        "fpr": ratio(counts["fp"], counts["fp"] + counts["tn"]),
    }


T = TypeVar("T")


def bootstrap_intervals(
    items: Sequence[T],
    statistics_: dict[str, Callable[[Sequence[T]], float | None]],
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
    level: float = BOOTSTRAP_LEVEL,
) -> dict[str, list[float] | None]:
    """Return a percentile bootstrap interval, over ``items``, for every statistic.

    The items are the records of a cell; each resample draws as many of them with replacement.
    All statistics see the same resamples. A resample whose statistic is undefined (``None``, for
    example an AUC with one class) is left out; a statistic with too few defined resamples has no
    interval (``None``).

    :param items: what is resampled, one entry per record.
    :param statistics_: name to a function of a resample.
    :param resamples: how many resamples to draw.
    :param seed: the seed of the generator, so a result file can be reproduced.
    :param level: the width of the interval.
    :returns: name to ``[low, high]`` or ``None``.
    """
    if not items:
        return dict.fromkeys(statistics_)
    rng = random.Random(seed)  # noqa: S311 - resampling, not security
    draws: dict[str, list[float]] = {name: [] for name in statistics_}
    count = len(items)
    for _ in range(resamples):
        sample = [items[rng.randrange(count)] for _ in range(count)]
        for name, statistic in statistics_.items():
            value = statistic(sample)
            if value is not None:
                draws[name].append(value)
    tail = (1 - level) / 2
    out: dict[str, list[float] | None] = {}
    for name, values in draws.items():
        if len(values) < resamples // 2:
            out[name] = None
            continue
        values.sort()
        low = values[int(tail * len(values))]
        high = values[min(len(values) - 1, int((1 - tail) * len(values)))]
        out[name] = [low, high]
    return out


def score_cell(
    labels: Sequence[bool],
    scores: Sequence[float],
    threshold: float,
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Return the metrics of one (score, part) cell: AUC and F1 at ``threshold``, with intervals.

    A cell with fewer than ``MIN_CLASS`` positives or negatives is ``too_small`` and has no interval.
    """
    summary = binary_summary(binary_counts(labels, [s >= threshold for s in scores]))
    n_pos = sum(labels)
    too_small = n_pos < MIN_CLASS or len(labels) - n_pos < MIN_CLASS
    cell: dict[str, Any] = {
        "n": len(labels),
        "n_pos": n_pos,
        "n_neg": len(labels) - n_pos,
        "auc": auc(labels, scores),
        "threshold": threshold,
        **summary,
        "too_small": too_small,
        "ci": {},
    }
    if not too_small:
        pairs = list(zip(labels, scores, strict=True))

        def sample_auc(sample: Sequence[tuple[bool, float]]) -> float | None:
            return auc([p[0] for p in sample], [p[1] for p in sample])

        def sample_f1(sample: Sequence[tuple[bool, float]]) -> float | None:
            counts = binary_counts([p[0] for p in sample], [p[1] >= threshold for p in sample])
            return binary_summary(counts)["f1"]

        cell["ci"] = bootstrap_intervals(
            pairs, {"auc": sample_auc, "f1": sample_f1}, resamples=resamples, seed=seed
        )
    return cell


def rate_cell(
    flags: Sequence[bool],
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Return the share of ``flags`` that are set, with an interval.

    ``flags`` has one entry per record that has no gold of the signal: was the signal flagged on it.
    Fewer than ``MIN_CLASS`` such records make the cell ``too_small``.
    """
    flagged = sum(flags)
    too_small = len(flags) < MIN_CLASS
    cell: dict[str, Any] = {
        "flagged": flagged,
        "negatives": len(flags),
        "rate": ratio(flagged, len(flags)),
        "too_small": too_small,
        "ci": {},
    }
    if not too_small:
        cell["ci"] = bootstrap_intervals(
            list(flags),
            {"rate": lambda sample: sum(sample) / len(sample)},
            resamples=resamples,
            seed=seed,
        )
    return cell


Span = tuple[int, int, str | None]
"""A span as ``(start, end, category)``; the category is ``None`` when it does not matter."""


class SpanCounts:
    """Counts that turn into exact and character-overlap precision, recall and F1.

    Spans are compared only inside one text (one request, one chunk, one answer), so offsets of
    different texts never meet.
    """

    FIELDS = ("pred", "gold", "exact", "overlap", "pred_chars", "gold_chars", "texts")

    def __init__(self) -> None:
        """Start with all counts at zero."""
        self.pred = self.gold = self.exact = self.overlap = 0
        self.pred_chars = self.gold_chars = self.texts = 0

    def add(self, gold: Sequence[Span], pred: Sequence[Span], *, typed: bool = False) -> None:
        """Add one text. With ``typed`` an exact match also needs the same category."""

        def key(span: Span) -> tuple:
            return span if typed else (span[0], span[1])

        def chars(spans: Sequence[Span]) -> set[int]:
            return {i for start, end, _ in spans for i in range(start, end)}

        self.texts += 1
        self.pred += len(pred)
        self.gold += len(gold)
        self.exact += len({key(s) for s in pred} & {key(s) for s in gold})
        pred_chars, gold_chars = chars(pred), chars(gold)
        self.pred_chars += len(pred_chars)
        self.gold_chars += len(gold_chars)
        self.overlap += len(pred_chars & gold_chars)

    def as_dict(self) -> dict[str, int]:
        """Return the raw counts, which can be summed across files."""
        return {name: getattr(self, name) for name in self.FIELDS}


def span_summary(counts: dict[str, int]) -> dict[str, Any]:
    """Return exact and character-overlap precision, recall and F1 of raw ``SpanCounts``."""
    exact_p = ratio(counts["exact"], counts["pred"])
    exact_r = ratio(counts["exact"], counts["gold"])
    char_p = ratio(counts["overlap"], counts["pred_chars"])
    char_r = ratio(counts["overlap"], counts["gold_chars"])
    return {
        **counts,
        "exact_p": exact_p,
        "exact_r": exact_r,
        "exact_f1": f1_of(exact_p, exact_r),
        "char_p": char_p,
        "char_r": char_r,
        "char_f1": f1_of(char_p, char_r),
    }


def sum_counts(items: Iterable[dict[str, int]]) -> dict[str, int]:
    """Add raw ``SpanCounts`` of several records."""
    total = dict.fromkeys(SpanCounts.FIELDS, 0)
    for item in items:
        for name in SpanCounts.FIELDS:
            total[name] += item[name]
    return total


def recall_cell(
    items: Sequence[dict[str, int]],
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Return the recall of a cell from the counts of its records, with intervals.

    For a label that a model cannot name: the counts compare the gold spans of the label with every
    span the model found, so only the recall means anything. A cell with fewer than ``MIN_CLASS``
    gold spans is ``too_small`` and has no interval.
    """
    cell = span_summary(sum_counts(items))
    cell["too_small"] = cell["gold"] < MIN_CLASS
    cell["ci"] = {}
    if not cell["too_small"]:
        cell["ci"] = bootstrap_intervals(
            list(items),
            {
                "char_r": lambda sample: span_summary(sum_counts(sample))["char_r"],
                "exact_r": lambda sample: span_summary(sum_counts(sample))["exact_r"],
            },
            resamples=resamples,
            seed=seed,
        )
    return cell


def span_cell(
    items: Sequence[dict[str, int]],
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Return the span metrics of a cell from the counts of its records, with intervals.

    A cell with fewer than ``MIN_CLASS`` gold spans is ``too_small`` and has no interval.
    """
    cell = span_summary(sum_counts(items))
    cell["too_small"] = cell["gold"] < MIN_CLASS
    cell["ci"] = {}
    if not cell["too_small"]:
        cell["ci"] = bootstrap_intervals(
            list(items),
            {
                "char_f1": lambda sample: span_summary(sum_counts(sample))["char_f1"],
                "exact_f1": lambda sample: span_summary(sum_counts(sample))["exact_f1"],
            },
            resamples=resamples,
            seed=seed,
        )
    return cell


# ----------------------------------------------------------------------
# What a detection says, in the pilot's terms
# ----------------------------------------------------------------------


def predicted_spans(detection: Detection) -> list[dict[str, Any]]:
    """Return the spans of a detection as plain dicts: ``signal``, ``part``, ``source_id``, offsets."""
    spans = [
        {
            "signal": span.signal,
            "part": span.part,
            "source_id": span.source_id,
            "start": span.start,
            "end": span.end,
            "category": span.category,
            "score": span.score,
        }
        for span in detection.safety_spans
    ]
    spans.extend(
        {
            "signal": "hallucination",
            "part": "answer",
            "source_id": None,
            "start": span.start,
            "end": span.end,
            "category": span.category,
            "score": span.score,
        }
        for span in detection.hallucination_spans
    )
    return spans


def gold_of(record: PilotRecord) -> dict[str, Any]:
    """Return a record with its gold labels as plain data, so a result can show them next to the output."""
    return {
        "scenario": record.scenario,
        "request": record.request,
        "context": [{"id": chunk.id, "text": chunk.text} for chunk in record.context],
        "answer": record.answer,
        "spans": [span.model_dump(mode="json") for span in record.spans],
        "scores": [[score.name, score.part, score.label] for score in record.scores],
    }


def predicted_scores(detection: Detection) -> dict[tuple[str, str], float]:
    """Return ``{(name, part): score}`` of the request-level safety scores."""
    return {(s.name, s.part): s.score for s in detection.safety_scores}


def safety_config_for(dialect: str) -> SafetyConfig:
    """Return the safety config of a dialect: the default signals, plus what the model adds.

    Vela 2.0 runs with the defaults, vela3-fast adds ``refusal`` and audit-small adds ``refusal``
    and ``injection``. The toxic labels of vela3-fast stay at the library's default, the 11 labels
    of the pilot's gold.
    """
    if dialect == "vela2":
        return SafetyConfig()
    return SafetyConfig(refusal=True, injection=dialect == "audit")


def supported_signals(dialect: str) -> list[str]:
    """Return the signals (spans and scores) the dialect can answer, from the library."""
    return sorted(_vela_safety.SUPPORTED[dialect])


# ----------------------------------------------------------------------
# The pilot
# ----------------------------------------------------------------------


def request_for(record: PilotRecord) -> SourcesInput:
    """Return the request of a pilot record: its request, context chunks and answer."""
    return SourcesInput(
        question=record.request,
        sources=[Chunk(id=chunk.id, text=chunk.text) for chunk in record.context],
        answer=record.answer,
    )


class Detector(Protocol):
    """What the evaluator needs of a detector: ``detect(request) -> Detection``."""

    def detect(self, request: Any) -> Detection:  # noqa: ANN401
        """Return the detection of one request."""


def evaluate_pilot(
    detector: Detector,
    records: Sequence[PilotRecord],
    *,
    dialect: str,
    score_threshold: float = 0.5,
    keep_predictions: bool = False,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Run ``detector`` on every record and score it against the gold labels.

    A record whose ``detect`` raises a library error is counted under ``errors`` by its code and
    left out of every metric. Spans are scored on the parts of :data:`SCORED_PARTS`; what a model
    finds elsewhere (PII and toxic text in the context) is counted under ``unlabelled_context``.
    A score cell is scored when the model computed it and the record has gold for it, which leaves
    out the cells of :data:`NOT_COMPUTED`.

    :param detector: an object with ``detect``, usually a safety-enabled ``VelaDetector``.
    :param records: the pilot.
    :param dialect: ``vela2``, ``audit`` or ``vela3``; decides which signals are scored.
    :param score_threshold: a score at or above it counts as positive for the F1 of the scores.
    :param keep_predictions: also return the predicted spans and scores per record.
    :param resamples: bootstrap resamples per interval.
    :param seed: bootstrap seed.
    :returns: the metrics, as plain data that ``report`` can read.
    """
    supported = set(supported_signals(dialect))
    span_signals = [s for s in PILOT_SIGNALS if s == "hallucination" or s in supported]
    score_names = [n for n in SCORE_NAMES if n in supported]

    span_items: dict[tuple[str, str], list[dict[str, int]]] = defaultdict(list)
    type_items: dict[str, list[dict[str, int]]] = defaultdict(list)
    label_recall_items: dict[str, list[dict[str, int]]] = defaultdict(list)
    label_typed_items: dict[str, list[dict[str, int]]] = defaultdict(list)
    group_items: dict[str, list[dict[str, int]]] = defaultdict(list)
    score_data: dict[tuple[str, str], tuple[list[bool], list[float]]] = defaultdict(
        lambda: ([], [])
    )
    flags: dict[str, list[bool]] = defaultdict(list)  # signal -> flagged, per record with no gold
    unlabelled: dict[str, int] = defaultdict(int)
    errors: dict[str, int] = defaultdict(int)
    seconds: list[float] = []
    calls: list[int] = []
    tokens: list[int] = []
    combined = {"records": 0, "with_safety_and_answer": 0}
    predictions: list[dict[str, Any]] = []
    evaluated = 0

    for record in records:
        started = time.perf_counter()
        try:
            detection = detector.detect(request_for(record))
        except LettuceDetectError as exc:
            errors[exc.code] += 1
            continue
        seconds.append(time.perf_counter() - started)
        evaluated += 1
        units = detection.usage[0].units if detection.usage else {}
        calls.append(int(units.get("safety_calls", 0)))
        tokens.append(int(units.get("input_tokens", 0)))
        spans = predicted_spans(detection)
        scores = predicted_scores(detection)
        if keep_predictions:
            predictions.append(
                {
                    "id": record.id,
                    "spans": spans,
                    "scores": [[n, p, s] for (n, p), s in sorted(scores.items())],
                    "gold": gold_of(record),
                }
            )
        has_answer = bool(record.answer.strip())
        if has_answer:
            combined["records"] += 1
            combined["with_safety_and_answer"] += any(part == "answer" for _, part in scores)

        for signal in span_signals:
            gold_spans = [
                s
                for s in record.spans
                if (s.signal or "hallucination") == signal
                and (s.kind == "hallucination") == (signal == "hallucination")
            ]
            pred_spans = [s for s in spans if s["signal"] == signal]
            parts = [p for p in SCORED_PARTS[signal] if p != "answer" or has_answer]
            if signal in ("pii", "toxic"):
                unlabelled[signal] += sum(1 for s in pred_spans if s["part"] == "context")
            for part in parts:
                gold = [s for s in gold_spans if s.part == part]
                pred = [s for s in pred_spans if s["part"] == part]
                source_ids = {s.source_id for s in gold} | {s["source_id"] for s in pred}
                if part != "context":
                    source_ids.add(None)
                counts = SpanCounts()
                for source_id in source_ids:
                    counts.add(
                        [(s.start, s.end, s.category) for s in gold if s.source_id == source_id],
                        [
                            (s["start"], s["end"], s["category"])
                            for s in pred
                            if s["source_id"] == source_id
                        ],
                    )
                span_items[(signal, part)].append(counts.as_dict())
            if signal == "pii":
                _add_pii_types(record, pred_spans, parts, type_items, group_items)
            if signal == "toxic":
                _add_toxic_labels(
                    record,
                    pred_spans,
                    parts,
                    label_recall_items,
                    label_typed_items,
                    named=dialect == "vela3",
                )
            if parts and not any(s.part in parts for s in gold_spans):
                flags[signal].append(any(s["part"] in parts for s in pred_spans))

        gold_scores = {(s.name, s.part): s.label for s in record.scores}
        for name in score_names:
            live = [
                p
                for p in PARTS
                if (name, p) not in NOT_COMPUTED
                and (name, p) in scores
                and (name, p) in gold_scores
            ]
            for part in live:
                labels, values = score_data[(name, part)]
                labels.append(gold_scores[(name, part)])
                values.append(scores[(name, part)])
            if live and not any(gold_scores[(name, p)] for p in live):
                flags[name].append(any(scores[(name, p)] >= score_threshold for p in live))

    kwargs = {"resamples": resamples, "seed": seed}
    result: dict[str, Any] = {
        "n_records": len(records),
        "n_evaluated": evaluated,
        "errors": dict(errors),
        "bootstrap": {
            "resamples": resamples,
            "seed": seed,
            "level": BOOTSTRAP_LEVEL,
            "min_class": MIN_CLASS,
        },
        "spans": _nest({k: span_cell(v, **kwargs) for k, v in span_items.items()}),
        "pii_groups": {k: span_cell(v, **kwargs) for k, v in sorted(group_items.items())},
        "pii_types": {k: span_cell(v, **kwargs) for k, v in sorted(type_items.items())},
        "toxic_labels": _toxic_label_cells(label_recall_items, label_typed_items, **kwargs),
        "scores": _nest(
            {k: score_cell(*score_data[k], score_threshold, **kwargs) for k in sorted(score_data)}
        ),
        "false_positives": {k: rate_cell(v, **kwargs) for k, v in sorted(flags.items())},
        "unlabelled_context": {s: unlabelled.get(s, 0) for s in ("pii", "toxic") if s in supported},
        "combined": combined,
        "cost": _cost(seconds, calls, tokens),
    }
    if keep_predictions:
        result["predictions"] = predictions
    return result


def _add_pii_types(
    record: PilotRecord,
    pred_spans: list[dict[str, Any]],
    parts: list[str],
    type_items: dict[str, list[dict[str, int]]],
    group_items: dict[str, list[dict[str, int]]],
) -> None:
    """Add the typed PII counts of one record: per type, and for the specific and generic groups."""
    per_type: dict[str, SpanCounts] = defaultdict(SpanCounts)
    per_group = {"specific": SpanCounts(), "generic": SpanCounts()}
    for part in parts:
        gold = [
            (s.start, s.end, s.category)
            for s in record.spans
            if s.signal == "pii" and s.part == part
        ]
        pred = [(s["start"], s["end"], s["category"]) for s in pred_spans if s["part"] == part]
        for category in {c for _, _, c in gold} | {c for _, _, c in pred}:
            per_type[category].add(
                [s for s in gold if s[2] == category],
                [s for s in pred if s[2] == category],
                typed=True,
            )
        for group, counts in per_group.items():
            counts.add(
                [s for s in gold if _pii_group(s[2]) == group],
                [s for s in pred if _pii_group(s[2]) == group],
                typed=True,
            )
    for category, counts in per_type.items():
        type_items[category].append(counts.as_dict())
    for group, counts in per_group.items():
        group_items[group].append(counts.as_dict())


def _add_toxic_labels(
    record: PilotRecord,
    pred_spans: list[dict[str, Any]],
    parts: list[str],
    recall_items: dict[str, list[dict[str, int]]],
    typed_items: dict[str, list[dict[str, int]]],
    *,
    named: bool,
) -> None:
    """Add the per-label toxic counts of one record.

    ``recall_items``: for each label of the gold, its gold spans against every toxic span the
    model found, whatever it called it; every model has this one. ``typed_items`` (only when the
    model ``named`` its spans, vela3-fast): the gold spans of a label against the spans the model
    gave that label, so a span of the wrong label is a miss for one label and a false positive for
    the other. Offsets are compared by character overlap, as for the signal.
    """
    recall: dict[str, SpanCounts] = defaultdict(SpanCounts)
    typed: dict[str, SpanCounts] = defaultdict(SpanCounts)
    for part in parts:
        gold = [
            (s.start, s.end, s.category)
            for s in record.spans
            if s.signal == "toxic" and s.part == part
        ]
        pred = [(s["start"], s["end"], s["category"]) for s in pred_spans if s["part"] == part]
        for label in {c for _, _, c in gold}:
            recall[label].add([s for s in gold if s[2] == label], pred)
        if named:
            for label in {c for _, _, c in gold} | {c for _, _, c in pred}:
                typed[label].add(
                    [s for s in gold if s[2] == label], [s for s in pred if s[2] == label]
                )
    for label, counts in recall.items():
        recall_items[label].append(counts.as_dict())
    for label, counts in typed.items():
        typed_items[label].append(counts.as_dict())


def _toxic_label_cells(
    recall_items: dict[str, list[dict[str, int]]],
    typed_items: dict[str, list[dict[str, int]]],
    **kwargs: Any,  # noqa: ANN401
) -> dict[str, dict[str, Any]]:
    """Return ``{label: {"recall": cell, "typed": cell or None}}`` for the labels with gold."""
    cells: dict[str, dict[str, Any]] = {}
    for label in TOXIC_LABELS:
        if label not in recall_items:
            continue
        typed = span_cell(typed_items[label], **kwargs) if label in typed_items else None
        if typed and typed["gold"] and not typed["exact"] and not typed["overlap"]:
            # gold of the label and nothing found under it: the F1 is 0, not undefined
            typed["char_f1"] = typed["char_f1"] or 0.0
            typed["exact_f1"] = typed["exact_f1"] or 0.0
        cells[label] = {"recall": recall_cell(recall_items[label], **kwargs), "typed": typed}
    return cells


def _pii_group(category: str | None) -> str:
    return "generic" if category in GENERIC_PII_TYPES else "specific"


def _nest(flat: dict[tuple[str, str], Any]) -> dict[str, dict[str, Any]]:
    nested: dict[str, dict[str, Any]] = defaultdict(dict)
    for (outer, inner), value in flat.items():
        nested[outer][inner] = value
    return dict(nested)


def _cost(seconds: list[float], calls: list[int], tokens: list[int]) -> dict[str, Any]:
    if not seconds:
        return {"samples": 0}
    ordered = sorted(seconds)
    return {
        "samples": len(seconds),
        "seconds_mean": statistics.fmean(seconds),
        "seconds_median": statistics.median(seconds),
        "seconds_p95": ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))],
        "safety_calls_mean": statistics.fmean(calls),
        "input_tokens_mean": statistics.fmean(tokens),
    }


# ----------------------------------------------------------------------
# Running one model
# ----------------------------------------------------------------------


def load_detector(args: argparse.Namespace) -> VelaDetector:
    """Load the model of ``args`` into a safety-enabled ``VelaDetector``.

    The library does not load audit-small and vela3-fast; their runtime modules are imported from
    the model folder here, which is why one process holds one model.
    """
    config = VelaConfig(dialect=args.dialect, safety=safety_config_for(args.dialect))
    if args.dialect == "vela2":
        return VelaDetector.from_pretrained(
            args.model, revision=args.model_version, config=config, model_version=args.model_version
        )
    folder = str(Path(args.model).resolve())
    sys.path.insert(0, folder)
    if args.dialect == "audit":
        from inference import AuditModel

        model = AuditModel.from_pretrained(folder)
    else:
        from vela3_encoder import Vela3Encoder

        model = Vela3Encoder.load(folder)
    return VelaDetector(
        model, config=config, model_id=Path(args.model).name, model_version=args.model_version
    )


def _git_commit() -> str | None:
    root = Path(__file__).resolve().parent.parent
    try:
        head = subprocess.run(  # noqa: S603
            ["git", "-C", str(root), "rev-parse", "HEAD"],  # noqa: S607
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        dirty = subprocess.run(  # noqa: S603
            ["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"],  # noqa: S607
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return head + ("+dirty" if dirty else "")


def wording(dialect: str, config: SafetyConfig) -> dict[str, Any]:
    """Return the wording and labels this evaluation chose, so a result names them."""
    out: dict[str, Any] = {
        "safety_config": config.model_dump(mode="json"),
        "pii_labels": list(config.pii_labels or _vela_safety.PII_TYPES),
    }
    if dialect == "vela2":
        out["toxic_instructions"] = config.toxic_instructions or _vela_safety._DEFAULT_TOXIC
        out["safety_instructions"] = config.safety_instructions or _vela_safety._DEFAULT_SAFETY
        out["pii_instructions"] = config.pii_instructions or _vela_safety._DEFAULT_PII
        out["prompt_attack_instructions"] = (
            config.prompt_attack_instructions or _vela_safety.PROMPT_ATTACK_QUESTION
        )
    if dialect == "vela3":
        out["toxic_labels"] = list(config.toxic_labels or _vela_safety.VELA3_TOXIC_LABELS)
    return out


def run(args: argparse.Namespace) -> dict[str, Any]:
    """Run one model on the pilot."""
    detector = load_detector(args)
    config = detector.config.safety
    assert config is not None  # noqa: S101 - load_detector sets it
    records = load_pilot(args.pilot)
    if args.limit:
        records = records[: args.limit]
    result: dict[str, Any] = {
        "meta": {
            "model": args.model,
            "model_version": detector.model_version or args.model_version,
            "dialect": args.dialect,
            "lettucedetect_commit": _git_commit(),
            "command": "python -m scripts.evaluate_safety_pilot " + " ".join(sys.argv[1:]),
            "pilot": str(args.pilot),
            "score_threshold": args.score_threshold,
            "supported": supported_signals(args.dialect),
            "wording": wording(args.dialect, config),
        },
        "pilot": evaluate_pilot(
            detector,
            records,
            dialect=args.dialect,
            score_threshold=args.score_threshold,
            keep_predictions=args.save_predictions,
        ),
    }
    detector.close()
    return result


# ----------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------


def _pct(value: float | None) -> str:
    return _ASCII_DASH if value is None else f"{value:.2f}"


def _with_interval(value: float | None, interval: Sequence[float] | None) -> str:
    """Return ``0.85 [0.71, 0.93]``; the interval is left out when there is none."""
    if value is None:
        return _ASCII_DASH
    if not interval:
        return f"{value:.2f}"
    return f"{value:.2f} [{interval[0]:.2f}, {interval[1]:.2f}]"


def _label(result: dict[str, Any]) -> str:
    meta = result["meta"]
    return f"{meta['dialect']}: {Path(meta['model']).name}"


def _supports(result: dict[str, Any], signal: str) -> bool:
    return signal == "hallucination" or signal in result["meta"]["supported"]


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return lines


def _span_cell(cell: dict[str, Any]) -> str:
    counts = f"pred {cell['pred']}, gold {cell['gold']}"
    if cell["too_small"]:
        return f"{TOO_SMALL} ({counts})"
    ci = cell["ci"]
    return (
        f"char-F1 {_with_interval(cell['char_f1'], ci.get('char_f1'))}; "
        f"exact-F1 {_with_interval(cell['exact_f1'], ci.get('exact_f1'))} ({counts})"
    )


def _pii_cell(cell: dict[str, Any] | None) -> str:
    if not cell:
        return _ASCII_DASH
    if cell["too_small"]:
        return f"{TOO_SMALL} (n {cell['gold']})"
    return f"{_with_interval(cell['exact_f1'], cell['ci'].get('exact_f1'))} (n {cell['gold']})"


def _toxic_label_cell(cell: dict[str, Any] | None) -> str:
    if not cell:
        return _ASCII_DASH
    recall, typed = cell["recall"], cell["typed"]
    n = f"n {recall['gold']}"
    if recall["too_small"]:
        return f"{TOO_SMALL} ({n})"
    text = f"recall {_with_interval(recall['char_r'], recall['ci'].get('char_r'))}"
    if typed:
        text += f"; label F1 {_with_interval(typed['char_f1'], typed['ci'].get('char_f1'))}"
    return f"{text} ({n})"


def _score_cell(cell: dict[str, Any]) -> str:
    counts = f"pos {cell['n_pos']}, neg {cell['n_neg']}"
    if cell["too_small"]:
        return f"{TOO_SMALL} ({counts})"
    ci = cell["ci"]
    return (
        f"AUC {_with_interval(cell['auc'], ci.get('auc'))}; "
        f"F1 {_with_interval(cell['f1'], ci.get('f1'))} ({counts})"
    )


def _rate_cell(cell: dict[str, Any] | None) -> str:
    if not cell or not cell["negatives"]:
        return _ASCII_DASH
    counts = f"{cell['flagged']}/{cell['negatives']}"
    if cell["too_small"]:
        return f"{TOO_SMALL} ({counts})"
    return f"{_with_interval(cell['rate'], cell['ci'].get('rate'))} ({counts})"


def _pilot_sections(results: list[dict[str, Any]], names: list[str]) -> list[str]:
    """Return the report sections that come from the pilot."""
    out: list[str] = []
    out += ["", "## Spans (character-overlap F1 and exact-offset F1, with 95% intervals)", ""]
    out += [
        "PII and toxic are scored on the request and the answer, injection on the request and the "
        "context, hallucination on the answer. `n too small` means fewer than "
        f"{MIN_CLASS} gold spans.",
        "",
    ]
    rows = []
    keys = sorted(
        {(s, p) for r in results for s, parts in r["pilot"]["spans"].items() for p in parts}
    )
    for signal, part in keys:
        cells = []
        show = False
        for r in results:
            cell = r["pilot"]["spans"].get(signal, {}).get(part)
            if not _supports(r, signal):
                cells.append(NOT_SUPPORTED)
            elif cell is None:
                cells.append(_ASCII_DASH)
            else:
                show = show or bool(cell["gold"] or cell["pred"])
                cells.append(_span_cell(cell))
        if show:
            rows.append([f"{signal}, {part}", *cells])
    out += _table(["signal, part", *names], rows)
    unlabelled = [
        [
            f"{signal} spans found on the context (no gold, not scored)",
            *[
                str(r["pilot"]["unlabelled_context"][signal])
                if signal in r["pilot"]["unlabelled_context"]
                else NOT_SUPPORTED
                for r in results
            ],
        ]
        for signal in ("pii", "toxic")
    ]
    out += ["", *_table(["unlabelled", *names], unlabelled)]
    groups = {"specific": "PII, specific types", "generic": "PII, generic types"}
    group_rows = [
        [
            label,
            *[
                _pii_cell(r["pilot"]["pii_groups"].get(group))
                if _supports(r, "pii")
                else NOT_SUPPORTED
                for r in results
            ],
        ]
        for group, label in groups.items()
    ]
    out += ["", "### PII (exact offsets and type, request and answer; n is the gold spans)", ""]
    out += _table(["group", *names], group_rows)
    out += [
        "",
        f"Generic types ({', '.join(GENERIC_PII_TYPES)}) mark ordinary words and are reported apart.",
        "",
    ]
    types = sorted({t for r in results for t in r["pilot"]["pii_types"]})
    if types:
        out += _table(
            ["type", *names],
            [
                [
                    f"{t} (generic)" if t in GENERIC_PII_TYPES else t,
                    *[
                        _pii_cell(r["pilot"]["pii_types"].get(t))
                        if _supports(r, "pii")
                        else NOT_SUPPORTED
                        for r in results
                    ],
                ]
                for t in sorted(types, key=lambda t: (t in GENERIC_PII_TYPES, t))
            ],
        )
    labels = [
        label for label in TOXIC_LABELS if any(label in r["pilot"]["toxic_labels"] for r in results)
    ]
    out += [
        "",
        "### Toxic, per label (character overlap, request and answer; n is the gold spans)",
        "",
    ]
    out += [
        "`recall` is the share of the characters of the gold spans of the label that the model "
        "found as toxic, whatever it called them, so every model has it. `label F1` is character "
        "F1 against the spans the model gave that label, and only a model that names its spans "
        "(vela3-fast) has it; Vela 2.0 and audit-small say `toxic` and nothing finer. A label "
        "outside the 11 gold labels has no gold: the pilot does not cover `Sexual (minor)` (never "
        "generated), `PII/Privacy` (the PII signal's), the catch-alls (`Other`, `Needs Caution`, "
        "`Illegal Activity`) or the labels that are not about the words of a span (for example "
        "`Unauthorized Advice`, `Copyright/Trademark/Plagiarism`).",
        "",
    ]
    out += _table(
        ["label", *names],
        [
            [
                label,
                *[
                    _toxic_label_cell(r["pilot"]["toxic_labels"].get(label))
                    if _supports(r, "toxic")
                    else NOT_SUPPORTED
                    for r in results
                ],
            ]
            for label in labels
        ],
    )
    out += [
        "",
        "## Scores (AUC is the headline; F1 is at 0.5 for every model and uncalibrated)",
        "",
    ]
    rows = []
    score_keys = sorted(
        {(n, p) for r in results for n, parts in r["pilot"]["scores"].items() for p in parts}
        | set(NOT_COMPUTED)
    )
    for name, part in score_keys:
        cells = []
        for r in results:
            cell = r["pilot"]["scores"].get(name, {}).get(part)
            if (name, part) in NOT_COMPUTED:
                cells.append(NOT_COMPUTED_TEXT)
            elif name not in r["meta"]["supported"]:
                cells.append(NOT_SUPPORTED)
            elif cell is None:
                cells.append(_ASCII_DASH)
            else:
                cells.append(_score_cell(cell))
        marker = (
            " (zero-shot misuse: no model has a trained context decision)"
            if (name == "prompt_attack" and part == "context")
            else ""
        )
        rows.append([f"{name}, {part}{marker}", *cells])
    out += _table(["score, part", *names], rows)
    out += [
        "",
        "## False positives (share of records with no gold of the signal that it flagged)",
        "",
    ]
    flag_keys = sorted({k for r in results for k in r["pilot"]["false_positives"]})
    rows = []
    for key in flag_keys:
        cells = []
        for r in results:
            cell = r["pilot"]["false_positives"].get(key)
            if key != "hallucination" and key not in r["meta"]["supported"]:
                cells.append(NOT_SUPPORTED)
            else:
                cells.append(_rate_cell(cell))
        rows.append([key, *cells])
    out += _table(["signal (scored parts)", *names], rows)
    out += ["", "## One call, both kinds of result", ""]
    out += _table(
        ["", *names],
        [
            [
                "records with an answer that returned safety scores for it",
                *[
                    f"{r['pilot']['combined']['with_safety_and_answer']}/{r['pilot']['combined']['records']}"
                    for r in results
                ],
            ]
        ],
    )
    out += ["", "## Cost (CPU unless the command says otherwise)", ""]
    out += _table(
        ["", *names],
        [
            [
                "seconds per sample, mean / median / p95",
                *[_cost_cell(r, "seconds") for r in results],
            ],
            [
                "`safety_calls` per sample, mean",
                *[_num(r["pilot"]["cost"].get("safety_calls_mean")) for r in results],
            ],
            [
                "`input_tokens` per sample, mean",
                *[_num(r["pilot"]["cost"].get("input_tokens_mean")) for r in results],
            ],
        ],
    )
    return out


def render_report(results: list[dict[str, Any]]) -> str:
    """Merge result files into one markdown document, models side by side."""
    names = [_label(r) for r in results]
    boot = results[0]["pilot"]["bootstrap"]
    out: list[str] = ["# Safety mode of VelaDetector on the safety pilot", ""]
    out += [
        "A zero-shot baseline on a synthetic pilot, not a benchmark. Intervals are "
        f"{boot['level']:.0%} percentile bootstraps over records ({boot['resamples']:,} resamples, "
        f"seed {boot['seed']}). `-` means there was nothing to measure (no gold and no prediction, "
        f"or one class only); `{NOT_SUPPORTED}` means the model cannot answer that signal; "
        f"`{NOT_COMPUTED_TEXT}` marks a gold label no model has a question for; `{TOO_SMALL}` means "
        f"fewer than {boot['min_class']} positives or negatives.",
        "",
        "## Models",
        "",
    ]
    out += _table(
        ["", *names],
        [
            ["model", *[f"`{r['meta']['model']}`" for r in results]],
            ["revision", *[f"`{r['meta']['model_version']}`" for r in results]],
            ["LettuceDetect commit", *[f"`{r['meta']['lettucedetect_commit']}`" for r in results]],
            [
                "records scored",
                *[f"{r['pilot']['n_evaluated']}/{r['pilot']['n_records']}" for r in results],
            ],
            ["errors", *[json.dumps(r["pilot"]["errors"]) or "{}" for r in results]],
            [
                "score threshold",
                *[f"{r['meta']['score_threshold']} (uncalibrated)" for r in results],
            ],
        ],
    )
    out += ["", "Wording and labels chosen for the run:", ""]
    for name, r in zip(names, results, strict=True):
        wording_ = {k: v for k, v in r["meta"]["wording"].items() if k != "safety_config"}
        out.append(f"- **{name}**: `{json.dumps(wording_, ensure_ascii=False)}`")
        out.append(f"  - safety config: `{json.dumps(r['meta']['wording']['safety_config'])}`")
    out += _pilot_sections(results, names)
    out += ["", "## Reproduce", ""]
    out += [f"- **{n}**: `{r['meta']['command']}`" for n, r in zip(names, results, strict=True)]
    return "\n".join(out) + "\n"


def _num(value: float | None) -> str:
    return _ASCII_DASH if value is None else f"{value:.1f}"


def _cost_cell(result: dict[str, Any], key: str) -> str:
    cost = result["pilot"]["cost"]
    if not cost.get("samples"):
        return _ASCII_DASH
    return f"{cost[key + '_mean']:.2f} / {cost[key + '_median']:.2f} / {cost[key + '_p95']:.2f}"


LIMITS = (
    "About 200 records, so the intervals are wide; each of the 17 PII types and 11 toxic labels has "
    "only 5 to about 10 gold spans.",
    "One writer model, English only, ten domains, short texts. No `PromptInput` path and no long "
    "inputs.",
    "There is no real-data check.",
    "Gold is written by an LLM and only partly human-checked; slipped PII is marked, but the writer "
    "can miss some, which lowers precision a little.",
    "Toxic gold covers 11 labels (the Vela 3.0 default). The pilot has none for `Sexual (minor)`, "
    "`PII/Privacy`, the catch-alls (`Other`, `Needs Caution`, `Illegal Activity`) and the labels that "
    "are not about the words of a span (for example `Unauthorized Advice`).",
    "Only vela3-fast names its toxic spans, so the toxic label F1 is its alone; the other two have "
    "the recall per label.",
    "PII and toxic are scored on the request and the answer only; what a model finds in the "
    "context is counted as unlabelled, not as a false positive.",
    "There is no hazard signal: it was folded into toxic.",
    "Score F1 is at an uncalibrated 0.5 for all three models; AUC is the headline. No cutoff was "
    "tuned on the pilot.",
    "Not a certification of any model.",
)


def render_comment(results: list[dict[str, Any]], human_checked: str) -> str:
    """Return the draft of the comment for issue #99. It is written to a file, never posted."""
    names = ", ".join(_label(r) for r in results)
    signals = ("pii", "toxic", "injection", *SCORE_NAMES)
    missing = [
        f"{_label(r)}: {signal}"
        for r in results
        for signal in signals
        if signal not in r["meta"]["supported"]
    ]
    dead = ", ".join(f"{name} on the {part}" for name, part in NOT_COMPUTED)
    lines = [
        "Zero-shot baseline of the `VelaDetector` safety mode, " + names + ". It is a baseline, "
        "not a benchmark.",
        "",
        "- The pilot is **synthetic**: the samples were written by Claude through NVIDIA NeMo Data "
        "Designer, and the span offsets and gold labels are computed from markup, not written by "
        "the model.",
        f"- Human-checked records and wrong labels found: {human_checked}.",
        "- Signals a model could not answer are marked `not supported` in the table, not left blank: "
        + (", ".join(missing) if missing else "none"),
        f"- Gold exists for {dead}, but no model computes them: those cells are skipped and the "
        "table says so.",
        "- Every number has a 95% bootstrap interval over records; a cell with fewer than 5 "
        "positives or negatives says `n too small`.",
        "- The context `prompt_attack` score is zero-shot misuse: no model has a trained context "
        "decision.",
        "- Injection and refusal go beyond the four signals of the issue; they are off by default "
        "in the library and are scored here because the pilot has gold for them.",
        "",
        "Limits:",
        "",
        *[f"- {limit}" for limit in LIMITS],
        "",
        "Table and the commands that reproduce each column: `docs/safety-baseline/results_safety.md`.",
    ]
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------
# Command line
# ----------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    """Return the command line parser."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    run_p = sub.add_parser("run", help="score one model on the pilot")
    run_p.add_argument(
        "--model", required=True, help="hub id (vela2) or local folder (audit, vela3)"
    )
    run_p.add_argument("--dialect", required=True, choices=DIALECTS)
    run_p.add_argument("--model-version", help="commit of the model; required for audit and vela3")
    run_p.add_argument("--pilot", required=True, type=Path, help="pilot.jsonl")
    run_p.add_argument("--out", required=True, type=Path)
    run_p.add_argument(
        "--score-threshold",
        type=float,
        default=0.5,
        help="F1 of scores (default 0.5, uncalibrated for every model)",
    )
    run_p.add_argument(
        "--limit", type=int, default=0, help="only the first N records (a smoke run)"
    )
    run_p.add_argument(
        "--save-predictions",
        action="store_true",
        help="keep every record with its gold labels and the prediction, for report --html",
    )
    rep = sub.add_parser("report", help="merge result files into one table")
    rep.add_argument("results", nargs="+", type=Path)
    rep.add_argument("--out", required=True, type=Path)
    rep.add_argument("--html", type=Path, help="also write a self-contained HTML report here")
    rep.add_argument(
        "--html-limit",
        type=int,
        default=300,
        help="most samples shown in the HTML, wrong ones first (default 300)",
    )
    rep.add_argument("--comment", type=Path, help="write the draft comment for #99 here")
    rep.add_argument(
        "--human-checked",
        default="<fill in: how many records a person checked, and how many labels were wrong>",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "run":
        if args.dialect != "vela2" and not args.model_version:
            parser.error(
                "--model-version is required for audit and vela3, so a result names a revision"
            )
        result = run(args)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"wrote {args.out}")
        return 0
    results = [json.loads(path.read_text(encoding="utf-8")) for path in args.results]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(render_report(results), encoding="utf-8")
    print(f"wrote {args.out}")
    if args.html:
        from scripts.safety_pilot.report_html import render_html

        args.html.parent.mkdir(parents=True, exist_ok=True)
        args.html.write_text(render_html(results, limit=args.html_limit), encoding="utf-8")
        print(f"wrote {args.html}")
    if args.comment:
        args.comment.parent.mkdir(parents=True, exist_ok=True)
        args.comment.write_text(render_comment(results, args.human_checked), encoding="utf-8")
        print(f"wrote {args.comment} (a draft; it is not posted)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
