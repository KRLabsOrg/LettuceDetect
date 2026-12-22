"""Score a SafeSpans model on a test-set folder, with the model card's metrics for task P or A.

Every ``*.jsonl`` file of the folder is a set of rows, one JSON object a line, with the labelled
text as ``text`` and its gold spans as ``spans``: ``[[start, end, label], ...]`` in characters of
the text. An optional ``group`` names the row's group; other keys are ignored. Each text is run
through :class:`~lettucedetect.detectors.SafeSpansDetector` as the request of a ``PromptInput``,
a file in one ``detect_batch`` at the training length (8192 tokens), and the spans of the task's
signal are scored as the card scores them: task P (``--task P``, the default) on the toxic spans
of a prompt, task A on the attack spans of a user message.

- span P/R/F1: character overlap, micro, pooled over all rows of the set;
- example P/R/F1: a row counts as flagged when it has any span;
- typed F1: the span F1 counting only characters whose label agrees;
- row-F1: the mean per-row character F1 over the rows that have gold spans.

The rows that name a group are also scored by group, as the card's attack-span table is:
character micro-F1, row-F1 on gold rows and detection (example) F1.

Usage::

    python -m scripts.evaluate_safespans FOLDER [--task P|A] [--model ID] [--revision SHA]
        [--device cpu] [--threshold T]
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from lettucedetect.detectors import PromptInput, SafeSpansConfig, SafeSpansDetector
from lettucedetect.detectors.registry import SAFESPANS_MODELS
from lettucedetect.detectors.types import Signal
from scripts.safety_pilot.score import PilotSpan, score_spans

__all__ = [
    "DEFAULT_MODEL",
    "TASKS",
    "Metrics",
    "Report",
    "evaluate_folder",
    "group_lines",
    "load",
    "main",
    "metrics",
]

DEFAULT_MODEL = "KRLabsOrg/safespans-mmbert-base"
# The tasks this script scores, and the signal of the request each one is.
TASKS: dict[str, Signal] = {"P": "toxic", "A": "attack"}

# A span as the test sets and this script hold it: start, end and label.
Span = tuple[int, int, str | None]


@dataclass(frozen=True)
class Metrics:
    """The task P metrics of a set of rows; ``row_f1`` is ``None`` when no row has gold spans."""

    rows: int
    gold_rows: int
    span_precision: float
    span_recall: float
    span_f1: float
    example_precision: float
    example_recall: float
    example_f1: float
    typed_f1: float
    row_f1: float | None


@dataclass(frozen=True)
class Report:
    """The metrics of a folder: by file and ``"all"``, and by group for the rows that name one."""

    sets: dict[str, Metrics]
    groups: dict[str, Metrics]


def _pilot(spans: Sequence[Span]) -> list[PilotSpan]:
    return [PilotSpan(part="request", start=s, end=e, label=label) for s, e, label in spans]


def _row_f1(gold: Sequence[Span], predicted: Sequence[Span]) -> float:
    gold_chars = {i for start, end, _ in gold for i in range(start, end)}
    predicted_chars = {i for start, end, _ in predicted for i in range(start, end)}
    shared = len(gold_chars & predicted_chars)
    return 2 * shared / (len(gold_chars) + len(predicted_chars)) if shared else 0.0


def metrics(gold: Sequence[Sequence[Span]], predicted: Sequence[Sequence[Span]]) -> Metrics:
    """Score the predicted spans of each row against its gold spans.

    :raises ValueError: the two lists do not have the same number of rows.
    """
    gold_spans = [_pilot(row) for row in gold]
    predicted_spans = [_pilot(row) for row in predicted]
    labels = {span.label for row in (*gold_spans, *predicted_spans) for span in row}
    scores = score_spans(gold_spans, predicted_spans, {label for label in labels if label})
    per_row = [_row_f1(g, p) for g, p in zip(gold, predicted, strict=True) if g]
    return Metrics(
        rows=scores.rows,
        gold_rows=len(per_row),
        span_precision=scores.span_precision,
        span_recall=scores.span_recall,
        span_f1=scores.span_f1,
        example_precision=scores.example_precision,
        example_recall=scores.example_recall,
        example_f1=scores.example_f1,
        typed_f1=scores.typed_span_f1 or 0.0,
        row_f1=sum(per_row) / len(per_row) if per_row else None,
    )


@dataclass(frozen=True)
class _Row:
    text: str
    gold: list[Span]
    group: str | None


def _read(path: Path) -> list[_Row]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                spans = [(int(s), int(e), label) for s, e, label in row.get("spans") or []]
                group = row.get("group")
                rows.append(_Row(row["text"], spans, None if group is None else str(group)))
    return rows


def _signal(task: str) -> Signal:
    if task not in TASKS:
        raise ValueError(f"The script scores task {' or '.join(TASKS)}, not task {task!r}.")
    return TASKS[task]


def _predict(detector: SafeSpansDetector, texts: Sequence[str], signal: Signal) -> list[list[Span]]:
    """Run the texts through one ``detect_batch``; a text that fails stops the evaluation."""
    results = detector.detect_batch([PromptInput(prompt=text) for text in texts])
    return [
        [(s.start, s.end, s.category) for s in result.get_or_raise().spans if s.signal == signal]
        for result in results
    ]


def evaluate_folder(detector: SafeSpansDetector, folder: Path, task: str = "P") -> Report:
    """Score each ``*.jsonl`` file of the folder on the task's spans.

    :returns: the metrics by file name and of all rows as ``"all"``, and by group.
    :raises ValueError: the script does not score the task.
    :raises SystemExit: the folder has no ``.jsonl`` file.
    """
    signal = _signal(task)
    paths = sorted(Path(folder).glob("*.jsonl"))
    if not paths:
        raise SystemExit(f"{folder} has no .jsonl file.")
    sets: dict[str, Metrics] = {}
    scored: list[tuple[_Row, list[Span]]] = []
    for path in paths:
        read = _read(path)
        rows = list(zip(read, _predict(detector, [row.text for row in read], signal), strict=True))
        sets[path.name] = metrics([row.gold for row, _ in rows], [p for _, p in rows])
        scored += rows
    sets["all"] = metrics([row.gold for row, _ in scored], [p for _, p in scored])
    by_group: dict[str, list[tuple[_Row, list[Span]]]] = {}
    for row, predicted in scored:
        if row.group is not None:
            by_group.setdefault(row.group, []).append((row, predicted))
    groups = {
        name: metrics([row.gold for row, _ in rows], [p for _, p in rows])
        for name, rows in sorted(by_group.items())
    }
    return Report(sets=sets, groups=groups)


def load(
    model: str,
    *,
    revision: str | None,
    device: str | None,
    threshold: float | None,
    task: str = "P",
) -> SafeSpansDetector:
    """Load the detector the folder is scored with: the task's signal over the request alone.

    A registered id runs its own code when the registry says so (UltraBERT); a folder never does.
    """
    signal = _signal(task)
    config = SafeSpansConfig(signals=(signal,), **{f"{signal}_threshold": threshold})
    return SafeSpansDetector.from_pretrained(
        model,
        revision=revision,
        device=device,
        config=config,
        trust_remote_code=SAFESPANS_MODELS.get(model, False),
    )


def _line(name: str, m: Metrics) -> str:
    row_f1 = "-" if m.row_f1 is None else f"{100 * m.row_f1:.1f}"
    figures = (
        m.span_f1,
        m.span_precision,
        m.span_recall,
        m.example_f1,
        m.example_precision,
        m.example_recall,
        m.typed_f1,
    )
    return (
        f"{name:<24} {m.rows:>6} ({m.gold_rows:>5}) "
        + " ".join(f"{100 * value:>6.1f}" for value in figures)
        + f" {row_f1:>6}"
    )


def group_lines(report: Report) -> list[str]:
    """Return the table by group, as the card's attack-span table: a header, then one line each."""
    lines = [f"{'group':<24} {'n':>6} {'(gold)':>7} {'char-F1':>8} {'rowF1':>6} {'detF1':>6}"]
    for name, m in report.groups.items():
        row_f1 = "-" if m.row_f1 is None else f"{100 * m.row_f1:.1f}"
        lines.append(
            f"{name:<24} {m.rows:>6} ({m.gold_rows:>5}) {100 * m.span_f1:>8.1f} {row_f1:>6}"
            f" {100 * m.example_f1:>6.1f}"
        )
    return lines


def main(argv: list[str] | None = None) -> int:
    """Score the folder; print one line per file and one for all rows, then the groups, in percent."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("folder", type=Path, help="a folder of .jsonl test-set files")
    parser.add_argument("--task", choices=sorted(TASKS), default="P", help="the card's task")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="a hub id or a local folder")
    parser.add_argument("--revision", default=None, help="the commit to load")
    parser.add_argument("--device", default=None, help="for example cpu, cuda or mps")
    parser.add_argument(
        "--threshold", type=float, default=None, help="the span threshold; the model's by default"
    )
    args = parser.parse_args(argv)
    detector = load(
        args.model,
        revision=args.revision,
        device=args.device,
        threshold=args.threshold,
        task=args.task,
    )
    report = evaluate_folder(detector, args.folder, args.task)
    print(
        f"{'set':<24} {'n':>6} {'(pos)':>7} "
        + " ".join(f"{h:>6}" for h in ("spanF1", "spanP", "spanR", "exF1", "exP", "exR", "typed"))
        + f" {'rowF1':>6}"
    )
    for name, result in report.sets.items():
        print(_line(name, result))
    if report.groups:
        print()
        for line in group_lines(report):
            print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
