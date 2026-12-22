"""Score a SafeSpans model on test-set files, with the model card's metrics for task P, R or A.

Each ``.jsonl`` file given, and each one in a folder given, is a set of rows, one JSON object a
line, with the labelled text as ``text`` and its gold spans as ``spans``: ``[[start, end, label],
...]`` in characters of the text. For task R the text is the assistant response, and ``prompt``
the user prompt it answers (empty when the row has none). A row may give the card's model input
``s1`` instead of ``prompt``: for task R and the indirect group of task A, the prompt is then what
follows that task's line in ``s1``, and a row whose ``s1`` does not start with it stops the run
with its file and line number; the other rows ignore ``s1``. An optional ``group`` names the row's
group; other keys are ignored. Each row is run through :class:`~lettucedetect.detectors.SafeSpansDetector`: for task
P (toxic spans) and task A (attack spans) the text is the prompt (the request) of a
``PromptInput``, for task R (toxic spans) the answer, with the row's prompt as the request. For
task A the rows of the indirect group (``indirect`` unless ``--indirect-group`` names another) are
an indirect injection: the text is the one source chunk of a ``SourcesInput`` and the row's
``prompt`` its question, so the chunk is labelled after the card's indirect task line, with the
prompt as the user request. Only the task's signal and parts are asked, and a row is scored on its
own part's spans; a file runs in one ``detect_batch`` at the training length (8192 tokens). The spans are scored as the card scores them:

- span P/R/F1: character overlap, micro, pooled over all rows of the set;
- example P/R/F1: a row counts as flagged when it has any span;
- typed F1: the span F1 counting only characters whose label agrees;
- row-F1: the mean per-row character F1 over the rows that have gold spans;
- semF1 (task P only, for the toxic-spans set): the official SemEval-2021 Task 5 score, the mean
  per-post character F1 over every row, where a row with no gold and no predicted span scores 1
  and a row with only one of them 0.

The rows that name a group are also scored by group, as the card's attack-span table is:
character micro-F1, row-F1 on gold rows and detection (example) F1.

Usage::

    python -m scripts.evaluate_safespans PATH [PATH ...] [--task P|R|A] [--model ID] [--revision SHA]
        [--device cpu] [--threshold T] [--indirect-group NAME]
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from lettucedetect.detectors import (
    Chunk,
    DetectRequest,
    PromptInput,
    SafeSpansConfig,
    SafeSpansDetector,
    SourcesInput,
)
from lettucedetect.detectors.registry import SAFESPANS_MODELS
from lettucedetect.detectors.safespans import TASK_LINES
from lettucedetect.detectors.types import Part, Signal
from scripts.safety_pilot.score import PilotSpan, score_spans

__all__ = [
    "DEFAULT_MODEL",
    "INDIRECT_GROUP",
    "TASKS",
    "Metrics",
    "Report",
    "config_for",
    "evaluate_folder",
    "group_lines",
    "load",
    "main",
    "metrics",
]

DEFAULT_MODEL = "KRLabsOrg/safespans-mmbert-base"
# The card's tasks this script scores, by the signal and the part of the request each labels.
TASKS: dict[str, tuple[Signal, Part]] = {
    "P": ("toxic", "request"),
    "R": ("toxic", "answer"),
    "A": ("attack", "request"),
}
# The tasks whose indirect group is labelled as a source (the card's A indirect), and that group's
# name unless the caller names another.
_SOURCE_TASKS = frozenset({"A"})
INDIRECT_GROUP = "indirect"
# The parts whose task line is followed by a context, and that task: a row given as the card's
# model input (``s1``) has its prompt after this line.
_CONTEXT_TASKS: dict[Part, str] = {"answer": "R", "source": "A_indirect"}

# A span as the test sets and this script hold it: start, end and label.
Span = tuple[int, int, str | None]


@dataclass(frozen=True)
class Metrics:
    """The card's metrics of a set of rows; ``row_f1`` is ``None`` when no row has gold spans.

    ``semeval_f1`` is the SemEval-2021 Task 5 per-post F1: the mean over every row, the rows
    without gold spans included.
    """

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
    semeval_f1: float


def _pilot(spans: Sequence[Span]) -> list[PilotSpan]:
    return [PilotSpan(part="request", start=s, end=e, label=label) for s, e, label in spans]


def _row_f1(gold: Sequence[Span], predicted: Sequence[Span]) -> float:
    """Return the character F1 of one row; no gold and no predicted character scores 1."""
    gold_chars = {i for start, end, _ in gold for i in range(start, end)}
    predicted_chars = {i for start, end, _ in predicted for i in range(start, end)}
    if not gold_chars and not predicted_chars:
        return 1.0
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
    pairs = list(zip(gold, predicted, strict=True))
    per_row = [_row_f1(g, p) for g, p in pairs if g]
    per_post = [_row_f1(g, p) for g, p in pairs]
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
        semeval_f1=sum(per_post) / len(per_post) if per_post else 0.0,
    )


@dataclass(frozen=True)
class Report:
    """The metrics of a folder: by file and ``"all"``, and by group for the rows that name one."""

    sets: dict[str, Metrics]
    groups: dict[str, Metrics]


@dataclass(frozen=True)
class _Row:
    text: str
    prompt: str
    spans: list[Span]
    group: str | None


def _prompt(row: dict, task: str, part: Part, where: str) -> str:
    """Return a row's prompt: its ``prompt``, else for a part with context the rest of its ``s1``.

    :raises ValueError: the row's ``s1`` does not start with its part's task line.
    """
    if "prompt" in row or "s1" not in row or part not in _CONTEXT_TASKS:
        return row.get("prompt") or ""
    name = _CONTEXT_TASKS[part]
    line = TASK_LINES[name]
    s1 = str(row["s1"])
    if not s1.startswith(line):
        raise ValueError(f"{where}: s1 does not start with the task line of task {name}.")
    return s1[len(line) :]


def _read(path: Path, task: str, indirect_group: str) -> list[_Row]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if line.strip():
                row = json.loads(line)
                spans = [(int(s), int(e), label) for s, e, label in row.get("spans") or []]
                group = None if row.get("group") is None else str(row["group"])
                part = _part_of(task, group, indirect_group)
                prompt = _prompt(row, task, part, f"{path.name}:{number}")
                rows.append(_Row(row["text"], prompt, spans, group))
    return rows


def _task(task: str) -> tuple[Signal, Part]:
    if task not in TASKS:
        raise ValueError(f"The script scores task {', '.join(TASKS)}, not task {task!r}.")
    return TASKS[task]


def _part_of(task: str, group: str | None, indirect_group: str) -> Part:
    """Return the part a row is labelled as: a source for the indirect group of task A."""
    _, part = _task(task)
    return "source" if task in _SOURCE_TASKS and group == indirect_group else part


def _part(row: _Row, task: str, indirect_group: str) -> Part:
    return _part_of(task, row.group, indirect_group)


def _request(row: _Row, part: Part) -> DetectRequest:
    if part == "answer":
        return PromptInput(prompt=row.prompt, answer=row.text)
    if part == "source":
        return SourcesInput(question=row.prompt or None, sources=[Chunk(id="row", text=row.text)])
    return PromptInput(prompt=row.text)


def _predict(
    detector: SafeSpansDetector, rows: Sequence[_Row], task: str, indirect_group: str
) -> list[list[Span]]:
    """Run the rows through one ``detect_batch``; a row that fails stops the evaluation."""
    signal, _ = _task(task)
    parts = [_part(row, task, indirect_group) for row in rows]
    results = detector.detect_batch([_request(row, part) for row, part in zip(rows, parts)])
    return [
        [
            (span.start, span.end, span.category)
            for span in result.get_or_raise().spans
            if (span.signal, span.part) == (signal, part)
        ]
        for result, part in zip(results, parts, strict=True)
    ]


def _scored(scored: Sequence[tuple[_Row, list[Span]]]) -> Metrics:
    return metrics([row.spans for row, _ in scored], [predicted for _, predicted in scored])


def _files(paths: Path | Sequence[Path]) -> list[Path]:
    """Return the ``.jsonl`` files named: a file as it is, a folder as every ``*.jsonl`` in it."""
    found: list[Path] = []
    for path in [paths] if isinstance(paths, (str, Path)) else paths:
        path = Path(path)
        found += sorted(path.glob("*.jsonl")) if path.is_dir() else [path]
    return found


def evaluate_folder(
    detector: SafeSpansDetector,
    folder: Path | Sequence[Path],
    *,
    task: str = "P",
    indirect_group: str = INDIRECT_GROUP,
) -> Report:
    """Score each ``.jsonl`` file given, or each one in a folder given, on the task's spans.

    :param task: ``P`` (the text is a user prompt), ``R`` (an assistant response) or ``A`` (a
        user message, for attack spans, or a tool output or document in the indirect group).
    :param indirect_group: the group whose task A rows are an indirect injection.
    :returns: the metrics by file name and of all rows as ``"all"``, and by group.
    :raises ValueError: the script does not score the task, or a row's ``s1`` does not start with
        its part's task line.
    :raises SystemExit: no ``.jsonl`` file is given or in a folder given.
    """
    _task(task)
    paths = _files(folder)
    if not paths:
        raise SystemExit(f"{folder} has no .jsonl file.")
    sets: dict[str, Metrics] = {}
    scored: list[tuple[_Row, list[Span]]] = []
    for path in paths:
        rows = _read(path, task, indirect_group)
        pairs = list(zip(rows, _predict(detector, rows, task, indirect_group), strict=True))
        sets[path.name] = _scored(pairs)
        scored += pairs
    sets["all"] = _scored(scored)
    by_group: dict[str, list[tuple[_Row, list[Span]]]] = {}
    for row, predicted in scored:
        if row.group is not None:
            by_group.setdefault(row.group, []).append((row, predicted))
    groups = {name: _scored(pairs) for name, pairs in sorted(by_group.items())}
    return Report(sets=sets, groups=groups)


def config_for(task: str, threshold: float | None) -> SafeSpansConfig:
    """Return the config that asks a task: its signal over its parts only, at the given threshold.

    Task A asks the request and the sources, for its direct and its indirect rows.
    """
    signal, part = _task(task)
    parts: tuple[Part, ...] = (part, "source") if task in _SOURCE_TASKS else (part,)
    return SafeSpansConfig(
        signals=(signal,), parts={signal: parts}, **{f"{signal}_threshold": threshold}
    )


def load(
    model: str,
    *,
    revision: str | None,
    device: str | None,
    threshold: float | None,
    task: str = "P",
) -> SafeSpansDetector:
    """Load the detector the folder is scored with: the task's signal over the task's part.

    A registered id runs its own code when the registry says so (UltraBERT); a folder never does.
    """
    return SafeSpansDetector.from_pretrained(
        model,
        revision=revision,
        device=device,
        config=config_for(task, threshold),
        trust_remote_code=SAFESPANS_MODELS.get(model, False),
    )


def _line(name: str, m: Metrics, *, semeval: bool = False) -> str:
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
        + (f" {100 * m.semeval_f1:>6.1f}" if semeval else "")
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
    """Score the files; print one line per file and one for all rows, then the groups, in percent."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "paths", nargs="+", type=Path, help=".jsonl test-set files, or folders of them"
    )
    parser.add_argument(
        "--task", choices=sorted(TASKS), default="P", help="the card's task the folder holds"
    )
    parser.add_argument("--model", default=DEFAULT_MODEL, help="a hub id or a local folder")
    parser.add_argument("--revision", default=None, help="the commit to load")
    parser.add_argument("--device", default=None, help="for example cpu, cuda or mps")
    parser.add_argument(
        "--threshold", type=float, default=None, help="the span threshold; the model's by default"
    )
    parser.add_argument(
        "--indirect-group",
        default=INDIRECT_GROUP,
        help="the group whose task A rows are a tool output or document (indirect injection)",
    )
    args = parser.parse_args(argv)
    detector = load(
        args.model,
        revision=args.revision,
        device=args.device,
        threshold=args.threshold,
        task=args.task,
    )
    report = evaluate_folder(
        detector, args.paths, task=args.task, indirect_group=args.indirect_group
    )
    # The SemEval score is the toxic-spans set's own metric, which that set is read as task P for.
    semeval = args.task == "P"
    print(
        f"{'set':<24} {'n':>6} {'(pos)':>7} "
        + " ".join(f"{h:>6}" for h in ("spanF1", "spanP", "spanR", "exF1", "exP", "exR", "typed"))
        + f" {'rowF1':>6}"
        + (f" {'semF1':>6}" if semeval else "")
    )
    for name, result in report.sets.items():
        print(_line(name, result, semeval=semeval))
    if report.groups:
        print()
        for line in group_lines(report):
            print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
