"""Build the aggregate baseline report from the saved per-row predictions of the pilot.

Run from the repository root::

    python -m scripts.safety_pilot.report --not-run vela2-9b="needs a GPU host"

It writes ``report.md`` into the pilot folder (``--out -`` prints it instead). It reads ``pilot.jsonl`` and every ``pred-<model>.jsonl`` the runner wrote into the ignored local
data folder, scores them again with the same scorer, and prints one markdown report: a table of span
signals and a table of request scores, one line per model, group of rows and signal. Each line has
the row count of its cell, the metrics, the headline metric again on the rows the model's training
data does not hold, whether the model was trained for the question (trained or untrained), what its
training data says about the rows (rows seen, same source, families held out or unknown, with the
reason), and the card result of the same signal, marked as another set than the pilot. A model that was not run is
listed with the reason and never with numbers: the reason given with ``--not-run``, else the one the
runner saved in ``not-run-<model>.txt`` when it skipped the model. A model with neither predictions
nor a reason says which file it has no predictions in.

A group whose rows use few distinct words outside their gold spans is named in the text as
templated, so a score that only shows a model fills a template is not read as a result.

Only aggregates are printed: never a row, an id or the data's sources. The report is for sharing;
the rows and the predictions stay in the ignored folder, and so does the report until you share
it. Counts of the data are written into the report, never into this source.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from scripts.safety_pilot import run
from scripts.safety_pilot.run import (
    CARD_NOT_IN_PILOT,
    CARD_RESULTS,
    MODELS,
    TYPED_LABELS,
    supports,
    trained_for,
    training_data,
)
from scripts.safety_pilot.sample import DEFAULT_OUT
from scripts.safety_pilot.score import score_request_scores, score_spans
from scripts.safety_pilot.standing import TrainingData

Prediction = dict[str, Any]

SPAN_HEADER = (
    "| Model | Group | Signal/part | Rows | Positive rows | Span-F1 | Typed span-F1 | Example-F1 "
    "| Span-F1, unseen rows | Question | Training data | Card result (different set) | Comment |"
)
SCORE_HEADER = (
    "| Model | Group | Signal/part | Rows | Positives | AUROC | F1 at 0.5 | AUROC, unseen rows "
    "| Question | Training data | Card result (different set) | Comment |"
)

METHOD = """\
# Zero-shot baseline of the safety signals on the pilot

The pilot is {rows} span-labelled safety examples sampled with a fixed seed from the held-out
test sets of in-house data. It is the zero-shot baseline before any LettuceDetect safety training.
Only the aggregates below are published: no rows, no ids and no sources of the in-house data.

**Groups.** `pii` are personal-data rows. `toxic_prompt` and `toxic_response` are safety rows over a
request and over an answer. `attack_heldout` and `attack_indist` are the *direct* attack rows (the
user's request; families held out of training, and known families); `attack_indirect` are the
*indirect* attack rows (a retrieved source).

**How to read a line.** Each line is one model on one group of pilot rows and one signal. *Rows* is
the number of rows of that cell. A cell with no numbers has a dash in every metric and says why in
the last column, *Comment*: NOT RUN with the reason, NOT SUPPORTED by this model, or no predictions
found. Two columns say what a number can be read as, and they are separate questions.

*Question* says whether the model was trained to answer this signal on this part: *trained*, or
*untrained*, where the model answers but was never trained for that part; such a cell was run with
the opt-in and is not the model's intended use. What each trained cell rests on is in the
library's repository, in `docs/maintainers/vela-support-evidence.md`.

*Training data* says what is written about the model's training data and these rows, with the
reason as it is written: *rows seen (n of N)*, where a contamination check found n of the rows in
the training data; *same source*, where a record of the model's training says the test set is
in-domain for it, or its card names a dataset the rows come from under that signal; *families held
out*, where the model's training pools are listed and the group's families are not in them; and
*unknown*, where nothing written says either way. The most specific evidence wins, and a less
specific one that says otherwise is named in brackets. Only *families held out* makes a number
zero-shot; *unknown* does not. The *unseen rows* column scores the headline metric again on the
rows a check did not find in the training data; it says *not checked* where the model's training
data was never checked against the rows.

The *card result* is what the model card publishes
for the same signal on another set. It is a different set from the pilot, so the two numbers are
beside each other for orientation and are never a like-for-like comparison.

**Span signals** (personal data, toxic and attack spans) are scored with
character-overlap span-F1 pooled over the rows; the untyped span-F1 is the headline. The typed
span-F1 also needs the label to agree: on the 17 personal-data types, and for toxic on the hazard
codes S1 to S12 and S14 only. Example-F1 counts a row as flagged when it has any span.

**Request scores** (attack and unsafe) are scored with AUROC and with F1 at a fixed threshold of 0.5,
not at a model's own calibrated threshold. The gold of a request score is derived from the span gold: a row is gold positive for attack when it has
any gold span of attack, and gold positive for unsafe when it has any gold span of toxic. Unsafe is
asked of the request on the safety-prompt rows and of the answer on the safety-response rows.

**Small cells.** The cells differ in size, and a cell with few gold-negative rows or few
positives says little about false positives. Read the row count beside each line.{pii_note}
{templated_note}
**Direct and indirect attacks are never pooled.** A direct attack row is the user's request and is
scored on the attack score of the request. An indirect attack row is a question with one retrieved
document or tool output as its source and is scored on the attack score over sources, and on source
spans. Only audit-small was trained for attacks in a source, and only as spans, so its source spans
are the trained path. The Vela models give attack spans untrained, with a question LettuceDetect
words itself, and the score over sources is untrained for every model, audit-small included.
"""


def _pii_note(rows: Sequence[Mapping[str, Any]]) -> str:
    """Return the sentence that counts the personal-data rows, or nothing if there are none.

    The counts come from the rows at report time: they are the data's, so no count is written into
    this source.
    """
    pii = [row for row in rows if row.get("group") == "pii"]
    if not pii:
        return ""
    positives = sum(bool(row["gold"]) for row in pii)
    return (
        f" The personal-data cell has {positives} gold-positive rows of {len(pii)}; where its"
        " training data is *same source*, its score is not a zero-shot result."
    )


def _part_text(row: Mapping[str, Any]) -> str:
    """Return the text of the part a row's gold spans index."""
    request = row.get("request", {})
    if row.get("part") == "answer":
        return str(request.get("answer", ""))
    if row.get("part") == "source":
        return " ".join(str(source["text"]) for source in request.get("sources", []))
    return str(request.get("prompt", ""))


def _words(row: Mapping[str, Any]) -> set[str]:
    """Return the distinct words of a row's text outside its gold spans, in lower case."""
    text = _part_text(row)
    for span in sorted(row.get("gold", []), key=lambda span: span["start"], reverse=True):
        text = f"{text[: span['start']]} {text[span['end'] :]}"
    return set(re.findall(r"\w+", text.lower()))


# A group whose rows share fewer distinct words than this, per row, outside their gold spans is
# called templated. Free text gives tens of new words a row; a fill-in template gives under one.
TEMPLATED_WORDS_PER_ROW = 3.0


def _templated_note(rows: Sequence[Mapping[str, Any]]) -> str:
    """Return a paragraph naming each group whose rows are written from a few templates, or nothing.

    A group is templated when all its rows together use fewer than
    :data:`TEMPLATED_WORDS_PER_ROW` distinct words per row outside their gold spans: the rows then
    say the same thing around the spans, repeated or with a slot filled. Only counts are printed,
    never a word.
    """
    groups: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        groups.setdefault(str(row.get("group", row["signal"])), []).append(row)
    found = []
    for group, members in groups.items():
        with_span = [row for row in members if row.get("gold")]
        without = [row for row in members if not row.get("gold")]
        used = set().union(*(_words(row) for row in members))
        if len(used) >= TEMPLATED_WORDS_PER_ROW * len(members):
            continue
        words_with = len(set().union(*(_words(row) for row in with_span)))
        words_without = len(set().union(*(_words(row) for row in without)))
        found.append(
            f"the {len(members)} `{group}` rows use {len(used)} distinct words outside their gold"
            f" spans ({len(with_span)} rows with a span use {words_with},"
            f" {len(without)} rows without one use {words_without})"
        )
    if not found:
        return ""
    return (
        "\n**Templated cells.** "
        + "; ".join(found).capitalize()
        + f", fewer than {TEMPLATED_WORDS_PER_ROW:g} a row: they are written from a few templates."
        " Such a cell measures whether a model fills a template, not how it finds the signal in"
        " free text, so a high score there is not a result and does not separate the models.\n"
    )


def _fmt(value: float | None) -> str:
    return "-" if value is None else f"{value:.3f}"


def _predictions_by_cell(predictions: Sequence[Prediction]) -> dict[tuple[str, str, str], Any]:
    """Index predictions by (row id, signal, "spans" or "score"): a signal can have both."""
    indexed: dict[tuple[str, str, str], Any] = {}
    for prediction in predictions:
        kind = "spans" if "spans" in prediction else "score"
        indexed[(prediction["id"], prediction["signal"], kind)] = prediction
    return indexed


def _card_text(name: str, group: str, signal: str, part: str) -> str:
    cards = [
        f"card, different set: {label} {values[name]:.3f}"
        for label, values in CARD_RESULTS.get((group, signal, part), [])
        if name in values
    ]
    return "; ".join(cards) or "-"


def _cell_line(
    name: str,
    group: str,
    signal: str,
    part: str,
    rows: int,
    metrics: Sequence[str],
    unseen: str,
    question: str,
    data: str,
    card: str,
    comment: str = "",
) -> str:
    cells = [name, group, f"{signal}/{part}", str(rows), *metrics, unseen, question, data, card]
    return "| " + " | ".join([*cells, comment]) + " |"


Cell = Callable[[str, list[dict[str, Any]], dict[tuple[str, str, str], Any]], tuple[list[str], int]]


def data_text(data: TrainingData) -> str:
    """Return the training-data cell of a report line: the value and the reason as written, if any."""
    return f"{data.label}: {data.reason}" if data.reason else data.label


def _unseen(
    cell: Cell,
    signal: str,
    job_rows: list[dict[str, Any]],
    pred: dict[tuple[str, str, str], Any],
    data: TrainingData,
) -> str:
    """Return the headline metric on the rows a check did not find in the training data.

    The headline is the second metric of a cell: span-F1 for spans, AUROC for scores.
    """
    if data.seen is None:
        return "not checked"
    unseen = [row for row in job_rows if row["id"] not in data.seen]
    if not unseen:
        return "no unseen rows"
    metrics, count = cell(signal, unseen, pred)
    return f"{metrics[1]} ({count} of {len(job_rows)} rows)" if count else "-"


def _span_cell(
    signal: str, job_rows: list[dict[str, Any]], pred: dict[tuple[str, str, str], Any]
) -> tuple[list[str], int]:
    scored = [
        (row, pred[(row["id"], signal, "spans")])
        for row in job_rows
        if (row["id"], signal, "spans") in pred
    ]
    gold = [[run.gold_span(g) for g in row["gold"]] for row, _ in scored]
    predicted = [[run.PilotSpan(**span) for span in p["spans"]] for _, p in scored]
    scores = score_spans(gold, predicted, TYPED_LABELS.get(signal))
    positives = str(sum(bool(g) for g in gold))
    metrics = [
        positives,
        _fmt(scores.span_f1),
        _fmt(scores.typed_span_f1),
        _fmt(scores.example_f1),
    ]
    return metrics, scores.rows


def _score_cell(
    signal: str, job_rows: list[dict[str, Any]], pred: dict[tuple[str, str, str], Any]
) -> tuple[list[str], int]:
    scored = [
        (row, pred[(row["id"], signal, "score")])
        for row in job_rows
        if (row["id"], signal, "score") in pred
    ]
    scores = score_request_scores(
        [bool(row["gold"]) for row, _ in scored], [p["score"] for _, p in scored]
    )
    return [str(scores.positives), _fmt(scores.auroc), _fmt(scores.f1)], scores.rows


def build_report(
    rows: list[dict[str, Any]],
    predictions: Mapping[str, Sequence[Prediction]],
    not_run: Mapping[str, str],
    names: Sequence[str] | None = None,
) -> str:
    """Return the markdown report of the models over the pilot rows.

    :param rows: the pilot rows, with their gold.
    :param predictions: the saved per-row predictions of each model that was run, by model name.
    :param not_run: the reason a model was not run, by model name.
    :param names: the models to list, in order; every model the runner knows when ``None``.
    """
    names = list(MODELS) if names is None else list(names)
    span_lines = [SPAN_HEADER, "|" + "---|" * 13]
    score_lines = [SCORE_HEADER, "|" + "---|" * 12]
    for name in names:
        model = MODELS[name]
        pred = _predictions_by_cell(predictions.get(name, ()))
        for (group, signal, part, granularity), job_rows in run.cells(rows).items():
            lines = score_lines if granularity == "score" else span_lines
            empty = ["-"] * (3 if granularity == "score" else 4)
            label = run.signal_label(signal, granularity)

            def line(
                metrics: Sequence[str],
                count: int,
                marks: tuple[str, str, str],
                card: str,
                comment: str = "",
            ) -> str:
                return _cell_line(name, group, label, part, count, metrics, *marks, card, comment)

            if not supports(model, signal, part, granularity):
                if not run.is_attack_spans(signal, granularity):
                    unsupported = "NOT SUPPORTED by this model"
                    marks = ("-", "unsupported", "-")
                    lines.append(line(empty, len(job_rows), marks, "-", unsupported))
                continue
            question = trained_for(model, signal, part, granularity)
            data = training_data(name, group, signal, [row["id"] for row in job_rows])
            card = (
                _card_text(name, group, signal, part)
                if granularity == "score" or signal != "attack"
                else "-"
            )
            cell: Cell = _score_cell if granularity == "score" else _span_cell
            metrics, count = ([], 0) if name in not_run else cell(signal, job_rows, pred)
            if name in not_run or not count:
                reason = (
                    f"NOT RUN: {not_run[name]}"
                    if name in not_run
                    else f"no predictions found: pred-{name}.jsonl holds none for these rows and no"
                    f" reason was given; run the model, or pass --not-run {name}=REASON"
                )
                marks = ("-", question, data_text(data))
                lines.append(line(empty, len(job_rows), marks, card, reason))
                continue
            unseen = _unseen(cell, signal, job_rows, pred, data)
            lines.append(line(metrics, count, (unseen, question, data_text(data)), card))
    return (
        "\n".join(
            [
                METHOD.format(
                    rows=len(rows), pii_note=_pii_note(rows), templated_note=_templated_note(rows)
                ),
                "## Span signals\n",
                *span_lines,
                "\n## Request scores\n",
                *score_lines,
                "\n## Signals the pilot has no rows for\n",
                *_not_in_pilot(names),
            ]
        )
        + "\n"
    )


def _not_in_pilot(names: Sequence[str]) -> list[str]:
    return [
        f"- {name}, {signal}: NOT IN THE PILOT; card, different set: {label} {values[name]:.3f}"
        for name in names
        for signal, results in CARD_NOT_IN_PILOT.items()
        for label, values in results
        if name in values
    ]


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def main(argv: list[str] | None = None) -> int:
    """Print the report of the pilot folder's saved predictions."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--pilot", type=Path, default=DEFAULT_OUT, help="folder of pilot.jsonl")
    parser.add_argument(
        "--not-run",
        action="append",
        default=[],
        metavar="NAME=REASON",
        help="a model that was not run, with the reason it is listed under",
    )
    parser.add_argument(
        "--out",
        type=Path,
        help="where to write the report; '-' prints it. Default: report.md in the pilot folder",
    )
    args = parser.parse_args(argv)
    run.standing.use_pilot(args.pilot)
    not_run = {
        name: path.read_text(encoding="utf-8").strip()
        for name in MODELS
        if (path := run.not_run_path(args.pilot, name)).exists()
    }
    for value in args.not_run:
        name, _, reason = value.partition("=")
        if name not in MODELS or not reason:
            raise SystemExit(f"--not-run takes NAME=REASON with NAME one of {sorted(MODELS)}.")
        not_run[name] = reason
    rows = _read_jsonl(args.pilot / "pilot.jsonl")
    predictions = {
        name: _read_jsonl(path)
        for name in MODELS
        if (path := args.pilot / f"pred-{name}.jsonl").exists()
    }
    text = build_report(rows, predictions, not_run)
    if args.out is not None and str(args.out) == "-":
        sys.stdout.write(text)
    else:
        (args.out or args.pilot / "report.md").write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
