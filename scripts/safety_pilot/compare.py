"""Build a local page that shows what each model gave for each pilot row, and how it was asked.

Run from the repository root, after ``run`` has saved ``pred-<model>.jsonl`` next to a pilot::

    python -m scripts.safety_pilot.compare
    python -m scripts.safety_pilot.compare --pilot .data/safety-pilot/runs/<timestamp>

It writes ``compare.html`` into the pilot folder: one self-contained file, no network. It opens on
a summary: every model's metrics per group, signal and part, scored as ``report`` scores them, and
how many rows it called right. Pick a row
and see, for every model, the spans it found laid over the text (green found, red extra, amber
missed), the score it gave against the 0.5 line, and the options the runner asked it with: the
model, its dialect, whether it was trained for that question (trained, untrained or unsupported, as
the guide's support matrix gives it, with its evidence in the maintainers' file), what its training data says about the row's group, whether
a check found the row itself in that data, and the ``VelaConfig``. Every summary line is scored
twice: on all rows and on the rows no check found in the training data.

The page holds the text of in-house rows. It is for reading on this machine only: it is written
only into an ignored ``.data`` folder, and it is never committed, published or shared.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from scripts.safety_pilot import run
from scripts.safety_pilot.sample import DEFAULT_OUT
from scripts.safety_pilot.score import score_request_scores, score_spans

THRESHOLD = 0.5  # where the scorer turns a request score into yes: at or above it
TEMPLATE = Path(__file__).with_name("compare_template.html")
# What each support matrix cell rests on, opened from the page as a file of this checkout.
EVIDENCE_DOC = (
    Path(__file__).resolve().parents[2] / "docs" / "maintainers" / "vela-support-evidence.md"
)
_CONFIG_FIELDS = (
    "signals",
    "parts",
    "allow_untrained",
    "attack_output",
    "threshold",
    "pii_threshold",
    "toxic_threshold",
    "attack_threshold",
    "unsafe_threshold",
)


def family(name: str) -> str:
    """Return the family of a model, the part of its name before the first dash: ``vela3.1``."""
    return name.split("-", 1)[0]


def by_family(names: Sequence[str]) -> list[str]:
    """Return the models family by family, families and models in the order they first come."""
    order = list(dict.fromkeys(family(name) for name in names))
    return sorted(names, key=lambda name: order.index(family(name)))


def _parts(request: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Return the text of a request as the parts a signal scans, plus its context."""
    parts: list[dict[str, Any]] = []
    if "sources" in request:
        if request.get("question"):
            parts.append({"part": "question", "source_id": None, "text": request["question"]})
        parts.extend(
            {"part": "source", "source_id": chunk["id"], "text": chunk["text"]}
            for chunk in request["sources"]
        )
    else:
        parts.append({"part": "request", "source_id": None, "text": request["prompt"]})
    if request.get("answer"):
        parts.append({"part": "answer", "source_id": None, "text": request["answer"]})
    return parts


def _config(signal: str, part: str, granularity: str, model: run.Model) -> dict[str, Any]:
    """Return the options the runner asked a cell with; a field the model's config lacks is left out."""
    dumped = run._config(signal, part, granularity, model).model_dump(mode="json")
    return {field: dumped[field] for field in _CONFIG_FIELDS if field in dumped}


def _cell(
    name: str,
    row: Mapping[str, Any],
    key: tuple[str, str, str, str],
    saved: Mapping[tuple[str, str, str], Mapping[str, Any]],
) -> dict[str, Any] | None:
    """Return one model's result for one cell of a row, ``None`` for a cell it has no part in."""
    _, signal, part, granularity = key
    model = run.MODELS[name]
    cell: dict[str, Any] = {
        "model": name,
        "signal": signal,
        "label": run.signal_label(signal, granularity),
        "part": part,
        "granularity": granularity,
        "gold_positive": bool(row["gold"]),
        "state": "ok",
        "question": None,
        "seen": None,
        "config": None,
        "spans": None,
        "score": None,
        "predicted_positive": None,
    }
    if not run.supports(model, signal, part, granularity):
        if run.is_attack_spans(signal, granularity):  # a model without them has no such cell
            return None
        return {**cell, "state": "unsupported"}
    cell["question"] = run.trained_for(model, signal, part, granularity)
    seen = run.training_data(name, row["group"], signal, [row["id"]]).seen
    cell["seen"] = None if seen is None else row["id"] in seen
    cell["config"] = _config(signal, part, granularity, model)
    prediction = saved.get((row["id"], signal, "spans" if granularity == "span" else "score"))
    if prediction is None:
        return {**cell, "state": "no prediction"}
    if granularity == "span":
        cell["spans"] = prediction["spans"]
        cell["predicted_positive"] = bool(prediction["spans"])
    else:
        cell["score"] = prediction["score"]
        cell["predicted_positive"] = prediction["score"] >= THRESHOLD
    return cell


def _summary_line(
    name: str,
    key: tuple[str, str, str, str],
    job_rows: Sequence[Mapping[str, Any]],
    saved: Mapping[tuple[str, str, str], Mapping[str, Any]],
) -> dict[str, Any] | None:
    """Return one model's metrics over one cell of the pilot, scored as ``report`` scores it."""
    group, signal, part, granularity = key
    model = run.MODELS[name]
    line: dict[str, Any] = {
        "model": name,
        "group": group,
        "signal": signal,
        "label": run.signal_label(signal, granularity),
        "part": part,
        "granularity": granularity,
        "rows": len(job_rows),
        "state": "ok",
        "question": None,
        "data": None,
        "scored": 0,
        "positives": sum(bool(row["gold"]) for row in job_rows),
        "right": None,
        "metrics": None,
        "unseen": None,
    }
    if not run.supports(model, signal, part, granularity):
        if run.is_attack_spans(signal, granularity):
            return None
        return {**line, "state": "unsupported"}
    line["question"] = run.trained_for(model, signal, part, granularity)
    data = run.training_data(name, group, signal, [row["id"] for row in job_rows])
    line["data"] = {
        "label": data.label,
        "value": data.value,
        "reason": data.reason,
        "source": data.source,
        "checked": data.seen is not None,
        "seen": None if data.seen is None else len(data.seen),
    }
    kind = "spans" if granularity == "span" else "score"
    scored = [
        (row, saved[(row["id"], signal, kind)])
        for row in job_rows
        if (row["id"], signal, kind) in saved
    ]
    if not scored:
        return {**line, "state": "no prediction"}
    unseen = None
    if data.seen is not None:
        rest = [(row, p) for row, p in scored if row["id"] not in data.seen]
        unseen = {"scored": len(rest), **_metrics(signal, granularity, rest)} if rest else None
    return {
        **line,
        "scored": len(scored),
        **_metrics(signal, granularity, scored),
        "unseen": unseen,
    }


def _metrics(
    signal: str,
    granularity: str,
    scored: Sequence[tuple[Mapping[str, Any], Mapping[str, Any]]],
) -> dict[str, Any]:
    """Return the metrics of rows and their predictions, how many are positive and called right."""
    gold_positive = [bool(row["gold"]) for row, _ in scored]
    if granularity == "span":
        spans = score_spans(
            [[run.gold_span(g) for g in row["gold"]] for row, _ in scored],
            [[run.PilotSpan(**span) for span in p["spans"]] for _, p in scored],
            run.TYPED_LABELS.get(signal),
        )
        said = [bool(p["spans"]) for _, p in scored]
        metrics = {
            "span_f1": spans.span_f1,
            "span_precision": spans.span_precision,
            "span_recall": spans.span_recall,
            "typed_span_f1": spans.typed_span_f1,
            "example_f1": spans.example_f1,
        }
    else:
        scores = score_request_scores(gold_positive, [p["score"] for _, p in scored], THRESHOLD)
        said = [p["score"] >= THRESHOLD for _, p in scored]
        metrics = {
            "auroc": scores.auroc,
            "f1": scores.f1,
            "precision": scores.precision,
            "recall": scores.recall,
        }
    return {
        "positives": sum(gold_positive),
        "right": sum(g == s for g, s in zip(gold_positive, said, strict=True)),
        "metrics": metrics,
    }


def build_summary(
    rows: Sequence[Mapping[str, Any]],
    saved: Mapping[str, Mapping[tuple[str, str, str], Mapping[str, Any]]],
    names: Sequence[str],
) -> list[dict[str, Any]]:
    """Return every model's metrics over every cell of the pilot: family, model, then group."""
    cells = run.cells([dict(row) for row in rows])
    return [
        line
        for name in names
        for key, job_rows in cells.items()
        if (line := _summary_line(name, key, job_rows, saved[name])) is not None
    ]


def build_data(
    rows: Sequence[Mapping[str, Any]],
    predictions: Mapping[str, Sequence[Mapping[str, Any]]],
    names: Sequence[str],
    device: str | None = None,
) -> dict[str, Any]:
    """Return what the page shows: every row with the cells of every model.

    :param rows: the pilot rows, with their gold.
    :param predictions: the saved per-row predictions of each model, by model name.
    :param names: the models to show, in order.
    :param device: the device the models ran on, when the run folder says so.
    """
    names = by_family(names)
    saved = {
        name: {
            (p["id"], p["signal"], "spans" if "spans" in p else "score"): p
            for p in predictions.get(name, ())
        }
        for name in names
    }
    shown = []
    for row in rows:
        cells = []
        for key in run.cells([dict(row)]):
            cells.extend(
                cell for name in names if (cell := _cell(name, row, key, saved[name])) is not None
            )
        shown.append(
            {
                "id": row["id"],
                "group": row["group"],
                "signal": row["signal"],
                "gold_positive": bool(row["gold"]),
                "parts": _parts(row["request"]),
                "gold": row["gold"],
                "cells": cells,
            }
        )
    return {
        "threshold": THRESHOLD,
        "evidence_doc": EVIDENCE_DOC.as_uri(),
        "device": device,
        "models": [
            {
                "name": name,
                "family": family(name),
                "hub_id": run.MODELS[name].hub_id,
                "dialect": run.MODELS[name].dialect,
                "package": run.MODELS[name].package,
                "weights_gb": run.MODELS[name].weights_gb,
            }
            for name in names
        ],
        "summary": build_summary(rows, saved, names),
        "rows": shown,
    }


def build_html(data: Mapping[str, Any]) -> str:
    """Return the page, with the data inside it."""
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    return TEMPLATE.read_text(encoding="utf-8").replace("__DATA__", payload)


def _git_ignores(path: Path) -> bool:
    """Return whether git says it ignores ``path``.

    Anything else is a no: git reports the path as not ignored, the folder is not in a repository,
    or git cannot be run. The page holds row text, so a page git has not been seen to ignore is
    not written.
    """
    try:
        found = subprocess.run(  # noqa: S603 (fixed command, the path is passed as an argument)
            ["git", "check-ignore", "-q", "--", path.name],  # noqa: S607
            cwd=path.parent,
            capture_output=True,
            check=False,
        )
    except OSError:
        return False
    return found.returncode == 0


def write(data: Mapping[str, Any], out: Path) -> Path:
    """Write the page to ``out``: inside a ``.data`` folder, and where git says it ignores it.

    The page holds row text, so it must never be committable: a path outside ``.data`` is refused,
    and so is a path git does not report as ignored (a repository whose ``.gitignore`` does not
    cover it, a folder outside any repository, or a machine without git).
    """
    if ".data" not in out.resolve().parts:
        raise SystemExit(
            f"{out} is not inside a .data folder. The page holds the text of in-house rows, "
            "so it is written only into the ignored local data folder."
        )
    if not _git_ignores(out.resolve()):
        raise SystemExit(
            f"{out} is not ignored by git, or git could not say. The page holds the text of "
            "in-house rows: ignore the .data folder in .gitignore of the repository first."
        )
    out.write_text(build_html(data), encoding="utf-8")
    return out


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def main(argv: list[str] | None = None) -> int:
    """Write the comparison page of a pilot folder's saved predictions."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--pilot", type=Path, default=DEFAULT_OUT, help="folder of pilot.jsonl")
    parser.add_argument("--out", type=Path, help="the page; compare.html in the folder if unset")
    args = parser.parse_args(argv)
    run.standing.use_pilot(args.pilot)
    rows = _read_jsonl(args.pilot / "pilot.jsonl")
    predictions = {
        name: _read_jsonl(path)
        for name in run.MODELS
        if (path := args.pilot / f"pred-{name}.jsonl").exists()
    }
    if not predictions:
        raise SystemExit(f"no pred-<model>.jsonl in {args.pilot}: run the models first.")
    choice = args.pilot / "choice.json"
    device = json.loads(choice.read_text()).get("device") if choice.exists() else None
    out = write(
        build_data(rows, predictions, list(predictions), device),
        args.out or args.pilot / "compare.html",
    )
    print(f"{len(rows)} rows, {len(predictions)} models: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
