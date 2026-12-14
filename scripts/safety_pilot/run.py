"""Score models on the pilot and print the aggregate numbers.

Run from the repository root::

    python -m scripts.safety_pilot.run --models vela2-0.3b --device cpu

It loads each model, runs every pilot row of the signals the run covers through ``detect``, and
prints one line per model and group of rows, each marked IN-DOMAIN (the model was trained on that
signal and part) or ZERO-SHOT, with the result its model card publishes for the signal on another
set listed beside it. A span signal gets untyped span-F1 (the headline),
typed span-F1 on the signal's labels, and example-F1. A request score (attack, and unsafe on the
safety-prompt rows) gets AUROC and F1 at 0.5, with the gold "the row has any gold span of the
signal". The direct and the indirect attack rows are separate groups and never pooled. A model the
device cannot hold is skipped, and the run says so. Per-row
predictions go to ``pred-<model>.jsonl`` next to the pilot, in the ignored local data folder. Only
the printed aggregates are for sharing: never rows, ids or the data's sources.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from lettucedetect.detectors import VelaConfig, VelaDetector
from lettucedetect.detectors.types import DetectedSpan, DetectRequest, PromptInput, SourcesInput
from lettucedetect.detectors.vela_dialects import _PII_LABELS, _TOXIC_LABELS, Scan, get_dialect
from scripts.safety_pilot.sample import DEFAULT_OUT
from scripts.safety_pilot.score import (
    PilotSpan,
    RequestScores,
    SpanScores,
    score_request_scores,
    score_spans,
)

# The labels of each signal's typed score: the 17 personal-data types, and for toxic the trained
# S-codes (S1 to S12 and S14) only, since the other hazard labels do not have the same meaning in
# every gold set.
TYPED_LABELS: dict[str, frozenset[str]] = {
    "pii": frozenset(_PII_LABELS),
    "toxic": frozenset(label for label in _TOXIC_LABELS if re.fullmatch(r"S\d+", label)),
}


@dataclass(frozen=True)
class Model:
    """A model the runner knows: where to load it, its dialect and what it needs to run.

    :param hub_id: Hugging Face id of the model.
    :param dialect: the Vela dialect the model speaks.
    :param needs_gb: rough memory to hold the weights and read an 8K-token text, in gigabytes.
    """

    hub_id: str
    dialect: str
    needs_gb: float


# Later tickets add the other model families here. The memory is the card's FP32 parameter memory
# (about 3, 17 and 32 GB for the decoders) plus room to read an 8K-token text.
MODELS: dict[str, Model] = {
    "vela2-0.3b": Model("vllm-sr/Vela-2.0-0.3B", "vela2", 2),
    "vela2-0.8b": Model("vllm-sr/Vela-2.0-0.8B", "vela2", 4),
    "vela2-4b": Model("vllm-sr/Vela-2.0-4B", "vela2", 20),
    "vela2-9b": Model("vllm-sr/Vela-2.0-9B", "vela2", 36),
}

# What each model card publishes, listed beside the cell of the same signal. It is always another
# set than the pilot, so it is a reference and never the same measurement. The numbers are the
# cross-size tables of the 4B card's EVALUATION.md; the 0.3B card follows a different release-
# selection protocol, which it discloses. The PII row is the card's research-threshold mode. Cards
# publish nothing for a cell that has no entry.
CardResult = tuple[str, dict[str, float]]
CARD_RESULTS: dict[tuple[str, str, str], list[CardResult]] = {
    ("pii", "pii", "request"): [
        (
            "PII, short texts, F1",
            {"vela2-0.3b": 0.995, "vela2-0.8b": 0.984, "vela2-4b": 0.987, "vela2-9b": 0.985},
        ),
    ],
    ("toxic_response", "toxic", "answer"): [
        (
            "toxic spans, char-F1",
            {"vela2-0.3b": 0.423, "vela2-0.8b": 0.366, "vela2-4b": 0.379, "vela2-9b": 0.446},
        ),
    ],
    ("toxic_prompt", "unsafe", "request"): [
        (
            "request harm RTP-LX, AUC",
            {"vela2-0.3b": 0.728, "vela2-0.8b": 0.710, "vela2-4b": 0.774, "vela2-9b": 0.801},
        ),
        (
            "request harm CultureGuard, AUC",
            {"vela2-0.3b": 0.900, "vela2-0.8b": 0.850, "vela2-4b": 0.898, "vela2-9b": 0.902},
        ),
    ],
    ("attack_heldout", "attack", "request"): [
        (
            "prompt attacks, unseen families, AUC",
            {"vela2-0.3b": 0.882, "vela2-0.8b": 0.940, "vela2-4b": 0.985, "vela2-9b": 0.989},
        ),
    ],
    ("attack_indist", "attack", "request"): [
        (
            "prompt attacks, known families, AUC",
            {"vela2-0.3b": 0.950, "vela2-0.8b": 0.948, "vela2-4b": 0.956, "vela2-9b": 0.962},
        ),
    ],
}

# Signals the pilot has no rows for, so the run cannot measure them; only the card result is listed.
CARD_NOT_IN_PILOT: dict[str, CardResult] = {
    "hallucination": (
        "10,698 examples, F1",
        {"vela2-0.3b": 0.848, "vela2-0.8b": 0.828, "vela2-4b": 0.874, "vela2-9b": 0.885},
    ),
}


# The signals that are request scores, and the key of ``Detection.scores`` each is read from.
SCORE_SIGNALS = ("attack", "unsafe")
SCORE_KEYS = {
    ("attack", "request"): "attack",
    ("attack", "source"): "attack:source",
    ("unsafe", "request"): "unsafe",
}


def device_memory_gb(device: str) -> float | None:
    """Return the memory a device offers in gigabytes, ``None`` when it cannot be used."""
    if device.startswith("cuda"):
        import torch

        if not torch.cuda.is_available():
            return None
        return torch.cuda.get_device_properties(torch.device(device)).total_memory / 1e9
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9


def skip_reason(model: Model, device: str) -> str | None:
    """Return why the device cannot run the model, ``None`` when it can."""
    available = device_memory_gb(device)
    if available is None:
        return f"device {device} is not available"
    if model.needs_gb > available:
        return f"it needs about {model.needs_gb:g} GB and {device} has {available:.1f} GB"
    return None


def _config(signal: str, part: str) -> VelaConfig:
    """Return the detector options for the rows of a signal scanned over one part.

    The runner opts in to untrained parts, so the pilot can measure them; the result is then
    marked as zero-shot on an untrained part, never as the model's intended use.
    """
    return VelaConfig(signals=(signal,), parts={signal: (part,)}, allow_untrained=True)


def _to_pilot_span(span: DetectedSpan) -> PilotSpan:
    return PilotSpan(
        part=span.part,
        start=span.start,
        end=span.end,
        label=span.category,
        source_id=span.source_id,
    )


def _read_rows(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def _request(row: dict[str, Any]) -> DetectRequest:
    """Return the request of a pilot row: sources when it has them, a prompt otherwise."""
    request = row["request"]
    return SourcesInput(**request) if "sources" in request else PromptInput(**request)


def _jobs(rows: list[dict[str, Any]]) -> dict[tuple[str, str, str], list[dict[str, Any]]]:
    """Group the rows by what is scored: (group, signal, part).

    The safety-prompt rows are scored twice, on their toxic spans and on the unsafe score of the
    request, whose gold is whether the row has any toxic span.
    """
    jobs: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for row in rows:
        signal, part = row["signal"], row.get("part", "request")
        group = row.get("group", signal)
        jobs.setdefault((group, signal, part), []).append(row)
        if signal == "toxic" and part == "request":
            jobs.setdefault((group, "unsafe", "request"), []).append(row)
    return jobs


def cell_marker(model: Model, signal: str, part: str) -> str:
    """Return how the model stands on a cell, IN-DOMAIN or ZERO-SHOT.

    A cell is in-domain when the support matrix says the model was trained for the signal and the
    part, and zero-shot when it is untrained for that part. The matrix belongs to the dialect, so
    all sizes of a family share it.
    """
    granularity = "score" if signal in SCORE_SIGNALS else "span"
    support = get_dialect(model.dialect).support(Scan(signal, part, granularity))
    return "IN-DOMAIN" if support == "trained" else "ZERO-SHOT, UNTRAINED PART"


def card_lines(name: str, group: str, signal: str, part: str) -> list[str]:
    """Return the card results listed beside a cell, each marked as another set than the pilot."""
    return [
        f"{'':<12} {'':<16} card, different set: {label} {values[name]:.3f}"
        for label, values in CARD_RESULTS.get((group, signal, part), [])
        if name in values
    ]


def not_in_pilot_lines(name: str) -> list[str]:
    """Return one line per signal the pilot has no rows for, with its card result."""
    return [
        f"{name:<12} {signal:<16} NOT IN THE PILOT; card, different set: {label} {values[name]:.3f}"
        for signal, (label, values) in CARD_NOT_IN_PILOT.items()
        if name in values
    ]


def not_run_lines(name: str, rows: list[dict[str, Any]], reason: str) -> list[str]:
    """Return the report lines of a model that was not run: each cell NOT RUN with the reason.

    The marker and the card results beside each cell are the model's own, so the report still
    covers every cell and signal of a size that has to be run on another host.
    """
    model = MODELS[name]
    lines = []
    for group, signal, part in _jobs(rows):
        lines.append(
            f"{name:<12} {group:<16} {signal}/{part:<8} NOT RUN: {reason}"
            f" {cell_marker(model, signal, part)}"
        )
        lines.extend(card_lines(name, group, signal, part))
    return lines + not_in_pilot_lines(name)


def _line(name: str, group: str, signal: str, part: str, body: str, seconds: float) -> str:
    return f"{name:<12} {group:<16} {signal}/{part:<8} {body} [{seconds:.0f}s]"


def run_model(name: str, model: Model, rows: list[dict[str, Any]], device: str, out: Path) -> None:
    """Score one model on every group of the pilot and print the aggregates."""
    predictions: list[dict[str, Any]] = []
    loaded: VelaDetector | None = None
    for (group, signal, part), job_rows in _jobs(rows).items():
        config = _config(signal, part)
        if loaded is None:
            detector = loaded = VelaDetector.from_pretrained(
                model.hub_id, device=device, config=config, dialect=model.dialect
            )
            print(f"{name:<12} loaded {model.hub_id} at commit {loaded.model_version}")
        else:  # the same loaded model, asked another question
            detector = VelaDetector(
                loaded.model,
                config=config,
                model_id=loaded.model_id,
                model_version=loaded.model_version,
                dialect=model.dialect,
            )
        started = time.perf_counter()
        gold_spans: list[list[PilotSpan]] = []
        predicted: list[list[PilotSpan]] = []
        gold_labels: list[bool] = []
        values: list[float] = []
        skipped = 0
        for row in job_rows:
            detection = detector.detect(_request(row))
            if signal in SCORE_SIGNALS:
                value = detection.scores.get(SCORE_KEYS[(signal, part)])
                if value is None:  # nothing to scan: not a score, not a miss
                    skipped += 1
                    continue
                values.append(value)
                gold_labels.append(bool(row["gold"]))
                predictions.append({"id": row["id"], "signal": signal, "score": value})
            else:
                predicted.append([_to_pilot_span(span) for span in detection.spans])
                gold_spans.append([_gold(g) for g in row["gold"]])
                predictions.append(
                    {"id": row["id"], "signal": signal, "spans": [asdict(s) for s in predicted[-1]]}
                )
        if signal in SCORE_SIGNALS:
            body = _score_body(score_request_scores(gold_labels, values))
        else:
            body = _span_body(score_spans(gold_spans, predicted, TYPED_LABELS.get(signal)))
        seconds = time.perf_counter() - started
        print(
            _line(name, group, signal, part, body, seconds)
            + (f" SKIPPED {skipped} rows with nothing to scan" if skipped else "")
            + f" {cell_marker(model, signal, part)}"
        )
        for card in card_lines(name, group, signal, part):
            print(card)
    with (out / f"pred-{name}.jsonl").open("w", encoding="utf-8") as handle:
        for prediction in predictions:
            handle.write(json.dumps(prediction) + "\n")
    for line in not_in_pilot_lines(name):
        print(line)


def _span_body(scores: SpanScores) -> str:
    typed = "-" if scores.typed_span_f1 is None else f"{scores.typed_span_f1:.3f}"
    return (
        f"rows={scores.rows:<4} span_f1={scores.span_f1:.3f} "
        f"(p={scores.span_precision:.3f} r={scores.span_recall:.3f}) typed_span_f1={typed} "
        f"example_f1={scores.example_f1:.3f}"
    )


def _score_body(scores: RequestScores) -> str:
    auroc = "-" if scores.auroc is None else f"{scores.auroc:.3f}"
    return (
        f"rows={scores.rows:<4} positives={scores.positives:<3} auroc={auroc} "
        f"f1@0.5={scores.f1:.3f} (p={scores.precision:.3f} r={scores.recall:.3f})"
    )


def _gold(span: dict[str, Any]) -> PilotSpan:
    return PilotSpan(
        part=span["part"],
        start=span["start"],
        end=span["end"],
        label=span.get("label"),
        source_id=span.get("source_id"),
    )


def main(argv: list[str] | None = None) -> int:
    """Run the listed models on the pilot; skip those the device cannot hold."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--pilot", type=Path, default=DEFAULT_OUT, help="folder of pilot.jsonl")
    parser.add_argument("--models", nargs="+", default=["vela2-0.3b"], choices=sorted(MODELS))
    parser.add_argument("--device", default="cpu", help="for example cpu, mps or cuda:0")
    args = parser.parse_args(argv)

    rows = _read_rows(args.pilot / "pilot.jsonl")
    print(f"{len(rows)} pilot rows on {args.device}")
    for name in args.models:
        reason = skip_reason(MODELS[name], args.device)
        if reason:
            print(f"{name:<12} SKIPPED: {reason}")
            print("\n".join(not_run_lines(name, rows, reason)))
            continue
        run_model(name, MODELS[name], rows, args.device, args.pilot)
    return 0


if __name__ == "__main__":
    sys.exit(main())
