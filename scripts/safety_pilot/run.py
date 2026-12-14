"""Score models on the pilot and print the aggregate numbers.

Run from the repository root::

    python -m scripts.safety_pilot.run --models vela2-0.3b --device cpu

It loads each model, runs every pilot row of the signals the run covers through ``detect``, and
prints one line per model and signal: untyped span-F1 (the headline), typed span-F1 on the signal's
labels, and example-F1. A model the device cannot hold is skipped, and the run says so. Per-row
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
from lettucedetect.detectors.types import DetectedSpan, PromptInput
from lettucedetect.detectors.vela_dialects import _PII_LABELS, _TOXIC_LABELS
from scripts.safety_pilot.sample import DEFAULT_OUT
from scripts.safety_pilot.score import PilotSpan, score_spans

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


# Later tickets add the other model families here.
MODELS: dict[str, Model] = {
    "vela2-0.3b": Model("vllm-sr/Vela-2.0-0.3B", "vela2", 2),
    "vela2-0.8b": Model("vllm-sr/Vela-2.0-0.8B", "vela2", 4),
    "vela2-4b": Model("vllm-sr/Vela-2.0-4B", "vela2", 12),
    "vela2-9b": Model("vllm-sr/Vela-2.0-9B", "vela2", 26),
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


def run_model(name: str, model: Model, rows: list[dict[str, Any]], device: str, out: Path) -> None:
    """Score one model on every signal and part of the pilot and print the aggregates."""
    by_scan: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        by_scan.setdefault((row["signal"], row.get("part", "request")), []).append(row)
    predictions: list[dict[str, Any]] = []
    loaded: VelaDetector | None = None
    for (signal, part), scan_rows in by_scan.items():
        config = _config(signal, part)
        if loaded is None:
            detector = loaded = VelaDetector.from_pretrained(
                model.hub_id, device=device, config=config, dialect=model.dialect
            )
        else:  # the same loaded model, asked another question
            detector = VelaDetector(
                loaded.model,
                config=config,
                model_id=loaded.model_id,
                model_version=loaded.model_version,
                dialect=model.dialect,
            )
        started = time.perf_counter()
        gold, predicted = [], []
        untrained = False
        for row in scan_rows:
            detection = detector.detect(PromptInput(**row["request"]))
            untrained = untrained or any(w.code == "untrained_part" for w in detection.warnings)
            predicted.append([_to_pilot_span(span) for span in detection.spans])
            gold.append([_gold(g) for g in row["gold"]])
            predictions.append({"id": row["id"], "spans": [asdict(s) for s in predicted[-1]]})
        scores = score_spans(gold, predicted, TYPED_LABELS.get(signal))
        typed = "-" if scores.typed_span_f1 is None else f"{scores.typed_span_f1:.3f}"
        print(
            f"{name:<12} {signal}/{part:<8} rows={scores.rows:<4} span_f1={scores.span_f1:.3f} "
            f"(p={scores.span_precision:.3f} r={scores.span_recall:.3f}) typed_span_f1={typed} "
            f"example_f1={scores.example_f1:.3f} [{time.perf_counter() - started:.0f}s]"
            + (" ZERO-SHOT, UNTRAINED PART" if untrained else "")
        )
    with (out / f"pred-{name}.jsonl").open("w", encoding="utf-8") as handle:
        for prediction in predictions:
            handle.write(json.dumps(prediction) + "\n")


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
            continue
        run_model(name, MODELS[name], rows, args.device, args.pilot)
    return 0


if __name__ == "__main__":
    sys.exit(main())
