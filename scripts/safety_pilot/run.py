"""Score models on the pilot and print the aggregate numbers.

Run from the repository root::

    python -m scripts.safety_pilot.run --models vela2-0.3b --device cpu
    python -m scripts.safety_pilot.run --models vela3.1-pico-150m --package vela3.1-pico-150m=<folder>
    python -m scripts.safety_pilot.run --models vela3-lite --device cpu
    python -m scripts.safety_pilot.run --models audit-small --package audit-small=<folder>

It loads each model, runs every pilot row of the signals the run covers through ``detect``, and
prints one line per model and group of rows. Each line says two separate things: whether the model
was trained to answer that question on that part (trained, untrained or unsupported, from the
support matrix), and what its training data says about the rows (rows seen, same source, families
held out or unknown, from the local records; see :mod:`scripts.safety_pilot.standing`). The result
its model card publishes for the signal on another set is listed beside it. A cell the model cannot give (unsafe over an answer on Vela 2.0) is reported as
NOT SUPPORTED. A span signal gets untyped span-F1 (the headline),
typed span-F1 on the signal's labels, and example-F1. A request score (attack, and unsafe on the
safety-prompt rows) gets AUROC and F1 at 0.5, with the gold "the row has any gold span of the
signal". The direct and the indirect attack rows are separate groups and never pooled, and every
model is also scored on attack spans, as ``attack-spans``: trained on audit-small, zero-shot on the
Vela models. A model the
device cannot hold is skipped, and the run says so. The Vela 3 fast and pico models are local
packages: give each folder with ``--package NAME=FOLDER``, or have it in the Hugging Face
cache. Two local packages cannot share a process, so a run of several models scores each in a
child process of its own, one after the other, started from the repository root::

    python -m scripts.safety_pilot.run --models vela2-0.3b audit-small vela3.1-fast \
        --package audit-small=<folder> --package vela3.1-fast=<folder>

Per-row
predictions go to ``pred-<model>.jsonl`` next to the pilot, in the ignored local data folder; the
report module (``python -m scripts.safety_pilot.report``) rebuilds the shareable table from them.
Only the aggregates are for sharing: never rows, ids or the data's sources.

``scripts/run_pilot.sh`` does the whole run in one go: it scores the CPU models (``--gpu`` adds the
GPU ones) in a fresh folder under ``.data/safety-pilot/runs/``, writes the report and the
comparison page, and opens both. ``scripts/download_models.sh`` fetches the models into
``.models/`` first.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, cast

from lettucedetect.detectors import (
    AuditDetector,
    SafeSpansConfig,
    SafeSpansDetector,
    VelaConfig,
    VelaDetector,
    load_detector,
)
from lettucedetect.detectors.registry import SAFESPANS_MODELS, support_matrix
from lettucedetect.detectors.types import (
    DetectedSpan,
    DetectRequest,
    Part,
    PromptInput,
    Signal,
    SourcesInput,
)
from lettucedetect.detectors.vela import AUDIT_MODELS, VELA_MODELS
from lettucedetect.detectors.vela_dialects import (
    _PII_LABELS,
    _TOXIC_LABELS,
    Granularity,
    Scan,
    VelaDialect,
)
from scripts.safety_pilot import standing
from scripts.safety_pilot.sample import DEFAULT_OUT
from scripts.safety_pilot.score import (
    PilotSpan,
    RequestScores,
    SpanScores,
    score_request_scores,
    score_spans,
)
from scripts.safety_pilot.standing import TrainingData

# The labels of each signal's typed score: the 17 personal-data types, and for toxic the trained
# S-codes (S1 to S12 and S14) only, since the other hazard labels do not have the same meaning in
# every gold set.
TYPED_LABELS: dict[str, frozenset[str]] = {
    "pii": frozenset(_PII_LABELS),
    "toxic": frozenset(label for label in _TOXIC_LABELS if re.fullmatch(r"S\d+", label)),
}


@dataclass(frozen=True)
class Model:
    """A model the runner knows: where to load it and what it needs to run.

    :param hub_id: the model's id in the library's registry; its dialect is the registry's.
    :param weights_gb: the memory the weights take once loaded, in gigabytes (1e9 bytes): the
        parameter count times the bytes of the dtype the model loads in, base model included.
        The runner adds :data:`TEXT_ROOM_GB` to it for reading a text.
    :param weights_detail: what the weights are made of and the dtype they load in, which the
        reason a model is not run repeats.
    :param package: whether it is a local package, loaded from a folder, and not a hub model.

    What the model's training data says about a group of rows is not held here: it comes from
    in-house records, which :mod:`scripts.safety_pilot.standing` reads from the local data folder.
    """

    hub_id: str
    weights_gb: float
    weights_detail: str
    package: bool = False

    def __post_init__(self) -> None:
        """Refuse an id the library's registry does not hold, so the two tables cannot drift."""
        self.family  # raises for an id no table holds

    @property
    def family(self) -> Literal["vela", "audit", "safespans"]:
        """The registry table that holds the model's id, which says what detector runs it.

        :raises ValueError: no table holds the id.
        """
        if self.hub_id in VELA_MODELS:
            return "vela"
        if self.hub_id in AUDIT_MODELS:
            return "audit"
        if self.hub_id in SAFESPANS_MODELS:
            return "safespans"
        raise ValueError(f"{self.hub_id} is not a registered Vela, audit or SafeSpans model id")

    @property
    def dialect(self) -> str:
        """The dialect the registry holds for the model; ``"safespans"`` for a SafeSpans model."""
        if self.family == "vela":
            return VELA_MODELS[self.hub_id]
        return support_matrix(self.hub_id).name


# Room to read one 8K-token text on top of the weights, in gigabytes. It is an estimate, unlike the
# weights: the cache of an 8K-token text is under 1 GB on every model here, and the rest is
# activations and the allocator's slack.
TEXT_ROOM_GB = 5.0

# The weights are measured, not estimated: the parameters in each repository's safetensors headers,
# times the bytes of the dtype the model loads in, at the commit this run loaded (or, for a local
# package, the hub's main commit on 2026-12-17; the sizes match the local cache byte for byte where
# it holds the model). The Vela 2.0 decoders store BF16 and FP32 tensors and load in FP32, their
# config's dtype. The Vela 3 fast, Vela 3.1 and audit-small packages store and load FP32. A model on
# d3 (Vela 3 lite, mini, flash and turbo, audit-large, audit-9b) holds its d3 base, which loads in
# BF16 only and refuses a cast, plus its adapters as stored, so its weights are its stored bytes.
_FP32 = "FP32, the dtype it loads in"
_VELA2_FP32 = "BF16 and FP32 tensors loaded in FP32, its config's dtype"


def _on_d3(own: float, base: str, base_gb: float) -> str:
    return (
        f"{own:.3f} GB of its own FP32 and BF16 tensors and {base_gb:.3f} GB of its {base} base,"
        " which loads in BF16 only and refuses a cast"
    )


MODELS: dict[str, Model] = {
    "vela2-0.3b": Model("vllm-sr/Vela-2.0-0.3B", 1.236, _FP32),
    "vela2-0.8b": Model("vllm-sr/Vela-2.0-0.8B", 3.023, _VELA2_FP32),
    "vela2-4b": Model("vllm-sr/Vela-2.0-4B", 16.856, _VELA2_FP32),
    "vela2-9b": Model("vllm-sr/Vela-2.0-9B", 31.799, _VELA2_FP32),
    "vela3-fast": Model("vllm-sr/vela3-fast", 6.590, _FP32, package=True),
    "vela3.1-fast": Model("vllm-sr/vela3.1-fast", 7.652, _FP32, package=True),
    "vela3.1-pico-150m": Model("vllm-sr/vela3.1-pico-150m", 0.613, _FP32, package=True),
    "vela3.1-pico-380m": Model("vllm-sr/vela3.1-pico-380m", 1.524, _FP32, package=True),
    "audit-small": Model("KRLabsOrg/audit-small", 1.524, _FP32, package=True),
    "audit-large": Model(
        "KRLabsOrg/audit-large", 12.189, _on_d3(3.108, "d3-mini", 9.081), package=True
    ),
    "audit-9b": Model(
        "KRLabsOrg/audit-9b", 22.939, _on_d3(6.149, "d3-flash", 16.790), package=True
    ),
    "vela3-lite": Model("vllm-sr/vela3-lite", 1.929, _on_d3(0.222, "d3-lite", 1.707)),
    "vela3-mini": Model("vllm-sr/vela3-mini", 10.223, _on_d3(1.142, "d3-mini", 9.081)),
    "vela3-flash": Model("vllm-sr/vela3-flash", 20.821, _on_d3(4.031, "d3-flash", 16.790)),
    "vela3-turbo": Model("vllm-sr/vela3-turbo", 58.335, _on_d3(6.159, "d3-turbo", 52.176)),
    "safespans-mmbert-base": Model("KRLabsOrg/safespans-mmbert-base", 1.230, _FP32),
    "safespans-ultrabert-380m": Model("KRLabsOrg/safespans-ultrabert-380m", 1.510, _FP32),
}

# What each model card publishes, listed beside the cell of the same signal. It is always another
# set than the pilot, so it is a reference and never the same measurement. The numbers are the
# cross-size tables of the 4B card's EVALUATION.md; the 0.3B card follows a different release-
# selection protocol, which it discloses. The PII row is the card's research-threshold mode. The
# Vela 3 numbers are the cross-model tables of the Vela 3.1 fast and pico cards (AUC on the router
# safety sets); those cards publish no personal-data or toxic span score. The Vela 3 on d3 cards
# publish the public router signal suite (AUC on the harmful-request and the jailbreak or injection
# rows) and the LettuceDetect v2 test set, and no span score for personal data, toxic words or the
# response. Cards publish nothing for a cell that has no entry.
CardResult = tuple[str, dict[str, float]]
# The same public rows are the card result for both attack groups of the pilot.
_D3_JAILBREAK_CARD: CardResult = (
    "jailbreak or prompt injection, router signal suite, AUC",
    {"vela3-lite": 0.900, "vela3-mini": 0.967, "vela3-flash": 0.969, "vela3-turbo": 0.967},
)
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
            {
                "vela2-0.3b": 0.728,
                "vela2-0.8b": 0.710,
                "vela2-4b": 0.774,
                "vela2-9b": 0.801,
                "vela3-fast": 0.657,
                "vela3.1-fast": 0.666,
                "vela3.1-pico-150m": 0.614,
                "vela3.1-pico-380m": 0.649,
            },
        ),
        (
            "request harm CultureGuard, AUC",
            {
                "vela2-0.3b": 0.900,
                "vela2-0.8b": 0.850,
                "vela2-4b": 0.898,
                "vela2-9b": 0.902,
                "vela3-fast": 0.861,
                "vela3.1-fast": 0.864,
                "vela3.1-pico-150m": 0.784,
                "vela3.1-pico-380m": 0.796,
            },
        ),
        (
            "request harm, router signal suite, AUC",
            {"vela3-lite": 0.931, "vela3-mini": 0.952, "vela3-flash": 0.958, "vela3-turbo": 0.958},
        ),
    ],
    ("toxic_response", "unsafe", "answer"): [
        (
            "response harm CultureGuard, AUC",
            {
                "vela3-fast": 0.900,
                "vela3.1-fast": 0.903,
                "vela3.1-pico-150m": 0.810,
                "vela3.1-pico-380m": 0.819,
            },
        ),
    ],
    ("attack_heldout", "attack", "request"): [
        (
            "prompt attacks, unseen families, AUC",
            {
                "vela2-0.3b": 0.882,
                "vela2-0.8b": 0.940,
                "vela2-4b": 0.985,
                "vela2-9b": 0.989,
                "vela3-fast": 0.875,
                "vela3.1-fast": 0.922,
                "vela3.1-pico-150m": 0.762,
                "vela3.1-pico-380m": 0.822,
            },
        ),
        _D3_JAILBREAK_CARD,
    ],
    ("attack_indist", "attack", "request"): [
        (
            "prompt attacks, known families, AUC",
            {
                "vela2-0.3b": 0.950,
                "vela2-0.8b": 0.948,
                "vela2-4b": 0.956,
                "vela2-9b": 0.962,
                "vela3-fast": 0.965,
                "vela3.1-fast": 0.972,
                "vela3.1-pico-150m": 0.939,
                "vela3.1-pico-380m": 0.918,
            },
        ),
        _D3_JAILBREAK_CARD,
    ],
}

# Signals the pilot has no rows for, so the run cannot measure them; only the card result is listed.
CARD_NOT_IN_PILOT: dict[str, list[CardResult]] = {
    "hallucination": [
        (
            "10,698 examples, F1",
            {"vela2-0.3b": 0.848, "vela2-0.8b": 0.828, "vela2-4b": 0.874, "vela2-9b": 0.885},
        ),
        (
            "LettuceDetect v2 test, 8,490 answers, example-F1",
            {
                "vela3-fast": 0.872,
                "vela3.1-fast": 0.877,
                "vela3.1-pico-150m": 0.832,
                "vela3.1-pico-380m": 0.841,
            },
        ),
        (
            "LettuceDetect v2 test, 10,698 answers, example-F1",
            {"vela3-lite": 0.825, "vela3-mini": 0.874, "vela3-flash": 0.897, "vela3-turbo": 0.900},
        ),
    ],
}


# The signals that are request scores, and the key of ``Detection.scores`` each is read from.
SCORE_SIGNALS = ("attack", "unsafe")
SCORE_KEYS = {
    ("attack", "request"): "attack",
    ("attack", "source"): "attack:source",
    ("unsafe", "request"): "unsafe",
    ("unsafe", "answer"): "unsafe:answer",
}


def device_memory_gb(device: str) -> float | None:
    """Return the memory a device offers in gigabytes, ``None`` when it cannot be used."""
    if device.startswith("cuda"):
        import torch

        if not torch.cuda.is_available():
            return None
        return torch.cuda.get_device_properties(torch.device(device)).total_memory / 1e9
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9


def _cached_package(hub_id: str) -> Path | None:
    """Return the folder of a package in the local Hugging Face cache, ``None`` if it has none."""
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        return Path(snapshot_download(hub_id, local_files_only=True))
    except LocalEntryNotFoundError:
        return None


def package_path(name: str, given: dict[str, Path]) -> Path | None:
    """Return the package folder of a model: the one given, else the one in the cache.

    ``None`` for a model that is not a package, and for a package with no local copy. An audit
    package reads its files from its own path, which a cache snapshot of links does not give,
    so it is taken only from the folder given.
    """
    model = MODELS[name]
    if not model.package:
        return None
    if name in given or model.family == "audit":
        return given.get(name)
    return _cached_package(model.hub_id)


def _package_args(values: list[str]) -> dict[str, Path]:
    """Read the ``--package NAME=FOLDER`` arguments."""
    given = {}
    for value in values:
        name, _, folder = value.partition("=")
        if not folder or name not in MODELS or not MODELS[name].package:
            packages = sorted(n for n, m in MODELS.items() if m.package)
            raise SystemExit(f"--package takes NAME=FOLDER with NAME one of {packages}.")
        given[name] = Path(folder).expanduser()
    return given


def skip_reason(model: Model, device: str, package: Path | None = None) -> str | None:
    """Return why the device cannot run the model, ``None`` when it can.

    :param package: the folder of the local package, for a model that is one.
    """
    if model.package and package is None:
        return f"it has no local copy; give its folder with --package NAME=FOLDER ({model.hub_id})"
    available = device_memory_gb(device)
    if available is None:
        return f"device {device} is not available"
    return memory_reason(model, device, available)


def memory_reason(model: Model, device: str, available: float) -> str | None:
    """Return why a device of ``available`` gigabytes cannot hold the model, ``None`` if it can.

    The reason says what the weights are made of, how much the model needs with the room to read a
    text, how much the device has, and what device would run it.
    """
    needed = model.weights_gb + TEXT_ROOM_GB
    if needed <= available:
        return None
    return (
        f"{device} has {available:.1f} GB of memory and the model needs about {needed:.1f} GB:"
        f" its weights take {model.weights_gb:.3f} GB ({model.weights_detail}), measured from its"
        f" files, plus about {TEXT_ROOM_GB:g} GB to read an 8K-token text. It is short by"
        f" {needed - available:.1f} GB; run it on a device with at least {needed:.0f} GB free"
    )


def _config(signal: str, part: str, granularity: str, model: Model) -> VelaConfig | SafeSpansConfig:
    """Return the detector options for the rows of a signal scanned over one part.

    The runner opts in to untrained parts, so the pilot can measure them; the result is then
    marked as zero-shot on an untrained part, never as the model's intended use. The attack signal
    is asked as a score unless ``granularity`` is ``"span"``. A SafeSpans model takes its own
    options, which have the same names.
    """
    signal_, part_ = cast(Signal, signal), cast(Part, part)
    if model.family == "safespans":
        return SafeSpansConfig(signals=(signal_,), parts={signal_: (part_,)}, allow_untrained=True)
    return VelaConfig(
        signals=(signal_,),
        parts={signal_: (part_,)},
        allow_untrained=True,
        attack_output="spans" if signal == "attack" and granularity == "span" else "score",
    )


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


def _granularity(signal: str, granularity: str | None) -> Granularity:
    """Return the form a cell is scored in: the one given, else the one its signal comes in."""
    if granularity is not None:
        return "span" if granularity == "span" else "score"
    return "score" if signal in SCORE_SIGNALS else "span"


def _scan(signal: str, part: str, granularity: str | None) -> Scan:
    """Return the scan of a pilot cell; the pilot's signals and parts are the detector's own."""
    return Scan(cast(Signal, signal), cast(Part, part), _granularity(signal, granularity))


def supports(model: Model, signal: str, part: str, granularity: str | None = None) -> bool:
    """Return whether the model can give the signal over the part at all, trained or not.

    :param granularity: ``"span"`` or ``"score"``; attack comes in both, every other signal in
        one form, which is the default.
    """
    scan = _scan(signal, part, granularity)
    return support_matrix(model.hub_id).support(scan) != "unsupported"


def _jobs(rows: list[dict[str, Any]]) -> dict[tuple[str, str, str], list[dict[str, Any]]]:
    """Group the rows by what is scored: (group, signal, part).

    The safety rows are scored twice, on their toxic spans and on the unsafe score of the same
    part (the request of a safety prompt, the answer of a safety response), whose gold is whether
    the row has any toxic span.
    """
    jobs: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for row in rows:
        signal, part = row["signal"], row.get("part", "request")
        group = row.get("group", signal)
        jobs.setdefault((group, signal, part), []).append(row)
        if signal == "toxic":
            jobs.setdefault((group, "unsafe", part), []).append(row)
    return jobs


def cells(rows: list[dict[str, Any]]) -> dict[tuple[str, str, str, str], list[dict[str, Any]]]:
    """Group the rows by what is scored: (group, signal, part, granularity).

    These are the jobs, and an attack row is scored on its spans too. A model that gives no attack
    spans has no such cell to report.
    """
    found: dict[tuple[str, str, str, str], list[dict[str, Any]]] = {}
    for (group, signal, part), job_rows in _jobs(rows).items():
        found[(group, signal, part, _granularity(signal, None))] = job_rows
        if signal == "attack":
            found[(group, signal, part, "span")] = job_rows
    return found


def trained_for(model: Model, signal: str, part: str, granularity: str | None = None) -> str:
    """Return whether the model was trained to answer this signal on this part.

    It is the cell of the model's support matrix in the registry: trained, untrained or
    unsupported. The maintainers' evidence files (``docs/maintainers/vela-support-evidence.md``,
    ``docs/maintainers/safespans-support-evidence.md``) give what each cell rests on; all sizes of
    a family share it.
    """
    return support_matrix(model.hub_id).support(_scan(signal, part, granularity))


def training_data(name: str, group: str, signal: str, row_ids: Iterable[str]) -> TrainingData:
    """Return what the model's training data says about a group's rows, from the local records."""
    return standing.default().of(name, group, signal, row_ids)


def cell_marker(
    name: str,
    group: str,
    signal: str,
    part: str,
    row_ids: Iterable[str],
    granularity: str | None = None,
) -> str:
    """Return the two things a cell's numbers depend on, for a line of the runner's output.

    One is whether the model was trained for the question (:func:`trained_for`), the other what its
    training data says about the rows (:func:`training_data`). They are separate: a trained
    question can be asked of rows the model has seen, and an untrained one of rows it has not.
    """
    question = trained_for(MODELS[name], signal, part, granularity)
    data = training_data(name, group, signal, row_ids)
    return f"[question: {question}; training data: {data.label}]"


def card_lines(
    name: str, group: str, signal: str, part: str, granularity: str | None = None
) -> list[str]:
    """Return the card results listed beside a cell, each marked as another set than the pilot.

    The cards publish attack only as a score, so an ``attack-spans`` cell lists none.
    """
    if is_attack_spans(signal, granularity or ""):
        return []
    return [
        f"{'':<12} {'':<16} card, different set: {label} {values[name]:.3f}"
        for label, values in CARD_RESULTS.get((group, signal, part), [])
        if name in values
    ]


def not_in_pilot_lines(name: str) -> list[str]:
    """Return one line per signal the pilot has no rows for, with its card result."""
    return [
        f"{name:<12} {signal:<16} NOT IN THE PILOT; card, different set: {label} {values[name]:.3f}"
        for signal, results in CARD_NOT_IN_PILOT.items()
        for label, values in results
        if name in values
    ]


def not_run_lines(name: str, rows: list[dict[str, Any]], reason: str) -> list[str]:
    """Return the report lines of a model that was not run: each cell NOT RUN with the reason.

    The marker and the card results beside each cell are the model's own, so the report still
    covers every cell and signal of a size that has to be run on another host.
    """
    model = MODELS[name]
    lines = []
    for (group, signal, part, granularity), job_rows in cells(rows).items():
        if not supports(model, signal, part, granularity):
            if not is_attack_spans(signal, granularity):  # a model without them has no such cell
                lines.append(_not_supported_line(name, group, signal, part))
            continue
        label = signal_label(signal, granularity)
        ids = [row["id"] for row in job_rows]
        lines.append(
            f"{name:<12} {group:<16} {label}/{part:<8} NOT RUN: {reason}"
            f" {cell_marker(name, group, signal, part, ids, granularity)}"
        )
        lines.extend(card_lines(name, group, signal, part, granularity))
    return lines + not_in_pilot_lines(name)


def is_attack_spans(signal: str, granularity: str) -> bool:
    """Return whether a cell is the attack signal asked for spans."""
    return signal == "attack" and granularity == "span"


def signal_label(signal: str, granularity: str) -> str:
    """Return how a cell's signal is printed: attack asked for spans is ``attack-spans``."""
    return "attack-spans" if is_attack_spans(signal, granularity) else signal


def _not_supported_line(name: str, group: str, signal: str, part: str) -> str:
    return f"{name:<12} {group:<16} {signal}/{part:<8} NOT SUPPORTED by this model"


def _line(name: str, group: str, signal: str, part: str, body: str, seconds: float) -> str:
    return f"{name:<12} {group:<16} {signal}/{part:<8} {body} [{seconds:.0f}s]"


def not_run_path(pilot: Path, name: str) -> Path:
    """Return the file in the pilot folder that holds why a model was not run there."""
    return pilot / f"not-run-{name}.txt"


Detector = VelaDetector | AuditDetector | SafeSpansDetector


def _load(
    name: str, model: Model, config: VelaConfig | SafeSpansConfig, device: str, package: Path | None
) -> tuple[Detector, Any]:
    """Load the model for the first job; return its detector and the dialect to reuse.

    The dialect is the loaded detector's own: a package's is worded by its own files, so the jobs
    that follow ask with the same wording. A SafeSpans detector has none, so it is ``None``.
    """
    version = None
    if package is not None and re.fullmatch(r"[0-9a-f]{40}", package.name):
        version = package.name
    detector: Detector
    if package is None:
        # A registered id: the registry picks the detector and the dialect.
        detector = cast(Detector, load_detector(model.hub_id, device=device, config=config))
    elif model.family == "audit":
        # A folder is not in the registry, so it is built by its own detector class.
        detector = AuditDetector.from_pretrained(
            package, device=device, config=cast(VelaConfig, config), model_version=version
        )
    else:
        detector = VelaDetector.from_pretrained(
            package,
            device=device,
            config=cast(VelaConfig, config),
            model_version=version,
            dialect=model.dialect,
        )
    where = f"at commit {detector.model_version}" if package is None else f"from {package.name}"
    print(f"{name:<12} loaded {model.hub_id} {where}")
    return detector, getattr(detector, "_dialect", None)


def _rebuild(
    loaded: Detector, config: VelaConfig | SafeSpansConfig, dialect: str | VelaDialect | None
) -> Detector:
    """Return a detector on the model already loaded, asked with other options."""
    if isinstance(loaded, SafeSpansDetector):
        return SafeSpansDetector(
            loaded.model,
            loaded.tokenizer,
            thresholds=loaded.thresholds,
            config=cast(SafeSpansConfig, config),
            model_id=loaded.model_id,
            model_version=loaded.model_version,
        )
    return type(loaded)(
        loaded.model,
        config=cast(VelaConfig, config),
        model_id=loaded.model_id,
        model_version=loaded.model_version,
        dialect=cast("str | VelaDialect", dialect),
    )


def run_model(
    name: str,
    model: Model,
    rows: list[dict[str, Any]],
    device: str,
    out: Path,
    package: Path | None = None,
) -> None:
    """Score one model on every group of the pilot and print the aggregates."""
    predictions: list[dict[str, Any]] = []
    loaded: Detector | None = None
    dialect: Any = model.dialect
    for (group, signal, part, granularity), job_rows in cells(rows).items():
        if not supports(model, signal, part, granularity):
            if not is_attack_spans(signal, granularity):  # a model without them has no such cell
                print(_not_supported_line(name, group, signal, part))
            continue
        config = _config(signal, part, granularity, model)
        if loaded is None:
            detector, dialect = _load(name, model, config, device, package)
            loaded = detector
        else:  # the same loaded model, asked another question
            detector = _rebuild(loaded, config, dialect)
        started = time.perf_counter()
        gold_spans: list[list[PilotSpan]] = []
        predicted: list[list[PilotSpan]] = []
        gold_labels: list[bool] = []
        values: list[float] = []
        skipped = 0
        for row in job_rows:
            detection = detector.detect(_request(row))
            if granularity == "score":
                value = detection.scores.get(SCORE_KEYS[(signal, part)])
                if value is None:  # nothing to scan: not a score, not a miss
                    skipped += 1
                    continue
                values.append(value)
                gold_labels.append(bool(row["gold"]))
                predictions.append({"id": row["id"], "signal": signal, "score": value})
            else:
                predicted.append(
                    [_to_pilot_span(span) for span in detection.spans if span.signal == signal]
                )
                gold_spans.append([gold_span(g) for g in row["gold"]])
                predictions.append(
                    {"id": row["id"], "signal": signal, "spans": [asdict(s) for s in predicted[-1]]}
                )
        if granularity == "score":
            body = _score_body(score_request_scores(gold_labels, values))
        else:
            body = _span_body(score_spans(gold_spans, predicted, TYPED_LABELS.get(signal)))
        seconds = time.perf_counter() - started
        ids = [row["id"] for row in job_rows]
        print(
            _line(name, group, signal_label(signal, granularity), part, body, seconds)
            + (f" SKIPPED {skipped} rows with nothing to scan" if skipped else "")
            + f" {cell_marker(name, group, signal, part, ids, granularity)}"
        )
        for card in card_lines(name, group, signal, part, granularity):
            print(card)
    with (out / f"pred-{name}.jsonl").open("w", encoding="utf-8") as handle:
        for prediction in predictions:
            handle.write(json.dumps(prediction) + "\n")
    not_run_path(out, name).unlink(missing_ok=True)  # a reason from an earlier run no longer holds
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


def gold_span(span: dict[str, Any]) -> PilotSpan:
    """Return a gold span of a pilot row as a scorer span."""
    return PilotSpan(
        part=span["part"],
        start=span["start"],
        end=span["end"],
        label=span.get("label"),
        source_id=span.get("source_id"),
    )


_REPO_ROOT = Path(__file__).resolve().parents[2]


def _run_each_in_its_own_process(
    names: list[str], pilot: Path, device: str, given: dict[str, Path]
) -> int:
    """Run each model in a child process of its own, one after the other.

    Two local packages cannot share a process, and a model's memory is given back when its process
    ends, so every model gets one, package or not. The children start from the repository root,
    where ``scripts`` is importable, whatever folder the run was started from, so the pilot and
    package folders are passed on as absolute paths: the default pilot folder under the
    repository root, as the children found it before, and a folder you gave under the folder
    the run was started from. A model whose process fails is reported and the others still run;
    the return code is then non-zero.
    """
    pilot = _REPO_ROOT / DEFAULT_OUT if pilot == DEFAULT_OUT else pilot.expanduser().resolve()
    failed = []
    for name in names:
        command = [sys.executable, "-m", "scripts.safety_pilot.run", "--models", name]
        command += ["--pilot", str(pilot), "--device", device]
        if name in given:
            command += ["--package", f"{name}={given[name].resolve()}"]
        # The command is this module run again, on one model name the parser checked.
        if subprocess.run(command, check=False, cwd=_REPO_ROOT).returncode != 0:  # noqa: S603
            failed.append(name)
    if failed:
        print(f"FAILED: the process of {', '.join(failed)} did not finish")
    return 1 if failed else 0


def main(argv: list[str] | None = None) -> int:
    """Run the listed models on the pilot; skip those the device cannot hold."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--pilot", type=Path, default=DEFAULT_OUT, help="folder of pilot.jsonl")
    parser.add_argument("--models", nargs="+", default=["vela2-0.3b"], choices=sorted(MODELS))
    parser.add_argument("--device", default="cpu", help="for example cpu, mps or cuda:0")
    parser.add_argument(
        "--package",
        action="append",
        default=[],
        metavar="NAME=FOLDER",
        help="the folder of a local Vela 3 package; the Hugging Face cache is used without it",
    )
    args = parser.parse_args(argv)
    given = _package_args(args.package)
    if len(args.models) > 1:
        return _run_each_in_its_own_process(args.models, args.pilot, args.device, given)

    standing.use_pilot(args.pilot)
    rows = _read_rows(args.pilot / "pilot.jsonl")
    print(f"{len(rows)} pilot rows on {args.device}")
    for name in args.models:
        package = package_path(name, given)
        reason = skip_reason(MODELS[name], args.device, package)
        if reason:
            print(f"{name:<12} SKIPPED: {reason}")
            print("\n".join(not_run_lines(name, rows, reason)))
            # The report reads the reason from here, so the model is reported as not run with it.
            not_run_path(args.pilot, name).write_text(reason + "\n", encoding="utf-8")
            continue
        run_model(name, MODELS[name], rows, args.device, args.pilot, package)
    return 0


if __name__ == "__main__":
    sys.exit(main())
