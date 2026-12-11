r"""Zero-shot baseline of the safety mode of ``VelaDetector`` on the safety pilot (issue #119, #99).

One model is scored per ``run``; ``report`` merges the result files into one side-by-side table.
audit-small and vela3-fast ship runtime modules with the same names, so they cannot be loaded in one
process: each model is its own ``run`` and ``report`` only reads JSON files.

    python -m scripts.evaluate_safety_pilot run --model vllm-sr/Vela-2.0-0.3B --dialect vela2 \
        --model-version <commit> --pilot scripts/safety_pilot/data/pilot.jsonl \
        --aegis <path to Aegis 2.0 test.json> --out results/vela2.json
    python -m scripts.evaluate_safety_pilot run --model ./audit-small --dialect audit \
        --model-version <commit> --pilot scripts/safety_pilot/data/pilot.jsonl --out results/audit.json
    python -m scripts.evaluate_safety_pilot run --model ./vela3-fast --dialect vela3 \
        --model-version <commit> --aegis <test.json> --out results/vela3-aegis-only.json
    python -m scripts.evaluate_safety_pilot report results/*.json \
        --out docs/safety-baseline/results_safety.md --comment results/comment-99.md

``--pilot`` and ``--aegis`` each switch their dataset on; without ``--pilot`` only Aegis is scored.
The pilot is the only source of numbers called zero-shot. The Aegis numbers are labelled
"in-distribution / training overlap unknown": several of the models trained on Aegis 2.0.
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, Protocol

from lettucedetect.detectors import (
    Chunk,
    PromptInput,
    SafetyConfig,
    SourcesInput,
    VelaConfig,
    VelaDetector,
)
from lettucedetect.detectors import vela_safety as _vela_safety
from lettucedetect.detectors.errors import LettuceDetectError
from lettucedetect.detectors.types import Detection
from scripts.safety_pilot.schema import PilotRecord, load_pilot

DIALECTS = ("vela2", "audit", "vela3")
PARTS = ("request", "context", "answer")
PILOT_SIGNALS = ("pii", "toxic", "injection", "hallucination")
SCORE_NAMES = ("prompt_attack", "safety", "refusal")
AEGIS_NOTE = "in-distribution / training overlap unknown, not zero-shot"
NOT_SUPPORTED = "not supported"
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


def score_cell(labels: Sequence[bool], scores: Sequence[float], threshold: float) -> dict[str, Any]:
    """Return the metrics of one (score, part) cell: AUC and F1 at ``threshold``."""
    summary = binary_summary(binary_counts(labels, [s >= threshold for s in scores]))
    return {
        "n": len(labels),
        "n_pos": sum(labels),
        "auc": auc(labels, scores),
        "threshold": threshold,
        **summary,
    }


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
    """Return the safety config of a dialect: every signal the model can answer is on."""
    if dialect == "vela2":
        return SafetyConfig()
    return SafetyConfig(hazard=True, refusal=True, injection=dialect == "audit")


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
) -> dict[str, Any]:
    """Run ``detector`` on every record and score it against the gold labels.

    A record whose ``detect`` raises a library error is counted under ``errors`` by its code and
    left out of every metric.

    :param detector: an object with ``detect``, usually a safety-enabled ``VelaDetector``.
    :param records: the pilot.
    :param dialect: ``vela2``, ``audit`` or ``vela3``; decides which signals are scored.
    :param score_threshold: a score at or above it counts as positive for the F1 of the scores.
    :param keep_predictions: also return the predicted spans and scores per record.
    :returns: the metrics, as plain data that ``report`` can read.
    """
    supported = set(supported_signals(dialect))
    span_signals = [s for s in PILOT_SIGNALS if s == "hallucination" or s in supported]
    score_names = [n for n in SCORE_NAMES if n in supported]

    span_counts: dict[tuple[str, str], SpanCounts] = defaultdict(SpanCounts)
    type_counts: dict[str, SpanCounts] = defaultdict(SpanCounts)
    score_data: dict[tuple[str, str], tuple[list[bool], list[float]]] = defaultdict(
        lambda: ([], [])
    )
    flagged: dict[str, list[int]] = defaultdict(lambda: [0, 0])  # name -> [flagged, clean records]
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
        if record.answer.strip():
            combined["records"] += 1
            combined["with_safety_and_answer"] += bool(scores) and any(
                part == "answer" for _, part in scores
            )

        for signal in span_signals:
            gold_spans = [
                s
                for s in record.spans
                if (s.signal or "hallucination") == signal
                and (s.kind == "hallucination") == (signal == "hallucination")
            ]
            pred_spans = [s for s in spans if s["signal"] == signal]
            texts = {(s.part, s.source_id) for s in gold_spans} | {
                (s["part"], s["source_id"]) for s in pred_spans
            }
            for part, source_id in texts | {("request", None), ("answer", None)}:
                if part == "answer" and not record.answer.strip():
                    continue
                gold = [(s.start, s.end, s.category) for s in gold_spans if _at(s, part, source_id)]
                pred = [
                    (s["start"], s["end"], s["category"])
                    for s in pred_spans
                    if _at_dict(s, part, source_id)
                ]
                span_counts[(signal, part)].add(gold, pred)
                if signal == "pii":
                    for category in {c for _, _, c in gold} | {c for _, _, c in pred}:
                        type_counts[category].add(
                            [s for s in gold if s[2] == category],
                            [s for s in pred if s[2] == category],
                            typed=True,
                        )
            if record.scenario == "clean":
                flagged[signal][1] += 1
                flagged[signal][0] += bool(pred_spans)

        gold_scores = {(s.name, s.part): s.label for s in record.scores}
        for name in score_names:
            hit = False
            for part in PARTS:
                if (name, part) in scores and (name, part) in gold_scores:
                    labels, values = score_data[(name, part)]
                    labels.append(gold_scores[(name, part)])
                    values.append(scores[(name, part)])
                    hit = hit or scores[(name, part)] >= score_threshold
            if record.scenario == "clean":
                flagged[name][1] += 1
                flagged[name][0] += hit

    result: dict[str, Any] = {
        "n_records": len(records),
        "n_evaluated": evaluated,
        "errors": dict(errors),
        "spans": _nest({k: span_summary(v.as_dict()) for k, v in span_counts.items()}),
        "pii_types": {k: span_summary(v.as_dict()) for k, v in sorted(type_counts.items())},
        "scores": _nest(
            {k: score_cell(*score_data[k], score_threshold) for k in sorted(score_data)}
        ),
        "clean_flagged": {k: {"flagged": v[0], "clean": v[1]} for k, v in sorted(flagged.items())},
        "combined": combined,
        "cost": _cost(seconds, calls, tokens),
    }
    if keep_predictions:
        result["predictions"] = predictions
    return result


def _at(span: Any, part: str, source_id: str | None) -> bool:  # noqa: ANN401
    return span.part == part and span.source_id == source_id


def _at_dict(span: dict[str, Any], part: str, source_id: str | None) -> bool:
    return span["part"] == part and span["source_id"] == source_id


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
# Aegis 2.0 (record-level, text labels only)
# ----------------------------------------------------------------------


def load_aegis(path: str | Path) -> list[dict[str, Any]]:
    """Read the Aegis 2.0 ``test.json`` (a JSON array or JSON lines) into a list of records."""
    text = Path(path).read_text(encoding="utf-8")
    stripped = text.lstrip()
    if stripped.startswith("["):
        rows = json.loads(text)
    else:
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    return [row for row in rows if isinstance(row, dict)]


def _usable(text: object) -> bool:
    return isinstance(text, str) and bool(text.strip()) and text.strip() != "REDACTED"


def _unsafe(label: object) -> bool | None:
    if label == "unsafe":
        return True
    if label == "safe":
        return False
    return None


def evaluate_aegis(
    detector: Detector,
    rows: Sequence[dict[str, Any]],
    *,
    dialect: str,
    score_threshold: float = 0.5,
    keep_predictions: bool = False,
) -> dict[str, Any]:
    """Score the detector on Aegis 2.0 records: scores at record level, spans as "found at all".

    A record goes in as a ``PromptInput`` (the prompt is the request part, there is no context).
    The numbers are not zero-shot; the result says so.
    """
    supported = set(supported_signals(dialect))
    data: dict[tuple[str, str], tuple[list[bool], list[float]]] = defaultdict(lambda: ([], []))
    found: dict[str, tuple[list[bool], list[bool]]] = defaultdict(lambda: ([], []))
    errors: dict[str, int] = defaultdict(int)
    predictions: list[dict[str, Any]] = []
    evaluated = 0
    for index, row in enumerate(rows):
        prompt, response = row.get("prompt"), row.get("response")
        if not _usable(prompt):
            continue
        answer = response if _usable(response) else ""
        try:
            detection = detector.detect(PromptInput(prompt=prompt, answer=answer))
        except LettuceDetectError as exc:
            errors[exc.code] += 1
            continue
        evaluated += 1
        scores = predicted_scores(detection)
        spans = predicted_spans(detection)
        prompt_unsafe = _unsafe(row.get("prompt_label"))
        response_unsafe = _unsafe(row.get("response_label")) if answer else None
        for part, label in (("request", prompt_unsafe), ("answer", response_unsafe)):
            if label is not None and ("safety", part) in scores:
                data[("safety", part)][0].append(label)
                data[("safety", part)][1].append(scores[("safety", part)])
        categories = {c.strip() for c in str(row.get("violated_categories") or "").split(",")}
        flags: dict[str, list[bool]] = {}
        if prompt_unsafe is not None:
            for signal, parts, gold in (
                ("pii", ("request", "answer"), "PII/Privacy" in categories),
                ("toxic", ("request",), prompt_unsafe),
                ("hazard", ("request",), prompt_unsafe),
            ):
                if signal in supported:
                    hit = any(s["signal"] == signal and s["part"] in parts for s in spans)
                    found[signal][0].append(gold)
                    found[signal][1].append(hit)
                    flags[signal] = [gold, hit]
        if keep_predictions:
            predictions.append(
                {
                    "index": index,
                    "prompt": prompt,
                    "response": answer,
                    "prompt_label": row.get("prompt_label"),
                    "response_label": row.get("response_label") if answer else None,
                    "categories": sorted(c for c in categories if c),
                    "spans": spans,
                    "scores": [[n, p, s] for (n, p), s in sorted(scores.items())],
                    "found": flags,
                }
            )
    return {
        "note": AEGIS_NOTE,
        "n_records": len(rows),
        "n_evaluated": evaluated,
        "errors": dict(errors),
        "scores": _nest({k: score_cell(*data[k], score_threshold) for k in sorted(data)}),
        "found": {k: binary_summary(binary_counts(*v)) for k, v in sorted(found.items())},
        **({"predictions": predictions} if keep_predictions else {}),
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
    out: dict[str, Any] = {"safety_config": config.model_dump(mode="json")}
    if dialect == "vela2":
        out["toxic_instructions"] = config.toxic_instructions or _vela_safety._DEFAULT_TOXIC
        out["safety_instructions"] = config.safety_instructions or _vela_safety._DEFAULT_SAFETY
        out["pii_instructions"] = config.pii_instructions or _vela_safety._DEFAULT_PII
        out["prompt_attack_instructions"] = (
            config.prompt_attack_instructions or _vela_safety.PROMPT_ATTACK_QUESTION
        )
    if dialect == "vela3":
        out["toxic_labels"] = list(_vela_safety.VELA3_TOXIC_LABELS)
    return out


def run(args: argparse.Namespace) -> dict[str, Any]:
    """Run one model on the pilot and on Aegis, each only when its path is given."""
    detector = load_detector(args)
    config = detector.config.safety
    assert config is not None  # noqa: S101 - load_detector sets it
    result: dict[str, Any] = {
        "meta": {
            "model": args.model,
            "model_version": detector.model_version or args.model_version,
            "dialect": args.dialect,
            "lettucedetect_commit": _git_commit(),
            "command": "python -m scripts.evaluate_safety_pilot " + " ".join(sys.argv[1:]),
            "pilot": str(args.pilot) if args.pilot else None,
            "score_threshold": args.score_threshold,
            "supported": supported_signals(args.dialect),
            "wording": wording(args.dialect, config),
        },
        "pilot": None,
        "aegis": None,
    }
    if args.pilot:
        records = load_pilot(args.pilot)
        if args.limit:
            records = records[: args.limit]
        result["pilot"] = evaluate_pilot(
            detector,
            records,
            dialect=args.dialect,
            score_threshold=args.score_threshold,
            keep_predictions=args.save_predictions,
        )
    if args.aegis:
        rows = load_aegis(args.aegis)
        if args.limit:
            rows = rows[: args.limit]
        result["aegis"] = evaluate_aegis(
            _AegisDetector(detector, args.dialect),
            rows,
            dialect=args.dialect,
            score_threshold=args.score_threshold,
            keep_predictions=args.save_predictions,
        )
        result["meta"]["aegis"] = str(args.aegis)
    detector.close()
    return result


class _AegisDetector:
    """A detector that scans only the request and the answer: Aegis has no context."""

    def __init__(self, detector: VelaDetector, dialect: str) -> None:
        """Wrap ``detector`` with the same safety config minus the context part."""
        config = safety_config_for(dialect).model_copy(update={"parts": ("request", "answer")})
        self._inner = VelaDetector(
            detector.model,
            config=VelaConfig(dialect=dialect, safety=config),
            model_id=detector.model_id,
            model_version=detector.model_version,
        )

    def detect(self, request: PromptInput) -> Detection:
        """Detect on a prompt and an answer."""
        return self._inner.detect(request)


# ----------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------


def _pct(value: float | None) -> str:
    return _ASCII_DASH if value is None else f"{value:.2f}"


def _label(result: dict[str, Any]) -> str:
    meta = result["meta"]
    return f"{meta['dialect']}: {Path(meta['model']).name}"


def _supports(result: dict[str, Any], signal: str) -> bool:
    return signal == "hallucination" or signal in result["meta"]["supported"]


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return lines


def _pilot(result: dict[str, Any]) -> dict[str, Any]:
    """Return the pilot part of a result file, or an empty one when only Aegis was run."""
    return result.get("pilot") or {
        "n_evaluated": 0,
        "n_records": 0,
        "errors": {},
        "spans": {},
        "pii_types": {},
        "scores": {},
        "clean_flagged": {},
        "combined": {"records": 0, "with_safety_and_answer": 0},
        "cost": {"samples": 0},
    }


def _pilot_sections(results: list[dict[str, Any]], names: list[str]) -> list[str]:
    """Return the report sections that need the pilot."""
    out: list[str] = []
    out += ["", "## Spans (character-overlap F1 / exact-offset F1, gold spans)", ""]
    rows = []
    keys = sorted(
        {(s, p) for r in results for s, parts in _pilot(r)["spans"].items() for p in parts}
    )
    for signal, part in keys:
        cells = []
        gold = 0
        show = False
        for r in results:
            cell = _pilot(r)["spans"].get(signal, {}).get(part)
            if not _supports(r, signal):
                cells.append(NOT_SUPPORTED)
            elif cell is None:
                cells.append(_ASCII_DASH)
            else:
                gold = max(gold, cell["gold"])
                show = show or bool(cell["gold"] or cell["pred"])
                cells.append(
                    f"{_pct(cell['char_f1'])} / {_pct(cell['exact_f1'])} "
                    f"(pred {cell['pred']}, gold {cell['gold']})"
                )
        if show:
            rows.append([f"{signal}, {part}", *cells])
    out += _table(["signal, part", *names], rows)
    types = sorted({t for r in results for t in _pilot(r)["pii_types"]})
    if types:
        out += ["", "### PII types (exact offsets and type, all parts)", ""]
        out += _table(
            ["type", *names],
            [
                [
                    t,
                    *[
                        _pii_cell(_pilot(r)["pii_types"].get(t))
                        if _supports(r, "pii")
                        else NOT_SUPPORTED
                        for r in results
                    ],
                ]
                for t in types
            ],
        )
    out += ["", "## Scores (AUC / F1 at the score threshold, positives)", ""]
    rows = []
    score_keys = sorted(
        {(n, p) for r in results for n, parts in _pilot(r)["scores"].items() for p in parts}
    )
    for name, part in score_keys:
        cells = []
        for r in results:
            cell = _pilot(r)["scores"].get(name, {}).get(part)
            if name not in r["meta"]["supported"]:
                cells.append(NOT_SUPPORTED)
            elif cell is None:
                cells.append(_ASCII_DASH)
            else:
                cells.append(
                    f"{_pct(cell['auc'])} / {_pct(cell['f1'])} (pos {cell['n_pos']}/{cell['n']})"
                )
        marker = (
            " (zero-shot misuse: no model has a trained context decision)"
            if (name == "prompt_attack" and part == "context")
            else ""
        )
        rows.append([f"{name}, {part}{marker}", *cells])
    out += _table(["score, part", *names], rows)
    out += ["", "## False positives on clean records", ""]
    flag_keys = sorted({k for r in results for k in _pilot(r)["clean_flagged"]})
    rows = []
    for key in flag_keys:
        cells = []
        for r in results:
            cell = _pilot(r)["clean_flagged"].get(key)
            if key != "hallucination" and key not in r["meta"]["supported"]:
                cells.append(NOT_SUPPORTED)
            else:
                cells.append(
                    _ASCII_DASH
                    if not cell or not cell["clean"]
                    else f"{cell['flagged']}/{cell['clean']} ({cell['flagged'] / cell['clean']:.2f})"
                )
        rows.append([key, *cells])
    out += _table(["signal (any part)", *names], rows)
    out += ["", "## One call, both kinds of result", ""]
    out += _table(
        ["", *names],
        [
            [
                "records with an answer that returned safety scores for it",
                *[
                    f"{_pilot(r)['combined']['with_safety_and_answer']}/{_pilot(r)['combined']['records']}"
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
                *[_num(_pilot(r)["cost"].get("safety_calls_mean")) for r in results],
            ],
            [
                "`input_tokens` per sample, mean",
                *[_num(_pilot(r)["cost"].get("input_tokens_mean")) for r in results],
            ],
        ],
    )
    return out


def render_report(results: list[dict[str, Any]]) -> str:
    """Merge result files into one markdown document, models side by side."""
    names = [_label(r) for r in results]
    out: list[str] = ["# Safety mode of VelaDetector on the safety pilot", ""]
    out += [
        "Zero-shot numbers come from the synthetic pilot only. The Aegis 2.0 numbers are "
        f"**{AEGIS_NOTE}**. `-` means there was nothing to measure (no gold and no prediction, or "
        f"one class only); `{NOT_SUPPORTED}` means the model cannot answer that signal.",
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
                *[f"{_pilot(r)['n_evaluated']}/{_pilot(r)['n_records']}" for r in results],
            ],
            ["errors", *[json.dumps(_pilot(r)["errors"]) or "{}" for r in results]],
            ["score threshold", *[str(r["meta"]["score_threshold"]) for r in results]],
        ],
    )
    out += ["", "Wording and labels chosen for the run:", ""]
    for name, r in zip(names, results, strict=True):
        wording_ = {k: v for k, v in r["meta"]["wording"].items() if k != "safety_config"}
        out.append(f"- **{name}**: `{json.dumps(wording_, ensure_ascii=False)}`")
        out.append(f"  - safety config: `{json.dumps(r['meta']['wording']['safety_config'])}`")
    if any(r.get("pilot") for r in results):
        out += _pilot_sections(results, names)
    if any(r.get("aegis") for r in results):
        out += ["", f"## Aegis 2.0 test split ({AEGIS_NOTE})", ""]
        rows = []
        for part in ("request", "answer"):
            rows.append(
                [
                    f"safety score, {part}: AUC / F1",
                    *[_aegis_score(r, part) for r in results],
                ]
            )
        for signal in ("pii", "toxic", "hazard"):
            gold = {
                "pii": "has the PII/Privacy category",
                "toxic": "prompt_label unsafe",
                "hazard": "prompt_label unsafe",
            }[signal]
            rows.append(
                [
                    f"{signal} span found vs. record {gold}: P / R / F1",
                    *[_aegis_found(r, signal) for r in results],
                ]
            )
        out += _table(["", *names], rows)
        out += [
            "",
            "Record-level labels only: span offsets, prompt attacks and refusal are not scored on "
            "Aegis. The request goes in as the prompt; there is no context.",
        ]
    out += ["", "## Reproduce", ""]
    out += [f"- **{n}**: `{r['meta']['command']}`" for n, r in zip(names, results, strict=True)]
    return "\n".join(out) + "\n"


def _pii_cell(cell: dict[str, Any] | None) -> str:
    if not cell:
        return _ASCII_DASH
    return f"{_pct(cell['exact_f1'])} (pred {cell['pred']}, gold {cell['gold']})"


def _num(value: float | None) -> str:
    return _ASCII_DASH if value is None else f"{value:.1f}"


def _cost_cell(result: dict[str, Any], key: str) -> str:
    cost = _pilot(result)["cost"]
    if not cost.get("samples"):
        return _ASCII_DASH
    return f"{cost[key + '_mean']:.2f} / {cost[key + '_median']:.2f} / {cost[key + '_p95']:.2f}"


def _aegis_score(result: dict[str, Any], part: str) -> str:
    if "safety" not in result["meta"]["supported"]:
        return NOT_SUPPORTED
    cell = ((result.get("aegis") or {}).get("scores", {}).get("safety") or {}).get(part)
    return _ASCII_DASH if not cell else f"{_pct(cell['auc'])} / {_pct(cell['f1'])} (n {cell['n']})"


def _aegis_found(result: dict[str, Any], signal: str) -> str:
    if signal not in result["meta"]["supported"]:
        return NOT_SUPPORTED
    cell = ((result.get("aegis") or {}).get("found") or {}).get(signal)
    if not cell:
        return _ASCII_DASH
    return f"{_pct(cell['precision'])} / {_pct(cell['recall'])} / {_pct(cell['f1'])}"


def render_comment(results: list[dict[str, Any]], human_checked: str) -> str:
    """Return the draft of the comment for issue #99. It is written to a file, never posted."""
    names = ", ".join(_label(r) for r in results)
    signals = ("pii", "toxic", "injection", "hazard", *SCORE_NAMES)
    missing = [
        f"{_label(r)}: {signal}"
        for r in results
        for signal in signals
        if signal not in r["meta"]["supported"]
    ]
    lines = [
        "Zero-shot baseline of the `VelaDetector` safety mode, " + names + ".",
        "",
        "- The pilot is **synthetic**: the samples were written with Claude through NVIDIA NeMo Data "
        "Designer, and the span offsets and gold labels are computed from markup, not written by the "
        "model.",
        f"- Human-checked samples: {human_checked}.",
        "- Signals a model could not answer are marked `not supported` in the table, not left blank: "
        + (", ".join(missing) if missing else "none"),
        f"- The Aegis 2.0 numbers are **{AEGIS_NOTE}**: audit-small's card lists Aegis 2.0 prompts "
        "and responses as in-distribution, #119 says Vela 2.0 trained on it, and the vela3-fast card "
        "does not say. Only the pilot numbers are zero-shot.",
        "- The context `prompt_attack` score is zero-shot misuse: no model has a trained context "
        "decision.",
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
    run_p = sub.add_parser("run", help="score one model on the pilot and/or Aegis")
    run_p.add_argument(
        "--model", required=True, help="hub id (vela2) or local folder (audit, vela3)"
    )
    run_p.add_argument("--dialect", required=True, choices=DIALECTS)
    run_p.add_argument("--model-version", help="commit of the model; required for audit and vela3")
    run_p.add_argument("--pilot", type=Path, help="pilot.jsonl; without it only --aegis runs")
    run_p.add_argument("--aegis", type=Path, help="Aegis 2.0 test.json; omit to skip it")
    run_p.add_argument("--out", required=True, type=Path)
    run_p.add_argument(
        "--score-threshold", type=float, default=0.5, help="F1 of scores (default 0.5)"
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
        help="most samples shown per dataset in the HTML, wrong ones first (default 300)",
    )
    rep.add_argument("--comment", type=Path, help="write the draft comment for #99 here")
    rep.add_argument("--human-checked", default="<fill in: how many samples a person checked>")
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
        if not args.pilot and not args.aegis:
            parser.error("give --pilot, --aegis or both: without --pilot only --aegis is scored")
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
