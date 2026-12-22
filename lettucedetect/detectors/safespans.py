"""Detector backed by a safespans token classifier: safety spans chosen by a task line."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, ClassVar

import torch
import transformers
from packaging.version import Version
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from transformers import AutoModelForTokenClassification, AutoTokenizer
from transformers.utils import cached_file

from lettucedetect.detectors._loading import (
    _invalid_output_error,
    _resolved_commit,
    _state_without_lock,
    _tokenizer_lock,
    config_error,
    invalid_option,
    log_model_loaded,
    model_load_error,
    place_model,
)
from lettucedetect.detectors.base import BaseDetector
from lettucedetect.detectors.errors import ConfigurationError, InvalidInputError, LettuceDetectError
from lettucedetect.detectors.types import (
    BatchResult,
    DetectedSpan,
    Detection,
    DetectRequest,
    Part,
    ResultWarning,
    Signal,
    SourcesInput,
    Usage,
)
from lettucedetect.detectors.vela_dialects import Scan, Support, _CellSets

logger = logging.getLogger(__name__)

__all__ = ["TASK_LINES", "SafeSpansConfig", "SafeSpansDetector", "SafeSpansMatrix"]

# The task lines of the model card, by task, exactly as ``inference.py`` holds them. The model was
# trained with these; they are not an option. R and A_indirect end in the context's label, and the
# context (the user prompt, or the user request) follows it.
TASK_LINES: Mapping[str, str] = MappingProxyType(
    {
        "P": "Task: mark the spans of this user prompt that violate the safety policy.",
        "R": (
            "Task: mark the spans of this assistant response that violate the safety policy.\n"
            "User prompt: "
        ),
        "A": "Task: mark the injected or jailbreak instructions in this text.",
        "A_indirect": (
            "Task: mark the injected instructions in this tool output or document.\nUser request: "
        ),
    }
)

# The task that answers each trained cell, by (signal, part). Its threshold in ``thresholds.json``
# is the key before the underscore.
_TRAINED_TASKS: dict[tuple[Signal, Part], str] = {
    ("toxic", "request"): "P",
    ("toxic", "answer"): "R",
    ("attack", "request"): "A",
    ("attack", "source"): "A_indirect",
}
# The untrained cells: the model accepts them, but was never trained or evaluated on them. Each is
# asked with the task of its signal on another part, and reads that task's threshold.
_UNTRAINED_TASKS: dict[tuple[Signal, Part], str] = {
    ("toxic", "source"): "P",
    ("attack", "answer"): "A",
}
_TASK_OF: dict[tuple[Signal, Part], str] = {**_TRAINED_TASKS, **_UNTRAINED_TASKS}
# The tasks whose line ends in a context label, which the request follows.
_CONTEXT_TASKS = frozenset({"R", "A_indirect"})

_PART_ORDER: tuple[Part, ...] = ("request", "answer", "source")
_DEFAULT_PARTS: dict[Signal, tuple[Part, ...]] = {
    "toxic": ("request", "answer"),
    "attack": ("request",),
}
_THRESHOLD_SIGNALS: tuple[Signal, ...] = ("toxic", "attack")
_MIN_TRANSFORMERS = "5"
_EXTRA_HINT = "pip install 'lettucedetect[safespans]'"


class SafeSpansMatrix(_CellSets):
    """The support matrix of the safespans models; the same for every size.

    The tasks of the card map onto cells: P is toxic over the request, R toxic over the answer,
    A attack over the request, and A indirect attack over each source chunk. Two cells are
    untrained: toxic over each source chunk is task P on the chunk, and attack over the answer
    the direct task A on the answer; the model accepts them but was never trained or evaluated on
    them. The model has no hallucination, personal-data or request-score output, so those cells
    are unsupported.
    """

    name = "safespans"
    _SUPPORTED: ClassVar[frozenset[tuple[Signal, Part]]] = frozenset(_TRAINED_TASKS)
    _UNTRAINED: ClassVar[frozenset[tuple[Signal, Part]]] = frozenset(_UNTRAINED_TASKS)
    _SCORES: ClassVar[frozenset[tuple[Signal, Part]]] = frozenset()
    _UNTRAINED_SCORES: ClassVar[frozenset[tuple[Signal, Part]]] = frozenset()


MATRIX = SafeSpansMatrix()


class SafeSpansConfig(BaseModel):
    """Options of a :class:`SafeSpansDetector`.

    The names and meanings follow :class:`VelaConfig`, so a config moves between the two easily.
    An invalid option raises :class:`ConfigurationError` with the code ``invalid_config`` and
    ``param`` set to the option.

    :param signals: what to ask, in the order the spans come back: ``toxic`` and ``attack`` by
        default. ``hallucination``, ``pii`` and ``unsafe`` are not outputs of the model and are
        rejected when the detector is built.
    :param parts: the parts of the request a signal scans, by signal. Unset, toxic scans the
        request (the question of a :class:`SourcesInput`, the prompt of a :class:`PromptInput`)
        and the answer, whichever the request has; attack scans the request. The sources are
        scanned only when asked (``{"attack": ("request", "source")}``), each chunk on its own.
    :param toxic_threshold: the score (``1 - p(O)``) above which a token is part of a toxic span:
        one float for every part, or a ``{part: float}`` mapping. A part it does not set uses the
        model's ``thresholds.json``. ``min_score`` of ``detect`` filters on top of it.
    :param attack_threshold: the same for attack spans (the card's task A).
    :param allow_untrained: accept a signal on a part the model was not trained for; such a result
        carries an ``untrained_part`` warning naming the signal and the part. The untrained cells
        are toxic over the sources (task P on each chunk) and attack over the answer (task A on
        the answer); each uses its task's threshold unless ``<signal>_threshold`` sets one.
    :param max_length: the token budget of one pass, task line, context and text together (the
        training length by default). A context that does not fit is cut, with an
        ``input_truncated`` warning; a text that does not fit with its task line raises
        ``InvalidInputError`` (``input_too_long``).
    :param batch_size: how many passes go through the model in one padded batch; ``detect_batch``
        fills the batches with the passes of all its requests.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    signals: tuple[Signal, ...] = Field(default=("toxic", "attack"), min_length=1)
    parts: dict[Signal, tuple[Part, ...]] = Field(default_factory=dict)
    toxic_threshold: float | dict[Part, float] | None = None
    attack_threshold: float | dict[Part, float] | None = None
    allow_untrained: bool = False
    max_length: int = Field(default=8192, gt=0)
    batch_size: int = Field(default=8, gt=0)

    @model_validator(mode="wrap")
    @classmethod
    def _raise_configuration_error(cls, data: Any, handler: Any) -> SafeSpansConfig:  # noqa: ANN401
        try:
            config = handler(data)
        except ValidationError as exc:
            raise config_error(exc, "SafeSpansConfig") from exc
        _check_options(config)
        return config

    def scans(self) -> list[Scan]:
        """Return what the config asks, in order: signals as listed, parts in request order.

        Every scan is of spans. Only toxic and attack have default parts: another signal is
        refused when the detector is built, before its scans are asked.
        """
        scans = []
        for signal in self.signals:
            parts = self.parts[signal] if signal in self.parts else _DEFAULT_PARTS[signal]
            scans.extend(
                Scan(signal, part, "span") for part in sorted(parts, key=_PART_ORDER.index)
            )
        return scans


def _check_options(config: SafeSpansConfig) -> None:
    """Reject options that contradict each other or the signals asked."""
    if len(set(config.signals)) != len(config.signals):
        raise invalid_option("SafeSpansConfig.signals must not list a signal twice.", "signals")
    for signal, parts in config.parts.items():
        if signal not in config.signals:
            raise invalid_option(
                f"SafeSpansConfig.parts names {signal!r}, which is not in signals.", "parts"
            )
        if not parts or len(set(parts)) != len(parts):
            raise invalid_option(
                f"SafeSpansConfig.parts[{signal!r}] must list each part once, at least one.",
                "parts",
            )
    for signal in _THRESHOLD_SIGNALS:
        _check_threshold(config, signal)


def _check_threshold(config: SafeSpansConfig, signal: Signal) -> None:
    """Reject a ``<signal>_threshold`` out of [0, 1], for a signal not asked or a part not scanned."""
    param = f"{signal}_threshold"
    threshold = getattr(config, param)
    if threshold is None:
        return
    if signal not in config.signals:
        raise invalid_option(
            f"SafeSpansConfig.{param} is set but {signal!r} is not in signals.", param
        )
    values = threshold.values() if isinstance(threshold, dict) else [threshold]
    if not all(0.0 <= value <= 1.0 for value in values):
        raise invalid_option(f"SafeSpansConfig.{param} must be in [0, 1].", param)
    if isinstance(threshold, dict):
        scanned = set(config.parts.get(signal, _DEFAULT_PARTS[signal]))
        for part in threshold:
            if part not in scanned:
                raise invalid_option(
                    f"SafeSpansConfig.{param} sets the {part}, which {signal} does not scan.",
                    param,
                )


def _classify(config: SafeSpansConfig) -> list[ResultWarning]:
    """Check the config against the support matrix; return the warnings every result carries.

    :raises ConfigurationError: (``unsupported_signal``) the model cannot give a signal over a
        part; (``untrained_part``) it can, but was not trained for it and ``allow_untrained`` is
        not set.
    """
    for signal in config.signals:
        if signal not in _DEFAULT_PARTS:
            raise ConfigurationError(
                f"The safespans models cannot give {signal}; see the support matrix in the "
                "documentation.",
                code="unsupported_signal",
                param="signals",
            )
    warnings = []
    for scan in config.scans():
        state: Support = MATRIX.support(scan)
        what = f"{scan.signal} as {scan.granularity} over the {scan.part}"
        if state == "unsupported":
            raise ConfigurationError(
                f"The safespans models cannot give {what}; see the support matrix in the "
                "documentation.",
                code="unsupported_signal",
                param="signals",
            )
        if state == "untrained":
            if not config.allow_untrained:
                raise ConfigurationError(
                    f"The safespans models were not trained for {what}. Set "
                    "allow_untrained=True to accept an unvalidated result.",
                    code="untrained_part",
                    param="allow_untrained",
                )
            warnings.append(
                ResultWarning(
                    code="untrained_part",
                    message=(
                        f"The model was not trained for {scan.signal} over the {scan.part}; "
                        "read its result as zero-shot."
                    ),
                )
            )
    return warnings


def _threshold_key(task: str) -> str:
    return task.split("_")[0]


def _thresholds(
    config: SafeSpansConfig, model_thresholds: Mapping[str, float]
) -> dict[Scan, float]:
    """Return the threshold of each scan: the config's, else the model's for the scan's task."""
    chosen = {}
    for scan in config.scans():
        given = getattr(config, f"{scan.signal}_threshold", None)
        if isinstance(given, dict):
            given = given.get(scan.part)
        if given is None:
            key = _threshold_key(_TASK_OF[(scan.signal, scan.part)])
            if key not in model_thresholds:
                raise ConfigurationError(
                    f"The model's thresholds.json has no threshold for task {key}; check the "
                    f"model, or set SafeSpansConfig.{scan.signal}_threshold.",
                    code="model_load_failed",
                    param="thresholds",
                )
            given = model_thresholds[key]
        chosen[scan] = float(given)
    return chosen


@dataclass(frozen=True)
class _Segment:
    """One pass of the model: a task line, the context after it, and the text it labels.

    The model reads the pair ``(task line + context, text)`` and labels only the text. The context
    (the user prompt of task R, the user request of an indirect injection) is the part that is cut
    when the pass does not fit; the task line and the text never are.
    """

    scan: Scan
    task: str
    text: str
    context: str | None = None
    source_id: str | None = None

    @property
    def task_line(self) -> str:
        """The card's task line of the segment's task."""
        return TASK_LINES[self.task]


@dataclass(frozen=True)
class _Prepared:
    """A segment ready to run: the first sequence as it fits, and its length in tokens."""

    segment: _Segment
    first: str
    tokens: int
    truncated: bool


_Decoded = list[tuple[int, int, float, str]]


def _request_text(request: DetectRequest) -> str | None:
    """Return the request part: the question of a sources request, the prompt of a prompt one."""
    text = request.question if isinstance(request, SourcesInput) else request.prompt
    return text if text and text.strip() else None


def _segments(request: DetectRequest, scans: list[Scan]) -> list[_Segment]:
    """Return the passes a request needs; a part with no text is skipped.

    The answer is task R: its task line ends in "User prompt: ", which the request follows, or
    nothing when the request has none. Each source chunk is one pass of task A indirect, in the
    order given, with the request after its "User request: " in the same way. An untrained cell
    runs a task with no context label (P on a chunk, A on the answer), so the text follows the
    bare task line.
    """
    prompt = _request_text(request)
    answer = request.answer if request.answer and request.answer.strip() else None
    segments = []
    for scan in scans:
        task = _TASK_OF[(scan.signal, scan.part)]
        context = (prompt or "") if task in _CONTEXT_TASKS else None
        if scan.part == "request" and prompt is not None:
            segments.append(_Segment(scan, task, prompt))
        elif scan.part == "answer" and answer is not None:
            segments.append(_Segment(scan, task, answer, context=context))
        elif scan.part == "source" and isinstance(request, SourcesInput):
            segments.extend(
                _Segment(scan, task, chunk.text, context=context, source_id=chunk.id)
                for chunk in request.sources
                if chunk.text.strip()
            )
    return segments


def _decode(
    probabilities: torch.Tensor,
    offsets: list[tuple[int, int]],
    sequence_ids: list[int | None],
    text: str,
    threshold: float,
    labels: list[str],
) -> _Decoded:
    """Turn the label probabilities of one pass into character spans, as the card's ``inference.py``.

    Only the tokens of the labelled text (the second segment) are read. A token's score is
    ``1 - p(O)``; a run of tokens above the threshold is one span, trimmed of whitespace. The
    category is the label with the largest summed probability over the run's tokens, and the
    score the highest token score of the run.

    :returns: ``(start, end, score, category)`` of each span, in text order.
    """
    runs: list[tuple[int, int, list[int]]] = []
    current: tuple[int, int, list[int]] | None = None
    for index, (sequence, (start, end)) in enumerate(zip(sequence_ids, offsets, strict=True)):
        if sequence != 1 or start == end:
            continue
        if 1 - float(probabilities[index, 0]) > threshold:
            current = (
                (start, end, [index])
                if current is None
                else (
                    current[0],
                    end,
                    [*current[2], index],
                )
            )
        elif current is not None:
            runs.append(current)
            current = None
    if current is not None:
        runs.append(current)
    spans = []
    for start, end, tokens in runs:
        while start < end and text[start].isspace():
            start += 1
        while end > start and text[end - 1].isspace():
            end -= 1
        if start < end:
            category = labels[1 + int(probabilities[tokens, 1:].sum(0).argmax())]
            score = max(1 - float(probabilities[k, 0]) for k in tokens)
            spans.append((start, end, min(max(score, 0.0), 1.0), category))
    return spans


def _missing_dependency(what: str) -> ConfigurationError:
    return ConfigurationError(
        f"The safespans models need {what}. Install the runtime with: {_EXTRA_HINT}",
        code="missing_dependency",
    )


def _transformers_version() -> str:
    """Return the installed transformers version."""
    return transformers.__version__


def _read_thresholds(path: str) -> dict[str, float]:
    """Read ``thresholds.json``: a JSON object of task to threshold in ``[0, 1]``.

    :raises ValueError: the file is not such an object.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not all(
        isinstance(v, int | float) and not isinstance(v, bool) and 0.0 <= v <= 1.0
        for v in data.values()
    ):
        raise ValueError("thresholds.json is not an object of thresholds in [0, 1]")
    return {str(k): float(v) for k, v in data.items()}


class SafeSpansDetector(BaseDetector):
    """Mark safety spans with a safespans token classifier the caller already holds.

    The model reads a pair ``(task line, text)``: the task line of the model card says which job
    to do, and only the text is labelled. Toxic spans of the request are the card's task P, those
    of the answer its task R, with the request as the user prompt; attack spans of the request are
    its task A. Each span has ``signal`` (from the task that was run), ``part`` and the model's
    label as ``category`` (``S1`` to ``S14``, ``OTHER`` or ``ATTACK``, as given, even an attack
    span labelled with an S-code), and its ``score`` is the highest ``1 - p(O)`` of its tokens. A
    part with no text is skipped, without an error or a warning; an answer is never required.
    Spans come in signal order (as in ``signals``), then part (request, answer), then ``start``.
    Toxic over the sources and attack over the answer are untrained: they are refused unless
    ``allow_untrained=True``, and then every result carries an ``untrained_part`` warning.

    Construction downloads nothing; :meth:`from_pretrained` loads a model by id or folder. Scoring
    runs under one lock per tokenizer, so concurrent calls on one instance run one at a time.

    :param model: a token classification model with the safespans labels.
    :param tokenizer: the model's fast tokenizer.
    :param thresholds: the model's ``thresholds.json``: a threshold per task (``P``, ``R``, ``A``).
    :param config: options, ``SafeSpansConfig()`` when ``None``.
    :param model_id: id reported in ``usage``.
    :param model_version: version reported in ``usage``.
    :raises ConfigurationError: (``unsupported_signal``, ``untrained_part``) the config asks for
        a cell the model cannot give; (``model_load_failed``) ``thresholds`` has no threshold for
        a task the config asks and sets none for, or the model's first label is not ``O``.
    """

    accepts_missing_answer = True
    model_id: str | None = None
    model_version: str | None = None

    def __init__(
        self,
        model: Any,  # noqa: ANN401
        tokenizer: Any,  # noqa: ANN401
        *,
        thresholds: Mapping[str, float],
        config: SafeSpansConfig | None = None,
        model_id: str | None = None,
        model_version: str | None = None,
    ) -> None:
        """Build the detector from loaded objects."""
        self.config = config if config is not None else SafeSpansConfig()
        self._warnings = _classify(self.config)
        self.model = model
        self.tokenizer = tokenizer
        self.thresholds = dict(thresholds)
        self._scans = self.config.scans()
        self._threshold = _thresholds(self.config, self.thresholds)
        self.model_id = model_id
        self.model_version = model_version
        id2label = model.config.id2label
        self._labels = [id2label[i] for i in range(model.config.num_labels)]
        if not self._labels or self._labels[0] != "O":
            # The decoder reads a token's score as 1 - p(label 0).
            raise ConfigurationError(
                "The model's first label (id2label[0]) is not O, so its scores cannot be read; "
                "check that the model is a safespans token classifier.",
                code="model_load_failed",
                param="model",
            )

    @classmethod
    def from_pretrained(
        cls,
        model_id: str,
        *,
        revision: str | None = None,
        device: torch.device | str | None = None,
        config: SafeSpansConfig | None = None,
        model_version: str | None = None,
        trust_remote_code: bool = False,
        **loader_kwargs: Any,  # noqa: ANN401
    ) -> SafeSpansDetector:
        """Load the tokenizer, the model and its ``thresholds.json``, and build the detector.

        The config is checked against the support matrix before anything is downloaded. It may
        download, unless the caller set ``HF_HUB_OFFLINE`` (this method neither reads nor sets it).

        :param model_id: Hugging Face id or local directory.
        :param revision: the commit, branch or tag to load; pin a commit to know what runs.
        :param device: device for the model; CUDA when available, else CPU, when ``None``.
        :param config: options, ``SafeSpansConfig()`` when ``None``.
        :param model_version: version reported in ``usage`` for a local path. For a hub id the
            resolved commit is used and this is only the fallback.
        :param trust_remote_code: run the model's own code from its repository. The registry sets
            it per id: on for ``KRLabsOrg/safespans-ultrabert-380m``, off for the mmBERT model.
            **The model's own Python code then runs in your process**, as a Vela model's does, so
            pin ``revision`` to a commit you have reviewed.
        :param loader_kwargs: passed to the Hugging Face loaders, for example ``cache_dir``.
        :raises ConfigurationError: (``unsupported_signal``, ``untrained_part``) the config asks
            for a cell the model cannot give; (``missing_dependency``) transformers is older than
            5; (``model_load_failed``) a local model could not be loaded, or the model loaded has
            no threshold for a task asked or a first label other than ``O``.
        :raises UpstreamError: (``model_load_failed``) a hub model could not be loaded.
        """
        config = config if config is not None else SafeSpansConfig()
        _classify(config)
        if Version(_transformers_version()) < Version(_MIN_TRANSFORMERS):
            raise _missing_dependency(f"transformers>={_MIN_TRANSFORMERS}")
        options = {**loader_kwargs, **({"revision": revision} if revision else {})}
        is_local = Path(model_id).is_dir()
        started = time.perf_counter()
        try:
            tokenizer = AutoTokenizer.from_pretrained(
                model_id, trust_remote_code=trust_remote_code, **options
            )
            model = AutoModelForTokenClassification.from_pretrained(
                model_id, trust_remote_code=trust_remote_code, **options
            )
            thresholds = _read_thresholds(cached_file(model_id, "thresholds.json", **options))
        except (OSError, ValueError) as exc:
            raise model_load_error(model_id, is_local) from exc
        placed = place_model(model, device)
        version = model_version
        if not is_local:
            version = _resolved_commit(model_id, options) or model_version
        detector = cls(
            model,
            tokenizer,
            thresholds=thresholds,
            config=config,
            model_id=model_id,
            model_version=version,
        )
        log_model_loaded(logger, model_id, version, placed, started)
        return detector

    def __getstate__(self) -> dict[str, Any]:
        """Return the state to pickle or copy, without the scoring lock."""
        return _state_without_lock(self)

    def _detect(
        self, request: DetectRequest, *, include_tokens: bool, include_detail: bool
    ) -> Detection:
        """Run every pass the request needs: a batch of one."""
        (outcome,) = self._detect_all([request])
        if isinstance(outcome, LettuceDetectError):
            raise outcome
        return outcome

    def detect_batch(
        self,
        requests: Sequence[DetectRequest],
        *,
        min_score: float = 0.0,
        include_tokens: bool = False,
        include_detail: bool = False,
    ) -> list[BatchResult]:
        """Detect spans for many requests, their passes run together; one result per request.

        Every pass of every request is one segment. The segments are sorted by length and run in
        padded batches of ``batch_size``, and each one's spans go back to its own request, so a
        result equals what :meth:`detect` returns for that request (in half precision a padded
        pass can move a score in its last digits). A request that does not fit
        (``input_too_long``) fails alone. When a padded batch raises a typed error, each of its
        segments is run again on its own, so only a request whose own segment fails gets the
        error.

        :param requests: the requests, any mix of ``SourcesInput`` and ``PromptInput``.
        :param min_score: drop spans scored below this value, in ``[0, 1]``.
        :param include_tokens: not supported, raises ``InvalidInputError``.
        :param include_detail: not supported, raises ``InvalidInputError``.
        :returns: one result per request, in input order.
        :raises InvalidInputError: before any request runs, as :meth:`BaseDetector.detect_batch`.
        """
        self._check_batch(requests, min_score, include_tokens, include_detail)
        return [
            BatchResult(error=outcome)
            if isinstance(outcome, LettuceDetectError)
            else BatchResult(detection=self._drop_spans_below(outcome, min_score))
            for outcome in self._detect_all(requests)
        ]

    def _detect_all(
        self, requests: Sequence[DetectRequest]
    ) -> list[Detection | LettuceDetectError]:
        """Run the passes of all requests together; return each request's detection or error."""
        outcomes: list[Detection | LettuceDetectError | None] = [None] * len(requests)
        prepared: list[list[_Prepared]] = [[] for _ in requests]
        with _tokenizer_lock(self):
            for i, request in enumerate(requests):
                try:
                    prepared[i] = [self._prepare(s) for s in _segments(request, self._scans)]
                except LettuceDetectError as exc:
                    outcomes[i] = exc
            queue = [
                (i, k, item)
                for i, items in enumerate(prepared)
                if outcomes[i] is None
                for k, item in enumerate(items)
            ]
            queue.sort(key=lambda entry: entry[2].tokens)
            found: dict[tuple[int, int], _Decoded] = {}
            size = self.config.batch_size
            for at in range(0, len(queue), size):
                batch = queue[at : at + size]
                try:
                    decoded = self._run([item for _, _, item in batch])
                except LettuceDetectError as exc:
                    if len(batch) == 1:
                        outcomes[batch[0][0]] = exc
                        continue
                    # The error may belong to one segment: run each alone to find whose it is.
                    for entry in batch:
                        self._run_alone(entry, outcomes, found)
                    continue
                for (i, k, _), spans in zip(batch, decoded, strict=True):
                    found[(i, k)] = spans
        for i, items in enumerate(prepared):
            if outcomes[i] is None:
                outcomes[i] = self._detection(items, [found[(i, k)] for k in range(len(items))])
        return outcomes  # type: ignore[return-value]

    def _run_alone(
        self,
        entry: tuple[int, int, _Prepared],
        outcomes: list[Detection | LettuceDetectError | None],
        found: dict[tuple[int, int], _Decoded],
    ) -> None:
        """Run one segment of a failed batch on its own; its error fails only its request."""
        i, k, item = entry
        if outcomes[i] is not None:  # another segment of the request already failed
            return
        try:
            (found[(i, k)],) = self._run([item])
        except LettuceDetectError as exc:
            outcomes[i] = exc

    def _detection(self, items: list[_Prepared], found: list[_Decoded]) -> Detection:
        """Build the result of one request from its passes, in signal, part, start order."""
        spans = [
            DetectedSpan(
                start=start,
                end=end,
                text=item.segment.text[start:end],
                score=score,
                category=category,
                signal=item.segment.scan.signal,
                part=item.segment.scan.part,
                source_id=item.segment.source_id,
            )
            for item, decoded in zip(items, found, strict=True)
            for start, end, score, category in decoded
        ]
        warnings = list(self._warnings)
        if any(item.truncated for item in items):
            warnings.append(
                ResultWarning(
                    code="input_truncated",
                    message=(
                        f"A context did not fit in max_length={self.config.max_length} tokens "
                        "and was cut; the labelled text was read whole."
                    ),
                )
            )
        return Detection(
            spans=spans,
            usage=[
                Usage(
                    model_id=self.model_id,
                    model_version=self.model_version,
                    units={
                        "input_tokens": sum(item.tokens for item in items),
                        "segments": len(items),
                    },
                )
            ],
            warnings=warnings,
        )

    def _length(self, first: str, text: str) -> int:
        return len(self.tokenizer(first, text)["input_ids"])

    def _prepare(self, segment: _Segment) -> _Prepared:
        """Fit a segment into ``max_length``: cut its context if needed, never the task line or text.

        :raises InvalidInputError: (``input_too_long``) the task line and the text alone do not
            fit.
        """
        limit = self.config.max_length
        bare = self._length(segment.task_line, segment.text)
        if bare > limit:
            raise InvalidInputError(
                f"The labelled {segment.scan.part} takes {bare} tokens with its task line, but "
                f"max_length is {limit}; pass a shorter text or raise max_length.",
                code="input_too_long",
                param="request",
            )
        context = segment.context or ""
        first = segment.task_line + context
        tokens = self._length(first, segment.text) if context else bare
        if tokens <= limit:
            return _Prepared(segment, first, tokens, truncated=False)
        # Keep as many context tokens as fit: cut at a token end, then shorten until it fits
        # (the tokens of a cut text can differ from those of the whole at the cut).
        offsets = self.tokenizer(context, add_special_tokens=False, return_offsets_mapping=True)[
            "offset_mapping"
        ]
        keep = min(len(offsets), max(limit - bare, 0))
        while keep > 0:
            first = segment.task_line + context[: offsets[keep - 1][1]]
            tokens = self._length(first, segment.text)
            if tokens <= limit:
                break
            keep -= 1
        if keep == 0:
            first, tokens = segment.task_line, bare
        logger.debug(
            "input_truncated: a %s context was cut to %d of %d tokens (max_length=%d)",
            segment.scan.part,
            keep,
            len(offsets),
            limit,
        )
        return _Prepared(segment, first, tokens, truncated=True)

    def _run(self, batch: list[_Prepared]) -> list[_Decoded]:
        """Run one padded pass over prepared segments; return each one's spans."""
        device = getattr(self.model, "device", None)
        encoded = self.tokenizer(
            [item.first for item in batch],
            [item.segment.text for item in batch],
            padding=True,
            return_offsets_mapping=True,
            return_tensors="pt",
        )
        offsets = encoded.pop("offset_mapping").tolist()
        sequence_ids = [encoded.sequence_ids(i) for i in range(len(batch))]
        inputs = {
            key: value.to(device) if isinstance(device, torch.device) else value
            for key, value in encoded.items()
        }
        with torch.no_grad():
            logits = self.model(**inputs).logits
        if logits.dim() != 3 or logits.shape[-1] != len(self._labels):
            raise _invalid_output_error()
        probabilities = torch.softmax(logits.float(), -1).cpu()
        if not torch.isfinite(probabilities).all():
            raise _invalid_output_error()
        return [
            _decode(
                probabilities[i],
                [tuple(pair) for pair in offsets[i]],
                sequence_ids[i],
                item.segment.text,
                self._threshold[item.segment.scan],
                self._labels,
            )
            for i, item in enumerate(batch)
        ]
