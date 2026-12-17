"""Detector backed by a Vela 2.0 model that answers the SystemOne hallucination span question."""

from __future__ import annotations

import contextlib
import importlib.util
import json
import logging
import re
import threading
import time
from pathlib import Path
from typing import Any, Literal, Self

import torch
import transformers
from packaging.version import Version
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from transformers import AutoModel

from lettucedetect.detectors._loading import (
    default_device,
    log_model_loaded,
    model_load_error,
    place_model,
)
from lettucedetect.detectors.base import BaseDetector, require_answer
from lettucedetect.detectors.errors import (
    ConfigurationError,
    InvalidInputError,
    LettuceDetectError,
    UpstreamError,
)
from lettucedetect.detectors.types import (
    DetectedSpan,
    Detection,
    DetectRequest,
    Part,
    ResultWarning,
    Signal,
    SourcesInput,
    Usage,
)
from lettucedetect.detectors.vela_client import SystemOneClient
from lettucedetect.detectors.vela_dialects import (
    ALLOWED_PARTS,
    DEFAULT_CRITERIA,
    DEFAULT_DIALECT,
    DEFAULT_INSTRUCTIONS,
    Ask,
    AuditDialect,
    Scan,
    Vela3D3Dialect,
    VelaDialect,
    get_dialect,
    scans_for,
)
from lettucedetect.detectors.vela_package import (
    DEFAULT_MODELS_DIR,
    HUB_OPTIONS,
    PACKAGES,
    download_model,
    load_audit,
    open_audit,
    read_d3_package,
)

logger = logging.getLogger(__name__)

__all__ = [
    "AUDIT_MODELS",
    "DEFAULT_MODELS_DIR",
    "VELA_MODELS",
    "AuditDetector",
    "VelaConfig",
    "VelaDetector",
]

# The registry's Vela ids, with the dialect each speaks. A mirror or a local folder names its
# dialect itself.
VELA_MODELS: dict[str, str] = {
    "vllm-sr/Vela-2.0-0.3B": "vela2",
    "vllm-sr/Vela-2.0-0.8B": "vela2",
    "vllm-sr/Vela-2.0-4B": "vela2",
    "vllm-sr/Vela-2.0-9B": "vela2",
    "vllm-sr/vela3-fast": "vela3",
    "vllm-sr/vela3.1-fast": "vela3",
    "vllm-sr/vela3.1-pico-150m": "vela3",
    "vllm-sr/vela3.1-pico-380m": "vela3",
    "vllm-sr/vela3-lite": "vela3_d3",
    "vllm-sr/vela3-mini": "vela3_d3",
    "vllm-sr/vela3-flash": "vela3_d3",
    "vllm-sr/vela3-turbo": "vela3_d3",
}
# The registry's audit ids; each runs on an AuditDetector.
AUDIT_MODELS: tuple[str, ...] = (
    "KRLabsOrg/audit-small",
    "KRLabsOrg/audit-large",
    "KRLabsOrg/audit-9b",
)

# Oldest transformers each Vela 2.0 model card asks for: the 0.3B encoder 4.57, the 0.8B, 4B and 9B
# decoders 5.17. The ``vela`` extra pins the higher one, which every size accepts.
_MIN_TRANSFORMERS = "4.57"
_MIN_TRANSFORMERS_DECODER = "5.17"
# The local Vela 3 packages pin transformers 5.17.0 in their requirements.txt, where they were tested.
_MIN_TRANSFORMERS_PACKAGE = "5.17"
_DECODER_MODEL_TYPE = "vela2-decoder"
_RUNTIME_PACKAGES = ("safetensors", "tokenizers")
# The d3 base model places its weights with accelerate, and its remote code imports PIL.
_D3_RUNTIME_PACKAGES = (*_RUNTIME_PACKAGES, "accelerate", "PIL")
_EXTRA_HINT = "pip install 'lettucedetect[vela]'"


def _missing_dependency(what: str) -> ConfigurationError:
    """Build the error for a missing or too old runtime package; the caller chains the cause."""
    return ConfigurationError(
        f"Vela needs {what}. Install the runtime with: {_EXTRA_HINT}",
        code="missing_dependency",
    )


def _missing_import(exc: ImportError) -> ConfigurationError:
    """Build the error for a package the model's own code imports, naming it when known."""
    return _missing_dependency(f"a package its model code imports ({exc.name or exc})")


def _transformers_version() -> str:
    """Return the installed transformers version."""
    return transformers.__version__


def _unreadable_config(folder: Path) -> ConfigurationError:
    """Build the error for a Vela 2.0 model folder whose ``config.json`` cannot be read."""
    return ConfigurationError(
        f"The folder {folder.name!r} has no config.json that can be read as a JSON object, so it "
        "is not a Vela 2.0 model; pass the folder the model was saved to, or the model's "
        "dialect if it is not Vela 2.0.",
        code="invalid_config",
        param="model_id",
    )


def _is_decoder(folder: Path) -> bool:
    """Return whether the Vela 2.0 model in ``folder`` is a decoder (0.8B, 4B, 9B), not the encoder.

    The size is the ``model_type`` of the folder's ``config.json``, whether the folder is the
    caller's or a hub download, so a mirror under any name is told apart.

    :raises ConfigurationError: (``invalid_config``) the folder has no ``config.json`` that can be
        read as a JSON object, so which model it holds cannot be told.
    """
    try:
        config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise _unreadable_config(folder) from exc
    if not isinstance(config, dict):
        raise _unreadable_config(folder)
    return config.get("model_type") == _DECODER_MODEL_TYPE


def _check_decoder_runtime(folder: Path, name: str) -> None:
    """Raise :class:`ConfigurationError` if ``folder`` holds a decoder and transformers is too old.

    The caller has checked what every size needs before the download.

    :param folder: the model's folder; its size sets the transformers minimum.
    :param name: the model, for the message.
    :raises ConfigurationError: (``missing_dependency``) transformers is too old for a decoder;
        (``invalid_config``) the folder's ``config.json`` cannot be read.
    """
    if _is_decoder(folder):
        _require_runtime(_MIN_TRANSFORMERS_DECODER, name)


def _require_runtime(
    minimum: str, name: str, packages: tuple[str, ...] = _RUNTIME_PACKAGES
) -> None:
    """Raise :class:`ConfigurationError` if transformers is older than ``minimum`` or a package is missing.

    :param minimum: the oldest transformers ``name`` runs on.
    :param name: the model, for the message.
    :param packages: the packages the model's code imports besides transformers.
    :raises ConfigurationError: (``missing_dependency``) transformers is too old or a package is
        not installed.
    """
    if Version(_transformers_version()) < Version(minimum):
        raise _missing_dependency(f"transformers>={minimum} for {name}")
    for package in packages:
        if importlib.util.find_spec(package) is None:
            raise _missing_dependency(f"the {package} package")


def _invalid_option(message: str, param: str) -> ConfigurationError:
    """Build the error for an option that is not valid together with the others."""
    return ConfigurationError(message, code="invalid_config", param=param)


def _check_safety_options(config: VelaConfig) -> None:
    """Reject safety options that contradict each other or the signals asked.

    :raises ConfigurationError: (``invalid_config``) a signal is listed twice, a signal is given
        parts it cannot scan, or an option belongs to a signal that is not asked.
    """
    asked = set(config.signals)
    if len(asked) != len(config.signals):
        raise _invalid_option("VelaConfig.signals must not list a signal twice.", "signals")
    for signal, parts in config.parts.items():
        if signal not in asked:
            raise _invalid_option(
                f"VelaConfig.parts names {signal!r}, which is not in signals.", "parts"
            )
        if not parts or len(set(parts)) != len(parts):
            raise _invalid_option(
                f"VelaConfig.parts[{signal!r}] must list each part once, at least one.", "parts"
            )
        for part in parts:
            if part not in ALLOWED_PARTS[signal]:
                hint = " Only attack scans sources." if part == "source" else ""
                raise _invalid_option(
                    f"The {signal} signal cannot scan the {part}; it scans "
                    f"{', '.join(ALLOWED_PARTS[signal])}.{hint}",
                    "parts",
                )
    if config.attack_output != "score" and "attack" not in asked:
        raise _invalid_option(
            "VelaConfig.attack_output is set but 'attack' is not in signals.", "attack_output"
        )
    for signal in ("pii", "toxic", "attack", "unsafe"):
        for option in (f"{signal}_threshold", f"{signal}_labels"):
            if getattr(config, option, None) is not None and signal not in asked:
                raise _invalid_option(
                    f"VelaConfig.{option} is set but {signal!r} is not in signals.", option
                )
    for option in ("pii_labels", "toxic_labels"):
        labels = getattr(config, option)
        if labels is not None and (len(set(labels)) != len(labels) or any(not x for x in labels)):
            raise _invalid_option(f"VelaConfig.{option} must list each label once.", option)


class VelaConfig(BaseModel):
    """Options of a :class:`VelaDetector`.

    The defaults are the hallucination question Vela was trained with; changing the wording can
    change the scores. An invalid option raises :class:`ConfigurationError` with the code
    ``invalid_config`` and ``param`` set to the option.

    :param instructions: the span question asked about the answer.
    :param criteria: span labels and their descriptions, at least one. With more than one, each
        span's ``category`` is the label it matched; with one, ``category`` is ``None``.
    :param threshold: probability above which Vela returns a span, in ``[0, 1]``. ``None`` uses
        the model's calibrated threshold. ``min_score`` of ``detect`` filters on top of it.
    :param max_length: the model's input budget in tokens. It does not change the model; a reply
        that used the whole budget is reported with the ``input_truncated`` warning. The reply
        cannot tell a cut input from one that fits exactly or a long answer scored in windows,
        so those are reported too. ``None`` uses the window the model reports (8,192 tokens for
        the 0.3B encoder, 16,384 for the 0.8B, 4B and 9B decoders), or 8,192 for a model that
        reports none, such as a server.
    :param signals: what to ask, from ``hallucination``, ``pii``, ``toxic``, ``attack`` and
        ``unsafe``. The default, hallucination alone, is the detector without safety mode; naming
        more, or another signal, turns safety mode on, and every span then says which ``signal``
        it belongs to. A model that cannot give a signal at the granularity it comes in (spans or
        a request score) is rejected when the detector is built.
    :param parts: the parts of the request a signal scans, by signal, for example
        ``{"attack": ["request", "source"]}``. Unset signals scan their default: hallucination the
        answer, personal data the request and the answer, toxic words the answer on Vela 2.0 (the
        request and the answer on a model that can calibrate both), attack the request, unsafe the
        request. Only attack can scan sources, where an indirect injection sits.
    :param pii_threshold: probability above which a personal-data span is returned. ``None`` uses
        the model's calibrated threshold.
    :param toxic_threshold: the same for toxic spans.
    :param attack_threshold: the threshold of attack spans, sent whenever attack is asked as spans.
        No model has a threshold for the attack score, so setting it while attack is asked only as
        a score raises ``ConfigurationError``.
    :param attack_output: how attack is asked: ``"score"`` (the default), ``"spans"`` or
        ``"both"``. Spans are the injected instructions themselves; over sources, each span says
        which chunk it is in. Only audit-small is trained for them; Vela 2.0 and the Vela 3 models
        give them zero-shot, as untrained cells that need ``allow_untrained=True``.
    :param unsafe_threshold: the same for the unsafe score; Vela 2.0 has none either.
    :param pii_labels: the personal-data types to ask, a subset of what the model was trained on.
        ``None`` asks all of them.
    :param toxic_labels: the same for toxic categories.
    :param split_span_questions: ask each span question in its own ``system_one`` call, and the
        other questions together in one more, instead of every question in one call. Off by
        default. A package or a server may answer a call's span questions in one forward pass,
        which reads them together and can change a span; the result then carries a
        ``grouped_span_pass`` warning. Set this to avoid it when the model cannot be told to ask
        questions one at a time, as a server cannot. It costs one call, and one pass over the
        input, per span question; the input tokens in ``usage`` are the sum over the calls.
    :param allow_untrained: accept a signal on a part the model was not trained for. It is
        rejected when the detector is built unless this is set; with it set, every result
        carries an ``untrained_part`` warning that names the signal and the part.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    instructions: str = Field(default=DEFAULT_INSTRUCTIONS, min_length=1)
    criteria: dict[str, str] = Field(default_factory=lambda: dict(DEFAULT_CRITERIA), min_length=1)
    threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    max_length: int | None = Field(default=None, gt=0)
    signals: tuple[Signal, ...] = Field(default=("hallucination",), min_length=1)
    parts: dict[Signal, tuple[Part, ...]] = Field(default_factory=dict)
    pii_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    toxic_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    attack_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    unsafe_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    pii_labels: tuple[str, ...] | None = Field(default=None, min_length=1)
    toxic_labels: tuple[str, ...] | None = Field(default=None, min_length=1)
    attack_output: Literal["score", "spans", "both"] = "score"
    allow_untrained: bool = False
    split_span_questions: bool = False

    @property
    def safety_mode(self) -> bool:
        """Whether a signal other than hallucination alone is asked, so each span names its ``signal``."""
        return self.signals != ("hallucination",)

    @model_validator(mode="wrap")
    @classmethod
    def _raise_configuration_error(cls, data: Any, handler: Any) -> VelaConfig:  # noqa: ANN401
        try:
            config = handler(data)
        except ValidationError as exc:
            first = exc.errors(include_input=False, include_url=False)[0]
            param = str(first["loc"][0]) if first["loc"] else None
            raise ConfigurationError(
                f"Invalid VelaConfig option {param!r}; see the VelaConfig docstring.",
                code="invalid_config",
                param=param,
            ) from exc
        if not config.instructions.strip():
            raise ConfigurationError(
                "VelaConfig.instructions must not be blank.",
                code="invalid_config",
                param="instructions",
            )
        if any(not key.strip() or not value.strip() for key, value in config.criteria.items()):
            raise ConfigurationError(
                "VelaConfig.criteria must not have blank labels or descriptions.",
                code="invalid_config",
                param="criteria",
            )
        _check_safety_options(config)
        return config


_GROUPED_SPAN_PASS = ResultWarning(
    code="grouped_span_pass",
    message=(
        "The model answered several span questions in one pass, which reads them together and "
        "can change a span or a score. Set VelaConfig.split_span_questions to ask each span "
        "question in its own call."
    ),
)


# The token budget held against a model that does not report its window: the 0.3B encoder's.
_DEFAULT_MAX_LENGTH = 8192


def _model_window(model: object) -> int | None:
    """Return the token window a loaded Vela 2.0 model reads, ``None`` for any other model.

    The window is ``max_len`` of the model's inference engine, which the model's ``config.json``
    sets (``max_length``). Asking for the engine builds it, as the first call would, so a model
    whose engine cannot be built fails here, with the model's own error, instead of later.
    """
    window = getattr(getattr(model, "vela2_engine", None), "max_len", None)
    return (
        window if isinstance(window, int) and not isinstance(window, bool) and window > 0 else None
    )


_UNPINNED_REVISION = ResultWarning(
    code="unpinned_revision",
    message=(
        "The model's own Python code runs in this process from a source that is not pinned to a "
        "full commit, so it can change under you. Pin revision (or, for a local folder, "
        "model_version) to a commit you have reviewed."
    ),
)
_PART_EMPTY = "The {part} has no text to scan, so the {signal} signal was not checked over it."


def _empty_part_warnings(
    scans: list[Scan], asks: list[Ask], request: DetectRequest
) -> list[ResultWarning]:
    """Return a ``part_empty`` warning for each scan no question was asked for.

    A scan is dropped when the part it reads is blank, or when the request that a model reads an
    answer with is blank, and the result would then look like a clean one. The warning names the
    blank part. Hallucination is left out: a blank answer has nothing to hallucinate, and its result
    stays what it was before the safety signals.
    """
    if isinstance(request, SourcesInput):
        texts = {
            "request": request.question or "",
            "source": "".join(chunk.text for chunk in request.sources),
        }
    else:
        texts = {"request": request.prompt, "source": ""}
    texts["answer"] = request.answer or ""
    asked = {scan for ask in asks for scan in ask.asked.values()}
    return [
        ResultWarning(
            code="part_empty",
            message=_PART_EMPTY.format(
                part=scan.part if not texts[scan.part].strip() else "request", signal=scan.signal
            ),
        )
        for scan in scans
        if scan.signal != "hallucination" and scan not in asked
    ]


_COMMIT = re.compile(r"[0-9a-f]{40}", re.IGNORECASE)


def _unpinned(pin: str | None) -> tuple[ResultWarning, ...]:
    """Return the ``unpinned_revision`` warning unless ``pin`` is a full commit hash."""
    return () if pin is not None and _COMMIT.fullmatch(pin) else (_UNPINNED_REVISION,)


def _classify(dialect: VelaDialect, config: VelaConfig) -> list[ResultWarning]:
    """Check what the config asks against the dialect's support matrix; return the warnings to carry.

    :raises ConfigurationError: (``unsupported_signal``) the model cannot give a signal over a
        part at that granularity; (``untrained_part``) it can, but was not trained for it and
        ``allow_untrained`` is not set.
    """
    dialect.check_config(config)
    warnings: list[ResultWarning] = []
    for scan in scans_for(config, dialect):
        state = dialect.support(scan)
        what = f"{scan.signal} as {scan.granularity} over the {scan.part}"
        if state == "unsupported":
            raise ConfigurationError(
                f"The {dialect.name} dialect cannot give {what}; see the support "
                "matrix in the documentation.",
                code="unsupported_signal",
                param="signals",
            )
        if state == "untrained":
            if not config.allow_untrained:
                raise ConfigurationError(
                    f"The {dialect.name} dialect was not trained for {what}. Set "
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


def _fetch(
    model_id: str, revision: str | None, local_dir: str | Path | None, options: dict[str, Any]
) -> tuple[Path, str | None]:
    """Return the folder ``model_id`` loads from and the commit of its download (see the loading rule).

    :raises ConfigurationError: (``model_load_failed``) a local path that does not exist or a
        malformed hub id; (``invalid_config``) ``local_dir`` with a folder.
    :raises UpstreamError: (``model_load_failed``) the download failed.
    """
    hub = {k: options[k] for k in HUB_OPTIONS if k in options}
    try:
        return download_model(model_id, revision=revision, local_dir=local_dir, **hub)
    except (OSError, ValueError) as exc:
        raise model_load_error(model_id, Path(model_id).is_dir()) from exc


def _refuse_audit(what: str, param: str = "dialect") -> ConfigurationError:
    """Build the error for an audit model asked of VelaDetector, naming the argument that asked."""
    return ConfigurationError(
        f"{what} is an audit model; build it with AuditDetector.from_pretrained.",
        code="invalid_config",
        param=param,
    )


class _VelaDetectorBase(BaseDetector):
    """The machinery the Vela detectors share, whatever builds the model.

    It holds the dialect, the config checked against the dialect's support matrix, the scoring
    lock, the result warnings, the usage entry and the mapping of a model's errors to typed ones.
    A public detector builds on it and adds the loaders of its model families.
    """

    supports_tokens = False
    supports_detail = False
    accepts_missing_answer = True
    model_id: str | None = None
    model_version: str | None = None

    def __init__(
        self,
        model: Any,  # noqa: ANN401
        *,
        config: VelaConfig | None = None,
        model_id: str | None = None,
        model_version: str | None = None,
        dialect: str | VelaDialect = DEFAULT_DIALECT,
    ) -> None:
        """Build the detector from a loaded model."""
        self._dialect = get_dialect(dialect) if isinstance(dialect, str) else dialect
        self.config = config if config is not None else VelaConfig()
        self._scans = scans_for(self.config, self._dialect)
        self._untrained = _classify(self._dialect, self.config)
        # Set by the loaders that run a model's own code; a detector built from a model you
        # loaded yourself has nothing to say about where it came from.
        self._load_warnings: tuple[ResultWarning, ...] = ()
        self.model = model
        self.model_id = model_id
        self.model_version = model_version
        # The budget the input_truncated warning is held against: the config's, else the model's.
        # Only a dialect that truncates asks: asking builds the engine, which others skip.
        self._max_length = (
            self.config.max_length
            or (_model_window(model) if self._dialect.truncates_input else None)
            or _DEFAULT_MAX_LENGTH
        )
        # Scoring lock is created here, not lazily as in EncoderDetector: every loader
        # calls cls(), so __init__ always runs and no first-call race exists. A plain Lock is
        # enough because only _detect takes it, once per call. A model that says it is
        # thread_safe, such as SystemOneClient, is called without it.
        self._scoring_lock = threading.Lock()
        self._lock_calls = not getattr(model, "thread_safe", False)
        # What the dialect needs on top of the state and the questions, looked for once.
        self._call_options = self._dialect.call_options(model)
        logger.debug(
            "vela detector built: model_id=%s criteria=%d threshold=%s max_length=%d",
            model_id,
            len(self.config.criteria),
            self.config.threshold,
            self._max_length,
        )

    @property
    def dialect(self) -> str:
        """The name of the dialect the detector was built with."""
        return self._dialect.name

    def close(self) -> None:
        """Close the model's connections, if it has any.

        A detector that calls a server closes its HTTP client; for a local model this does
        nothing. Calling it more than once is safe.
        """
        close = getattr(self.model, "close", None)
        if callable(close):
            close()

    def __enter__(self) -> Self:
        """Return the detector, for use in a ``with`` block."""
        return self

    def __exit__(self, *exc_info: object) -> None:
        """Close the model's connections at the end of a ``with`` block."""
        self.close()

    # ------------------------------------------------------------------
    # Detection
    # ------------------------------------------------------------------

    def _detect(
        self, request: DetectRequest, *, include_tokens: bool, include_detail: bool
    ) -> Detection:
        """Ask Vela the span question and return its spans, usage and warnings.

        :param request: the sources (or prompt) and the answer to check.
        :param include_tokens: unused, there are no token scores.
        :param include_detail: unused, there is no detail.
        :returns: the detection result.
        :raises InvalidInputError: (``answer_required``) hallucination is asked and the request
            has no answer; (``empty_context``) the request has no context to check against;
            (``input_too_long``) Vela could not cut the input into its token window.
        :raises UpstreamError: (``invalid_model_output``) Vela rejected the request, or the reply
            does not have the span shape.
            A detector that calls a server also raises the errors of
            :meth:`SystemOneClient.system_one`.
        """
        answer = request.answer
        if "hallucination" in self.config.signals:
            require_answer(
                request,
                "Hallucination is checked against an answer; pass one, or leave hallucination "
                "out of VelaConfig.signals.",
            )
        units: dict[str, int] = {"answer_chars": len(answer or "")}
        if isinstance(request, SourcesInput):
            units["sources"] = len(request.sources)
            units["source_chars"] = sum(len(chunk.text) for chunk in request.sources)
            # The question is sent only when a signal scans the request, so a hallucination-only
            # call keeps the units it always had. A prompt is counted as ``source_chars``.
            if request.question and any(scan.part == "request" for scan in self._scans):
                units["question_chars"] = len(request.question)
        else:
            units["source_chars"] = len(request.prompt)
        asks = self._dialect.ask(request, self._scans, self.config)
        empty = _empty_part_warnings(self._scans, asks, request)
        if not asks:
            # Vela rejects an empty part, and there is nothing to flag in a blank one.
            logger.debug("detect skipped: there is no text to scan")
            return Detection(
                usage=[self._usage(units)],
                warnings=[*self._untrained, *self._load_warnings, *empty],
            )

        requested = time.perf_counter()
        with self._scoring_lock if self._lock_calls else contextlib.nullcontext():
            started = time.perf_counter()
            logger.debug(
                "detect started: kind=%s model_id=%s lock_wait_ms=%.1f",
                request.kind,
                self.model_id,
                (started - requested) * 1000,
            )
            # Each ask is a call of its own state; its questions may go as several calls.
            sent = [
                [self._system_one(ask.state, questions) for questions in self._call_groups(ask)]
                for ask in asks
            ]
            scoring_ms = (time.perf_counter() - started) * 1000

        replies = [reply for group in sent for reply in group]
        spans: list[DetectedSpan] = []
        scores: dict[str, float] = {}
        for ask, group in zip(asks, sent, strict=True):
            reply = group[0] if len(group) == 1 else self._merge_replies(group)
            parsed = self._dialect.parse(reply, request, ask, self.config)
            spans.extend(parsed.spans)
            scores.update(parsed.scores)
        counts = [self._dialect.input_tokens(each) for each in replies]
        input_tokens = None if all(n is None for n in counts) else sum(n or 0 for n in counts)
        warnings: list[ResultWarning] = [*self._untrained, *self._load_warnings, *empty]
        if any(self._dialect.grouped_span_pass(each) for each in replies):
            warnings.append(_GROUPED_SPAN_PASS)
        if input_tokens is not None:
            units["input_tokens"] = input_tokens
            # Vela cuts one part of the input until the sequence is exactly max_length tokens, and
            # scores a long answer in windows whose tokens add up past it. An input that fits
            # exactly is reported too: the reply has no way to tell the two apart.
            # With split calls each call is held against the budget on its own.
            if self._dialect.truncates_input and any((n or 0) >= self._max_length for n in counts):
                # The reply counts tokens after the cut, so the input's size is logged in chars.
                logger.warning(
                    "input_truncated: the input was cut to max_length=%d tokens "
                    "(source_chars=%d answer_chars=%d)",
                    self._max_length,
                    units["source_chars"],
                    units["answer_chars"],
                )
                warnings.append(
                    ResultWarning(
                        code="input_truncated",
                        message=(
                            "The input reached the model's token budget, so part of it may not "
                            "have been scored. An input that fits exactly, or a long answer "
                            "scored in windows, is reported the same way."
                        ),
                    )
                )
        logger.debug(
            "detect finished: spans=%d input_tokens=%s truncated=%s scoring_ms=%.1f",
            len(spans),
            input_tokens,
            any(w.code == "input_truncated" for w in warnings),
            scoring_ms,
        )
        return Detection(spans=spans, scores=scores, usage=[self._usage(units)], warnings=warnings)

    def _call_groups(self, ask: Ask) -> list[dict[str, dict[str, Any]]]:
        """Return the questions of each ``system_one`` call: all of them in one call.

        With ``split_span_questions``, each span question is a call of its own, and the other
        questions are one more call, left out when there are none.
        """
        if not self.config.split_span_questions:
            return [ask.questions]
        spans = [{qid: q} for qid, q in ask.questions.items() if q.get("type") == "span"]
        rest = {qid: q for qid, q in ask.questions.items() if q.get("type") != "span"}
        return [*spans, *([rest] if rest else [])]

    def _system_one(
        self, state: str | dict[str, str], questions: dict[str, dict[str, Any]]
    ) -> dict:
        """Call the model once and return its reply object.

        :raises InvalidInputError: (``input_too_long``) the input does not fit the model's window.
        :raises UpstreamError: (``invalid_model_output``) the model rejected the request, or its
            reply is not an object.
        """
        try:
            reply = self.model.system_one(state=state, questions=questions, **self._call_options)
        except LettuceDetectError:
            # A model that already raises typed errors (InvalidInputError is a ValueError)
            # passes them through as they are.
            raise
        except ValueError as exc:
            # Vela raises its SystemOneError (a ValueError) for a request it rejects. Its
            # message may quote the input, so it is chained but never repeated.
            if getattr(exc, "type", None) == "too_long":
                # With one source part Vela can cut the input, so this is left for questions
                # that alone do not fit the window.
                raise InvalidInputError(
                    "The input does not fit the model's token window; pass a shorter input.",
                    code="input_too_long",
                    param="request",
                ) from exc
            raise UpstreamError(
                "Vela rejected the request. Check that the model speaks SystemOne.",
                code="invalid_model_output",
                service="vela",
            ) from exc
        if not isinstance(reply, dict):
            raise UpstreamError(
                "Vela returned an unreadable reply: the reply is not an object. "
                "Check that the model speaks SystemOne.",
                code="invalid_model_output",
                service="vela",
            )
        return reply

    def _merge_replies(self, replies: list[dict[str, Any]]) -> dict[str, Any]:
        """Return one reply with the mappings of every reply merged and the input tokens summed.

        The mappings are the per-question parts of a reply, such as ``answers`` (every dialect)
        and ``spans`` (Vela 2.0), each keyed by question id, so calls that asked different
        questions never overlap. Anything else in a reply, such as ``model``, is dropped.
        """
        merged: dict[str, Any] = {}
        tokens: int | None = None
        for reply in replies:
            for key, value in reply.items():
                if key != "usage" and isinstance(value, dict):
                    merged.setdefault(key, {}).update(value)
            count = self._dialect.input_tokens(reply)
            if count is not None:
                tokens = (tokens or 0) + count
        if tokens is not None:
            merged["usage"] = {"input_tokens": tokens}
        return merged

    def _usage(self, units: dict[str, int]) -> Usage:
        """Return the usage entry of the Vela model."""
        return Usage(model_id=self.model_id, model_version=self.model_version, units=units)


class VelaDetector(_VelaDetectorBase):
    r"""Detect hallucinations with a Vela 2.0 model the caller already holds.

    Vela answers typed SystemOne questions about a request, a context and an answer. This detector
    asks one span question, "which spans of the answer are not supported by the context?", and
    returns Vela's spans with their probability as score. Any model with a
    ``system_one(state=..., questions=...)`` method that speaks SystemOne works.

    The state sent to the model has two SystemOne keys, ``source`` and ``answer``:

    * ``SourcesInput``: ``"User request: <question>\n\n<sources>"``, the non-blank sources joined
      with blank lines. Either the question or the sources may be left out, but not both.
    * ``PromptInput``: the prompt. A LettuceDetect prompt holds the request and the context.

    The question goes into ``source`` because that is how Vela's hallucination question was
    trained. Measured on the 10,698-example test set with every row sent as ``SourcesInput``, the
    0.3B scores an example-F1 of 0.847 with this join, 0.844 with the question and the sources
    joined by a blank line, and 0.840 with the encoder's prompt (``PromptUtils.format_context``).
    With the question as a separate ``request`` part it scored 0.830, and 586 rows failed: Vela
    fits an input into its token window by cutting the first part it does not score, which was
    then the request, so long sources could not be cut. With one ``source`` a long input is cut
    and reported with the ``input_truncated`` warning. That warning also marks an input that fits
    exactly or a long answer scored in windows, since the reply cannot tell them apart.

    With more than one criterion in the config, each span's ``category`` is the label Vela matched.

    Safety mode is off unless ``VelaConfig.signals`` asks for more than hallucination. Personal data
    is then asked in the same ``system_one`` call, over the request and the answer, and each span
    says which ``signal`` and ``part`` it belongs to. The state then has a ``request`` key beside
    ``source`` and ``answer``. ``answer`` may be left out of the request when hallucination is not
    asked. Every signal, part and granularity a model family can give is listed in the support
    matrix of the documentation; one it cannot give is rejected when the detector is built.

    Construction downloads nothing, reads no environment variable and writes no file. Calls to a
    local model run under one private lock, so concurrent calls on one instance run one at a time.

    Vela ships its code in the model repository, so loading needs ``trust_remote_code=True``.
    :meth:`from_pretrained` sets it; pin ``revision`` to a commit you have reviewed.
    :meth:`from_server` calls a SystemOne server instead, such as the ``vela2_serve.py`` script in
    the model repository; nothing is loaded in-process then. Call :meth:`close`, or use the
    detector in a ``with`` block, to close its HTTP connections when it is no longer needed.

    Example::

        detector = VelaDetector.from_pretrained("vllm-sr/Vela-2.0-0.3B", revision="<commit>")
        result = detector.detect(
            SourcesInput(
                question="When does it ship?",
                sources=[Chunk(id="doc-1", text="Ships Friday.")],
                answer="Ships Monday.",
            ),
            min_score=0.5,
        )

        served = VelaDetector.from_server(
            "http://127.0.0.1:8001", model="vllm-sr/Vela-2.0-0.3B", api_key="<key>"
        )

    :param model: a loaded Vela model, or any object with a system_one(state=..., questions=...) method..
    :param config: options, ``VelaConfig()`` when ``None``.
    :param model_id: id reported in ``usage``.
    :param model_version: version reported in ``usage``.
    :param dialect: the model family's dialect, named by the caller and never guessed from a
        reply: ``"vela2"`` (Vela 2.0), ``"vela3"`` (Vela 3 fast, Vela 3.1 fast and Vela 3.1
        pico, with the wording they share) or ``"vela3_d3"`` (Vela 3 lite, mini, flash and turbo,
        built on the d3 decision models). :meth:`from_pretrained` passes a dialect that holds
        the wording of the model it loaded. The ``audit`` dialect is refused: an audit model runs
        on :class:`AuditDetector`.
    :raises ConfigurationError: (``invalid_config``, ``param="dialect"``) the dialect is unknown
        or is ``audit``.
    """

    def __init__(
        self,
        model: Any,  # noqa: ANN401
        *,
        config: VelaConfig | None = None,
        model_id: str | None = None,
        model_version: str | None = None,
        dialect: str | VelaDialect = DEFAULT_DIALECT,
    ) -> None:
        """Build the detector from a loaded model."""
        name = dialect if isinstance(dialect, str) else dialect.name
        if name == AuditDialect.name:
            raise _refuse_audit("The audit dialect")
        super().__init__(
            model, config=config, model_id=model_id, model_version=model_version, dialect=dialect
        )

    @classmethod
    def from_pretrained(
        cls,
        model_id: str | Path,
        *,
        revision: str | None = None,
        local_dir: str | Path | None = None,
        device: torch.device | str | None = None,
        config: VelaConfig | None = None,
        model_version: str | None = None,
        dialect: str | None = None,
        **loader_kwargs: Any,  # noqa: ANN401
    ) -> VelaDetector:
        """Load the Vela model for ``model_id`` and build the detector.

        This is the one place where a model name becomes a model. A hub id is downloaded as real
        files, not links into the Hugging Face cache, into ``<local_dir>/<org>/<name>``, and the
        model is loaded from that folder; a folder already there is brought up to date and reused.
        A local folder is loaded in place. Downloading needs the network unless the caller set
        ``HF_HUB_OFFLINE`` or ``local_files_only`` (this method neither reads nor sets them).

        **The model's own Python code runs in your process** (``trust_remote_code=True``, or a
        Vela 3 package's runtime), so pin ``revision`` to a commit you have reviewed: a revision
        that is not a full 40-character commit hash makes every result carry an
        ``unpinned_revision`` warning. For a local folder, ``model_version`` is the pin.

        A Vela 3 package (Vela 3 fast, Vela 3.1 fast, Vela 3.1 pico) is a folder with its own
        runtime, and its wording is read from its own ``vela3_config.json`` and
        ``router_questions.json``. One package fits one process: its files import each other by
        names that are the same in every package, so a second, different package is refused with a
        ``ConfigurationError`` that points to :meth:`from_server`. Loading the same one again is
        allowed.

        :param model_id: Hugging Face id or local folder.
        :param revision: branch, tag or commit of the model repository; pin a commit.
        :param local_dir: the folder hub ids are downloaded into, one folder per repo;
            ``~/.cache/lettucedetect/models`` when ``None``. Not accepted with a local folder.
        :param device: device for the model; CUDA when available, else CPU, when ``None``.
        :param config: options, ``VelaConfig()`` when ``None``.
        :param model_version: version reported in ``usage`` for a local folder. For a hub id the
            commit of the download is used and this is only the fallback.
        :param dialect: the model family's dialect. ``None`` takes the registered dialect of a
            known id (see :func:`~lettucedetect.detectors.load_detector`), and ``"vela2"`` for any
            other; name it for a mirror or a local folder: ``"vela2"`` (Vela 2.0), ``"vela3"``
            (Vela 3 fast, Vela 3.1 fast, Vela 3.1 pico) or ``"vela3_d3"`` (Vela 3 lite, mini, flash
            and turbo). ``"audit"`` is refused: an audit model runs on :class:`AuditDetector`.
            A ``vela3_d3`` model downloads its base model, at a revision it pins itself, when it
            loads: 1.7 GB (lite), 9.1 GB (mini), 16.8 GB (flash) or 52.2 GB (turbo). It needs
            ``transformers>=5.17`` and places that base model on ``device`` itself. Before it loads,
            its ``vela3_config.json`` and ``router_questions.json`` are read and the detector asks
            with their wording; the toxic wording is the shared one, because the files have none.
        :param loader_kwargs: passed to ``AutoModel.from_pretrained``, for example ``torch_dtype``;
            the ones that say how to reach the hub (``token``, ``cache_dir``,
            ``local_files_only``, ``force_download``, ``endpoint``, ``max_workers``) also reach the
            download. A Vela 3 package takes none.
        :raises ConfigurationError: (``missing_dependency``) the ``vela`` extra is not installed;
            (``model_load_failed``) a local model could not be loaded, a hub id is malformed, or
            the model's files lack a question or a label set a signal needs; (``invalid_config``)
            the dialect is ``audit``, ``local_dir`` is given with a folder, a local Vela 2.0
            folder has no readable ``config.json``, an option is not valid for the dialect, or
            another Vela 3 package is already loaded; (``untrained_part``,
            ``unsupported_signal``) the config asks for a signal the model cannot give.
        :raises UpstreamError: (``model_load_failed``) a hub model could not be downloaded or
            loaded.
        """
        model_id = str(model_id)
        if model_id in AUDIT_MODELS:
            raise _refuse_audit(model_id, "model_id")
        name = dialect if dialect is not None else VELA_MODELS.get(model_id, DEFAULT_DIALECT)
        if name == AuditDialect.name:
            raise _refuse_audit("The audit dialect")
        chosen = get_dialect(name)
        # Fail on an option the model cannot honour before downloading or loading a model.
        _classify(chosen, config or VelaConfig())
        title = Path(model_id).name or model_id
        if chosen.loads_from == "package":
            unknown = sorted(loader_kwargs.keys() - set(HUB_OPTIONS))
            if unknown:
                raise _invalid_option("A Vela 3 package takes no model loader options.", unknown[0])
            _require_runtime(_MIN_TRANSFORMERS_PACKAGE, title)
        elif chosen.wording_in_model_files:
            _require_runtime(_MIN_TRANSFORMERS_PACKAGE, title, _D3_RUNTIME_PACKAGES)
        else:
            # What every Vela 2.0 size needs, before a download; a decoder's own minimum is
            # read from its files once they are there.
            _require_runtime(_MIN_TRANSFORMERS, title)
        is_local = Path(model_id).is_dir()
        folder, commit = _fetch(model_id, revision, local_dir, loader_kwargs)
        if chosen.loads_from != "package" and not chosen.wording_in_model_files:
            # A Vela 2.0 size is read from the files it downloaded, not guessed from its name.
            _check_decoder_runtime(folder, title)
        started = time.perf_counter()
        reported = model_id
        if chosen.loads_from == "package":
            package = PACKAGES[name]
            package_name, built = package.open(folder)
            # The package's own labels can refuse an option, before its code runs.
            _classify(built, config or VelaConfig())
            if is_local:
                reported = package_name
            placed = default_device(device)
            try:
                model = package.load(folder, device)
            except ImportError as exc:
                raise _missing_import(exc) from exc
            except OSError as exc:
                raise model_load_error(model_id, is_local) from exc
        else:
            kwargs: dict[str, Any] = {**loader_kwargs, "trust_remote_code": True}
            built = chosen
            if chosen.wording_in_model_files:
                # Read what the model was trained with before its code runs.
                wording, router = read_d3_package(folder)
                built = Vela3D3Dialect(wording, router)
                placed = default_device(device)
                kwargs["device"] = str(placed)
            try:
                model = AutoModel.from_pretrained(str(folder), **kwargs)
            except ImportError as exc:
                raise _missing_import(exc) from exc
            except OSError as exc:
                raise model_load_error(model_id, is_local) from exc
            if chosen.wording_in_model_files:
                model.eval()
            else:
                placed = place_model(model, device)
                # Vela builds its inference engine on first use; build it now so a call does not.
                getattr(model, "vela2_engine", None)
        version = model_version if is_local else (commit or model_version)
        detector = cls(
            model, config=config, model_id=reported, model_version=version, dialect=built
        )
        detector._load_warnings = _unpinned(model_version if is_local else revision)
        log_model_loaded(logger, reported, version, placed, started)
        return detector

    @classmethod
    def from_server(
        cls,
        base_url: str,
        *,
        model: str,
        api_key: str | None = None,
        timeout: float = 30.0,
        config: VelaConfig | None = None,
        model_version: str | None = None,
        dialect: str = DEFAULT_DIALECT,
    ) -> VelaDetector:
        """Build a detector that calls a SystemOne server (``POST /v1/systemone``).

        No request is sent here, and nothing is read from the environment: the URL and the key
        come from the caller. The server does not report which commit of the model it runs, so
        ``usage`` carries the caller's ``model_version``. The detector holds an HTTP connection
        pool; call :meth:`close` or use it in a ``with`` block when it is no longer needed.

        :param base_url: the server's base URL, for example ``http://127.0.0.1:8001``.
        :param model: the model name the server serves; also the ``model_id`` in ``usage``.
        :param api_key: sent as ``Authorization: Bearer <api_key>``; ``None`` sends no header.
        :param timeout: seconds to wait for the server, per request.
        :param config: options, ``VelaConfig()`` when ``None``.
        :param model_version: version reported in ``usage``.
        :param dialect: the model family's dialect, named by the caller: ``"vela2"`` (the default,
            for a ``vela2_serve.py`` server) or ``"vela3"`` (for the ``vela3_server.py`` script of
            a Vela 3 package). A Vela 3 server cannot be told to ask a call's span questions one
            at a time, so a reply that shows them answered in one pass adds a
            ``grouped_span_pass`` warning to the result; ``VelaConfig.split_span_questions`` asks
            each span question in its own call instead.
        :raises ConfigurationError: (``invalid_config``) ``base_url`` or ``model`` is blank,
            ``base_url`` is not an ``http://`` or ``https://`` URL, or ``timeout`` is not positive;
            (``unsupported_signal``) the server cannot answer a question of the request.
        """
        chosen = get_dialect(dialect)
        if not chosen.servable:
            raise ConfigurationError(
                f"The {dialect!r} family has no server; load it with "
                "AuditDetector.from_pretrained.",
                code="invalid_config",
                param="dialect",
            )
        # Fail on an option the model cannot honour before building a client.
        _classify(chosen, config or VelaConfig())
        client = SystemOneClient(base_url, model=model, api_key=api_key, timeout=timeout)
        return cls(
            client,
            config=config,
            model_id=model,
            model_version=model_version,
            dialect=dialect,
        )


class AuditDetector(_VelaDetectorBase):
    r"""Detect hallucinations and safety signals with a KR Labs audit model.

    The audit models (audit-small, audit-large, audit-9b) answer SystemOne questions through their
    package's own interface, ``inference.AuditModel``, which routes each span question by its
    labels and picks its own thresholds. The detector asks them in the ``audit`` dialect and takes
    the same :class:`VelaConfig` as :class:`VelaDetector`; every signal, part and granularity they
    can give is in the audit table of the support matrix in the documentation. audit-small asks
    its decisions with the wording of its own ``questions.json``; audit-large and audit-9b send
    theirs to their d3 base model, with the d3 question ids and wording. An audit model has no
    server.

    Example::

        detector = AuditDetector.from_pretrained("KRLabsOrg/audit-small", revision="<commit>")

    :param model: a loaded audit model, or any object with a
        ``system_one(state=..., questions=...)`` method that answers like one.
    :param config: options, ``VelaConfig()`` when ``None``.
    :param model_id: id reported in ``usage``.
    :param model_version: version reported in ``usage``.
    :param dialect: the audit dialect worded by the package; audit-small's wording when ``None``.
    """

    def __init__(
        self,
        model: Any,  # noqa: ANN401
        *,
        config: VelaConfig | None = None,
        model_id: str | None = None,
        model_version: str | None = None,
        dialect: AuditDialect | None = None,
    ) -> None:
        """Build the detector from a loaded model."""
        super().__init__(
            model,
            config=config,
            model_id=model_id,
            model_version=model_version,
            dialect=dialect if dialect is not None else AuditDialect(),
        )

    @classmethod
    def from_pretrained(
        cls,
        model_id: str | Path,
        *,
        revision: str | None = None,
        local_dir: str | Path | None = None,
        device: torch.device | str | None = None,
        config: VelaConfig | None = None,
        model_version: str | None = None,
        **loader_kwargs: Any,  # noqa: ANN401
    ) -> AuditDetector:
        """Download the audit model for ``model_id`` and build the detector.

        A hub id is downloaded as real files into ``<local_dir>/<org>/<name>`` and loaded from that
        folder, as :meth:`VelaDetector.from_pretrained` does; a local folder is loaded in place.
        The labels and the decision questions the detector asks with are read from the package's
        own files before its code runs. audit-large and audit-9b then download their d3 base model,
        at a revision they pin themselves.

        **The package's own Python code runs in your process**, so pin ``revision`` to a commit you
        have reviewed: a revision that is not a full 40-character commit hash makes every result
        carry an ``unpinned_revision`` warning. For a local folder, ``model_version`` is the pin.
        One audit package fits one process: a second, different one is refused with a
        ``ConfigurationError``; loading the same one again is allowed.

        :param model_id: Hugging Face id or local folder.
        :param revision: branch, tag or commit of the model repository; pin a commit.
        :param local_dir: the folder hub ids are downloaded into, one folder per repo;
            ``~/.cache/lettucedetect/models`` when ``None``. Not accepted with a local folder.
        :param device: device for the model; CUDA when available, else CPU, when ``None``.
        :param config: options, ``VelaConfig()`` when ``None``.
        :param model_version: version reported in ``usage`` for a local folder. For a hub id the
            commit of the download is used and this is only the fallback.
        :param loader_kwargs: ``token``, ``cache_dir``, ``local_files_only``,
            ``force_download``, ``endpoint`` and ``max_workers`` go to the download. audit-large and
            audit-9b pass the rest to their package's ``AuditModel.from_pretrained``, which hands
            them to the d3 runtime (``batch_size``, for example); audit-small takes no others.
        :raises ConfigurationError: (``invalid_config``) an option is not valid for the model,
            audit-small is given a loader option, ``local_dir`` is given with a folder, or another
            audit package is already loaded; (``untrained_part``, ``unsupported_signal``) the config asks for a
            signal the model cannot give; (``model_load_failed``) the folder is not an audit
            package or its files lack the wording; (``missing_dependency``) the runtime is not
            installed or too old.
        :raises UpstreamError: (``model_load_failed``) a hub model could not be downloaded.
        """
        model_id = str(model_id)
        # Fail on an option the model cannot honour before downloading anything.
        _classify(AuditDialect(), config or VelaConfig())
        _require_runtime(_MIN_TRANSFORMERS_PACKAGE, Path(model_id).name or model_id)
        is_local = Path(model_id).is_dir()
        folder, commit = _fetch(model_id, revision, local_dir, loader_kwargs)
        name, dialect = open_audit(folder)
        _classify(dialect, config or VelaConfig())
        package_options = {k: v for k, v in loader_kwargs.items() if k not in HUB_OPTIONS}
        if package_options and dialect.wording.router is None:
            option = sorted(package_options)[0]
            raise _invalid_option(
                f"audit-small does not accept {option!r}; it takes the download options "
                f"{', '.join(HUB_OPTIONS)}.",
                option,
            )
        started = time.perf_counter()
        try:
            model = load_audit(folder, device, **package_options)
        except ImportError as exc:
            raise _missing_import(exc) from exc
        except OSError as exc:
            raise model_load_error(model_id, is_local) from exc
        reported = name if is_local else model_id
        version = model_version if is_local else (commit or model_version)
        detector = cls(
            model, config=config, model_id=reported, model_version=version, dialect=dialect
        )
        detector._load_warnings = _unpinned(model_version if is_local else revision)
        log_model_loaded(logger, reported, version, default_device(device), started)
        return detector
