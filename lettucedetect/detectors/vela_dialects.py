"""Dialects of the Vela detector: how a request becomes SystemOne questions and a reply spans.

A dialect owns the state mapping, the question set, the reply parsing and the thresholds of one
model family. The detector keeps the lock, usage, warnings and error mapping. The caller names the
dialect when the detector is built; it is never guessed from a reply.
"""

from __future__ import annotations

import numbers
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Protocol

from lettucedetect.detectors.errors import ConfigurationError, InvalidInputError, UpstreamError
from lettucedetect.detectors.types import (
    DetectedSpan,
    DetectRequest,
    Part,
    Signal,
    SourcesInput,
)

if TYPE_CHECKING:
    from lettucedetect.detectors.vela import VelaConfig

__all__ = [
    "ALLOWED_PARTS",
    "DEFAULT_DIALECT",
    "DEFAULT_PARTS",
    "SIGNALS",
    "Ask",
    "Granularity",
    "Parsed",
    "Scan",
    "Support",
    "VelaDialect",
    "get_dialect",
    "scans_for",
    "score_key",
]

DEFAULT_DIALECT = "vela2"

# The hallucination question as Vela 2.0 documents it (``halu_schema`` in calibration.json).
DEFAULT_INSTRUCTIONS = "Which spans of the answer are not supported by the context?"
DEFAULT_CRITERIA = {"unsupported": "a claim not supported by the context"}

# Id of the hallucination span question in the SystemOne request and reply.
_QUESTION_ID = "halu"

# The question the 17 trained PII types are asked with (``pii_schema`` in calibration.json).
_PII_INSTRUCTIONS = "Which spans are personal information?"
_PII_LABELS = {
    "AGE": "a person's age",
    "CREDIT_CARD": "a payment card number",
    "DATE_TIME": "a date, time or date of birth",
    "DOMAIN_NAME": "an internet domain name or website address",
    "EMAIL_ADDRESS": "an e-mail address",
    "GPE": "a country, city, state or other geopolitical place",
    "IBAN_CODE": "an international bank account number (IBAN)",
    "IP_ADDRESS": "an IPv4 or IPv6 address",
    "NRP": "a nationality, religious or political group",
    "ORGANIZATION": "the name of a company, institution or other organisation",
    "PERSON": "a person's name",
    "PHONE_NUMBER": "a telephone number",
    "STREET_ADDRESS": "a street address or postal address",
    "TITLE": "a personal or professional title such as Dr. or Mrs.",
    "US_DRIVER_LICENSE": "a US driver's licence number",
    "US_SSN": "a US social security number",
    "ZIP_CODE": "a postal or ZIP code",
}

SIGNALS: tuple[Signal, ...] = ("hallucination", "pii", "toxic", "attack", "unsafe")

# The parts each signal can be asked over, and the ones it is asked over unless the config says
# otherwise. Only the attack signal scans sources; hallucination needs the answer.
ALLOWED_PARTS: dict[Signal, tuple[Part, ...]] = {
    "hallucination": ("answer",),
    "pii": ("request", "answer"),
    "toxic": ("request", "answer"),
    "attack": ("request", "source"),
    "unsafe": ("request",),
}
DEFAULT_PARTS: dict[Signal, tuple[Part, ...]] = {
    "hallucination": ("answer",),
    "pii": ("request", "answer"),
    "toxic": ("request", "answer"),
    "attack": ("request",),
    "unsafe": ("request",),
}

Granularity = Literal["span", "score"]
Support = Literal["trained", "untrained", "unsupported"]

_SPAN_SIGNALS: frozenset[Signal] = frozenset({"hallucination", "pii", "toxic"})


@dataclass(frozen=True)
class Scan:
    """One thing to ask: a signal about a part of the request, as spans or as a score."""

    signal: Signal
    part: Part
    granularity: Granularity


def scans_for(config: VelaConfig) -> list[Scan]:
    """Return what the config asks, in a fixed order: signals as listed, parts as listed."""
    scans = []
    for signal in config.signals:
        granularity: Granularity = "span" if signal in _SPAN_SIGNALS else "score"
        parts = config.parts.get(signal, DEFAULT_PARTS[signal])
        scans.extend(Scan(signal, part, granularity) for part in parts)
    return scans


def score_key(scan: Scan) -> str:
    """Return the key of ``Detection.scores`` a score scan fills: ``attack:source``, ``attack``."""
    return scan.signal if scan.part == "request" else f"{scan.signal}:{scan.part}"


@dataclass(frozen=True)
class Ask:
    """What goes to the model for one request.

    :param state: the SystemOne state.
    :param questions: the SystemOne questions by id.
    :param asked: the scan each question id answers.
    """

    state: dict[str, str]
    questions: dict[str, dict[str, Any]]
    asked: dict[str, Scan]


@dataclass(frozen=True)
class Parsed:
    """What the reply says: spans and request scores."""

    spans: list[DetectedSpan]
    scores: dict[str, float]


# How Vela's hallucination question was trained to see a question: in front of the context, as
# "User request: <question>\n\n<context>" (``detect_hallucination`` in the model's code).
_REQUEST_PREFIX = "User request: "


def _invalid_output(message: str) -> UpstreamError:
    """Build the error for a reply that does not have the SystemOne span shape."""
    return UpstreamError(
        f"Vela returned an unreadable reply: {message}. Check that the model speaks SystemOne.",
        code="invalid_model_output",
        service="vela",
    )


def _is_int(value: object) -> bool:
    """Whether ``value`` is an integer (NumPy integers included) and not a bool."""
    return isinstance(value, numbers.Integral) and not isinstance(value, bool)


def _is_number(value: object) -> bool:
    """Whether ``value`` is a real number (NumPy floats included) and not a bool."""
    return isinstance(value, numbers.Real) and not isinstance(value, bool)


class VelaDialect(Protocol):
    """What the detector needs from a model family."""

    name: str

    def support(self, scan: Scan) -> Support:
        """Return how the model family stands on a scan: its cell of the support matrix."""
        ...

    def check_config(self, config: VelaConfig) -> None:
        """Reject an option the family cannot honour, such as an untrained label.

        :raises ConfigurationError: (``invalid_config``) an option is not valid for this family.
        """
        ...

    def ask(self, request: DetectRequest, scans: list[Scan], config: VelaConfig) -> Ask | None:
        """Return the state and questions for the scans that have text to scan in the request.

        A scan whose part is missing or blank is left out. ``None`` means there is nothing to ask.

        :raises InvalidInputError: (``empty_context``) hallucination is asked and there is nothing
            to check against.
        """
        ...

    def parse(
        self, reply: dict[str, Any], request: DetectRequest, ask: Ask, config: VelaConfig
    ) -> Parsed:
        """Map the reply to spans and scores.

        :raises UpstreamError: (``invalid_model_output``) a span is missing or malformed.
        """
        ...

    def input_tokens(self, reply: dict[str, Any]) -> int | None:
        """Return the reply's input token count, ``None`` when the model does not report it.

        :raises UpstreamError: (``invalid_model_output``) the count is malformed.
        """
        ...


def _request_text(request: DetectRequest) -> str:
    """Return the text of the request part: the question, or the prompt; blank gives ``""``."""
    text = (request.question if isinstance(request, SourcesInput) else request.prompt) or ""
    return text if text.strip() else ""


class Vela2Dialect:
    r"""Vela 2.0: state keys ``request``, ``source`` and ``answer``, span questions ``over`` them.

    Hallucination is one ``halu`` question over the answer. For ``SourcesInput`` its ``source`` is
    ``"User request: <question>\n\n<sources>"``. A blank question or blank sources are left out,
    since Vela rejects an empty part. Personal data is one question per part, ``pii_request`` over
    the ``request`` key (the question, or the prompt) and ``pii_answer`` over the answer. Without
    a threshold in the config, the model's calibrated threshold applies: it follows the question
    id for ``halu`` and the 17 personal-data labels for the PII questions.
    """

    name = "vela2"

    _SUPPORTED: frozenset[tuple[Signal, Part]] = frozenset(
        {("hallucination", "answer"), ("pii", "request"), ("pii", "answer")}
    )

    def support(self, scan: Scan) -> Support:
        """Return ``trained`` for hallucination and personal data over the parts it was trained on."""
        if scan.granularity == "span" and (scan.signal, scan.part) in self._SUPPORTED:
            return "trained"
        return "unsupported"

    def check_config(self, config: VelaConfig) -> None:
        """Reject a personal-data label that is not one of the 17 trained types."""
        unknown = [label for label in config.pii_labels or () if label not in _PII_LABELS]
        if unknown:
            raise ConfigurationError(
                f"Vela 2.0 was not trained on the personal-data type {unknown[0]!r}; "
                f"choose from: {', '.join(_PII_LABELS)}.",
                code="invalid_config",
                param="pii_labels",
            )

    def _source(self, request: DetectRequest) -> str:
        """Return the hallucination context of a request, in the format Vela was trained on."""
        if isinstance(request, SourcesInput):
            parts = []
            if request.question and request.question.strip():
                parts.append(_REQUEST_PREFIX + request.question)
            parts.extend(chunk.text for chunk in request.sources if chunk.text.strip())
            source = "\n\n".join(parts)
        else:
            source = request.prompt if request.prompt.strip() else ""
        if not source:
            raise InvalidInputError(
                "The request has no context to check the answer against; pass non-empty "
                "sources, a question or a prompt.",
                code="empty_context",
                param="request",
            )
        return source

    def ask(self, request: DetectRequest, scans: list[Scan], config: VelaConfig) -> Ask | None:
        """Return the state and the span questions of the scans that have text."""
        wants_halu = any(scan.signal == "hallucination" for scan in scans)
        source = self._source(request) if wants_halu else ""
        request_text = _request_text(request)
        answer = request.answer if request.answer and request.answer.strip() else ""
        texts = {"request": request_text, "answer": answer}
        state: dict[str, str] = {}
        questions: dict[str, dict[str, Any]] = {}
        asked: dict[str, Scan] = {}
        for scan in scans:
            if not texts.get(scan.part):
                continue
            if scan.signal == "hallucination":
                state["source"] = source
                qid, question = _QUESTION_ID, self._halu_question(config)
            else:
                qid, question = f"pii_{scan.part}", self._pii_question(scan.part, config)
            state[scan.part] = texts[scan.part]
            questions[qid] = question
            asked[qid] = scan
        return Ask(state, questions, asked) if asked else None

    @staticmethod
    def _halu_question(config: VelaConfig) -> dict[str, Any]:
        """Return the hallucination span question, over the answer by default."""
        question: dict[str, Any] = {
            "type": "span",
            "instructions": config.instructions,
            "criteria": dict(config.criteria),
        }
        if config.threshold is not None:
            question["threshold"] = config.threshold
        return question

    @staticmethod
    def _pii_question(part: Part, config: VelaConfig) -> dict[str, Any]:
        """Return the personal-data span question over a part, for the configured types."""
        labels = config.pii_labels or tuple(_PII_LABELS)
        question: dict[str, Any] = {
            "type": "span",
            "instructions": _PII_INSTRUCTIONS,
            "criteria": {label: _PII_LABELS[label] for label in labels},
            "over": part,
        }
        if config.pii_threshold is not None:
            question["threshold"] = config.pii_threshold
        return question

    def parse(
        self, reply: dict[str, Any], request: DetectRequest, ask: Ask, config: VelaConfig
    ) -> Parsed:
        """Map Vela's ``{label, start, end, text, probability}`` spans to detected spans.

        The span text is taken from the part the question was asked over, so it always matches the
        offsets. Hallucination puts the label into ``category`` when the config has more than one
        criterion; personal data always does, since the label is the type.
        """
        spans_by_question = reply.get("spans")
        if not isinstance(spans_by_question, dict):
            spans_by_question = {}
        tag = config.signals != ("hallucination",)
        texts = {"request": _request_text(request), "answer": request.answer or ""}
        spans: list[DetectedSpan] = []
        for qid, scan in ask.asked.items():
            items = spans_by_question.get(qid)
            if not isinstance(items, list):
                raise _invalid_output(f"it has no span list for the {scan.signal} question")
            criteria = ask.questions[qid]["criteria"]
            labelled = scan.signal != "hallucination" or len(criteria) > 1
            spans.extend(self._parse_spans(items, texts[scan.part], scan, criteria, labelled, tag))
        return Parsed(spans=spans, scores={})

    @staticmethod
    def _parse_spans(
        items: list[Any],
        text: str,
        scan: Scan,
        criteria: dict[str, str],
        labelled: bool,
        tag: bool,
    ) -> list[DetectedSpan]:
        """Map the span items of one question; ``text`` is the part they index."""
        spans = []
        for index, item in enumerate(items):
            if not isinstance(item, dict):
                raise _invalid_output(f"spans[{index}] is not an object")
            start, end, probability = item.get("start"), item.get("end"), item.get("probability")
            if not (_is_int(start) and _is_int(end) and 0 <= start < end <= len(text)):
                raise _invalid_output(f"spans[{index}] has offsets outside the {scan.part}")
            if not (_is_number(probability) and 0.0 <= probability <= 1.0):
                raise _invalid_output(f"spans[{index}] has a probability outside [0, 1]")
            category = None
            if labelled:
                category = item.get("label")
                if not isinstance(category, str) or category not in criteria:
                    raise _invalid_output(f"spans[{index}] has a label that is not a criterion")
            start, end = int(start), int(end)
            spans.append(
                DetectedSpan(
                    start=start,
                    end=end,
                    text=text[start:end],
                    score=float(probability),
                    category=category,
                    signal=scan.signal if tag else None,
                    part=scan.part,
                )
            )
        return spans

    def input_tokens(self, reply: dict[str, Any]) -> int | None:
        """Return ``usage.input_tokens`` of the reply."""
        usage = reply.get("usage")
        value = usage.get("input_tokens") if isinstance(usage, dict) else None
        if value is None:
            return None
        if not _is_int(value) or value < 0:
            raise _invalid_output("usage.input_tokens is not a non-negative integer")
        return int(value)


_DIALECTS: dict[str, VelaDialect] = {"vela2": Vela2Dialect()}


def get_dialect(name: str) -> VelaDialect:
    """Return the dialect called ``name``.

    :raises ConfigurationError: (``invalid_config``, ``param="dialect"``) the name is unknown.
    """
    dialect = _DIALECTS.get(name) if isinstance(name, str) else None
    if dialect is None:
        raise ConfigurationError(
            f"Unknown Vela dialect {name!r}; choose one of: {', '.join(sorted(_DIALECTS))}.",
            code="invalid_config",
            param="dialect",
        )
    return dialect
