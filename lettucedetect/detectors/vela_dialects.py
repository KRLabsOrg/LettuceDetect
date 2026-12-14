"""Dialects of the Vela detector: how a request becomes SystemOne questions and a reply spans.

A dialect owns the state mapping, the question set, the reply parsing and the thresholds of one
model family. The detector keeps the lock, usage, warnings and error mapping. The caller names the
dialect when the detector is built; it is never guessed from a reply.
"""

from __future__ import annotations

import numbers
from typing import TYPE_CHECKING, Any, Protocol

from lettucedetect.detectors.errors import ConfigurationError, InvalidInputError, UpstreamError
from lettucedetect.detectors.types import DetectedSpan, DetectRequest, SourcesInput

if TYPE_CHECKING:
    from lettucedetect.detectors.vela import VelaConfig

__all__ = ["DEFAULT_DIALECT", "VelaDialect", "get_dialect"]

DEFAULT_DIALECT = "vela2"

# The hallucination question as Vela 2.0 documents it (``halu_schema`` in calibration.json).
DEFAULT_INSTRUCTIONS = "Which spans of the answer are not supported by the context?"
DEFAULT_CRITERIA = {"unsupported": "a claim not supported by the context"}

# Id of the span question in the SystemOne request and reply.
_QUESTION_ID = "halu"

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

    def state(self, request: DetectRequest) -> dict[str, str]:
        """Return the SystemOne state for a request.

        :raises InvalidInputError: (``empty_context``) there is nothing to check against.
        """
        ...

    def questions(self, config: VelaConfig) -> dict[str, dict[str, Any]]:
        """Return the SystemOne questions, with the threshold the config asks for."""
        ...

    def parse_spans(
        self, reply: dict[str, Any], answer: str, config: VelaConfig
    ) -> list[DetectedSpan]:
        """Map the reply to detected spans.

        :raises UpstreamError: (``invalid_model_output``) a span is missing or malformed.
        """
        ...

    def input_tokens(self, reply: dict[str, Any]) -> int | None:
        """Return the reply's input token count, ``None`` when the model does not report it.

        :raises UpstreamError: (``invalid_model_output``) the count is malformed.
        """
        ...


class Vela2Dialect:
    r"""Vela 2.0: state keys ``source`` and ``answer``, one ``halu`` span question.

    For ``SourcesInput`` the source is ``"User request: <question>\n\n<sources>"``. A blank
    question or blank sources are left out, since Vela rejects an empty part. Without a threshold
    in the config, the model's calibrated threshold applies.
    """

    name = "vela2"

    def state(self, request: DetectRequest) -> dict[str, str]:
        """Return ``source`` and ``answer``."""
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
        return {"source": source, "answer": request.answer}

    def questions(self, config: VelaConfig) -> dict[str, dict[str, Any]]:
        """Return the one span question, which targets the answer."""
        question: dict[str, Any] = {
            "type": "span",
            "instructions": config.instructions,
            "criteria": dict(config.criteria),
        }
        if config.threshold is not None:
            question["threshold"] = config.threshold
        return {_QUESTION_ID: question}

    def parse_spans(
        self, reply: dict[str, Any], answer: str, config: VelaConfig
    ) -> list[DetectedSpan]:
        """Map Vela's ``{label, start, end, text, probability}`` spans to detected spans.

        The span text is taken from the answer, so it always matches the offsets. With more than
        one criterion the label goes into ``category``; with one it says nothing and is dropped.
        """
        labelled = len(config.criteria) > 1
        spans_by_question = reply.get("spans")
        items = spans_by_question.get(_QUESTION_ID) if isinstance(spans_by_question, dict) else None
        if not isinstance(items, list):
            raise _invalid_output("it has no span list for the hallucination question")
        spans = []
        for index, item in enumerate(items):
            if not isinstance(item, dict):
                raise _invalid_output(f"spans[{index}] is not an object")
            start, end, probability = item.get("start"), item.get("end"), item.get("probability")
            if not (_is_int(start) and _is_int(end) and 0 <= start < end <= len(answer)):
                raise _invalid_output(f"spans[{index}] has offsets outside the answer")
            if not (_is_number(probability) and 0.0 <= probability <= 1.0):
                raise _invalid_output(f"spans[{index}] has a probability outside [0, 1]")
            category = None
            if labelled:
                category = item.get("label")
                if not isinstance(category, str) or category not in config.criteria:
                    raise _invalid_output(f"spans[{index}] has a label that is not a criterion")
            start, end = int(start), int(end)
            spans.append(
                DetectedSpan(
                    start=start,
                    end=end,
                    text=answer[start:end],
                    score=float(probability),
                    category=category,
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
