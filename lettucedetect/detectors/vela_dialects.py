"""The SystemOne dialects a :class:`VelaDetector` can speak.

Vela 2.0, audit-small and vela3-fast all answer ``system_one(state, questions)`` but disagree on
the state keys, where the spans are in the reply, what the score is called and how an error is
reported. One small class per model holds those differences; the detector keeps the lock, usage,
warnings and the typed errors.
"""

from __future__ import annotations

import numbers
from typing import Any, Literal

from lettucedetect.detectors.errors import InvalidInputError, UpstreamError
from lettucedetect.detectors.types import DetectedSpan

__all__ = ["DIALECTS", "Dialect", "DialectName", "invalid_output"]

DialectName = Literal["vela2", "audit", "vela3"]


def invalid_output(message: str) -> UpstreamError:
    """Build the error for a reply that does not have the SystemOne span shape."""
    return UpstreamError(
        f"Vela returned an unreadable reply: {message}. Check that the model speaks SystemOne.",
        code="invalid_model_output",
        service="vela",
    )


def is_int(value: object) -> bool:
    """Whether ``value`` is an integer (NumPy integers included) and not a bool."""
    return isinstance(value, numbers.Integral) and not isinstance(value, bool)


def is_number(value: object) -> bool:
    """Whether ``value`` is a real number (NumPy floats included) and not a bool."""
    return isinstance(value, numbers.Real) and not isinstance(value, bool)


class Dialect:
    """One model's way of speaking SystemOne for the hallucination span question.

    :cvar name: the value of ``VelaConfig.dialect``.
    :cvar context_key: the state key that carries the request and the sources.
    :cvar score_key: the span key that carries the score.
    :cvar max_length_applies: whether reaching ``VelaConfig.max_length`` means the input was cut.
    :cvar fixed_question: the model routes a question by its label set and ignores its wording, so
        a custom ``instructions`` or ``criteria`` has no effect and is refused.
    """

    name: DialectName
    context_key: str = "source"
    score_key: str = "probability"
    max_length_applies: bool = True
    fixed_question: bool = False

    def state(self, context: str, answer: str) -> dict[str, str]:
        """Return the SystemOne state for the joined context and the answer."""
        return {self.context_key: context, "answer": answer}

    def question_reply(self, reply: dict[str, Any], question_id: str) -> dict[str, Any] | None:
        """Return the reply of one question, or ``None`` when the reply does not have it."""
        answers = reply.get("answers")
        item = answers.get(question_id) if isinstance(answers, dict) else None
        return item if isinstance(item, dict) else None

    def check_errors(self, reply: dict[str, Any], question_id: str) -> None:
        """Raise the typed error for an error the model reports inside the reply.

        The message of the model is never repeated: it can quote the input.
        """

    def decision_score(self, reply: dict[str, Any], question_id: str, label: str) -> float:
        """Return the probability of ``label`` for a decision question.

        :raises UpstreamError: (``invalid_model_output``) the reply has no such score.
        """
        item = self.question_reply(reply, question_id)
        probabilities = item.get("probabilities") if item is not None else None
        value = probabilities.get(label) if isinstance(probabilities, dict) else None
        return _unit_interval(value, f"the probability of {label!r}")

    def span_items(self, reply: dict[str, Any], question_id: str) -> list[Any]:
        """Return the raw span list of one question.

        :raises UpstreamError: (``invalid_model_output``) the reply has no span list for it.
        """
        item = self.question_reply(reply, question_id)
        items = item.get("spans") if item is not None else None
        if not isinstance(items, list):
            raise invalid_output("it has no span list for the hallucination question")
        return items

    def parse_spans(
        self,
        reply: dict[str, Any],
        question_id: str,
        answer: str,
        criteria: dict[str, str],
    ) -> list[DetectedSpan]:
        """Map the model's spans to detected spans.

        The span text is taken from the answer, so it always matches the offsets. With more than
        one criterion the label goes into ``category``; with one it says nothing and is dropped.

        :raises UpstreamError: (``invalid_model_output``) a span is missing or malformed.
        """
        labelled = len(criteria) > 1
        spans = []
        for index, item in enumerate(self.span_items(reply, question_id)):
            if not isinstance(item, dict):
                raise invalid_output(f"spans[{index}] is not an object")
            start, end = item.get("start"), item.get("end")
            score = item.get(self.score_key)
            if not (is_int(start) and is_int(end) and 0 <= start < end <= len(answer)):
                raise invalid_output(f"spans[{index}] has offsets outside the answer")
            if not (is_number(score) and 0.0 <= score <= 1.0):
                raise invalid_output(f"spans[{index}] has a score outside [0, 1]")
            category = None
            if labelled:
                category = item.get("label")
                if not isinstance(category, str) or category not in criteria:
                    raise invalid_output(f"spans[{index}] has a label that is not a criterion")
            start, end = int(start), int(end)
            spans.append(
                DetectedSpan(
                    start=start,
                    end=end,
                    text=answer[start:end],
                    score=float(score),
                    category=category,
                )
            )
        return spans


def _unit_interval(value: object, where: str) -> float:
    """Return ``value`` as a float in [0, 1].

    :raises UpstreamError: (``invalid_model_output``) it is not a number in [0, 1].
    """
    if not (is_number(value) and 0.0 <= value <= 1.0):  # type: ignore[operator]
        raise invalid_output(f"{where} is not a score in [0, 1]")
    return float(value)  # type: ignore[arg-type]


class Vela2Dialect(Dialect):
    """Vela 2.0: ``source`` and ``answer``, spans at ``reply["spans"][id]`` with ``probability``.

    It raises a ``ValueError`` for a request it rejects, which the detector maps; nothing is
    reported inside the reply.
    """

    name: DialectName = "vela2"

    def decision_score(self, reply: dict[str, Any], question_id: str, label: str) -> float:
        """Return ``answers[question_id]["noul"]``, the probability of the yes answer."""
        item = self.question_reply(reply, question_id)
        return _unit_interval(item.get("noul") if item is not None else None, "noul")

    def span_items(self, reply: dict[str, Any], question_id: str) -> list[Any]:
        """Return ``reply["spans"][question_id]``."""
        spans_by_question = reply.get("spans")
        items = spans_by_question.get(question_id) if isinstance(spans_by_question, dict) else None
        if not isinstance(items, list):
            raise invalid_output("it has no span list for the hallucination question")
        return items


class _InBandDialect(Dialect):
    """Shared by the models that report an error inside ``answers[id]`` instead of raising."""

    context_key = "context"
    score_key = "score"
    max_length_applies = False

    def check_errors(self, reply: dict[str, Any], question_id: str) -> None:
        """Map ``answers[id]["error"]`` to a typed error.

        :raises InvalidInputError: (``input_too_long``) the model refused the input as too long.
        :raises UpstreamError: (``invalid_model_output``) the model rejected the question.
        """
        item = self.question_reply(reply, question_id)
        error = item.get("error") if item is not None else None
        if error is None:
            return
        if error == "unsupported":
            raise InvalidInputError(
                "The input does not fit the model's token window; pass a shorter input.",
                code="input_too_long",
                param="request",
            )
        raise UpstreamError(
            "Vela rejected the request. Check that the model speaks SystemOne.",
            code="invalid_model_output",
            service="vela",
        )


class AuditDialect(_InBandDialect):
    """audit-small: named parts, spans at ``answers[id]["spans"]`` with ``score``.

    The model routes a question by its label set and ignores the question's wording, so the
    hallucination question is fixed: ``unsupported`` is the label of its halu route.
    """

    name: DialectName = "audit"
    fixed_question = True


class Vela3Dialect(_InBandDialect):
    """vela3-fast: ``user``, ``context`` and ``answer`` only, spans at ``answers[id]["spans"]``.

    A span carries both ``probability`` and ``score``; ``score`` is read, as for audit-small.
    """

    name: DialectName = "vela3"


DIALECTS: dict[str, Dialect] = {
    dialect.name: dialect for dialect in (Vela2Dialect(), AuditDialect(), Vela3Dialect())
}
