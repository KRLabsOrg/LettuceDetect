"""Tests for ``VelaDetector.from_server`` with the ``vela3`` dialect: offline, on a mock transport.

``ServedVela3`` answers like a Vela 3 package's ``vela3_server.py``: the request body is the
SystemOne state and questions, the reply is what ``system_one`` returns, a question over the input
limit is a 422 whose detail says so, and any other failed question is a 422 that lists it. The
model behind it is the fake of ``test_vela3_pytest``. All text and replies are made up.
"""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from lettucedetect.detectors import VelaConfig, VelaDetector, vela_client
from lettucedetect.detectors.errors import ConfigurationError, InvalidInputError, UpstreamError
from tests.test_vela3_pytest import (
    ATTACK_WORDING,
    HALU_WORDING,
    HARMFUL_REQUEST_WORDING,
    PII_WORDING,
    SOURCES,
    TOXIC_WORDING,
    FakeVela3,
)

BASE_URL = "http://vela3.test"
MODEL = "vllm-sr/vela3.1-pico-150m"
SECRET = "ZEBRA-MODEL-MESSAGE"  # noqa: S105
CAPACITY = "longer than the maximum model length"


class OnePassVela3(FakeVela3):
    """A package that answers a call's span questions in one pass, as Vela 3.1 pico does."""

    def system_one(self, state: dict[str, str], questions: dict[str, dict[str, Any]]) -> dict:
        """Answer like ``FakeVela3``, with every span answer marked as one pass."""
        reply = super().system_one(state, questions)
        for answer in reply["answers"].values():
            if answer["type"] == "span":
                answer["head"] = "one_pass"
        reply["passes"] = 1
        return reply


class ServedVela3:
    """The HTTP face of a Vela 3 package, with the requests it got."""

    def __init__(self, model: FakeVela3 | None = None) -> None:
        """Serve ``model``, a fake package by default."""
        self.model = model or FakeVela3()
        self.requests: list[dict[str, Any]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        """Answer one ``POST /v1/systemone`` like ``vela3_server.py``."""
        body = json.loads(request.content)
        self.requests.append(body)
        reply = self.model.system_one(body["state"], body["questions"])
        errors = {k: a for k, a in reply["answers"].items() if "error" in a}
        over = [
            a for a in errors.values() if a["error"] == "unsupported" or CAPACITY in a["message"]
        ]
        if over:
            detail = f"input {CAPACITY} (32768 tokens per question): {over[0]['message']}"
            return httpx.Response(422, json={"detail": detail})
        if errors:
            invalid = {k: a["message"] for k, a in errors.items()}
            return httpx.Response(422, json={"detail": {"invalid_questions": invalid}})
        return httpx.Response(200, json=reply)


@pytest.fixture
def serve(monkeypatch):
    """Route every ``httpx.Client`` that ``SystemOneClient`` builds to the ``ServedVela3`` given."""
    real_client = httpx.Client

    def serving(served: ServedVela3) -> ServedVela3:
        def build(**kwargs: Any) -> httpx.Client:  # noqa: ANN401
            return real_client(**kwargs, transport=httpx.MockTransport(served))

        monkeypatch.setattr(vela_client.httpx, "Client", build)
        return served

    return serving


def _detector(**config: Any) -> VelaDetector:  # noqa: ANN401
    return VelaDetector.from_server(
        BASE_URL, model=MODEL, dialect="vela3", config=VelaConfig(**config)
    )


# -- the dialect over a server --------------------------------------------------------------------


def test_a_served_vela3_model_gets_the_vela3_state_and_questions_and_answers_in_spans(serve):
    served = serve(ServedVela3())

    with _detector(signals=("hallucination", "pii", "attack")) as detector:
        result = detector.detect(SOURCES)

    assert detector.dialect == "vela3"
    (body,) = served.requests
    assert set(body) == {"state", "model", "questions"}
    assert set(body["state"]) == {"user", "context", "answer"}
    assert {q["instructions"] for q in body["questions"].values()} == {
        HALU_WORDING,
        PII_WORDING,
        ATTACK_WORDING,
    }
    assert {span.signal for span in result.spans} == {"hallucination", "pii"}
    # The question has no attack in it, so the attack score over the request is low.
    assert result.scores == {"attack": pytest.approx(0.04)}


# -- failed requests become typed errors ---------------------------------------------------------


def test_a_server_that_says_the_input_is_too_long_raises_input_too_long(serve):
    model = FakeVela3(
        errors={
            PII_WORDING: {
                "type": "span",
                "error": "unsupported",
                "message": f"{SECRET} {CAPACITY}",
            }
        }
    )
    serve(ServedVela3(model))

    with pytest.raises(InvalidInputError) as info, _detector(signals=("hallucination", "pii")) as d:
        d.detect(SOURCES)

    assert info.value.code == "input_too_long"
    assert info.value.param == "request"
    assert SECRET not in str(info.value)


def test_a_question_the_server_lists_as_invalid_is_a_configuration_error(serve):
    model = FakeVela3(
        errors={
            PII_WORDING: {
                "type": "span",
                "error": "invalid_question",
                "message": f"{SECRET} unknown label",
            }
        }
    )
    serve(ServedVela3(model))

    with (
        pytest.raises(ConfigurationError) as info,
        _detector(signals=("hallucination", "pii")) as d,
    ):
        d.detect(SOURCES)

    assert info.value.code == "unsupported_signal"
    assert info.value.param == "signals"
    assert SECRET not in str(info.value)


def test_an_invalid_question_that_says_it_is_too_long_raises_input_too_long(serve):
    # A message that names the length without the server's capacity wording is listed per question.
    model = FakeVela3(
        errors={
            TOXIC_WORDING: {
                "type": "span",
                "error": "invalid_question",
                "message": "the input is longer than 32768 tokens",
            }
        }
    )
    serve(ServedVela3(model))

    with pytest.raises(InvalidInputError) as info, _detector(signals=("toxic",)) as d:
        d.detect(SOURCES)

    assert info.value.code == "input_too_long"


def test_a_failed_question_that_is_not_an_unsupported_one_is_an_upstream_error(serve):
    model = FakeVela3(
        errors={
            PII_WORDING: {
                "type": "span",
                "error": "invalid_question",
                "message": f"{SECRET} internal failure",
            }
        }
    )
    serve(ServedVela3(model))

    with (
        pytest.raises(UpstreamError) as info,
        _detector(signals=("hallucination", "pii")) as d,
    ):
        d.detect(SOURCES)

    assert info.value.code == "invalid_model_output"
    assert SECRET not in str(info.value)


@pytest.mark.parametrize(
    "reason",
    ["invalid output from the model", "label head returned nothing", "unknown failure"],
)
def test_a_model_fault_that_names_invalid_or_label_is_not_read_as_unsupported(serve, reason):
    model = FakeVela3(
        errors={PII_WORDING: {"type": "span", "error": "invalid_question", "message": reason}}
    )
    serve(ServedVela3(model))

    with (
        pytest.raises(UpstreamError) as info,
        _detector(signals=("hallucination", "pii")) as d,
    ):
        d.detect(SOURCES)

    assert info.value.code == "invalid_model_output"


@pytest.mark.parametrize(
    "reason",
    [
        "unsupported question type",
        "need criteria for this question",
        "another type than trained",
        "unknown label 'x'",
        "this question is not supported",
    ],
)
def test_the_package_reasons_for_an_unsupported_question_are_configuration_errors(serve, reason):
    model = FakeVela3(
        errors={PII_WORDING: {"type": "span", "error": "invalid_question", "message": reason}}
    )
    serve(ServedVela3(model))

    with (
        pytest.raises(ConfigurationError) as info,
        _detector(signals=("hallucination", "pii")) as d,
    ):
        d.detect(SOURCES)

    assert info.value.code == "unsupported_signal"


# -- span questions answered in one pass ---------------------------------------------------------

ALL_SPANS = ("hallucination", "pii", "toxic")


def _codes(result) -> list[str]:
    return [warning.code for warning in result.warnings]


def test_span_questions_answered_in_one_pass_add_the_grouped_span_pass_warning(serve):
    serve(ServedVela3(OnePassVela3()))

    with _detector(signals=ALL_SPANS) as detector:
        result = detector.detect(SOURCES)

    assert _codes(result) == ["grouped_span_pass"]
    assert result.spans  # the result is still returned
    assert "split_span_questions" in (result.warnings[0].message or "")


def test_a_single_span_question_is_not_a_grouped_pass(serve):
    serve(ServedVela3(OnePassVela3()))

    with _detector(signals=("hallucination", "attack")) as detector:
        result = detector.detect(SOURCES)

    assert _codes(result) == []


def test_a_server_that_asks_each_question_alone_adds_no_warning(serve):
    serve(ServedVela3())

    with _detector(signals=ALL_SPANS) as detector:
        result = detector.detect(SOURCES)

    assert _codes(result) == []


# -- one call per span question ------------------------------------------------------------------


def _questions_by_call(served: ServedVela3) -> list[set[str]]:
    """Return the wordings each request asked, one set per call."""
    return [{q["instructions"] for q in body["questions"].values()} for body in served.requests]


def test_by_default_every_question_goes_in_one_call(serve):
    served = serve(ServedVela3())

    with _detector(signals=(*ALL_SPANS, "attack")) as detector:
        detector.detect(SOURCES)

    assert len(served.requests) == 1


def test_the_option_sends_one_call_per_span_question_and_one_for_the_decision_questions(serve):
    served = serve(ServedVela3())

    with _detector(signals=(*ALL_SPANS, "attack", "unsafe"), split_span_questions=True) as d:
        d.detect(SOURCES)

    calls = _questions_by_call(served)
    assert len(calls) == 4
    spans, decisions = calls[:3], calls[3]
    assert all(len(call) == 1 for call in spans)
    assert set().union(*spans) == {HALU_WORDING, PII_WORDING, TOXIC_WORDING}
    assert decisions == {ATTACK_WORDING, HARMFUL_REQUEST_WORDING}


def test_split_calls_give_the_result_of_one_call_and_no_grouped_warning(serve):
    config = {"signals": (*ALL_SPANS, "attack")}
    serve(ServedVela3(OnePassVela3()))
    with _detector(**config) as grouped:
        together = grouped.detect(SOURCES)
    split_served = serve(ServedVela3(OnePassVela3()))
    with _detector(**config, split_span_questions=True) as detector:
        apart = detector.detect(SOURCES)

    assert len(split_served.requests) == 4
    assert apart.spans == together.spans
    assert apart.scores == together.scores
    assert _codes(together) == ["grouped_span_pass"]
    assert _codes(apart) == []


def test_split_calls_report_the_input_tokens_of_all_calls(serve):
    serve(ServedVela3())  # the fake counts 50 input tokens per call

    with _detector(signals=(*ALL_SPANS, "attack"), split_span_questions=True) as detector:
        result = detector.detect(SOURCES)

    assert result.usage[0].units["input_tokens"] == 4 * 50


def test_the_option_asks_no_decision_call_when_there_is_no_decision_question(serve):
    served = serve(ServedVela3())

    with _detector(signals=("hallucination", "pii"), split_span_questions=True) as detector:
        detector.detect(SOURCES)

    assert len(served.requests) == 2


def test_the_option_asks_one_call_when_there_are_only_decision_questions(serve):
    served = serve(ServedVela3())

    with _detector(signals=("attack", "unsafe"), split_span_questions=True) as detector:
        detector.detect(SOURCES)

    assert len(served.requests) == 1


def test_a_failed_split_call_raises_its_typed_error_and_no_result(serve):
    model = FakeVela3(
        errors={
            TOXIC_WORDING: {
                "type": "span",
                "error": "invalid_question",
                "message": f"unknown label {SECRET}",
            },
        }
    )
    serve(ServedVela3(model))

    with (
        pytest.raises(ConfigurationError) as info,
        _detector(signals=ALL_SPANS, split_span_questions=True) as detector,
    ):
        detector.detect(SOURCES)

    assert info.value.code == "unsupported_signal"
    assert SECRET not in str(info.value)


def test_the_option_must_be_a_boolean():
    with pytest.raises(ConfigurationError) as info:
        VelaConfig(split_span_questions=[])  # ty: ignore[invalid-argument-type]
    assert info.value.param == "split_span_questions"
