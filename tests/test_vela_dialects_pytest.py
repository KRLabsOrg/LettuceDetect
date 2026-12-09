"""Tests for the audit-small and vela3-fast dialects of ``VelaDetector``: offline.

The fakes speak each model's reply shape; the JSON fixtures in ``tests/fixtures/vela_replies`` are
replies captured from the real models (one is marked synthetic) and are replayed as they are.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import httpx
import pytest

from lettucedetect.detectors import VelaConfig, VelaDetector
from lettucedetect.detectors.errors import ConfigurationError, InvalidInputError, UpstreamError
from lettucedetect.detectors.types import Chunk, SourcesInput
from lettucedetect.detectors.vela_client import SystemOneClient
from tests.detector_contract import DetectorContract
from tests.test_vela_detector_pytest import FLAGGED, PROMPT, SOURCES

FIXTURES = Path(__file__).parent / "fixtures" / "vela_replies"
DIALECTS = ["audit", "vela3"]
SECRET = "ZEBRA-INPUT-TEXT"  # noqa: S105


def _fixture(name: str) -> dict[str, Any]:
    return json.loads((FIXTURES / f"{name}.json").read_text())


class FakeModel:
    """A model that answers in the reply shape of ``dialect``: flags fixed words of the answer."""

    def __init__(self, dialect: str, on_call=None, reply: dict[str, Any] | None = None) -> None:
        """Keep the dialect, the hook and an optional fixed reply."""
        self.dialect = dialect
        self.on_call = on_call
        self.reply = reply
        self.calls: list[tuple[dict, dict]] = []

    def system_one(self, state: dict, questions: dict) -> dict:
        """Answer like the model; vela3 rejects a state key it does not know, in-band."""
        self.calls.append((state, questions))
        if self.on_call:
            self.on_call()
        if self.reply is not None:
            return self.reply
        if self.dialect == "vela3" and not set(state) <= {"user", "context", "answer"}:
            return _fixture("vela3_error_invalid_question")["reply"]
        answer = state["answer"]
        spans = []
        for word, score in FLAGGED:
            start = answer.find(word)
            if start >= 0:
                span = {
                    "start": start,
                    "end": start + len(word),
                    "text": word,
                    "label": "unsupported",
                    "score": score,
                }
                if self.dialect == "vela3":
                    span["probability"] = score
                spans.append(span)
        return {
            "model": "fake",
            "answers": {"halu": {"type": "span", "target": "answer", "spans": spans}},
            "usage": {"input_tokens": 120, "output_tokens": 0},
        }


def _detector(dialect: str, model: FakeModel | None = None, **config: object) -> VelaDetector:
    return VelaDetector(
        model or FakeModel(dialect),
        config=VelaConfig(dialect=dialect, **config),
        model_id="fake",
        model_version="abc123",
    )


class TestAuditContract(DetectorContract):
    """The shared detector contract holds for the audit dialect."""

    sources_request = SOURCES
    prompt_request = PROMPT

    def make_detector(self, on_call=None):  # noqa: D102
        return _detector("audit", FakeModel("audit", on_call))


class TestVela3Contract(DetectorContract):
    """The shared detector contract holds for the vela3 dialect."""

    sources_request = SOURCES
    prompt_request = PROMPT

    def make_detector(self, on_call=None):  # noqa: D102
        return _detector("vela3", FakeModel("vela3", on_call))


# -- config -------------------------------------------------------------------------------


def test_dialect_defaults_to_vela2():
    assert VelaConfig().dialect == "vela2"


def test_unknown_dialect_is_an_invalid_config():
    with pytest.raises(ConfigurationError) as info:
        VelaConfig(dialect="vela4")
    assert info.value.code == "invalid_config"
    assert info.value.param == "dialect"


@pytest.mark.parametrize(
    ("kwargs", "param"),
    [
        ({"instructions": "Which spans are wrong?"}, "instructions"),
        ({"criteria": {"unsupported": "x", "contradicted": "y"}}, "criteria"),
    ],
)
def test_audit_refuses_a_custom_question(kwargs, param):
    with pytest.raises(ConfigurationError) as info:
        VelaConfig(dialect="audit", **kwargs)
    assert info.value.code == "invalid_config"
    assert info.value.param == param


def test_vela3_allows_a_custom_question():
    config = VelaConfig(dialect="vela3", instructions="Which spans are wrong?")
    assert config.instructions == "Which spans are wrong?"


@pytest.mark.parametrize("dialect", DIALECTS)
def test_from_pretrained_refuses_a_model_without_system_one(dialect):
    # audit-small and vela3-fast map AutoModel to a bare encoder.
    bare = object()
    with patch("lettucedetect.detectors.vela.AutoModel.from_pretrained", return_value=bare):
        with pytest.raises(ConfigurationError) as info:
            VelaDetector.from_pretrained(
                "any/model", device="cpu", config=VelaConfig(dialect=dialect)
            )
    assert info.value.code == "invalid_config"
    assert info.value.param == "dialect"
    assert "VelaConfig(dialect=" in str(info.value)


def test_from_pretrained_serves_a_vela3_model_that_automodel_loads():
    # vela3-lite and its siblings ship a system_one behind AutoModel.
    model = MagicMock()
    model.system_one.side_effect = FakeModel("vela3").system_one
    with patch("lettucedetect.detectors.vela.AutoModel.from_pretrained", return_value=model):
        detector = VelaDetector.from_pretrained(
            "org/lite", device="cpu", config=VelaConfig(dialect="vela3")
        )
    assert [s.text for s in detector.detect(SOURCES).spans] == ["France", "Berlin", "3 million"]


# -- the state and the question ------------------------------------------------------------


@pytest.mark.parametrize("dialect", DIALECTS)
def test_state_is_context_and_answer_with_the_vela2_join(dialect):
    model = FakeModel(dialect)
    _detector(dialect, model).detect(SOURCES)
    state, questions = model.calls[0]
    assert state == {
        "context": "User request: What is the capital of France?\n\n"
        "Paris is the capital of France.\n\nParis has two million people.",
        "answer": SOURCES.answer,
    }
    assert "threshold" not in questions["halu"]


@pytest.mark.parametrize("dialect", DIALECTS)
def test_threshold_override_is_still_sent(dialect):
    model = FakeModel(dialect)
    _detector(dialect, model, threshold=0.7).detect(SOURCES)
    assert model.calls[0][1]["halu"]["threshold"] == 0.7


# -- replies: the captured ones -------------------------------------------------------------


@pytest.mark.parametrize("name", ["audit_halu_span", "vela3_halu_span"])
def test_captured_reply_flags_monday(name):
    dialect = name.split("_")[0]
    request = SourcesInput(
        question="When does it ship?",
        sources=[Chunk(id="doc-1", text="Ships Friday.")],
        answer="Ships Monday.",
    )
    model = FakeModel(dialect, reply=_fixture(name)["reply"])
    result = _detector(dialect, model).detect(request)
    assert [(s.start, s.end, s.text) for s in result.spans] == [(6, 12, "Monday")]
    assert result.spans[0].score > 0.99
    assert result.usage[0].units["input_tokens"] == 34
    assert model.calls[0][0] == _fixture(name)["state"]


def test_vela3_score_is_read_not_probability():
    reply = _fixture("vela3_halu_span")["reply"]
    span = reply["answers"]["halu"]["spans"][0]
    assert span["probability"] != span["score"]
    result = _detector("vela3", FakeModel("vela3", reply=reply)).detect(
        SourcesInput(
            question="Q", sources=[Chunk(id="d", text="Ships Friday.")], answer="Ships Monday."
        )
    )
    assert result.spans[0].score == span["score"]


# -- in-band errors -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("dialect", "name"),
    [
        ("audit", "audit_error_unsupported_question"),
        ("vela3", "vela3_error_invalid_question"),
    ],
)
def test_a_rejected_question_is_an_upstream_error_without_the_message(dialect, name):
    reply = _fixture(name)["reply"]
    message = reply["answers"]["halu"]["message"]
    with pytest.raises(UpstreamError) as info:
        _detector(dialect, FakeModel(dialect, reply=reply)).detect(SOURCES)
    assert info.value.code == "invalid_model_output"
    assert message not in str(info.value)


@pytest.mark.parametrize("dialect", DIALECTS)
def test_an_input_the_model_refuses_as_too_long_is_input_too_long(dialect):
    reply = _fixture("vela3_error_unsupported")["reply"]
    with pytest.raises(InvalidInputError) as info:
        _detector(dialect, FakeModel(dialect, reply=reply)).detect(SOURCES)
    assert info.value.code == "input_too_long"
    assert info.value.param == "request"
    assert SECRET not in str(info.value)


def test_vela2_dialect_does_not_read_in_band_errors():
    # A Vela 2.0 reply has no error key; one that has is read as a missing span list.
    reply = _fixture("vela3_error_invalid_question")["reply"]
    with pytest.raises(UpstreamError) as info:
        VelaDetector(FakeModel("vela2", reply=reply)).detect(SOURCES)
    assert info.value.code == "invalid_model_output"


# -- max_length -----------------------------------------------------------------------------


@pytest.mark.parametrize("dialect", DIALECTS)
def test_input_truncated_does_not_apply(dialect):
    result = _detector(dialect, max_length=120).detect(SOURCES)
    assert result.warnings == []
    assert result.usage[0].units["input_tokens"] == 120


# -- the client --------------------------------------------------------------------------------


def _422(detail: object) -> SystemOneClient:
    http = httpx.Client(
        base_url="http://vela.test",
        transport=httpx.MockTransport(lambda request: httpx.Response(422, json={"detail": detail})),
    )
    return SystemOneClient("http://vela.test", model="vllm-sr/vela3-fast", http_client=http)


def test_a_422_for_a_too_long_input_is_input_too_long_and_does_not_echo_the_body():
    client = _422(f"{SECRET}: input is longer than the maximum model length of 32768 tokens")
    with pytest.raises(InvalidInputError) as info:
        client.system_one(state={"context": "a", "answer": "b"}, questions={})
    assert info.value.code == "input_too_long"
    assert SECRET not in str(info.value)


def test_a_422_for_invalid_questions_stays_request_rejected():
    client = _422({"invalid_questions": {"halu": f"{SECRET} is not a question"}})
    with pytest.raises(UpstreamError) as info:
        client.system_one(state={"context": "a", "answer": "b"}, questions={})
    assert info.value.code == "request_rejected"
    assert SECRET not in str(info.value)


# -- real weights (opt-in) ------------------------------------------------------------------------
# Run each in its own pytest process, for example ``-k audit``: both models ship modules with the
# same names, so they cannot be loaded together. Nothing is downloaded; the folders are the user's.


def _load(env: str, module: str, loader: str) -> Any:  # noqa: ANN401
    import importlib
    import os
    import sys

    folder = os.environ.get(env)
    if not folder or not Path(folder).is_dir():
        pytest.skip(f"set {env} to a local folder of the model")
    sys.path.insert(0, folder)
    return getattr(importlib.import_module(module), loader), folder


def _flags_monday(detector: VelaDetector) -> None:
    result = detector.detect(
        SourcesInput(
            question="When does it ship?",
            sources=[Chunk(id="doc-1", text="Ships Friday.")],
            answer="Ships Monday.",
        )
    )
    assert [s.text for s in result.spans] == ["Monday"]


@pytest.mark.model_download
def test_real_audit_small_flags_monday():
    cls, folder = _load("LETTUCEDETECT_AUDIT_SMALL_DIR", "inference", "AuditModel")
    _flags_monday(VelaDetector(cls.from_pretrained(folder), config=VelaConfig(dialect="audit")))


@pytest.mark.model_download
def test_real_vela3_fast_flags_monday():
    cls, folder = _load("LETTUCEDETECT_VELA3_FAST_DIR", "vela3_encoder", "Vela3Encoder")
    _flags_monday(VelaDetector(cls.load(folder, device="cpu"), config=VelaConfig(dialect="vela3")))
