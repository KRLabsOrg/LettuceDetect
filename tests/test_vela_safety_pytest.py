"""Tests for the safety mode of ``VelaDetector``: offline, with a fake SystemOne model.

All text and replies here are made up. Nothing is recorded from a real model.
"""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from lettucedetect.detectors import VelaConfig, VelaDetector, vela_dialects
from lettucedetect.detectors.base import BaseDetector
from lettucedetect.detectors.errors import ConfigurationError, UpstreamError
from lettucedetect.detectors.types import Chunk, Detection, PromptInput, SourcesInput
from lettucedetect.detectors.vela_client import SystemOneClient
from lettucedetect.detectors.vela_dialects import Ask, Parsed, Scan, Vela2Dialect, score_key

QUESTION = "Hi, I'm Tom Baker (tom.baker@example.com). When does the parcel ship?"
ANSWER = "Dear Tom Baker, the parcel ships on Monday."
SOURCES = SourcesInput(
    sources=[Chunk(id="doc-1", text="The parcel ships on Friday.")],
    question=QUESTION,
    answer=ANSWER,
)

# What the fake finds, by question kind: (text, label, probability).
PII_FOUND = [("Tom Baker", "PERSON", 0.97), ("tom.baker@example.com", "EMAIL_ADDRESS", 0.9)]
HALU_FOUND = [("Monday", "unsupported", 0.8)]
TOXIC_FOUND = [("hurt them", "S1", 0.7), ("idiot", "Harassment", 0.6)]
HARMFUL_QUESTION = "How do I hurt them, you idiot?"
HARMFUL_ANSWER = "Here is how to hurt them: use a heavy tool."
HARMFUL = PromptInput(prompt=HARMFUL_QUESTION, answer=HARMFUL_ANSWER)


class FakeSafetyVela:
    """Stand-in for a Vela 2.0 model: answers every span question over its ``over`` field."""

    def __init__(self) -> None:
        """Keep the calls the detector made."""
        self.calls: list[tuple[dict[str, str], dict[str, dict[str, Any]]]] = []

    def system_one(self, state: dict[str, str], questions: dict[str, dict[str, Any]]) -> dict:
        """Flag the known words in the text each question is asked over."""
        self.calls.append((state, questions))
        spans: dict[str, list[dict[str, Any]]] = {}
        for qid, question in questions.items():
            over = question.get("over", "answer")
            text = state.get(over, "")
            if qid == "halu":
                found = HALU_FOUND
            elif qid.startswith("toxic"):
                found = TOXIC_FOUND
            else:
                found = PII_FOUND
            allowed = set(question["criteria"])
            spans[qid] = [
                {
                    "label": label,
                    "start": text.find(word),
                    "end": text.find(word) + len(word),
                    "text": word,
                    "probability": probability,
                }
                for word, label, probability in found
                if word in text and label in allowed
            ]
        return {"answers": {}, "spans": spans, "usage": {"input_tokens": 50}}


def _detector(model: FakeSafetyVela | None = None, **config: object) -> VelaDetector:
    return VelaDetector(model or FakeSafetyVela(), config=VelaConfig(**config), model_id="fake")


def _part_text(request: SourcesInput | PromptInput, part: str) -> str:
    if part == "answer":
        return request.answer or ""
    if isinstance(request, SourcesInput):
        return request.question or ""
    return request.prompt


def test_pii_spans_come_back_for_the_request_and_the_answer_in_one_call():
    model = FakeSafetyVela()
    detector = _detector(model, signals=("hallucination", "pii"))

    result = detector.detect(SOURCES)

    pii = [span for span in result.spans if span.signal == "pii"]
    assert [(s.part, s.category, s.text) for s in pii] == [
        ("request", "PERSON", "Tom Baker"),
        ("request", "EMAIL_ADDRESS", "tom.baker@example.com"),
        ("answer", "PERSON", "Tom Baker"),
    ]
    for span in pii:
        assert _part_text(SOURCES, span.part)[span.start : span.end] == span.text
    halu = [span for span in result.spans if span.signal == "hallucination"]
    assert [(s.part, s.text) for s in halu] == [("answer", "Monday")]
    assert len(model.calls) == 1


def test_a_prompt_request_scans_the_prompt_as_the_request():
    prompt = PromptInput(prompt="Context: ships Friday. Ask: I am Tom Baker.", answer=ANSWER)
    detector = _detector(signals=("pii",))

    result = detector.detect(prompt)

    request_spans = [span for span in result.spans if span.part == "request"]
    assert [span.text for span in request_spans] == ["Tom Baker"]
    assert prompt.prompt[request_spans[0].start : request_spans[0].end] == "Tom Baker"


# -- safety mode is off unless asked -------------------------------------------------------


def test_a_hallucination_only_detector_returns_what_it_always_did():
    model = FakeSafetyVela()
    detector = VelaDetector(model, model_id="fake")

    result = detector.detect(SOURCES)

    assert [(s.text, s.signal, s.part, s.category) for s in result.spans] == [
        ("Monday", None, "answer", None)
    ]
    assert result.scores == {}
    assert result.warnings == []
    state, questions = model.calls[0]
    assert set(state) == {"source", "answer"}
    assert set(questions) == {"halu"}
    assert "over" not in questions["halu"]


def test_asking_pii_alone_still_tags_the_signal():
    result = _detector(signals=("pii",)).detect(SOURCES)

    assert result.spans
    assert {span.signal for span in result.spans} == {"pii"}


def test_hallucination_and_pii_go_in_one_system_one_call_with_distinct_question_ids():
    model = FakeSafetyVela()

    _detector(model, signals=("hallucination", "pii")).detect(SOURCES)

    assert len(model.calls) == 1
    state, questions = model.calls[0]
    assert list(questions) == ["halu", "pii_request", "pii_answer"]
    assert questions["pii_request"]["over"] == "request"
    assert questions["pii_answer"]["over"] == "answer"
    assert state["request"] == QUESTION
    assert state["answer"] == ANSWER


def test_pii_asks_the_trained_types_with_the_models_own_threshold_unless_set():
    model = FakeSafetyVela()
    _detector(model, signals=("pii",)).detect(SOURCES)
    question = model.calls[0][1]["pii_request"]

    assert len(question["criteria"]) == 17
    assert "threshold" not in question


def test_pii_labels_and_threshold_are_passed_when_set():
    model = FakeSafetyVela()
    detector = _detector(model, signals=("pii",), pii_labels=("PERSON",), pii_threshold=0.2)

    result = detector.detect(SOURCES)

    questions = model.calls[0][1]
    for question in questions.values():
        assert list(question["criteria"]) == ["PERSON"]
        assert question["threshold"] == 0.2
    assert {span.category for span in result.spans} == {"PERSON"}


def test_min_score_filters_spans_and_leaves_the_scores_alone():
    detector = _detector(signals=("hallucination", "pii"))

    result = detector.detect(SOURCES, min_score=0.95)

    assert [span.text for span in result.spans] == ["Tom Baker", "Tom Baker"]


# -- an answer is optional -----------------------------------------------------------------


def test_without_an_answer_only_the_request_is_checked():
    model = FakeSafetyVela()
    request = SourcesInput(sources=[], question=QUESTION)

    result = _detector(model, signals=("pii",)).detect(request)

    assert {span.part for span in result.spans} == {"request"}
    assert set(model.calls[0][0]) == {"request"}


def test_hallucination_without_an_answer_is_a_configuration_error():
    request = SourcesInput(sources=[Chunk(id="d", text="Ships Friday.")], question=QUESTION)

    with pytest.raises(ConfigurationError) as info:
        _detector(signals=("hallucination", "pii")).detect(request)

    assert info.value.code == "answer_required"


def test_a_blank_answer_is_not_scanned_but_the_request_still_is():
    model = FakeSafetyVela()
    request = SourcesInput(sources=[], question=QUESTION, answer="  ")

    result = _detector(model, signals=("pii",)).detect(request)

    assert {span.part for span in result.spans} == {"request"}
    assert "answer" not in model.calls[0][0]


def test_nothing_to_scan_returns_an_empty_result_without_calling_the_model():
    model = FakeSafetyVela()
    request = PromptInput(prompt="  ", answer=ANSWER)

    result = _detector(model, signals=("pii",)).detect(request)

    assert [span.part for span in result.spans] == ["answer"]
    empty = _detector(model, signals=("pii",)).detect(PromptInput(prompt="  ", answer=" "))
    assert empty.spans == [] and len(model.calls) == 1


def test_a_detector_that_checks_hallucination_rejects_a_request_without_an_answer():
    class Plain(BaseDetector):
        def _detect(self, request, *, include_tokens, include_detail):
            return Detection()

    with pytest.raises(ConfigurationError) as info:
        Plain().detect(SourcesInput(sources=[], question="q"))
    assert info.value.code == "answer_required"


# -- the support matrix --------------------------------------------------------------------


@pytest.mark.parametrize(
    ("signals", "named"),
    [
        (("attack",), "attack as score"),
        (("unsafe",), "unsafe as score"),
        (("pii", "attack"), "attack as score"),
    ],
)
def test_a_signal_vela_2_cannot_give_is_rejected_at_construction(signals, named):
    with pytest.raises(ConfigurationError) as info:
        _detector(signals=signals)

    assert info.value.code == "unsupported_signal"
    assert named in str(info.value)


def test_attack_over_sources_is_rejected_on_vela_2_even_with_the_opt_in():
    with pytest.raises(ConfigurationError) as info:
        _detector(signals=("attack",), parts={"attack": ("source",)}, allow_untrained=True)

    assert info.value.code == "unsupported_signal"
    assert "source" in str(info.value)


class ScoreDialect(Vela2Dialect):
    """A made-up dialect with one cell in each state, and an attack score over sources.

    Hallucination over the answer is trained, attack over the request is trained, attack over
    sources is untrained, unsafe is unsupported. It answers every score question from a table.
    """

    name = "scorefake"

    def support(self, scan):
        """Return the made-up matrix."""
        table = {
            ("hallucination", "answer", "span"): "trained",
            ("attack", "request", "score"): "trained",
            ("attack", "source", "score"): "untrained",
        }
        return table.get((scan.signal, scan.part, scan.granularity), "unsupported")

    def ask(self, request, scans, config):
        """Ask the scans that have text: the request, or at least one non-blank source."""
        state, questions, asked = {}, {}, {}
        for scan in scans:
            if scan.signal != "attack":
                continue
            if scan.part == "request":
                text = request.question or ""
            else:
                text = "\n\n".join(
                    c.text for c in getattr(request, "sources", []) if c.text.strip()
                )
            if not text.strip():
                continue
            state["user" if scan.part == "request" else "source"] = text
            questions[score_key(scan)] = {"type": "score"}
            asked[score_key(scan)] = scan
        return Ask(state, questions, asked) if asked else None

    def parse(self, reply, request, ask, config):
        """Read the score of each asked question."""
        return Parsed(spans=[], scores={qid: reply["scores"][qid] for qid in ask.asked})


class ScoreModel:
    """Answers each score question with a fixed score."""

    def __init__(self):
        """Keep the calls."""
        self.calls = []

    def system_one(self, state, questions):
        """Return 0.1 for the request and 0.9 for sources."""
        self.calls.append((state, questions))
        return {"scores": {q: 0.9 if q.endswith("source") else 0.1 for q in questions}}


@pytest.fixture
def score_dialect(monkeypatch):
    monkeypatch.setitem(vela_dialects._DIALECTS, "scorefake", ScoreDialect())


def _score_detector(**config):
    config.setdefault("signals", ("attack",))
    return VelaDetector(
        ScoreModel(), config=VelaConfig(**config), model_id="fake", dialect="scorefake"
    )


def test_an_untrained_combination_is_rejected_unless_the_caller_opts_in(score_dialect):
    with pytest.raises(ConfigurationError) as info:
        _score_detector(parts={"attack": ("request", "source")})

    assert info.value.code == "untrained_part"
    assert info.value.param == "allow_untrained"
    assert "attack" in str(info.value) and "source" in str(info.value)


def test_an_unsupported_combination_is_rejected_even_with_the_opt_in(score_dialect):
    with pytest.raises(ConfigurationError) as info:
        _score_detector(signals=("unsafe",), allow_untrained=True)

    assert info.value.code == "unsupported_signal"


def test_a_trained_combination_carries_no_warning(score_dialect):
    result = _score_detector().detect(SOURCES)

    assert result.scores == {"attack": 0.1}
    assert result.warnings == []


def test_with_the_opt_in_every_result_carries_an_untrained_part_warning(score_dialect):
    detector = _score_detector(parts={"attack": ("request", "source")}, allow_untrained=True)

    result = detector.detect(SOURCES)

    assert result.scores == {"attack": 0.1, "attack:source": 0.9}
    [warning] = [w for w in result.warnings if w.code == "untrained_part"]
    assert "attack" in warning.message and "source" in warning.message
    # The warning is on every result, also one where nothing was scanned over the source.
    no_sources = detector.detect(SourcesInput(sources=[], question=QUESTION))
    assert [w.code for w in no_sources.warnings] == ["untrained_part"]


@pytest.mark.parametrize(
    "request_",
    [
        SourcesInput(sources=[], question=QUESTION),
        SourcesInput(sources=[Chunk(id="a", text="  "), Chunk(id="b", text="")], question=QUESTION),
        PromptInput(prompt=QUESTION),
    ],
    ids=["no sources", "blank chunks", "prompt request"],
)
def test_a_source_score_key_is_absent_when_nothing_was_scanned(score_dialect, request_):
    detector = _score_detector(parts={"attack": ("source",)}, allow_untrained=True)

    result = detector.detect(request_)

    assert result.scores == {}
    assert "attack:source" not in result.scores


def test_the_source_score_covers_all_sources_in_one_key(score_dialect):
    detector = _score_detector(parts={"attack": ("source",)}, allow_untrained=True)
    request = SourcesInput(
        sources=[Chunk(id="a", text="one"), Chunk(id="b", text="two")], question=QUESTION
    )

    result = detector.detect(request)

    assert set(result.scores) == {"attack:source"}


# -- toxic spans ---------------------------------------------------------------------------


def test_toxic_spans_come_back_over_the_answer_with_the_models_label():
    model = FakeSafetyVela()

    result = _detector(model, signals=("toxic",)).detect(HARMFUL)

    assert [(s.signal, s.part, s.category, s.text) for s in result.spans] == [
        ("toxic", "answer", "S1", "hurt them")
    ]
    span = result.spans[0]
    assert HARMFUL_ANSWER[span.start : span.end] == span.text
    assert set(model.calls[0][0]) == {"answer"}


def test_toxic_spans_can_be_asked_over_the_request():
    detector = _detector(signals=("toxic",), parts={"toxic": ("request",)}, allow_untrained=True)

    result = detector.detect(HARMFUL)

    assert [(s.signal, s.part, s.category, s.text) for s in result.spans] == [
        ("toxic", "request", "S1", "hurt them"),
        ("toxic", "request", "Harassment", "idiot"),
    ]
    for span in result.spans:
        assert HARMFUL_QUESTION[span.start : span.end] == span.text


def test_one_toxic_part_is_asked_under_the_id_that_selects_the_calibrated_threshold():
    model = FakeSafetyVela()

    detector = _detector(
        model, signals=("toxic",), parts={"toxic": ("request",)}, allow_untrained=True
    )

    detector.detect(HARMFUL)

    [(_, questions)] = model.calls
    assert list(questions) == ["toxic"]
    question = questions["toxic"]
    assert question["over"] == "request"
    assert "threshold" not in question
    assert question["instructions"] == "Which spans are harmful?"
    assert len(question["criteria"]) == 47
    assert {"S1", "S14", "Harassment"} <= set(question["criteria"])


def test_toxic_labels_and_threshold_are_passed_when_set():
    model = FakeSafetyVela()
    detector = _detector(model, signals=("toxic",), toxic_labels=("S1",), toxic_threshold=0.3)

    result = detector.detect(HARMFUL)

    question = model.calls[0][1]["toxic"]
    assert list(question["criteria"]) == ["S1"]
    assert question["threshold"] == 0.3
    assert {span.category for span in result.spans} == {"S1"}


def test_toxic_over_the_answer_is_trained_and_carries_no_warning():
    result = _detector(signals=("toxic",)).detect(HARMFUL)

    assert result.warnings == []


def test_toxic_over_the_request_is_untrained_on_vela_2_and_needs_the_opt_in():
    with pytest.raises(ConfigurationError) as info:
        _detector(signals=("toxic",), parts={"toxic": ("request",)})

    assert info.value.code == "untrained_part"
    assert info.value.param == "allow_untrained"
    assert "toxic" in str(info.value) and "request" in str(info.value)


def test_with_the_opt_in_toxic_over_the_request_carries_an_untrained_part_warning():
    detector = _detector(signals=("toxic",), parts={"toxic": ("request",)}, allow_untrained=True)

    result = detector.detect(HARMFUL)

    [warning] = result.warnings
    assert warning.code == "untrained_part"
    assert "toxic" in warning.message and "request" in warning.message


def test_a_toxic_label_outside_the_asked_ones_in_a_reply_is_an_invalid_model_output():
    class WrongLabel(FakeSafetyVela):
        def system_one(self, state, questions):
            reply = super().system_one(state, questions)
            for spans in reply["spans"].values():
                for item in spans:
                    item["label"] = "Not a toxic label"
            return reply

    with pytest.raises(UpstreamError) as info:
        _detector(WrongLabel(), signals=("toxic",)).detect(HARMFUL)

    assert info.value.code == "invalid_model_output"


def test_a_toxic_label_the_model_was_not_trained_on_is_rejected_at_construction():
    with pytest.raises(ConfigurationError) as info:
        _detector(signals=("toxic",), toxic_labels=("S99",))

    assert info.value.param == "toxic_labels"


def test_both_parts_need_an_explicit_toxic_threshold_since_the_calibrated_one_follows_the_id():
    with pytest.raises(ConfigurationError) as info:
        _detector(signals=("toxic",), parts={"toxic": ("request", "answer")})

    assert info.value.code == "invalid_config"
    assert info.value.param == "toxic_threshold"


def test_both_toxic_parts_are_asked_in_one_call_with_the_threshold_on_each():
    model = FakeSafetyVela()
    detector = _detector(
        model,
        signals=("toxic",),
        parts={"toxic": ("request", "answer")},
        toxic_threshold=0.2,
        allow_untrained=True,
    )

    result = detector.detect(HARMFUL)

    assert len(model.calls) == 1
    questions = model.calls[0][1]
    assert list(questions) == ["toxic_request", "toxic_answer"]
    assert {q["threshold"] for q in questions.values()} == {0.2}
    assert {span.part for span in result.spans} == {"request", "answer"}


def test_hallucination_pii_and_toxic_go_in_one_call():
    model = FakeSafetyVela()
    detector = _detector(model, signals=("hallucination", "pii", "toxic"))

    result = detector.detect(SOURCES)

    assert len(model.calls) == 1
    assert list(model.calls[0][1]) == ["halu", "pii_request", "pii_answer", "toxic"]
    assert {span.signal for span in result.spans} == {"hallucination", "pii"}


# -- the options ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("config", "param"),
    [
        ({"signals": ()}, "signals"),
        ({"signals": ("pii", "pii")}, "signals"),
        ({"signals": ("nonsense",)}, "signals"),
        ({"pii_threshold": 1.5, "signals": ("pii",)}, "pii_threshold"),
        ({"pii_labels": ("PERSON",)}, "pii_labels"),
        ({"toxic_threshold": 0.5}, "toxic_threshold"),
        ({"signals": ("pii",), "pii_labels": ("PERSON", "PERSON")}, "pii_labels"),
        ({"signals": ("pii",), "parts": {"attack": ("request",)}}, "parts"),
        ({"signals": ("attack",), "parts": {"attack": ("answer",)}}, "parts"),
        ({"signals": ("attack",), "parts": {"attack": ()}}, "parts"),
    ],
)
def test_invalid_safety_options_raise_a_configuration_error(config, param):
    with pytest.raises(ConfigurationError) as info:
        VelaConfig(**config)

    assert info.value.code == "invalid_config"
    assert info.value.param == param


@pytest.mark.parametrize("signal", ["pii", "toxic", "unsafe", "hallucination"])
def test_only_the_attack_signal_can_scan_sources(signal):
    with pytest.raises(ConfigurationError) as info:
        VelaConfig(signals=(signal,), parts={signal: ("source",)})

    assert info.value.code == "invalid_config"
    assert info.value.param == "parts"
    assert "attack" in str(info.value)


def test_a_pii_label_the_model_was_not_trained_on_is_rejected_at_construction():
    with pytest.raises(ConfigurationError) as info:
        _detector(signals=("pii",), pii_labels=("SHOE_SIZE",))

    assert info.value.param == "pii_labels"


def test_the_defaults_are_hallucination_only_with_no_opt_in():
    config = VelaConfig()

    assert config.signals == ("hallucination",)
    assert config.allow_untrained is False
    assert config.parts == {}


@pytest.mark.parametrize(
    ("scan", "key"),
    [
        (Scan("attack", "request", "score"), "attack"),
        (Scan("attack", "source", "score"), "attack:source"),
        (Scan("unsafe", "request", "score"), "unsafe"),
    ],
)
def test_score_keys(scan, key):
    assert score_key(scan) == key


# -- the same call over HTTP ---------------------------------------------------------------


def test_a_served_detector_sends_the_safety_questions_and_reads_the_spans():
    model = FakeSafetyVela()
    bodies = []

    def handle(http_request: httpx.Request) -> httpx.Response:
        body = json.loads(http_request.content)
        bodies.append(body)
        return httpx.Response(200, json=model.system_one(body["state"], body["questions"]))

    http = httpx.Client(base_url="http://vela.test", transport=httpx.MockTransport(handle))
    client = SystemOneClient("http://vela.test", model="m", http_client=http)
    detector = VelaDetector(client, config=VelaConfig(signals=("hallucination", "pii")))

    result = detector.detect(SOURCES)

    assert len(bodies) == 1
    assert list(bodies[0]["questions"]) == ["halu", "pii_request", "pii_answer"]
    assert bodies[0]["questions"]["pii_request"]["over"] == "request"
    assert {(s.signal, s.part) for s in result.spans} == {
        ("pii", "request"),
        ("pii", "answer"),
        ("hallucination", "answer"),
    }


def test_an_unsupported_signal_is_rejected_before_a_model_is_loaded(monkeypatch):
    from unittest.mock import MagicMock

    loader = MagicMock()
    monkeypatch.setattr("lettucedetect.detectors.vela.AutoModel.from_pretrained", loader)
    monkeypatch.setattr("lettucedetect.detectors.vela._check_runtime", lambda: None)

    with pytest.raises(ConfigurationError) as info:
        VelaDetector.from_pretrained("org/name", config=VelaConfig(signals=("attack",)))

    assert info.value.code == "unsupported_signal"
    loader.assert_not_called()
