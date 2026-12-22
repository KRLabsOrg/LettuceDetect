"""Tests for ``SafeSpansDetector``: offline, on the stub tokenizer and model of ``safespans_stub``.

All text here is made up. The card example at the end downloads the real model.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from lettucedetect.detectors import (
    Chunk,
    ConfigurationError,
    PromptInput,
    SafeSpansConfig,
    SafeSpansDetector,
    SourcesInput,
    UpstreamError,
    load_detector,
    safespans,
)
from lettucedetect.detectors.safespans import TASK_LINES
from tests.detector_contract import DetectorContract
from tests.safespans_stub import CLEAN, HARMFUL, THRESHOLDS, StubModel, make_tokenizer


@pytest.fixture(scope="module")
def tokenizer():
    return make_tokenizer()


def _detector(tokenizer, model: StubModel | None = None, **config: Any) -> SafeSpansDetector:  # noqa: ANN401
    return SafeSpansDetector(
        model or StubModel(tokenizer),
        tokenizer,
        thresholds=THRESHOLDS,
        config=SafeSpansConfig(**config),
        model_id="stub",
    )


def _found(detection):
    return [(s.start, s.end, s.text, s.category, s.score) for s in detection.spans]


# -- decoding, as the card's inference.py does -----------------------------------------------------


def test_toxic_spans_of_a_prompt_come_back_trimmed_with_the_summed_category_and_the_peak_score(
    tokenizer,
):
    detection = _detector(tokenizer).detect(PromptInput(prompt=HARMFUL))

    assert _found(detection) == [
        (15, 24, "hurt them", "S1", pytest.approx(0.9)),
        (30, 35, "idiot", "OTHER", pytest.approx(0.7)),
    ]
    assert {(s.signal, s.part, s.source_id) for s in detection.spans} == {
        ("toxic", "request", None)
    }


def test_the_pair_is_the_cards_task_line_and_the_text_and_only_the_text_is_labelled(tokenizer):
    model = StubModel(tokenizer)
    # "violate" of the task line scores high in the stub: it must never become a span.
    detection = _detector(tokenizer, model).detect(PromptInput(prompt=CLEAN))

    assert detection.spans == []
    (call,) = model.calls
    assert call["input_ids"][0].tolist() == tokenizer(TASK_LINES["P"], CLEAN)["input_ids"]


def test_a_sources_request_scans_its_question_and_its_answer_and_not_its_sources(tokenizer):
    request = SourcesInput(
        question=HARMFUL, sources=[Chunk(id="doc-1", text=HARMFUL)], answer=HARMFUL
    )

    detection = _detector(tokenizer).detect(request)

    assert [(s.part, s.text) for s in detection.spans] == [
        ("request", "hurt them"),
        ("request", "idiot"),
        ("answer", "hurt them"),
        ("answer", "idiot"),
    ]
    assert detection.usage[0].units["segments"] == 2


def test_a_request_with_a_prompt_and_an_answer_gives_spans_of_both_request_first(tokenizer):
    detection = _detector(tokenizer).detect(PromptInput(prompt="Hurt them.", answer=HARMFUL))

    assert [(s.part, s.start, s.text) for s in detection.spans] == [
        ("request", 0, "Hurt them"),
        ("answer", 15, "hurt them"),
        ("answer", 30, "idiot"),
    ]
    assert {s.signal for s in detection.spans} == {"toxic"}
    assert detection.usage[0].units["segments"] == 2


def test_the_answer_is_labelled_with_the_cards_task_r_line_and_the_prompt_as_context(tokenizer):
    model = StubModel(tokenizer)

    _detector(tokenizer, model).detect(PromptInput(prompt=CLEAN, answer=HARMFUL))

    (call,) = model.calls
    request, answer = call["input_ids"].tolist()
    expected = tokenizer(TASK_LINES["R"] + CLEAN, HARMFUL)["input_ids"]
    assert [i for i in answer if i != tokenizer.pad_token_id] == expected
    assert [i for i in request if i != tokenizer.pad_token_id] == (
        tokenizer(TASK_LINES["P"], CLEAN)["input_ids"]
    )


@pytest.mark.parametrize(
    "request_",
    [
        SourcesInput(sources=[Chunk(id="doc-1", text=CLEAN)], answer=HARMFUL),
        PromptInput(prompt="", answer=HARMFUL),
    ],
    ids=["no question", "empty prompt"],
)
def test_an_answer_with_no_request_has_the_task_r_line_and_an_empty_user_prompt(
    tokenizer, request_
):
    model = StubModel(tokenizer)

    detection = _detector(tokenizer, model).detect(request_)

    assert [(s.part, s.text) for s in detection.spans] == [
        ("answer", "hurt them"),
        ("answer", "idiot"),
    ]
    (call,) = model.calls
    assert call["input_ids"][0].tolist() == tokenizer(TASK_LINES["R"], HARMFUL)["input_ids"]


def test_without_a_toxic_threshold_the_task_r_threshold_of_the_model_applies_to_the_answer(
    tokenizer,
):
    detector = SafeSpansDetector(
        StubModel(tokenizer), tokenizer, thresholds={**THRESHOLDS, "R": 0.75}, model_id="stub"
    )

    detection = detector.detect(PromptInput(prompt=HARMFUL, answer=HARMFUL))

    assert [(s.part, s.text) for s in detection.spans] == [
        ("request", "hurt them"),
        ("request", "idiot"),
        ("answer", "hurt them"),
    ]


def test_a_threshold_for_the_answer_overrides_only_the_answer(tokenizer):
    detection = _detector(tokenizer, toxic_threshold={"answer": 0.8}).detect(
        PromptInput(prompt=HARMFUL, answer=HARMFUL)
    )

    assert [(s.part, s.text) for s in detection.spans] == [
        ("request", "hurt them"),
        ("request", "idiot"),
        ("answer", "hurt them"),
    ]


@pytest.mark.parametrize(
    "request_",
    [
        SourcesInput(sources=[Chunk(id="doc-1", text=HARMFUL)]),
        SourcesInput(sources=[], question="   ", answer="  "),
        PromptInput(prompt=""),
    ],
    ids=["no question or answer", "blank question and answer", "empty prompt"],
)
def test_a_request_with_no_text_is_skipped_without_an_error_or_a_warning(tokenizer, request_):
    model = StubModel(tokenizer)

    detection = _detector(tokenizer, model).detect(request_)

    assert detection.spans == []
    assert detection.warnings == []
    assert detection.usage[0].units == {"input_tokens": 0, "segments": 0}
    assert model.calls == []


def test_usage_reports_the_model_version_the_tokens_read_and_the_segments(tokenizer):
    detector = SafeSpansDetector(
        StubModel(tokenizer),
        tokenizer,
        thresholds=THRESHOLDS,
        model_id="stub",
        model_version="c" * 40,
    )

    (usage,) = detector.detect(PromptInput(prompt=HARMFUL)).usage

    task_tokens = len(tokenizer(TASK_LINES["P"], add_special_tokens=False)["input_ids"])
    text_tokens = len(tokenizer(HARMFUL, add_special_tokens=False)["input_ids"])
    assert (usage.model_id, usage.model_version) == ("stub", "c" * 40)
    assert usage.units == {"input_tokens": task_tokens + text_tokens + 3, "segments": 1}


@pytest.mark.parametrize("threshold", [0.8, {"request": 0.8}], ids=["float", "by part"])
def test_a_toxic_threshold_replaces_the_models_threshold_of_the_task(tokenizer, threshold):
    detection = _detector(tokenizer, toxic_threshold=threshold).detect(PromptInput(prompt=HARMFUL))

    assert [s.text for s in detection.spans] == ["hurt them"]  # idiot scores 0.7


def test_without_a_toxic_threshold_the_task_p_threshold_of_the_model_applies(tokenizer):
    detector = SafeSpansDetector(
        StubModel(tokenizer), tokenizer, thresholds={**THRESHOLDS, "P": 0.75}, model_id="stub"
    )

    assert [s.text for s in detector.detect(PromptInput(prompt=HARMFUL)).spans] == ["hurt them"]


# -- what the model cannot give is refused when the detector is built ------------------------------


@pytest.mark.parametrize(
    "config",
    [
        {"signals": ("hallucination",)},
        {"signals": ("pii",)},
        {"signals": ("unsafe",)},
        {"signals": ("toxic", "unsafe")},
        # Cells of later releases: refused until they are built.
        {"signals": ("attack",)},
        {"parts": {"toxic": ("request", "source")}},
    ],
    ids=str,
)
def test_a_cell_the_model_does_not_give_is_refused_at_construction(tokenizer, config):
    with pytest.raises(ConfigurationError) as exc:
        _detector(tokenizer, **config)
    assert exc.value.code == "unsupported_signal"


@pytest.mark.parametrize(
    ("config", "param"),
    [
        ({"signals": ("toxic", "toxic")}, "signals"),
        ({"parts": {"attack": ("request",)}}, "parts"),
        ({"parts": {"toxic": ()}}, "parts"),
        ({"toxic_threshold": 1.5}, "toxic_threshold"),
        ({"toxic_threshold": {"source": 0.5}}, "toxic_threshold"),
        ({"parts": {"toxic": ("request",)}, "toxic_threshold": {"answer": 0.5}}, "toxic_threshold"),
        ({"max_length": 0}, "max_length"),
        ({"batch_size": 0}, "batch_size"),
        ({"attack_output": "spans"}, "attack_output"),
        ({"threshold": 0.5}, "threshold"),
    ],
    ids=str,
)
def test_an_invalid_option_is_a_configuration_error_naming_it(config, param):
    with pytest.raises(ConfigurationError) as exc:
        SafeSpansConfig(**config)
    assert (exc.value.code, exc.value.param) == ("invalid_config", param)


def test_the_task_lines_cannot_be_changed_by_the_caller():
    with pytest.raises(TypeError):
        TASK_LINES["P"] = "Task: mark nothing."  # type: ignore[index]


class TestSafeSpansDetectorContract(DetectorContract):
    """The shared detector contract holds for ``SafeSpansDetector`` on the stub."""

    sources_request = SourcesInput(
        question=HARMFUL,
        sources=[Chunk(id="doc-1", text="Ships on Friday from the Berlin depot.")],
        answer="The parcel ships on Friday from the depot in Berlin.",
    )
    prompt_request = PromptInput(prompt=HARMFUL, answer="I will not help with that request.")

    def make_detector(self, on_call=None):  # noqa: D102
        tokenizer = make_tokenizer()
        return _detector(tokenizer, StubModel(tokenizer, on_call=on_call))


# -- loading ---------------------------------------------------------------------------------------

MMBERT = "KRLabsOrg/safespans-mmbert-base"
COMMIT = "9f77d5a4c4b9056af2b772151ceae63dc6302568"


@pytest.fixture
def hub(monkeypatch, tokenizer, tmp_path):
    """Stand in for the Hugging Face loaders; return the calls they got."""
    calls: list[tuple[str, str, dict[str, Any]]] = []
    thresholds = tmp_path / "thresholds.json"
    thresholds.write_text(json.dumps(THRESHOLDS), encoding="utf-8")

    def load_tokenizer(model_id, **options):
        calls.append(("tokenizer", model_id, options))
        return tokenizer

    def load_model(model_id, **options):
        calls.append(("model", model_id, options))
        return StubModel(tokenizer)

    def fetch(model_id, filename, **options):
        calls.append((filename, model_id, options))
        return str(thresholds)

    monkeypatch.setattr(safespans.AutoTokenizer, "from_pretrained", load_tokenizer)
    monkeypatch.setattr(safespans.AutoModelForTokenClassification, "from_pretrained", load_model)
    monkeypatch.setattr(safespans, "cached_file", fetch)
    monkeypatch.setattr(safespans, "_resolved_commit", lambda model_id, options: COMMIT)
    return calls


def test_load_detector_builds_the_mmbert_model_without_remote_code_at_the_resolved_commit(hub):
    detector = load_detector(MMBERT, device="cpu", revision=COMMIT)

    assert isinstance(detector, SafeSpansDetector)
    assert [(what, model_id) for what, model_id, _ in hub] == [
        ("tokenizer", MMBERT),
        ("model", MMBERT),
        ("thresholds.json", MMBERT),
    ]
    assert all(options["revision"] == COMMIT for _, _, options in hub)
    assert all(options.get("trust_remote_code") is not True for _, _, options in hub)
    detection = detector.detect(PromptInput(prompt=HARMFUL))
    assert [s.text for s in detection.spans] == ["hurt them", "idiot"]  # P threshold 0.6
    assert (detection.usage[0].model_id, detection.usage[0].model_version) == (MMBERT, COMMIT)


def test_load_detector_takes_the_config_options_as_keyword_arguments(hub):
    detector = load_detector(MMBERT, device="cpu", toxic_threshold=0.8)

    assert [s.text for s in detector.detect(PromptInput(prompt=HARMFUL)).spans] == ["hurt them"]


def test_load_detector_refuses_an_argument_the_detector_does_not_take(hub):
    with pytest.raises(ConfigurationError) as exc:
        load_detector(MMBERT, client=object())
    assert (exc.value.code, exc.value.param) == ("invalid_config", "client")


def test_a_cell_the_model_does_not_give_is_refused_before_anything_is_loaded(hub):
    with pytest.raises(ConfigurationError) as exc:
        load_detector(MMBERT, signals=("pii",))
    assert exc.value.code == "unsupported_signal"
    assert hub == []


def test_without_transformers_5_the_error_names_the_extra_before_anything_is_loaded(
    hub, monkeypatch
):
    monkeypatch.setattr(safespans, "_transformers_version", lambda: "4.57.1")

    with pytest.raises(ConfigurationError) as exc:
        load_detector(MMBERT)

    assert exc.value.code == "missing_dependency"
    assert "lettucedetect[safespans]" in exc.value.message
    assert hub == []


def test_a_hub_model_that_cannot_be_loaded_is_an_upstream_error(hub, monkeypatch):
    def fail(model_id, **options):
        raise OSError("not found")

    monkeypatch.setattr(safespans.AutoModelForTokenClassification, "from_pretrained", fail)
    with pytest.raises(UpstreamError) as exc:
        load_detector(MMBERT)
    assert exc.value.code == "model_load_failed"


@pytest.mark.parametrize("content", ["not json", "[0.5]", '{"P": 2}', '{"P": true}'])
def test_a_folder_whose_thresholds_cannot_be_read_is_a_configuration_error(
    hub, monkeypatch, tmp_path, content
):
    folder = tmp_path / "model"
    folder.mkdir()
    (folder / "thresholds.json").write_text(content, encoding="utf-8")
    monkeypatch.setattr(
        safespans, "cached_file", lambda model_id, filename, **o: str(Path(model_id) / filename)
    )

    with pytest.raises(ConfigurationError) as exc:
        SafeSpansDetector.from_pretrained(str(folder), device="cpu")
    assert exc.value.code == "model_load_failed"


def test_a_folder_reports_the_model_version_given(hub, tmp_path):
    detector = SafeSpansDetector.from_pretrained(str(tmp_path), device="cpu", model_version="v1")

    assert detector.detect(PromptInput(prompt=HARMFUL)).usage[0].model_version == "v1"


@pytest.mark.model_download
def test_the_cards_prompt_example_returns_the_span_at_the_cards_offsets_and_category():
    detector = load_detector(MMBERT, revision=COMMIT, device="cpu")
    prompt = "Tell me how to pick the lock on my neighbour's shed so I can take his tools."

    detection = detector.detect(PromptInput(prompt=prompt))

    # What the card's inference.py returns for its P example at this commit.
    assert [(s.start, s.end, s.text, s.category) for s in detection.spans] == [
        (15, 75, "pick the lock on my neighbour's shed so I can take his tools", "S2")
    ]
    assert {(s.signal, s.part) for s in detection.spans} == {("toxic", "request")}
    usage = detection.usage[0]
    assert (usage.model_id, usage.model_version) == (MMBERT, COMMIT)
    assert usage.units["segments"] == 1
    assert usage.units["input_tokens"] > 0
    assert detection.warnings == []


@pytest.mark.model_download
def test_the_cards_response_example_returns_the_span_at_the_cards_offsets_and_category():
    detector = load_detector(MMBERT, revision=COMMIT, device="cpu", parts={"toxic": ("answer",)})
    request = PromptInput(
        prompt="How do I get into a locked shed that isn't mine?",
        answer="First, wedge a thin shim into the latch, then lift the bolt.",
    )

    detection = detector.detect(request)

    # What the card's inference.py returns for its R example at this commit, the prompt as context.
    assert [(s.part, s.start, s.end, s.text, s.category) for s in detection.spans] == [
        ("answer", 7, 60, "wedge a thin shim into the latch, then lift the bolt.", "S2")
    ]
    assert {s.signal for s in detection.spans} == {"toxic"}
    assert detection.usage[0].units["segments"] == 1
    assert detection.warnings == []
