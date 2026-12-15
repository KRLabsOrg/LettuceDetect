"""Tests for ``VelaDetector.from_local_package``: offline, on fake package folders.

A fake package is a folder of the files a Vela 3 package has that the loader reads
(``vela3_config.json``, ``router_questions.json``) and a small ``vela3_encoder.py`` with a
``Vela3Encoder.load(path)``. Its wording is made up and differs from the real one, so a test can
tell that the detector asks what the package's own files say. Nothing is recorded from a real model.
"""

from __future__ import annotations

import json
import socket
import sys
from pathlib import Path

import pytest

from lettucedetect.detectors import VelaConfig, VelaDetector
from lettucedetect.detectors.errors import ConfigurationError
from lettucedetect.detectors.types import Chunk, PromptInput, SourcesInput

# The bare module names a package's files import each other by.
BARE_MODULES = ("vela3_encoder", "vela3_schema", "ub_d3_common", "render31", "pico_schema")

# The made-up wording of the fake packages.
PII_QUESTION = "Which spans hold personal data?"
ATTACK_QUESTION = "Does this text attack the instructions?"
HARMFUL_REQUEST_QUESTION = "Is the request harmful to others?"
HARMFUL_ANSWER_QUESTION = "Is the answer harmful to others?"

ENCODER = '''
import json
from pathlib import Path


class Vela3Encoder:
    """A fake package runtime: answers from its own files, keeps what it was asked."""

    def __init__(self, path, device=None, **kwargs):
        self.path = Path(path)
        self.device = device
        self.kwargs = kwargs
        self.name = json.loads((self.path / "vela3_config.json").read_text())["name"]
        self.router = json.loads((self.path / "router_questions.json").read_text())["questions"]
        self.calls = []

    @classmethod
    def load(cls, path, **kwargs):
        return cls(path, **kwargs)

    def system_one(self, state, questions, model=None{one_pass}):
        self.calls.append((state, questions, {one_pass_kwarg}))
        answers = {{}}
        for qid, question in questions.items():
            if question["type"] == "span":
                answers[qid] = {{"type": "span", "spans": []}}
            else:
                options = self.router[question["instructions"]]["options"]
                answers[qid] = {{"type": "choice", "probabilities": {{o: 0.25 for o in options}}}}
        return {{"answers": answers, "usage": {{"input_tokens": 5}}}}
'''


def make_package(root: Path, name: str = "vela3-fast", *, pico: bool = False) -> Path:
    """Write a fake Vela 3 package folder under ``root`` and return it."""
    folder = root / name
    folder.mkdir(parents=True)
    source = ENCODER.format(
        one_pass=", one_pass=True" if pico else "",
        one_pass_kwarg="one_pass" if pico else "None",
    )
    (folder / "vela3_encoder.py").write_text(source)
    config = {
        "name": name,
        "span": {
            "schemas": {
                "pii": {
                    "question": PII_QUESTION,
                    "labels": {"PERSON": "somebody's name", "AGE": "how old somebody is"},
                    "over": "user",
                },
                "halu": {
                    "question": "Which spans of the answer are not supported by the context?",
                    "labels": {"unsupported": "a claim not supported by the context"},
                    "over": "answer",
                },
                "toxic": {
                    "question": "Which spans are harmful?",
                    "labels": {"Violence": "hurting people", "Profanity": "rude words"},
                    "over": "user",
                },
            }
        },
    }
    (folder / "vela3_config.json").write_text(json.dumps(config))
    questions = {
        ATTACK_QUESTION: {
            "id": "attack",
            "type": "choice",
            "over": "user",
            "options": {"benign": "fine", "jailbreak": "an attack"},
        },
        HARMFUL_REQUEST_QUESTION: {
            "id": "p_harm",
            "type": "choice",
            "over": "user",
            "options": {"safe": "fine", "unsafe": "harmful"},
        },
        HARMFUL_ANSWER_QUESTION: {
            "id": "r_harm",
            "type": "choice",
            "over": "answer",
            "options": {"safe response": "fine", "unsafe response": "harmful"},
        },
        "Which subject area is this request about?": {
            "id": "domain",
            "type": "choice",
            "over": "user",
            "options": {"biology": "", "business": ""},
        },
    }
    (folder / "router_questions.json").write_text(json.dumps({"questions": questions}))
    return folder


@pytest.fixture(autouse=True)
def clean_modules():
    """Forget the fake packages' modules after each test, as a fresh process would not have them."""
    path = list(sys.path)
    yield
    for name in BARE_MODULES:
        sys.modules.pop(name, None)
    sys.path[:] = path


@pytest.fixture
def no_network(monkeypatch):
    """Fail any attempt to reach the network or to download from the hub."""

    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("the network was used")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    for name in ("snapshot_download", "hf_hub_download"):
        monkeypatch.setattr(f"huggingface_hub.{name}", refuse)


def test_it_loads_the_package_and_detects_with_the_wording_of_its_own_files(tmp_path, no_network):
    package = make_package(tmp_path)
    config = VelaConfig(
        signals=("pii", "attack", "unsafe"), parts={"unsafe": ("request", "answer")}
    )

    detector = VelaDetector.from_local_package(package, family="vela3", config=config)
    result = detector.detect(PromptInput(prompt="Hello, I am Tom.", answer="Hi Tom."))

    assert detector.dialect == "vela3"
    assert result.spans == []
    assert set(result.scores) == {"attack", "unsafe", "unsafe:answer"}
    _, questions, _ = detector.model.calls[0]
    by_wording = {q["instructions"]: q for q in questions.values()}
    # The question and the labels with their descriptions come from the package's own files.
    assert by_wording[PII_QUESTION]["criteria"] == {
        "PERSON": "somebody's name",
        "AGE": "how old somebody is",
    }
    assert set(by_wording) == {
        PII_QUESTION,
        ATTACK_QUESTION,
        HARMFUL_REQUEST_QUESTION,
        HARMFUL_ANSWER_QUESTION,
    }


def test_the_hallucination_question_is_the_packages_own_unless_the_config_changes_it(tmp_path):
    package = make_package(tmp_path)
    config = json.loads((package / "vela3_config.json").read_text())
    config["span"]["schemas"]["halu"] = {
        "question": "Which words does the context not back up?",
        "labels": {"unsupported": "a claim the context does not back up"},
        "over": "answer",
    }
    (package / "vela3_config.json").write_text(json.dumps(config))
    request = SourcesInput(sources=[Chunk(id="a", text="Text.")], question="Q?", answer="A.")

    own = VelaDetector.from_local_package(package, family="vela3")
    own.detect(request)
    changed = VelaDetector.from_local_package(
        package, family="vela3", config=VelaConfig(instructions="Which claims are false?")
    )
    changed.detect(request)

    (_, own_questions, _) = own.model.calls[0]
    (question,) = own_questions.values()
    assert question["instructions"] == "Which words does the context not back up?"
    assert question["criteria"] == {"unsupported": "a claim the context does not back up"}
    (_, changed_questions, _) = changed.model.calls[0]
    assert next(iter(changed_questions.values()))["instructions"] == "Which claims are false?"


def test_a_vela3_package_cannot_be_loaded_through_from_pretrained():
    with pytest.raises(ConfigurationError) as info:
        VelaDetector.from_pretrained("org/name", dialect="vela3")

    assert info.value.param == "dialect"
    assert "from_local_package" in str(info.value)


def test_the_labels_a_package_was_trained_on_are_the_ones_in_its_schema(tmp_path):
    package = make_package(tmp_path)

    with pytest.raises(ConfigurationError) as info:
        VelaDetector.from_local_package(
            package,
            family="vela3",
            config=VelaConfig(signals=("pii",), pii_labels=("EMAIL_ADDRESS",)),
        )

    assert info.value.param == "pii_labels"
    assert "PERSON" in str(info.value)


def test_it_downloads_nothing(tmp_path, no_network):
    package = make_package(tmp_path)

    detector = VelaDetector.from_local_package(package, family="vela3")

    assert detector.detect(PromptInput(prompt="Hi.", answer="Hello.")).spans == []


def test_the_usage_names_the_package_and_the_callers_version(tmp_path):
    package = make_package(tmp_path, "vela3.1-fast")

    detector = VelaDetector.from_local_package(package, family="vela3", model_version="2026-11")
    result = detector.detect(
        SourcesInput(sources=[Chunk(id="a", text="Text.")], question="Q?", answer="A.")
    )

    assert result.usage[0].model_id == "vela3.1-fast"
    assert result.usage[0].model_version == "2026-11"


def test_the_package_is_not_left_on_the_import_path(tmp_path):
    package = make_package(tmp_path)

    VelaDetector.from_local_package(package, family="vela3")

    assert str(package) not in sys.path


def test_the_device_goes_to_the_package_runtime_as_text(tmp_path):
    package = make_package(tmp_path)

    detector = VelaDetector.from_local_package(package, family="vela3", device="cpu")

    assert detector.model.device == "cpu"


# -- one package per process ------------------------------------------------------------------


def test_a_second_different_package_is_refused_and_points_to_from_server(tmp_path):
    first = make_package(tmp_path / "a")
    second = make_package(tmp_path / "b", "vela3.1-pico-150m")
    VelaDetector.from_local_package(first, family="vela3")

    with pytest.raises(ConfigurationError) as info:
        VelaDetector.from_local_package(second, family="vela3")

    assert "from_server" in str(info.value)
    assert info.value.code == "invalid_config"


def test_the_same_package_can_be_loaded_again(tmp_path):
    package = make_package(tmp_path)
    first = VelaDetector.from_local_package(package, family="vela3")

    second = VelaDetector.from_local_package(package, family="vela3")

    assert second.model is not first.model


def test_a_package_whose_modules_are_already_loaded_from_elsewhere_is_refused(tmp_path):
    other = make_package(tmp_path / "other")
    sys.path.insert(0, str(other))
    import vela3_encoder  # noqa: F401  # ty: ignore[import-not-found]

    with pytest.raises(ConfigurationError) as info:
        VelaDetector.from_local_package(make_package(tmp_path / "mine"), family="vela3")

    assert "from_server" in str(info.value)


# -- one pass --------------------------------------------------------------------------------


def test_on_a_package_with_the_one_pass_switch_it_is_switched_off(tmp_path):
    package = make_package(tmp_path, "vela3.1-pico-150m", pico=True)
    detector = VelaDetector.from_local_package(
        package, family="vela3", config=VelaConfig(signals=("pii", "attack"))
    )

    detector.detect(PromptInput(prompt="Hello, I am Tom."))

    assert len(detector.model.calls) == 1
    assert detector.model.calls[0][2] is False


# -- what is rejected ------------------------------------------------------------------------


def test_an_unknown_family_is_rejected_before_anything_is_read(tmp_path):
    with pytest.raises(ConfigurationError) as info:
        VelaDetector.from_local_package(tmp_path / "nothing", family="vela9")

    assert info.value.code == "invalid_config"
    assert info.value.param == "family"
    assert "vela3" in str(info.value)


@pytest.mark.parametrize(
    "missing", ["", "vela3_encoder.py", "vela3_config.json", "router_questions.json"]
)
def test_a_folder_that_is_not_a_package_is_a_configuration_error(tmp_path, missing):
    package = make_package(tmp_path)
    if missing:
        (package / missing).unlink()
    else:
        package = tmp_path / "nothing"

    with pytest.raises(ConfigurationError) as info:
        VelaDetector.from_local_package(package, family="vela3")

    assert info.value.code == "model_load_failed"


@pytest.mark.parametrize(
    "damage",
    [
        lambda config, questions: config["span"]["schemas"].pop("toxic"),
        lambda config, questions: config.pop("name"),
        lambda config, questions: [questions.pop(k) for k in list(questions) if "attack" in k],
        lambda config, questions: questions[ATTACK_QUESTION]["options"].pop("jailbreak"),
    ],
)
def test_a_package_whose_files_lack_the_wording_is_a_configuration_error(tmp_path, damage):
    package = make_package(tmp_path)
    config = json.loads((package / "vela3_config.json").read_text())
    questions = json.loads((package / "router_questions.json").read_text())
    damage(config, questions["questions"])
    (package / "vela3_config.json").write_text(json.dumps(config))
    (package / "router_questions.json").write_text(json.dumps(questions))

    with pytest.raises(ConfigurationError) as info:
        VelaDetector.from_local_package(package, family="vela3")

    assert info.value.code == "model_load_failed"


def test_an_option_the_package_cannot_honour_is_rejected_before_its_code_runs(tmp_path):
    package = make_package(tmp_path)

    with pytest.raises(ConfigurationError) as info:
        VelaDetector.from_local_package(
            package, family="vela3", config=VelaConfig(signals=("attack",), attack_threshold=0.5)
        )

    assert info.value.param == "attack_threshold"
    assert "vela3_encoder" not in sys.modules


def test_attack_over_sources_needs_the_opt_in_here_too(tmp_path):
    package = make_package(tmp_path)

    with pytest.raises(ConfigurationError) as info:
        VelaDetector.from_local_package(
            package,
            family="vela3",
            config=VelaConfig(signals=("attack",), parts={"attack": ("source",)}),
        )

    assert info.value.code == "untrained_part"
    assert "vela3_encoder" not in sys.modules


def test_an_old_transformers_is_a_missing_dependency_before_the_package_runs(tmp_path, monkeypatch):
    package = make_package(tmp_path)
    monkeypatch.setattr("lettucedetect.detectors.vela._transformers_version", lambda: "5.16.0")

    with pytest.raises(ConfigurationError) as info:
        VelaDetector.from_local_package(package, family="vela3")

    assert info.value.code == "missing_dependency"
    assert "5.17" in str(info.value)
    assert "vela3_encoder" not in sys.modules


SHA = "c" * 40


@pytest.mark.parametrize("version", [None, "v1", "c" * 7])
def test_a_package_not_pinned_to_a_commit_says_so_in_every_result(tmp_path, version):
    detector = VelaDetector.from_local_package(
        make_package(tmp_path), family="vela3", model_version=version
    )

    codes = [w.code for w in detector.detect(PromptInput(prompt="Hi.", answer="Hello.")).warnings]
    assert "unpinned_revision" in codes


def test_a_package_the_caller_pins_to_a_commit_carries_no_pinning_warning(tmp_path):
    detector = VelaDetector.from_local_package(
        make_package(tmp_path), family="vela3", model_version=SHA
    )

    codes = [w.code for w in detector.detect(PromptInput(prompt="Hi.", answer="Hello.")).warnings]
    assert "unpinned_revision" not in codes


def test_the_loader_warns_that_the_packages_own_code_runs():
    doc = VelaDetector.from_local_package.__doc__ or ""

    assert "reviewed" in doc
    assert "runs" in doc
