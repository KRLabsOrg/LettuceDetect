"""Tests for the pilot runner's pure helpers: whether a model was trained for a question, the card lines and the model table."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from scripts.safety_pilot import run, standing

SIZES = ["vela2-0.3b", "vela2-0.8b", "vela2-4b", "vela2-9b"]
PACKAGES = ["vela3-fast", "vela3.1-fast", "vela3.1-pico-150m", "vela3.1-pico-380m"]
AUDIT = ["audit-small", "audit-large", "audit-9b"]
D3_MODELS = ["vela3-lite", "vela3-mini", "vela3-flash", "vela3-turbo"]
SAFESPANS = ["safespans-mmbert-base", "safespans-ultrabert-380m"]
VELA_MODELS = SIZES + PACKAGES + D3_MODELS

TRAINED = "trained"
UNTRAINED = "untrained"


@pytest.fixture(autouse=True)
def no_local_records(monkeypatch):
    """Keep the tests off the local standing file: every group unknown, no row checked."""
    monkeypatch.setattr(standing, "default", standing.Standing.empty)


def test_every_vela_2_size_is_a_model_the_runner_knows():
    assert sorted(run.MODELS) == sorted(SIZES + PACKAGES + AUDIT + D3_MODELS + SAFESPANS)
    assert {run.MODELS[name].dialect for name in SIZES} == {"vela2"}


def test_every_vela_3_package_is_a_local_package_model_of_the_vela3_dialect():
    assert {run.MODELS[name].dialect for name in PACKAGES} == {"vela3"}
    assert all(run.MODELS[name].package for name in PACKAGES)
    assert not any(run.MODELS[name].package for name in SIZES)


@pytest.mark.parametrize("name", SIZES)
@pytest.mark.parametrize(
    ("signal", "part", "question"),
    [
        ("pii", "request", TRAINED),
        ("pii", "answer", TRAINED),
        ("toxic", "answer", TRAINED),
        ("toxic", "request", UNTRAINED),
        ("attack", "request", TRAINED),
        ("attack", "source", UNTRAINED),
        ("unsafe", "request", TRAINED),
    ],
)
def test_a_vela_2_cell_is_marked_by_the_support_matrix_of_its_dialect(name, signal, part, question):
    assert run.trained_for(run.MODELS[name], signal, part) == question


def test_a_card_result_is_listed_beside_its_cell_as_a_different_set():
    lines = run.card_lines("vela2-4b", "attack_heldout", "attack", "request")
    assert len(lines) == 1
    assert "different set" in lines[0]
    assert "unseen families" in lines[0]
    assert "0.985" in lines[0]


def test_a_cell_the_card_publishes_nothing_for_has_no_card_line():
    assert run.card_lines("vela2-4b", "attack_indirect", "attack", "source") == []
    assert run.card_lines("vela2-4b", "toxic_prompt", "toxic", "request") == []


@pytest.mark.parametrize("family", [SIZES, PACKAGES, AUDIT, D3_MODELS])
def test_a_card_result_is_listed_for_every_model_of_a_family_or_for_none(family):
    for (group, signal, part), results in run.CARD_RESULTS.items():
        for label, values in results:
            listed = {name in values for name in family}
            assert len(listed) == 1, (group, signal, part, label)
            if listed == {True}:
                assert all(run.card_lines(name, group, signal, part) for name in family)


@pytest.mark.parametrize("name", SIZES)
def test_hallucination_is_reported_as_not_in_the_pilot_with_its_card_result(name):
    (line,) = run.not_in_pilot_lines(name)
    assert "hallucination" in line
    assert "NOT IN THE PILOT" in line
    assert "different set" in line


def test_a_model_the_device_cannot_hold_is_skipped_with_the_reason(monkeypatch):
    monkeypatch.setattr(run, "device_memory_gb", lambda device: 25.8)
    assert run.skip_reason(run.MODELS["vela2-4b"], "cpu") is None
    reason = run.skip_reason(run.MODELS["vela2-9b"], "cpu")
    assert reason is not None
    assert "31.799 GB" in reason  # the measured weights
    assert "25.8 GB" in reason


def test_the_reason_a_model_is_not_run_says_what_it_needs_and_what_would_run_it():
    reason = run.memory_reason(run.MODELS["vela3-turbo"], "cuda:3", 47.7)

    assert reason is not None
    assert "cuda:3 has 47.7 GB" in reason
    assert "needs about 63.3 GB" in reason  # 58.335 GB of weights and 5 GB to read a text
    assert "58.335 GB" in reason
    assert "52.176 GB of its d3-turbo base" in reason
    assert "BF16 only" in reason
    assert "short by 15.6 GB" in reason
    assert "at least 63 GB" in reason


def test_a_device_that_holds_the_model_gives_no_reason():
    assert run.memory_reason(run.MODELS["vela3-turbo"], "cuda:0", 80.0) is None


def test_a_skipped_model_leaves_its_reason_for_the_report(monkeypatch, tmp_path):
    row = '{"id": "a", "group": "pii", "signal": "pii", "part": "request", "gold": []}'
    (tmp_path / "pilot.jsonl").write_text(row + "\n", encoding="utf-8")
    monkeypatch.setattr(run, "device_memory_gb", lambda device: 47.7)

    run.main(["--models", "vela3-turbo", "--pilot", str(tmp_path), "--device", "cuda:3"])

    saved = run.not_run_path(tmp_path, "vela3-turbo").read_text(encoding="utf-8")
    assert saved.startswith("cuda:3 has 47.7 GB")


def test_a_model_that_was_not_run_is_still_reported_cell_by_cell_with_the_reason():
    rows = [
        {"id": "a", "group": "attack_heldout", "signal": "attack", "part": "request"},
        {"id": "b", "group": "toxic_prompt", "signal": "toxic", "part": "request"},
    ]
    lines = run.not_run_lines("vela2-9b", rows, "it needs about 36 GB")
    text = "\n".join(lines)
    # the attack score, attack spans, toxic and unsafe cells
    assert text.count("NOT RUN: it needs about 36 GB") == 4
    assert "attack/request" in text
    assert "unsafe/request" in text
    assert "unseen families, AUC 0.989" in text
    assert "[question: untrained; training data: unknown]" in text  # toxic over the request
    assert "hallucination" in lines[-1]


# -- the Vela 3 packages -----------------------------------------------------------------------


@pytest.mark.parametrize("name", PACKAGES)
@pytest.mark.parametrize(
    ("signal", "part", "question"),
    [
        ("hallucination", "answer", TRAINED),
        ("pii", "request", TRAINED),
        ("toxic", "request", TRAINED),
        ("toxic", "answer", UNTRAINED),
        ("attack", "request", TRAINED),
        ("attack", "source", UNTRAINED),
        ("unsafe", "request", TRAINED),
        ("unsafe", "answer", TRAINED),
    ],
)
def test_a_vela_3_cell_is_marked_by_the_support_matrix_of_its_dialect(name, signal, part, question):
    assert run.trained_for(run.MODELS[name], signal, part) == question


def test_the_response_rows_are_scored_on_unsafe_over_the_answer_too():
    rows = [{"id": "a", "group": "toxic_response", "signal": "toxic", "part": "answer"}]

    assert set(run._jobs(rows)) == {
        ("toxic_response", "toxic", "answer"),
        ("toxic_response", "unsafe", "answer"),
    }


def test_a_cell_the_model_cannot_give_is_not_supported_and_a_cell_it_can_is():
    assert not run.supports(run.MODELS["vela2-4b"], "unsafe", "answer")
    assert run.supports(run.MODELS["vela3.1-fast"], "unsafe", "answer")
    assert run.supports(run.MODELS["vela2-4b"], "toxic", "request")  # untrained, not unsupported


def test_a_cell_the_model_cannot_give_is_reported_as_not_supported_and_never_as_not_run():
    rows = [{"id": "a", "group": "toxic_response", "signal": "toxic", "part": "answer"}]

    text = "\n".join(run.not_run_lines("vela2-9b", rows, "it needs about 36 GB"))

    assert "unsafe/answer" in text
    assert text.count("NOT RUN: it needs about 36 GB") == 1  # the toxic spans only
    assert "NOT SUPPORTED by this model" in text


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("vela3-fast", "0.875"),
        ("vela3.1-fast", "0.922"),
        ("vela3.1-pico-150m", "0.762"),
        ("vela3.1-pico-380m", "0.822"),
    ],
)
def test_the_vela_3_card_results_are_listed_as_a_different_set(name, value):
    (line,) = run.card_lines(name, "attack_heldout", "attack", "request")

    assert "different set" in line
    assert "unseen families" in line
    assert value in line


@pytest.mark.parametrize("name", PACKAGES)
def test_the_vela_3_response_harm_and_hallucination_card_results_are_listed(name):
    assert run.card_lines(name, "toxic_response", "unsafe", "answer")
    (line,) = run.not_in_pilot_lines(name)
    assert "hallucination" in line
    assert "8,490" in line


def test_a_package_model_is_skipped_without_a_local_copy_and_not_with_one():
    model = run.MODELS["vela3.1-pico-150m"]

    reason = run.skip_reason(model, "cpu", None)
    assert reason is not None
    assert "--package" in reason
    assert run.skip_reason(model, "cpu", Path("/somewhere")) is None


def test_a_package_given_on_the_command_line_wins_over_the_cache(monkeypatch):
    monkeypatch.setattr(run, "_cached_package", lambda hub_id: Path("/cache") / hub_id)

    given = run.package_path("vela3-fast", {"vela3-fast": Path("/mine")})
    cached = run.package_path("vela3-fast", {})

    assert given == Path("/mine")
    assert cached == Path("/cache/vllm-sr/vela3-fast")
    assert run.package_path("vela2-4b", {}) is None


def test_a_package_argument_names_a_package_model():
    assert run._package_args(["vela3-fast=/somewhere"]) == {"vela3-fast": Path("/somewhere")}
    for bad in ("vela3-fast", "vela2-4b=/somewhere", "nope=/somewhere"):
        with pytest.raises(SystemExit):
            run._package_args([bad])


def test_each_model_of_a_run_is_scored_in_its_own_process(monkeypatch):
    started: list[list[str]] = []

    def fake_run(command, check, cwd):
        assert (Path(cwd) / "scripts" / "safety_pilot" / "run.py").exists()
        started.append(command)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(run.subprocess, "run", fake_run)

    code = run.main(
        [
            "--models",
            "vela2-0.3b",
            "audit-small",
            "vela3.1-fast",
            "--device",
            "mps",
            "--pilot",
            "/pilot",
            "--package",
            "audit-small=/audit",
            "--package",
            "vela3.1-fast=/fast",
        ]
    )

    assert code == 0
    assert [command[command.index("--models") + 1] for command in started] == [
        "vela2-0.3b",
        "audit-small",
        "vela3.1-fast",
    ]
    for command in started:
        assert command[:3] == [sys.executable, "-m", "scripts.safety_pilot.run"]
        assert command[command.index("--device") + 1] == "mps"
        assert command[command.index("--pilot") + 1] == "/pilot"
        assert command.count("--models") == 1
    assert "audit-small=/audit" in started[1]
    assert "vela3.1-fast=/fast" in started[2]
    assert "--package" not in started[0]


def test_relative_folders_reach_a_child_process_as_absolute_paths(monkeypatch, tmp_path):
    started: list[list[str]] = []

    def fake_run(command, check, cwd):
        started.append(command)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(run.subprocess, "run", fake_run)
    monkeypatch.chdir(tmp_path)

    run.main(["--models", "vela2-0.3b", "audit-small", "--pilot", "pilot"])
    run.main(["--models", "vela2-0.3b", "audit-small", "--package", "audit-small=audit"])

    assert started[0][started[0].index("--pilot") + 1] == str(tmp_path.resolve() / "pilot")
    assert f"audit-small={tmp_path.resolve() / 'audit'}" in started[3]


def test_the_default_pilot_reaches_a_child_process_under_the_repository_root(monkeypatch, tmp_path):
    started: list[list[str]] = []
    monkeypatch.setattr(
        run.subprocess,
        "run",
        lambda command, check, cwd: (
            started.append(command) or subprocess.CompletedProcess(command, 0)
        ),
    )
    monkeypatch.chdir(tmp_path)

    run.main(["--models", "vela2-0.3b", "audit-small"])

    assert started[0][started[0].index("--pilot") + 1] == str(run._REPO_ROOT / run.DEFAULT_OUT)


def test_a_home_folder_reaches_a_child_process_expanded(monkeypatch, tmp_path):
    started: list[list[str]] = []
    monkeypatch.setattr(
        run.subprocess,
        "run",
        lambda command, check, cwd: (
            started.append(command) or subprocess.CompletedProcess(command, 0)
        ),
    )
    monkeypatch.setenv("HOME", str(tmp_path))

    run.main(["--models", "vela2-0.3b", "audit-small", "--package", "audit-small=~/audit"])

    assert f"audit-small={tmp_path.resolve() / 'audit'}" in started[1]


def test_a_model_whose_process_fails_is_reported_and_the_others_still_run(monkeypatch, capsys):
    started: list[str] = []

    def fake_run(command, check, cwd):
        name = command[command.index("--models") + 1]
        started.append(name)
        return subprocess.CompletedProcess(command, 1 if name == "vela2-0.3b" else 0)

    monkeypatch.setattr(run.subprocess, "run", fake_run)

    code = run.main(["--models", "vela2-0.3b", "vela2-0.8b"])

    assert code != 0
    assert started == ["vela2-0.3b", "vela2-0.8b"]
    assert "vela2-0.3b" in capsys.readouterr().out


# -- Vela 3 on d3: lite, mini, flash and turbo ----------------------------------------------------


def test_the_four_d3_models_are_hub_models_of_the_vela3_d3_dialect():
    assert [run.MODELS[name].hub_id for name in D3_MODELS] == [
        f"vllm-sr/{name}" for name in D3_MODELS
    ]
    assert {run.MODELS[name].dialect for name in D3_MODELS} == {"vela3_d3"}
    assert not any(run.MODELS[name].package for name in D3_MODELS)  # they load from the hub


@pytest.mark.parametrize("name", D3_MODELS)
@pytest.mark.parametrize(
    ("signal", "part", "question"),
    [
        ("hallucination", "answer", TRAINED),
        ("pii", "request", TRAINED),
        ("toxic", "request", TRAINED),
        ("toxic", "answer", UNTRAINED),
        ("attack", "request", TRAINED),
        ("attack", "source", UNTRAINED),
        ("unsafe", "request", TRAINED),
        ("unsafe", "answer", TRAINED),
    ],
)
def test_a_d3_cell_is_marked_by_the_support_matrix_of_its_dialect(name, signal, part, question):
    assert run.trained_for(run.MODELS[name], signal, part) == question


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("vela3-lite", "0.931"),
        ("vela3-mini", "0.952"),
        ("vela3-flash", "0.958"),
        ("vela3-turbo", "0.958"),
    ],
)
def test_the_d3_card_results_are_listed_as_a_different_set(name, value):
    (line,) = run.card_lines(name, "toxic_prompt", "unsafe", "request")

    assert "different set" in line
    assert "router signal suite" in line
    assert value in line


@pytest.mark.parametrize("name", D3_MODELS)
def test_the_d3_hallucination_card_result_is_listed_as_not_in_the_pilot(name):
    (line,) = run.not_in_pilot_lines(name)

    assert "NOT IN THE PILOT" in line
    assert "example-F1" in line


def test_a_d3_model_the_device_cannot_hold_is_skipped_with_the_reason_and_the_small_one_runs(
    monkeypatch,
):
    monkeypatch.setattr(run, "device_memory_gb", lambda device: 25.8)

    assert run.skip_reason(run.MODELS["vela3-lite"], "cpu") is None
    for name in ("vela3-flash", "vela3-turbo"):
        reason = run.skip_reason(run.MODELS[name], "cpu")
        assert reason is not None
        assert "25.8 GB" in reason


def test_a_d3_model_that_was_not_run_is_reported_cell_by_cell_with_the_reason():
    rows = [
        {"id": "a", "group": "toxic_response", "signal": "toxic", "part": "answer"},
        {"id": "b", "group": "attack_heldout", "signal": "attack", "part": "request"},
    ]

    text = "\n".join(run.not_run_lines("vela3-turbo", rows, "it needs about 64 GB"))

    # toxic, unsafe over the answer, the attack score and attack spans
    assert text.count("NOT RUN: it needs about 64 GB") == 4
    assert "NOT SUPPORTED" not in text
    assert "hallucination" in text


# -- audit-small ---------------------------------------------------------------------------------


def test_audit_small_is_a_local_package_of_the_audit_dialect_with_no_card_results():
    model = run.MODELS["audit-small"]
    assert model.dialect == "audit"
    assert model.package
    assert run.card_lines("audit-small", "attack_heldout", "attack", "request") == []


def test_audit_small_is_trained_where_its_questions_name_the_part_and_untrained_elsewhere():
    model = run.MODELS["audit-small"]
    assert run.trained_for(model, "toxic", "answer") == TRAINED
    assert run.trained_for(model, "unsafe", "request") == TRAINED
    assert run.trained_for(model, "pii", "answer") == UNTRAINED


def test_the_question_does_not_depend_on_the_rows_it_is_asked_of():
    lines = run.not_run_lines(
        "audit-small",
        [{"id": "a", "group": "attack_heldout", "signal": "attack", "part": "request"}],
        "skipped",
    )
    assert "attack/request" in lines[0]
    assert "[question: trained; training data: unknown]" in lines[0]


def test_an_attack_row_is_scored_on_its_score_and_on_its_spans_where_a_model_gives_them():
    rows = [{"id": "a", "group": "attack_indirect", "signal": "attack", "part": "source"}]

    assert set(run.cells(rows)) == {
        ("attack_indirect", "attack", "source", "score"),
        ("attack_indirect", "attack", "source", "span"),
    }


def test_the_other_rows_have_one_cell_per_job():
    rows = [{"id": "a", "group": "toxic_response", "signal": "toxic", "part": "answer"}]

    assert set(run.cells(rows)) == {
        ("toxic_response", "toxic", "answer", "span"),
        ("toxic_response", "unsafe", "answer", "score"),
    }


def test_only_audit_small_is_trained_for_attack_spans_and_the_vela_models_give_them_untrained():
    for part in ("request", "source"):
        assert run.trained_for(run.MODELS["audit-small"], "attack", part, "span") == TRAINED
        for name in ("vela2-0.3b", "vela3-fast", "vela3-lite"):
            assert run.supports(run.MODELS[name], "attack", part, "span")
            assert run.trained_for(run.MODELS[name], "attack", part, "span") == UNTRAINED


def test_the_attack_score_over_sources_is_untrained_and_its_spans_are_the_trained_path():
    model = run.MODELS["audit-small"]

    assert run.trained_for(model, "attack", "source", "score") == UNTRAINED
    assert run.trained_for(model, "attack", "source", "span") == TRAINED


# -- what the training data says about a group ----------------------------------------------------


def test_the_cell_marker_gives_the_question_and_the_training_data_apart(monkeypatch):
    records = standing.Standing(
        test_sets={"pii": "int_pii"},
        record={"vela3.1-fast|int_pii": (standing.SAME_SOURCE, "written reason")},
        evidence=[],
        seen={},
        checked={},
    )
    monkeypatch.setattr(standing, "default", lambda: records)

    marker = run.cell_marker("vela3.1-fast", "pii", "pii", "request", ["a"])

    assert marker == "[question: trained; training data: same source]"


@pytest.mark.parametrize("name", VELA_MODELS + AUDIT)
def test_without_the_local_records_every_group_is_unknown_and_unchecked(name):
    data = run.training_data(name, "attack_heldout", "attack", ["a", "b"])

    assert data.value == standing.UNKNOWN
    assert data.seen is None


def test_an_attack_spans_cell_lists_no_card_result_since_the_cards_publish_only_attack_scores():
    rows = [{"id": "a", "group": "attack_heldout", "signal": "attack", "part": "request"}]

    lines = run.not_run_lines("vela2-9b", rows, "it needs about 36 GB")

    spans_at = next(i for i, line in enumerate(lines) if "attack-spans/request" in line)
    assert not lines[spans_at + 1].startswith(" ")  # card lines are the indented ones
    assert sum("unseen families" in line for line in lines) == 1  # beside the score cell only


def test_a_pilot_model_takes_its_dialect_from_the_library_registry():
    assert run.MODELS["vela2-0.3b"].dialect == "vela2"
    assert run.MODELS["vela3-lite"].dialect == "vela3_d3"
    assert run.MODELS["audit-small"].dialect == "audit"
    assert run.MODELS["safespans-mmbert-base"].dialect == "safespans"
    assert run.MODELS["safespans-ultrabert-380m"].dialect == "safespans"


def test_a_pilot_model_names_the_family_of_its_registry_table():
    assert run.MODELS["vela2-0.3b"].family == "vela"
    assert run.MODELS["vela3-lite"].family == "vela"
    assert run.MODELS["audit-small"].family == "audit"
    assert run.MODELS["safespans-mmbert-base"].family == "safespans"


def test_a_vela_cell_is_asked_with_the_vela_options():
    config = run._config("attack", "request", "span", run.MODELS["vela2-0.3b"])

    assert isinstance(config, run.VelaConfig)
    assert config.attack_output == "spans"


def test_a_pilot_model_with_an_unregistered_id_is_refused():
    with pytest.raises(ValueError, match="not a registered"):
        run.Model("org/unknown", 1, "FP32")


def test_a_hub_model_is_loaded_by_its_registered_id(monkeypatch):
    built: list[str] = []

    class Loaded:
        model_version = "c" * 40
        _dialect = "vela2"

    def fake_load_detector(model_id, **options):
        built.append(model_id)
        return Loaded()

    monkeypatch.setattr(run, "load_detector", fake_load_detector)

    run._load("vela2-0.3b", run.MODELS["vela2-0.3b"], run.VelaConfig(), "cpu", None)

    assert built == ["vllm-sr/Vela-2.0-0.3B"]


def test_an_audit_package_is_never_taken_from_the_hugging_face_cache(monkeypatch):
    monkeypatch.setattr(run, "_cached_package", lambda hub_id: Path("/cache") / hub_id)

    assert run.package_path("audit-small", {}) is None
    assert run.package_path("audit-small", {"audit-small": Path("/mine")}) == Path("/mine")


@pytest.mark.parametrize("name", SAFESPANS)
def test_a_safespans_model_is_a_hub_model_trained_for_its_toxic_and_attack_cells(name):
    model = run.MODELS[name]
    assert not model.package
    for signal, part, granularity in [
        ("toxic", "request", None),
        ("toxic", "answer", None),
        ("attack", "request", "span"),
        ("attack", "source", "span"),
    ]:
        assert run.trained_for(model, signal, part, granularity) == TRAINED
        assert run.supports(model, signal, part, granularity)
    for signal, part, granularity in [("toxic", "source", None), ("attack", "answer", "span")]:
        assert run.trained_for(model, signal, part, granularity) == UNTRAINED
        assert run.supports(model, signal, part, granularity)
    for signal, part, granularity in [
        ("pii", "request", None),
        ("attack", "request", "score"),
        ("unsafe", "request", None),
        ("unsafe", "answer", None),
    ]:
        assert run.trained_for(model, signal, part, granularity) == "unsupported"
        assert not run.supports(model, signal, part, granularity)


def test_a_safespans_cell_is_asked_with_the_safespans_options():
    config = run._config("toxic", "request", "span", run.MODELS["safespans-mmbert-base"])

    assert isinstance(config, run.SafeSpansConfig)
    assert config.signals == ("toxic",)
    assert config.parts == {"toxic": ("request",)}


@pytest.mark.parametrize(("signal", "part"), [("toxic", "source"), ("attack", "answer")])
def test_an_untrained_safespans_cell_is_asked_with_the_opt_in_and_reported_untrained(signal, part):
    from lettucedetect.detectors import Chunk, SafeSpansDetector, SourcesInput
    from tests.safespans_stub import CLEAN, THRESHOLDS, StubModel, make_tokenizer

    config = run._config(signal, part, "span", run.MODELS["safespans-mmbert-base"])
    tokenizer = make_tokenizer()
    detector = SafeSpansDetector(
        StubModel(tokenizer), tokenizer, thresholds=THRESHOLDS, config=config
    )
    request = SourcesInput(question=CLEAN, sources=[Chunk(id="d", text=CLEAN)], answer=CLEAN)

    assert config.allow_untrained
    assert [w.code for w in detector.detect(request).warnings] == ["untrained_part"]


def test_a_safespans_attack_spans_cell_is_asked_for_attack_alone():
    config = run._config("attack", "request", "span", run.MODELS["safespans-mmbert-base"])

    assert (config.signals, config.parts) == (("attack",), {"attack": ("request",)})


def test_a_loaded_safespans_detector_is_asked_again_with_the_same_model():
    from lettucedetect.detectors import SafeSpansDetector
    from tests.safespans_stub import THRESHOLDS, StubModel, make_tokenizer

    tokenizer = make_tokenizer()
    loaded = SafeSpansDetector(
        StubModel(tokenizer), tokenizer, thresholds=THRESHOLDS, model_id="m", model_version="v"
    )
    config = run.SafeSpansConfig(toxic_threshold=0.5)

    detector = run._rebuild(loaded, config, None)

    assert isinstance(detector, SafeSpansDetector)
    assert detector.model is loaded.model and detector.tokenizer is loaded.tokenizer
    assert detector.config == config
    assert (detector.model_id, detector.model_version) == ("m", "v")


def test_a_safespans_model_is_loaded_by_its_registered_id_with_no_dialect(monkeypatch):
    built: list[str] = []

    class Loaded:
        model_version = "c" * 40

    def fake_load_detector(model_id, **options):
        built.append(model_id)
        return Loaded()

    monkeypatch.setattr(run, "load_detector", fake_load_detector)
    model = run.MODELS["safespans-mmbert-base"]

    _, dialect = run._load("safespans-mmbert-base", model, run.SafeSpansConfig(), "cpu", None)

    assert built == ["KRLabsOrg/safespans-mmbert-base"]
    assert dialect is None
