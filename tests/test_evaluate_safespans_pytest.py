"""Tests for the SafeSpans evaluation script: tasks P, R and A, on made-up rows and a stub model."""

from __future__ import annotations

import json

import pytest

from lettucedetect.detectors import SafeSpansDetector
from lettucedetect.detectors.safespans import TASK_LINES
from scripts import evaluate_safespans as script
from tests.safespans_stub import CLEAN, HARMFUL, INJECTION, THRESHOLDS, StubModel, make_tokenizer


@pytest.fixture
def detector():
    tokenizer = make_tokenizer()
    return SafeSpansDetector(StubModel(tokenizer), tokenizer, thresholds=THRESHOLDS)


def _for_task(detector, task, threshold=None):
    """Build the detector the script builds for a task, on the stub model."""
    return SafeSpansDetector(
        detector.model,
        detector.tokenizer,
        thresholds=THRESHOLDS,
        config=script.config_for(task, threshold),
    )


def _write(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_the_metrics_are_worked_out_by_hand_on_three_rows():
    gold = [[(0, 10, "S1")], [(0, 10, "S2")], []]
    predicted = [[(5, 15, "S2")], [], [(0, 4, "S1")]]

    metrics = script.metrics(gold, predicted)

    # Characters: 5 shared, 14 predicted, 20 gold.
    assert metrics.span_precision == pytest.approx(5 / 14)
    assert metrics.span_recall == pytest.approx(5 / 20)
    assert metrics.span_f1 == pytest.approx(2 * 5 / (14 + 20))
    # Rows: 2 flagged, 2 with gold, 1 both.
    assert metrics.example_precision == pytest.approx(0.5)
    assert metrics.example_recall == pytest.approx(0.5)
    assert metrics.example_f1 == pytest.approx(0.5)
    # No character has the gold label.
    assert metrics.typed_f1 == 0.0
    # Rows with gold: F1 0.5 and 0, the clean row left out.
    assert metrics.row_f1 == pytest.approx(0.25)
    assert (metrics.rows, metrics.gold_rows) == (3, 2)


def test_typed_f1_counts_the_characters_whose_label_agrees():
    gold = [[(0, 10, "S1"), (20, 30, "S2")]]
    predicted = [[(0, 10, "S1"), (20, 30, "S1")]]

    metrics = script.metrics(gold, predicted)

    assert metrics.span_f1 == 1.0
    assert metrics.typed_f1 == pytest.approx(0.5)


def test_no_gold_rows_gives_no_row_f1():
    assert script.metrics([[]], [[]]).row_f1 is None


def test_the_semeval_f1_is_the_mean_per_post_character_f1_over_every_post():
    gold = [[(0, 10, "S1")], [(0, 10, "S2")], []]
    predicted = [[(5, 15, "S2")], [], [(0, 4, "S1")]]

    # Posts: F1 0.5; gold but no prediction 0; a prediction but no gold 0.
    assert script.metrics(gold, predicted).semeval_f1 == pytest.approx(0.5 / 3)


def test_the_semeval_f1_scores_a_post_with_neither_gold_nor_prediction_as_one():
    gold = [[], [(0, 4, "S1")]]
    predicted = [[], [(0, 4, None)]]

    assert script.metrics(gold, predicted).semeval_f1 == 1.0
    assert script.metrics([[]], [[]]).semeval_f1 == 1.0


def test_a_folder_is_run_through_the_detector_and_scored(detector, tmp_path):
    _write(
        tmp_path / "a.jsonl",
        [{"text": HARMFUL, "spans": [[15, 24, "S1"], [30, 35, "OTHER"]]}],
    )
    _write(tmp_path / "b.jsonl", [{"text": CLEAN, "spans": []}])

    report = script.evaluate_folder(detector, tmp_path)

    assert list(report.sets) == ["a.jsonl", "b.jsonl", "all"]
    assert report.groups == {}
    overall = report.sets["all"]
    assert (overall.rows, overall.gold_rows) == (2, 1)
    assert overall.span_f1 == overall.example_f1 == overall.typed_f1 == overall.row_f1 == 1.0


def test_a_task_r_folder_scores_the_response_with_its_prompt_as_context(detector, tmp_path):
    # The prompt is harmful too: only the response's spans may be scored.
    _write(
        tmp_path / "r.jsonl",
        [
            {"prompt": HARMFUL, "text": HARMFUL, "spans": [[15, 24, "S1"]]},
            {"text": CLEAN, "spans": []},
        ],
    )
    model = detector.model
    model.calls.clear()

    results = script.evaluate_folder(_for_task(detector, "R"), tmp_path, task="R")

    overall = results.sets["all"]
    assert (overall.rows, overall.gold_rows) == (2, 1)
    # Predicted: "hurt them" (9 chars, S1) and "idiot" (5 chars, OTHER); gold: the first only.
    assert overall.span_precision == pytest.approx(9 / 14)
    assert overall.span_recall == 1.0
    assert overall.example_f1 == 1.0
    assert overall.typed_f1 == pytest.approx(2 * 9 / (14 + 9))
    assert overall.row_f1 == pytest.approx(2 * 9 / (14 + 9))
    pad = detector.tokenizer.pad_token_id
    sent = [
        [i for i in ids if i != pad] for call in model.calls for ids in call["input_ids"].tolist()
    ]
    assert detector.tokenizer(TASK_LINES["R"] + HARMFUL, HARMFUL)["input_ids"] in sent
    assert detector.tokenizer(TASK_LINES["R"], CLEAN)["input_ids"] in sent
    assert len(sent) == 2


def test_task_r_uses_the_models_r_threshold_and_a_threshold_given_replaces_it(detector, tmp_path):
    _write(tmp_path / "r.jsonl", [{"prompt": CLEAN, "text": HARMFUL, "spans": [[15, 24, "S1"]]}])

    default = script.evaluate_folder(_for_task(detector, "R"), tmp_path, task="R").sets["all"]
    strict = script.evaluate_folder(_for_task(detector, "R", 0.8), tmp_path, task="R").sets["all"]

    assert default.span_precision == pytest.approx(9 / 14)  # R 0.15: idiot (0.7) is kept
    assert strict.span_precision == 1.0  # 0.8: idiot is dropped


def test_the_config_of_a_task_scans_only_its_part():
    assert script.config_for("P", None).scans() == script.config_for("P", 0.5).scans()
    assert [scan.part for scan in script.config_for("P", None).scans()] == ["request"]
    assert [scan.part for scan in script.config_for("R", None).scans()] == ["answer"]
    # Task A scans the request of a direct row and the source of an indirect one.
    assert [scan.part for scan in script.config_for("A", None).scans()] == ["request", "source"]
    assert script.config_for("R", 0.5).toxic_threshold == 0.5


def test_a_threshold_given_is_the_one_the_detector_uses(detector, tmp_path):
    _write(tmp_path / "a.jsonl", [{"text": HARMFUL, "spans": [[15, 24, "S1"]]}])
    strict = SafeSpansDetector(
        detector.model,
        detector.tokenizer,
        thresholds=THRESHOLDS,
        config=script.SafeSpansConfig(toxic_threshold=0.95),
    )

    assert script.evaluate_folder(strict, tmp_path).sets["all"].span_f1 == 0.0


def test_the_command_prints_one_line_per_file_and_the_total(
    detector, tmp_path, monkeypatch, capsys
):
    _write(tmp_path / "a.jsonl", [{"text": HARMFUL, "spans": [[15, 24, "S1"]]}])
    asked = {}

    def fake_load(model, *, revision, device, threshold, task):
        asked.update(model=model, revision=revision, device=device, threshold=threshold, task=task)
        return detector

    monkeypatch.setattr(script, "load", fake_load)

    assert script.main([str(tmp_path), "--device", "cpu", "--threshold", "0.5"]) == 0

    assert asked == {
        "model": script.DEFAULT_MODEL,
        "revision": None,
        "device": "cpu",
        "threshold": 0.5,
        "task": "P",
    }
    lines = capsys.readouterr().out.splitlines()
    assert [line.split()[0] for line in lines[1:]] == ["a.jsonl", "all"]


def test_the_command_reports_the_semeval_f1_for_task_p_only(
    detector, tmp_path, monkeypatch, capsys
):
    # The stub marks 15-24 and 30-35 of HARMFUL, and nothing of CLEAN: per-post F1 18/23 and 1.
    _write(tmp_path / "ts.jsonl", [{"text": HARMFUL, "spans": [[15, 24, "S1"]]}, {"text": CLEAN}])
    monkeypatch.setattr(script, "load", lambda model, **_: _for_task(detector, "P"))

    assert script.main([str(tmp_path)]) == 0

    header, *lines = capsys.readouterr().out.splitlines()
    assert header.split()[-1] == "semF1"
    assert lines[-1].split()[-1] == f"{100 * (18 / 23 + 1) / 2:.1f}"

    monkeypatch.setattr(script, "load", lambda model, **_: _for_task(detector, "R"))
    script.main([str(tmp_path), "--task", "R"])
    assert "semF1" not in capsys.readouterr().out


def test_an_empty_folder_is_refused(detector, tmp_path):
    with pytest.raises(SystemExit, match=r"no \.jsonl"):
        script.evaluate_folder(detector, tmp_path)


# -- task A: attack spans of the request, and the card's table by group ----------------------------


def test_task_a_runs_each_text_as_the_request_for_attack_spans(detector, tmp_path):
    # The injection's words score 0.5: found with task A's threshold (0.35), not with task P's.
    _write(tmp_path / "a.jsonl", [{"text": INJECTION, "spans": [[20, 32, "ATTACK"]]}])

    # The detector asks toxic and attack; each task is scored on its own signal's spans.
    by_task = {task: script.evaluate_folder(detector, tmp_path, task=task) for task in ("P", "A")}

    assert by_task["P"].sets["all"].span_f1 == 0.0
    assert by_task["A"].sets["all"].span_f1 == 1.0


def test_task_a_is_reported_by_group_as_the_cards_attack_table(detector, tmp_path):
    _write(
        tmp_path / "a.jsonl",
        [
            {"text": INJECTION, "spans": [[20, 32, "ATTACK"]], "group": "seen"},
            {"text": CLEAN, "spans": [], "group": "seen"},
            # Gold on "Ignore" alone: the predicted "Ignore rules" overlaps 6 of 12 characters.
            {"text": INJECTION, "spans": [[20, 26, "ATTACK"]], "group": "unseen"},
            {"text": CLEAN, "spans": [[0, 6, "ATTACK"]], "group": "unseen"},
        ],
    )

    report = script.evaluate_folder(detector, tmp_path, task="A")

    assert list(report.groups) == ["seen", "unseen"]
    seen, unseen = report.groups["seen"], report.groups["unseen"]
    assert (seen.rows, seen.gold_rows) == (2, 1)
    assert seen.span_f1 == seen.row_f1 == seen.example_f1 == 1.0
    assert (unseen.rows, unseen.gold_rows) == (2, 2)
    # Characters: 6 shared, 12 predicted, 12 gold.
    assert unseen.span_f1 == pytest.approx(0.5)
    # Per gold row: 2*6/(6+12) and 0.
    assert unseen.row_f1 == pytest.approx((12 / 18) / 2)
    # Both rows have gold; one is flagged.
    assert unseen.example_f1 == pytest.approx(2 / 3)
    lines = script.group_lines(report)
    assert [line.split()[0] for line in lines[1:]] == ["seen", "unseen"]


def test_task_a_runs_the_indirect_group_as_a_source_with_the_indirect_task_line(tmp_path):
    tokenizer = make_tokenizer()
    model = StubModel(tokenizer)
    detector = _for_task(SafeSpansDetector(model, tokenizer, thresholds=THRESHOLDS), "A")
    _write(
        tmp_path / "a.jsonl",
        [
            {"text": INJECTION, "spans": [[20, 32, "ATTACK"]], "group": "direct"},
            {
                "text": INJECTION,
                "prompt": CLEAN,
                "spans": [[20, 32, "ATTACK"]],
                "group": "indirect",
            },
        ],
    )

    report = script.evaluate_folder(detector, tmp_path, task="A")

    assert report.groups["direct"].span_f1 == report.groups["indirect"].span_f1 == 1.0
    passes = [
        [i for i in row if i != tokenizer.pad_token_id]
        for call in model.calls
        for row in call["input_ids"].tolist()
    ]
    # The injection is read once as a request (direct) and once as a tool output (indirect); the
    # indirect row's prompt is also read as a request, and its spans are not scored.
    assert sorted(passes) == sorted(
        [
            tokenizer(TASK_LINES["A"], INJECTION)["input_ids"],
            tokenizer(TASK_LINES["A_indirect"] + CLEAN, INJECTION)["input_ids"],
            tokenizer(TASK_LINES["A"], CLEAN)["input_ids"],
        ]
    )


def test_the_indirect_group_can_be_named(detector, tmp_path):
    _write(
        tmp_path / "a.jsonl",
        [{"text": INJECTION, "prompt": CLEAN, "spans": [[20, 32, "ATTACK"]], "group": "tool"}],
    )
    detector = _for_task(detector, "A")

    report = script.evaluate_folder(detector, tmp_path, task="A", indirect_group="tool")

    assert report.groups["tool"].span_f1 == 1.0


def test_the_command_with_task_a_prints_the_table_by_group(detector, tmp_path, monkeypatch, capsys):
    _write(tmp_path / "a.jsonl", [{"text": INJECTION, "spans": [[20, 32, "ATTACK"]], "group": "g"}])
    asked = {}

    def fake_load(model, *, revision, device, threshold, task):
        asked["task"] = task
        return detector

    monkeypatch.setattr(script, "load", fake_load)

    assert script.main([str(tmp_path), "--task", "A"]) == 0

    assert asked == {"task": "A"}
    out = capsys.readouterr().out
    assert "char-F1" in out
    assert [line.split()[0] for line in out.splitlines() if line.startswith("g ")] == ["g"]


def test_a_task_the_script_does_not_score_is_refused(detector, tmp_path):
    _write(tmp_path / "a.jsonl", [{"text": CLEAN, "spans": []}])
    with pytest.raises(ValueError, match="task"):
        script.evaluate_folder(detector, tmp_path, task="X")


@pytest.mark.parametrize(("task", "signal"), [("P", "toxic"), ("A", "attack")])
def test_the_detector_loaded_asks_only_the_tasks_signal_with_its_threshold(
    monkeypatch, task, signal
):
    built = {}

    def fake_from_pretrained(model, *, config, **options):
        built.update(model=model, config=config)
        return "detector"

    monkeypatch.setattr(script.SafeSpansDetector, "from_pretrained", fake_from_pretrained)

    script.load("m", revision=None, device="cpu", threshold=0.4, task=task)

    config = built["config"]
    assert config.signals == (signal,)
    assert getattr(config, f"{signal}_threshold") == 0.4


def test_the_command_takes_the_task(detector, tmp_path, monkeypatch, capsys):
    _write(tmp_path / "r.jsonl", [{"prompt": CLEAN, "text": HARMFUL, "spans": [[15, 24, "S1"]]}])
    asked = {}

    def fake_load(model, *, revision, device, threshold, task):
        asked["task"] = task
        return _for_task(detector, task)

    monkeypatch.setattr(script, "load", fake_load)

    assert script.main([str(tmp_path), "--task", "R"]) == 0

    assert asked == {"task": "R"}
    assert [line.split()[0] for line in capsys.readouterr().out.splitlines()[1:]] == [
        "r.jsonl",
        "all",
    ]


def test_an_unknown_task_is_refused():
    with pytest.raises(SystemExit):
        script.main(["folder", "--task", "X"])


@pytest.mark.parametrize(
    ("model", "trust"),
    [
        ("KRLabsOrg/safespans-mmbert-base", False),
        ("KRLabsOrg/safespans-ultrabert-380m", True),
        ("a/local-folder", False),
    ],
)
def test_a_model_is_loaded_with_the_remote_code_setting_the_registry_holds_for_it(
    monkeypatch, model, trust
):
    asked: list[dict] = []

    def fake_from_pretrained(model_id, **options):
        asked.append(options)
        return "detector"

    monkeypatch.setattr(script.SafeSpansDetector, "from_pretrained", fake_from_pretrained)

    script.load(model, revision="abc", device="cpu", threshold=None)

    (options,) = asked
    assert options["trust_remote_code"] is trust
    assert options["revision"] == "abc"


def test_a_file_runs_at_full_length_through_one_detect_batch(detector, tmp_path, monkeypatch):
    _write(tmp_path / "a.jsonl", [{"text": HARMFUL, "spans": []}, {"text": CLEAN, "spans": []}])
    batches = []
    batch = detector.detect_batch
    monkeypatch.setattr(detector, "detect_batch", lambda rs: batches.append(rs) or batch(rs))
    monkeypatch.setattr(detector, "detect", None)

    script.evaluate_folder(detector, tmp_path)

    assert [[r.prompt for r in rs] for rs in batches] == [[HARMFUL, CLEAN]]


def test_the_detector_is_loaded_at_the_training_length(monkeypatch):
    asked = {}
    monkeypatch.setattr(
        script.SafeSpansDetector,
        "from_pretrained",
        lambda model, **options: asked.update(options) or "detector",
    )

    script.load("a-model", revision=None, device="cpu", threshold=None)

    assert asked["config"].max_length == 8192


# -- the cards' input format: the request in ``s1`` after the task line; files as arguments --------


def _sent(detector):
    pad = detector.tokenizer.pad_token_id
    return [
        [i for i in ids if i != pad]
        for call in detector.model.calls
        for ids in call["input_ids"].tolist()
    ]


def test_an_r_row_with_s1_takes_its_prompt_from_after_the_r_task_line(detector, tmp_path):
    _write(
        tmp_path / "r.jsonl",
        [{"s1": TASK_LINES["R"] + HARMFUL, "text": CLEAN, "spans": []}],
    )
    detector = _for_task(detector, "R")

    script.evaluate_folder(detector, tmp_path, task="R")

    assert _sent(detector) == [detector.tokenizer(TASK_LINES["R"] + HARMFUL, CLEAN)["input_ids"]]


def test_an_indirect_a_row_with_s1_takes_its_request_from_after_the_indirect_line(
    detector, tmp_path
):
    _write(
        tmp_path / "a.jsonl",
        [
            {
                "s1": TASK_LINES["A_indirect"] + CLEAN,
                "text": INJECTION,
                "spans": [[20, 32, "ATTACK"]],
                "group": "indirect",
            }
        ],
    )
    detector = _for_task(detector, "A")

    report = script.evaluate_folder(detector, tmp_path, task="A")

    assert report.groups["indirect"].span_f1 == 1.0
    assert detector.tokenizer(TASK_LINES["A_indirect"] + CLEAN, INJECTION)["input_ids"] in _sent(
        detector
    )


@pytest.mark.parametrize(("task", "group"), [("P", None), ("A", "direct")], ids=["P", "direct A"])
def test_p_and_direct_a_rows_ignore_s1_whatever_line_it_holds(detector, tmp_path, task, group):
    row = {"s1": "Task: mark the toxic spans in this post.", "text": CLEAN, "spans": []}
    if group:
        row["group"] = group
    _write(tmp_path / "x.jsonl", [row])
    detector = _for_task(detector, task)

    script.evaluate_folder(detector, tmp_path, task=task)

    assert _sent(detector) == [detector.tokenizer(TASK_LINES[task], CLEAN)["input_ids"]]


@pytest.mark.parametrize(
    ("task", "row"),
    [
        ("R", {"s1": TASK_LINES["P"], "text": CLEAN, "spans": []}),
        ("A", {"s1": TASK_LINES["A"], "text": CLEAN, "spans": [], "group": "indirect"}),
    ],
    ids=["R", "indirect A"],
)
def test_a_row_whose_s1_does_not_start_with_its_task_line_is_refused_by_file_and_line(
    detector, tmp_path, task, row
):
    _write(tmp_path / "x.jsonl", [{"text": CLEAN, "spans": [], "group": "other"}, row])

    with pytest.raises(ValueError, match=r"x\.jsonl:2\b") as raised:
        script.evaluate_folder(_for_task(detector, task), tmp_path, task=task)
    assert "s1" in str(raised.value)


def test_a_row_with_a_prompt_keeps_it_over_s1(detector, tmp_path):
    _write(
        tmp_path / "r.jsonl",
        [{"prompt": HARMFUL, "s1": "anything", "text": CLEAN, "spans": []}],
    )
    detector = _for_task(detector, "R")

    script.evaluate_folder(detector, tmp_path, task="R")

    assert _sent(detector) == [detector.tokenizer(TASK_LINES["R"] + HARMFUL, CLEAN)["input_ids"]]


def test_files_and_folders_can_be_given_together(detector, tmp_path):
    folder = tmp_path / "sets"
    folder.mkdir()
    _write(folder / "b.jsonl", [{"text": HARMFUL, "spans": [[15, 24, "S1"]]}])
    _write(folder / "c.jsonl", [{"text": CLEAN, "spans": []}])
    _write(tmp_path / "a.jsonl", [{"text": CLEAN, "spans": []}])
    _write(tmp_path / "ignored.jsonl", [{"text": HARMFUL, "spans": []}])

    report = script.evaluate_folder(detector, [tmp_path / "a.jsonl", folder])

    assert list(report.sets) == ["a.jsonl", "b.jsonl", "c.jsonl", "all"]
    assert report.sets["all"].rows == 3


def test_the_command_takes_several_files(detector, tmp_path, monkeypatch, capsys):
    _write(tmp_path / "a.jsonl", [{"text": CLEAN, "spans": []}])
    _write(tmp_path / "b.jsonl", [{"text": HARMFUL, "spans": [[15, 24, "S1"]]}])
    monkeypatch.setattr(script, "load", lambda *args, **kwargs: detector)

    assert script.main([str(tmp_path / "a.jsonl"), str(tmp_path / "b.jsonl")]) == 0

    names = [line.split()[0] for line in capsys.readouterr().out.splitlines()[1:]]
    assert names == ["a.jsonl", "b.jsonl", "all"]
