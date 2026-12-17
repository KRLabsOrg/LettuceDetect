"""Tests for what a pilot model's training data says about a group of rows: made-up records only."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.safety_pilot import standing
from scripts.safety_pilot.standing import (
    FAMILIES_HELD_OUT,
    SAME_SOURCE,
    UNKNOWN,
    Standing,
)

TEST_SETS = {"pii": "set_pii", "toxic": "set_tox", "attack": "set_atk"}


def card(models, groups, signals=None, value=SAME_SOURCE) -> dict:
    entry = {
        "kind": "card",
        "models": models,
        "groups": groups,
        "value": value,
        "reason": "the card names the dataset",
        "source": "card",
    }
    if signals is not None:
        entry["signals"] = signals
    return entry


def pools(models, groups) -> dict:
    return {
        "kind": "pools",
        "models": models,
        "groups": groups,
        "value": FAMILIES_HELD_OUT,
        "reason": "the pools hold none of the group's families",
        "source": "pools",
    }


def make(**kwargs) -> Standing:
    args = {"test_sets": TEST_SETS, "record": {}, "evidence": [], "seen": {}, "checked": {}}
    return Standing(**{**args, **kwargs})


# -- the value and its rank --------------------------------------------------------------------


def test_nothing_written_is_unknown_and_unchecked():
    data = Standing.empty().of("m", "pii", "pii", ["a"])

    assert data.value == UNKNOWN
    assert data.reason == "nothing written says either way"
    assert data.seen is None


def test_a_record_that_says_unknown_gives_its_reason():
    data = make(record={"m|set_pii": (UNKNOWN, "card-level only")}).of("m", "pii", "pii", ["a"])

    assert (data.value, data.reason) == (UNKNOWN, "card-level only")


def test_a_record_entry_makes_the_group_same_source_with_the_reason_as_written():
    data = make(record={"m|set_pii": (SAME_SOURCE, "internal pool")}).of("m", "pii", "pii", ["a"])

    assert (data.value, data.reason, data.disagrees) == (SAME_SOURCE, "internal pool", ())


def test_a_card_counts_only_under_the_signal_it_names():
    records = make(evidence=[card(["m"], ["toxic"], signals=["unsafe"])])

    assert records.of("m", "toxic", "unsafe", ["a"]).value == SAME_SOURCE
    assert records.of("m", "toxic", "toxic", ["a"]).value == UNKNOWN
    assert records.of("other", "toxic", "unsafe", ["a"]).value == UNKNOWN


def test_the_pools_outrank_the_record_and_the_disagreement_is_named():
    records = make(
        record={"m|set_atk": (SAME_SOURCE, "internal")},
        evidence=[pools(["m"], ["attack"])],
    )

    data = records.of("m", "attack", "attack", ["a"])

    assert data.value == FAMILIES_HELD_OUT
    assert data.disagrees == ("record says same source",)
    assert data.label == "families held out (record says same source)"


def test_seen_rows_outrank_everything_and_agree_with_same_source():
    records = make(
        record={"m|set_atk": (SAME_SOURCE, "internal")},
        evidence=[pools(["m"], ["attack"])],
        seen={"m": frozenset({"a"})},
        checked={"m": frozenset({"set_atk"})},
    )

    data = records.of("m", "attack", "attack", ["a", "b"])

    assert data.value == "rows seen (1 of 2)"
    assert data.seen == frozenset({"a"})
    assert data.disagrees == ("training pools says families held out",)  # not the record


def test_a_checked_group_with_no_row_found_keeps_its_value_and_says_it_was_checked():
    records = make(
        record={"m|set_pii": (SAME_SOURCE, "internal")},
        checked={"m": frozenset({"set_pii"})},
    )

    data = records.of("m", "pii", "pii", ["a"])

    assert data.value == SAME_SOURCE
    assert data.seen == frozenset()


def test_a_group_whose_set_was_not_checked_is_not_checked():
    records = make(seen={"m": frozenset({"a"})}, checked={"m": frozenset({"set_pii"})})

    assert records.of("m", "toxic", "toxic", ["a"]).seen is None


# -- reading the local files -------------------------------------------------------------------


def write(path: Path, data) -> Path:
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


@pytest.fixture
def files(tmp_path: Path) -> dict[str, Path]:
    """Lay out a made-up record, row check and pilot, and a standing file that points at them."""
    pilot = tmp_path / "pilot"
    pilot.mkdir()
    flags = tmp_path / "flags"
    flags.mkdir()
    # The same test-set id "7" is in two sets: only the toxic one is found in the training data.
    rows = [
        {"id": "p1", "group": "pii"},
        {"id": "p2", "group": "toxic"},
        {"id": "p3", "group": "toxic"},
    ]
    (pilot / "pilot.jsonl").write_text("\n".join(map(json.dumps, rows)) + "\n", encoding="utf-8")
    write(pilot / "manifest.json", {"ids": {"p1": "7", "p2": "7", "p3": "8"}})
    layout = write(tmp_path / "layout.json", {"test_sets": TEST_SETS})
    (flags / "flag_fa__set_tox.txt").write_text("7\t1\t1.0\n", encoding="utf-8")
    summary = write(
        tmp_path / "summary.json",
        {"sets": {"set_tox": {"fa": {}, "fb": {}}, "set_pii": {"fa": {}}}},
    )
    values = write(tmp_path / "values.json", {"key-m|set_pii": "in-domain"})
    reasons = write(tmp_path / "reasons.json", {"key-m|set_pii": "internal pool"})
    path = write(
        tmp_path / "standing.json",
        {
            "record": {"values": str(values), "reasons": str(reasons), "models": {"m": "key-m"}},
            "row_check": {
                "summary": str(summary),
                "flags": str(flags),
                "families": {"m": ["fa"], "two": ["fa", "fb"]},
            },
            "evidence": [],
        },
    )
    return {"path": path, "pilot": pilot, "layout": layout, "values": values}


def load(files: dict[str, Path]) -> Standing:
    return standing.load(files["path"], files["pilot"], files["layout"])


def test_without_the_standing_file_every_group_is_unknown(tmp_path):
    records = standing.load(tmp_path / "missing.json")

    assert records.of("m", "pii", "pii", ["a"]).value == UNKNOWN


def test_the_record_is_read_under_the_model_name_it_is_kept_under(files):
    data = load(files).of("m", "pii", "pii", ["p1"])

    assert (data.value, data.reason) == (SAME_SOURCE, "internal pool")


def test_a_row_is_looked_up_in_its_own_group_set_only(files):
    records = load(files)

    assert records.of("m", "toxic", "toxic", ["p2", "p3"]).seen == frozenset({"p2"})
    # p1 has the same test-set id, but in the personal-data set, where nothing was found.
    assert records.of("m", "pii", "pii", ["p1"]).seen == frozenset()


def test_a_set_counts_as_checked_only_when_every_family_of_the_model_was_checked_on_it(files):
    records = load(files)

    assert records.of("two", "toxic", "toxic", ["p2"]).seen is not None
    assert records.of("two", "pii", "pii", ["p1"]).seen is None  # fb was never checked there


def test_a_record_value_the_module_does_not_know_is_refused(files):
    write(files["values"], {"key-m|set_pii": "probably"})

    with pytest.raises(ValueError, match="probably"):
        load(files)
