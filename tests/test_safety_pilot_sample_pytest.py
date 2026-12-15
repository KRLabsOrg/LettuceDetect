"""Tests for the pilot sampler: the split guard and the rows it draws, on made-up test sets."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.safety_pilot import sample


def _named(group: str) -> Path:
    """Return a path to the test set the group is drawn from, in some folder."""
    return Path("anywhere") / "else" / f"{sample.SIGNAL_ROWS[group].test_set}.jsonl"


@pytest.mark.parametrize("group", sorted(sample.SIGNAL_ROWS))
def test_the_named_test_set_of_a_group_is_accepted_wherever_it_lies(group):
    sample.refuse_wrong_test_set(group, _named(group))


@pytest.mark.parametrize(
    "name",
    [
        "dev.jsonl",
        "train.jsonl",
        "eval.jsonl",
        "pii_test.jsonl",  # a test-like name is no longer enough: the group names its set
        "latest.jsonl",
    ],
)
def test_a_file_that_is_not_the_test_set_of_the_group_is_refused(name):
    with pytest.raises(SystemExit, match="test set"):
        sample.refuse_wrong_test_set("pii", Path(name))


def test_the_test_set_of_another_group_is_refused():
    with pytest.raises(SystemExit, match="test set"):
        sample.refuse_wrong_test_set("pii", _named("toxic_prompt"))


def test_the_three_attack_groups_read_one_test_set():
    assert len({sample.SIGNAL_ROWS[g].test_set for g in sample.SIGNAL_ROWS if "attack" in g}) == 1


def test_the_other_groups_each_have_a_test_set_of_their_own():
    others = [sample.SIGNAL_ROWS[g].test_set for g in sample.SIGNAL_ROWS if "attack" not in g]

    assert len(set(others)) == len(others)


def test_a_group_is_refused_before_any_row_is_read(tmp_path):
    path = tmp_path / "dev.jsonl"
    path.write_text("not json at all\n", encoding="utf-8")

    with pytest.raises(SystemExit, match="test set"):
        sample.sample_signal("pii", path, 5, 0, "en", 8000)


# -- the rows it draws --------------------------------------------------------------------------


def _test_set(tmp_path: Path, positives: int, negatives: int) -> Path:
    """Write a made-up test set of personal-data rows, some with a gold span and some without."""
    path = tmp_path / f"{sample.SIGNAL_ROWS['pii'].test_set}.jsonl"
    rows = [
        {"id": f"p{i}", "text": f"Call Tom Baker at row {i}.", "spans": [[5, 14, "PERSON"]]}
        for i in range(positives)
    ] + [
        {"id": f"n{i}", "text": f"The parcel ships on day {i}.", "spans": []}
        for i in range(negatives)
    ]
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return path


def _draw(path: Path, n: int, negatives: int | None = None, seed: int = 0) -> list[dict]:
    rows, _, _ = sample.sample_signal(
        "pii", path, n, seed, "en", 8000, **({} if negatives is None else {"negatives": negatives})
    )
    return rows


def test_negatives_are_drawn_on_top_of_the_rows_asked_for(tmp_path):
    path = _test_set(tmp_path, positives=30, negatives=30)

    rows = _draw(path, n=5, negatives=4)

    assert len(rows) == 9
    assert len({row["id"] for row in rows}) == 9
    assert sum(1 for row in rows if not row["gold"]) >= 4


def test_negatives_stay_in_the_group_of_their_kind(tmp_path):
    rows = _draw(_test_set(tmp_path, positives=10, negatives=10), n=2, negatives=3)

    assert {row["group"] for row in rows} == {"pii"}


def test_fewer_negatives_than_asked_draws_all_there_are_without_repeating_a_row(tmp_path):
    path = _test_set(tmp_path, positives=10, negatives=2)

    rows = _draw(path, n=3, negatives=5)

    ids = [row["id"] for row in rows]
    assert len(ids) == len(set(ids))
    assert sum(1 for row in rows if not row["gold"]) == 2


def test_a_shortfall_of_negatives_is_said_on_stderr(tmp_path, capsys):
    path = _test_set(tmp_path, positives=10, negatives=2)

    _draw(path, n=3, negatives=5)

    err = capsys.readouterr().err
    assert err.startswith("pii: asked for 5 rows without a gold span")
    assert "fewer rows" in err


def test_no_shortfall_note_when_all_the_negatives_asked_for_were_drawn(tmp_path, capsys):
    path = _test_set(tmp_path, positives=10, negatives=10)

    _draw(path, n=3, negatives=5)

    assert capsys.readouterr().err == ""


def test_the_same_seed_draws_the_same_rows(tmp_path):
    path = _test_set(tmp_path, positives=30, negatives=30)

    assert _draw(path, 5, 4, seed=7) == _draw(path, 5, 4, seed=7)
    assert _draw(path, 5, 4, seed=7) != _draw(path, 5, 4, seed=8)


def test_the_default_draw_is_about_two_hundred_rows_with_about_twenty_five_negatives():
    kinds = sample.SIGNAL_ROWS.values()

    assert sum(kind.n + kind.negatives for kind in kinds) == 200
    assert sum(kind.negatives for kind in kinds) == 25
