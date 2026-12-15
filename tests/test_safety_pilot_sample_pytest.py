"""Tests for the pilot sampler: the split guard and the rows it draws, on made-up test sets."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.safety_pilot import sample


@pytest.mark.parametrize(
    "path",
    [
        "pii_test.jsonl",
        "test.jsonl",
        "pii-heldout.jsonl",
        "held_out_pii.jsonl",
        "test/pii.jsonl",
        "heldout/pii.jsonl",
    ],
)
def test_a_test_set_is_accepted(path):
    sample.refuse_development_split(Path(path))


@pytest.mark.parametrize(
    "path",
    [
        "dev.jsonl",
        "val.jsonl",
        "validation.jsonl",
        "train.jsonl",
        "pii.jsonl",  # nothing says it is held out
        "latest.jsonl",  # contains "test" but is not a test split
        "dev_test.jsonl",  # a name that says both is refused
        "validation/pii_test.jsonl",
        "dev/pii.jsonl",
        "devset.jsonl",
    ],
)
def test_a_split_that_is_not_named_a_test_set_is_refused(path):
    with pytest.raises(SystemExit):
        sample.refuse_development_split(Path(path))


# -- the rows it draws --------------------------------------------------------------------------


def _test_set(tmp_path: Path, positives: int, negatives: int) -> Path:
    """Write a made-up test set of personal-data rows, some with a gold span and some without."""
    path = tmp_path / "pii_test.jsonl"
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


def test_the_same_seed_draws_the_same_rows(tmp_path):
    path = _test_set(tmp_path, positives=30, negatives=30)

    assert _draw(path, 5, 4, seed=7) == _draw(path, 5, 4, seed=7)
    assert _draw(path, 5, 4, seed=7) != _draw(path, 5, 4, seed=8)


def test_the_default_draw_is_about_two_hundred_rows_with_about_twenty_five_negatives():
    kinds = sample.SIGNAL_ROWS.values()

    assert sum(kind.n + kind.negatives for kind in kinds) == 200
    assert sum(kind.negatives for kind in kinds) == 25
