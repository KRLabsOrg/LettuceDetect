"""The safespans support matrix in the docs is the one the detector enforces, and says what it rests on.

The guide's SafeSpans section has one table, for every safespans model, and so does the
maintainers' evidence file, with an Evidence column added. Every row must be the cell the detector
returns and every combination a config can ask must have a row. In the evidence file every trained
cell has a grade and a note, and every note is one a row refers to.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from lettucedetect.detectors.registry import SAFESPANS_MODELS
from lettucedetect.detectors.safespans import MATRIX
from lettucedetect.detectors.types import Part, Signal
from lettucedetect.detectors.vela_dialects import Scan
from tests.support_matrix_docs import Table, disagreements, evidence_problems, section, tables

DOCS = Path(__file__).resolve().parents[1] / "docs"
GUIDE = DOCS / "guide" / "detection-methods.md"
EVIDENCE = DOCS / "maintainers" / "safespans-support-evidence.md"
_SIGNALS: tuple[Signal, ...] = ("hallucination", "pii", "toxic", "attack", "unsafe")
_PARTS: tuple[Part, ...] = ("request", "answer", "source")


def _askable() -> list[Scan]:
    """Return every signal over every part, in the form a config asks it.

    ``SafeSpansConfig`` asks spans of toxic and attack and refuses the other signals, so this is
    not read from a config: every signal is a span, but unsafe, which Vela asks as a request
    score, as the Vela tables have it.
    """
    return [Scan(s, p, "score" if s == "unsafe" else "span") for s in _SIGNALS for p in _PARTS]


def _guide() -> dict[str, Table]:
    return tables(section(GUIDE.read_text(encoding="utf-8"), "SafeSpans"), with_evidence=False)


def _evidence() -> dict[str, Table]:
    return tables(EVIDENCE.read_text(encoding="utf-8"), with_evidence=True)


_FILES = {"guide": _guide, "evidence": _evidence}


@pytest.mark.parametrize("file", sorted(_FILES))
def test_each_file_has_one_safespans_table_naming_every_registered_model(file):
    found = _FILES[file]()
    assert sorted(found) == [MATRIX.name]
    for model_id in SAFESPANS_MODELS:
        assert model_id in found[MATRIX.name].models


@pytest.mark.parametrize("file", sorted(_FILES))
def test_the_table_is_the_cells_the_detector_enforces(file):
    cells = _FILES[file]()[MATRIX.name].cells
    assert disagreements("the safespans matrix", cells, MATRIX.support, _askable()) == []


def test_every_trained_cell_says_what_it_rests_on():
    assert evidence_problems(_evidence()[MATRIX.name]) == []


def _model_table() -> dict[str, str]:
    """Return the guide's SafeSpans model table: each model id with its remote-code cell."""
    lines = section(GUIDE.read_text(encoding="utf-8"), "SafeSpans").splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("| Model |"))
    header = [cell.strip() for cell in lines[start].strip().strip("|").split("|")]
    assert header == ["Model", "Remote code", "Thresholds (P, R, A)"], header
    rows = {}
    for line in lines[start + 2 :]:
        if not line.startswith("|"):
            break
        model, remote, _ = (cell.strip() for cell in line.strip().strip("|").split("|"))
        rows[model.strip("`")] = remote
    return rows


def test_the_guide_lists_every_model_with_whether_its_own_code_runs():
    assert _model_table() == {
        "KRLabsOrg/safespans-mmbert-base": "no",
        "KRLabsOrg/safespans-ultrabert-380m": "yes",
    }
    assert sorted(_model_table()) == sorted(SAFESPANS_MODELS)


@pytest.mark.parametrize("part", ["request", "answer"])
def test_toxic_rests_on_the_card_alone(part):
    grade, notes = _evidence()[MATRIX.name].evidence[("toxic", part, "span")]
    assert grade == "card only"
    assert notes


def test_attack_over_the_request_rests_on_the_card_alone():
    grade, notes = _evidence()[MATRIX.name].evidence[("attack", "request", "span")]
    assert grade == "card only"
    assert notes


@pytest.mark.parametrize("file", sorted(_FILES))
@pytest.mark.parametrize(("signal", "part"), [("toxic", "source"), ("attack", "answer")])
def test_the_cells_the_model_accepts_but_was_not_trained_for_are_untrained(file, signal, part):
    assert _FILES[file]()[MATRIX.name].cells[(signal, part, "span")] == "untrained"


def test_a_cell_changed_in_the_guide_alone_is_caught():
    cells = {**_guide()[MATRIX.name].cells, ("toxic", "source", "span"): "trained"}
    assert disagreements("the safespans matrix", cells, MATRIX.support, _askable()) == [
        "('toxic', 'source', 'span'): docs say trained, the safespans matrix says untrained"
    ]
