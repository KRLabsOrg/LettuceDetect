"""The support matrix in the docs is the one the dialects enforce, and says what it rests on.

The guide's Vela section gives one table per model family, each starting with a line that names
its models, and
so does the maintainers' evidence file, with an Evidence column added. In both, every row of a
family's table must be the cell its dialect returns, and every combination a config can ask must
have a row, so a cell changed in the code or in one file alone fails here. In the evidence file,
every trained cell must also say what it rests on: a grade from the list the file defines and a
note under its table, and every note must be one a row refers to.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path

import pytest

from lettucedetect.detectors import VelaConfig, vela_dialects
from lettucedetect.detectors.vela_dialects import ALLOWED_PARTS, Scan, get_dialect, scans_for
from tests.support_matrix_docs import (
    Cells,
    Table,
    disagreements,
    evidence_problems,
    section,
    tables,
)

DOCS = Path(__file__).resolve().parents[1] / "docs"
GUIDE = DOCS / "guide" / "detection-methods.md"
# The guide's section that holds the Vela tables; the other families have their own sections.
GUIDE_SECTION = "Vela 2.0"
EVIDENCE = DOCS / "maintainers" / "vela-support-evidence.md"
# Every dialect the library knows, so a new one without a docs table fails here.
FAMILIES = tuple(sorted(vela_dialects._DIALECTS))


def _askable() -> list[Scan]:
    """Return every signal, part and granularity a config can ask, whatever the model."""
    config = VelaConfig(
        signals=tuple(ALLOWED_PARTS),
        parts=dict(ALLOWED_PARTS),
        attack_output="both",
        allow_untrained=True,
    )
    return scans_for(config)


def _disagreements(family: str, cells: Cells) -> list[str]:
    """Return each cell where the docs and the family's dialect differ, and each missing row."""
    return disagreements(f"the {family} dialect", cells, get_dialect(family).support, _askable())


@cache
def _guide_tables() -> dict[str, Table]:
    """Return the guide's tables, read once, inside a test so a malformed guide fails one."""
    return tables(section(GUIDE.read_text(encoding="utf-8"), GUIDE_SECTION), with_evidence=False)


@cache
def _evidence_tables() -> dict[str, Table]:
    """Return the evidence file's tables, read once."""
    return tables(EVIDENCE.read_text(encoding="utf-8"), with_evidence=True)


_FILES = {"guide": _guide_tables, "evidence": _evidence_tables}


@pytest.mark.parametrize("file", sorted(_FILES))
def test_each_file_has_one_table_per_family_each_naming_its_models(file):
    tables = _FILES[file]()
    assert sorted(tables) == sorted(FAMILIES)
    for family, table in tables.items():
        assert table.models.strip(), f"the {family!r} table names no models"


@pytest.mark.parametrize("file", sorted(_FILES))
@pytest.mark.parametrize("family", FAMILIES)
def test_a_familys_table_is_the_cells_its_dialect_enforces(file, family):
    assert _disagreements(family, _FILES[file]()[family].cells) == []


@pytest.mark.parametrize("family", FAMILIES)
def test_every_trained_cell_says_what_it_rests_on(family):
    assert evidence_problems(_evidence_tables()[family]) == []


def test_a_trained_cell_without_a_note_is_caught():
    table = _evidence_tables()["vela3"]
    key = ("pii", "request", "span")
    table = Table(table.models, table.cells, {**table.evidence, key: ("file", ())}, table.notes)
    assert evidence_problems(table) == [
        "('pii', 'request', 'span'): trained, but no note says what it rests on",
        "note 2: no row refers to it",
    ]


def test_a_grade_the_file_does_not_define_is_caught():
    table = _evidence_tables()["vela2"]
    key = ("attack", "request", "score")
    table = Table(
        table.models, table.cells, {**table.evidence, key: ("probably", (5,))}, table.notes
    )
    assert evidence_problems(table) == [
        "('attack', 'request', 'score'): trained, but 'probably' is not a grade"
    ]


def test_a_cell_changed_in_the_docs_alone_is_caught():
    cells = _guide_tables()["vela2"].cells
    changed = {**cells, ("unsafe", "answer", "score"): "trained"}
    assert _disagreements("vela2", changed) == [
        "('unsafe', 'answer', 'score'): docs say trained, the vela2 dialect says unsupported"
    ]


def test_a_missing_row_is_caught():
    cells = _guide_tables()["audit"].cells
    dropped = {k: v for k, v in cells.items() if k != ("attack", "source", "span")}
    assert _disagreements("audit", dropped) == [
        "('attack', 'source', 'span'): docs say None, the audit dialect says trained"
    ]
