"""The support matrix in the docs is the one the dialects enforce, and says what it rests on.

The guide gives one table per model family, each starting with a line that names its models, and
so does the maintainers' evidence file, with an Evidence column added. In both, every row of a
family's table must be the cell its dialect returns, and every combination a config can ask must
have a row, so a cell changed in the code or in one file alone fails here. In the evidence file,
every trained cell must also say what it rests on: a grade from the list the file defines and a
note under its table, and every note must be one a row refers to.
"""

from __future__ import annotations

import re
from functools import cache
from pathlib import Path

import pytest

from lettucedetect.detectors import VelaConfig, vela_dialects
from lettucedetect.detectors.vela_dialects import ALLOWED_PARTS, Scan, get_dialect, scans_for

DOCS = Path(__file__).resolve().parents[1] / "docs"
GUIDE = DOCS / "guide" / "detection-methods.md"
EVIDENCE = DOCS / "maintainers" / "vela-support-evidence.md"
_HEADER = ["Signal", "Part", "Granularity", "Cell"]
# Every dialect the library knows, so a new one without a docs table fails here.
FAMILIES = tuple(sorted(vela_dialects._DIALECTS))
# The line that opens a family's table: **`vela2`**: Vela 2.0 0.3B, 0.8B, 4B and 9B.
_FAMILY_LINE = re.compile(r"^\*\*`(?P<family>\w+)`\*\*: (?P<models>\S.*)$")
_GRANULARITY = {"span": "span", "request score": "score"}
# The evidence file's Evidence column: a grade and its notes, "file, via base model (8)", or "—", with or without notes.
_EVIDENCE = re.compile(r"^(?P<grade>.+?)(?: \((?P<notes>\d+(?:, \d+)*)\))?$")
_NOTE = re.compile(r"^(?P<number>\d+)\. \S")
GRADES = frozenset(
    {"file", "file, part not in a file", "file, via base model", "card only", "none"}
)

Cells = dict[tuple[str, str, str], str]
Evidence = dict[tuple[str, str, str], tuple[str, tuple[int, ...]]]


class Table:
    """A family's table: its models line, its cells, and their evidence and notes where given."""

    def __init__(self, models: str, cells: Cells, evidence: Evidence, notes: list[int]) -> None:
        """Hold what a file gives for one family."""
        self.models = models
        self.cells = cells
        self.evidence = evidence
        self.notes = notes


def _tables(text: str, with_evidence: bool) -> dict[str, Table]:
    """Return each family's table, keyed by family, as a file gives it.

    :param with_evidence: whether the tables carry the Evidence column and notes under them.
    """
    tables: dict[str, Table] = {}
    lines = text.splitlines()
    for i, line in enumerate(lines):
        match = _FAMILY_LINE.match(line)
        if match is None:
            continue
        family = match["family"]
        assert family not in tables, f"the guide has two tables for {family!r}"
        rows = []
        after = i + 1
        for after, row in enumerate(lines[i + 1 :], start=i + 1):
            if not row.strip() and not rows:
                continue
            if not row.startswith("|"):
                break
            rows.append([cell.strip() for cell in row.strip().strip("|").split("|")])
        assert rows, f"the {family!r} line is not followed by a table"
        header, _, *body = rows
        assert header == _HEADER + (["Evidence"] if with_evidence else []), header
        cells: Cells = {}
        evidence: Evidence = {}
        for signal, part, granularity, cell, *grades in body:
            key = (signal, part, _GRANULARITY[granularity])
            assert key not in cells, f"{family!r} lists {key} twice"
            cells[key] = cell
            if not with_evidence:
                continue
            found = _EVIDENCE.match(grades[0])
            assert found is not None, f"{family!r} {key}: unreadable evidence {grades[0]!r}"
            numbers = tuple(int(n) for n in found["notes"].split(", ")) if found["notes"] else ()
            evidence[key] = (found["grade"], numbers)
        notes = []
        for note in lines[after:] if with_evidence else []:
            if not note.strip():
                continue
            numbered = _NOTE.match(note)
            if numbered is None:
                break
            notes.append(int(numbered["number"]))
        tables[family] = Table(match["models"], cells, evidence, notes)
    return tables


def _evidence_problems(family: str, table: Table) -> list[str]:
    """Return each cell whose evidence is missing or unknown, and each note no row refers to."""
    problems = []
    referred: set[int] = set()
    for key, (grade, numbers) in table.evidence.items():
        referred.update(numbers)
        if table.cells[key] == "trained":
            if grade not in GRADES:
                problems.append(f"{key}: trained, but {grade!r} is not a grade")
            if not numbers:
                problems.append(f"{key}: trained, but no note says what it rests on")
        elif grade != "—":
            problems.append(f"{key}: {table.cells[key]}, but graded {grade!r}")
        problems.extend(
            f"{key}: note {n} is not under the table" for n in numbers if n not in table.notes
        )
    if table.notes != list(range(1, len(table.notes) + 1)):
        problems.append(f"the notes are numbered {table.notes}, not 1 to {len(table.notes)}")
    problems.extend(f"note {n}: no row refers to it" for n in table.notes if n not in referred)
    return problems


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
    dialect = get_dialect(family)
    problems = []
    askable = {(s.signal, s.part, s.granularity): s for s in _askable()}
    for key, scan in askable.items():
        documented = cells.get(key)
        enforced = dialect.support(scan)
        if documented != enforced:
            problems.append(f"{key}: docs say {documented}, the {family} dialect says {enforced}")
    problems.extend(f"{key}: not a combination a config can ask" for key in cells.keys() - askable)
    return problems


@cache
def _guide_tables() -> dict[str, Table]:
    """Return the guide's tables, read once, inside a test so a malformed guide fails one."""
    return _tables(GUIDE.read_text(encoding="utf-8"), with_evidence=False)


@cache
def _evidence_tables() -> dict[str, Table]:
    """Return the evidence file's tables, read once."""
    return _tables(EVIDENCE.read_text(encoding="utf-8"), with_evidence=True)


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
    assert _evidence_problems(family, _evidence_tables()[family]) == []


def test_a_trained_cell_without_a_note_is_caught():
    table = _evidence_tables()["vela3"]
    key = ("pii", "request", "span")
    table = Table(table.models, table.cells, {**table.evidence, key: ("file", ())}, table.notes)
    assert _evidence_problems("vela3", table) == [
        "('pii', 'request', 'span'): trained, but no note says what it rests on",
        "note 2: no row refers to it",
    ]


def test_a_grade_the_file_does_not_define_is_caught():
    table = _evidence_tables()["vela2"]
    key = ("attack", "request", "score")
    table = Table(
        table.models, table.cells, {**table.evidence, key: ("probably", (5,))}, table.notes
    )
    assert _evidence_problems("vela2", table) == [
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
