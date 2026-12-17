"""The support matrix in the docs is the one the dialects enforce.

The guide gives one table per model family, each starting with a line that names its models. Every
row of a family's table must be the cell its dialect returns, and every combination a config can ask
must have a row, so a cell changed in the code or in the docs alone fails here.
"""

from __future__ import annotations

import re
from functools import cache
from pathlib import Path

import pytest

from lettucedetect.detectors import VelaConfig, vela_dialects
from lettucedetect.detectors.vela_dialects import ALLOWED_PARTS, Scan, get_dialect, scans_for

GUIDE = Path(__file__).resolve().parents[1] / "docs" / "guide" / "detection-methods.md"
# Every dialect the library knows, so a new one without a docs table fails here.
FAMILIES = tuple(sorted(vela_dialects._DIALECTS))
# The line that opens a family's table: **`vela2`**: Vela 2.0 0.3B, 0.8B, 4B and 9B.
_FAMILY_LINE = re.compile(r"^\*\*`(?P<family>\w+)`\*\*: (?P<models>\S.*)$")
_GRANULARITY = {"span": "span", "request score": "score"}

Cells = dict[tuple[str, str, str], str]


def _tables(text: str) -> dict[str, tuple[str, Cells]]:
    """Return each family's models line and cells, keyed by family, as the guide gives them."""
    tables: dict[str, tuple[str, Cells]] = {}
    lines = text.splitlines()
    for i, line in enumerate(lines):
        match = _FAMILY_LINE.match(line)
        if match is None:
            continue
        family = match["family"]
        assert family not in tables, f"the guide has two tables for {family!r}"
        rows = []
        for row in lines[i + 1 :]:
            if not row.strip() and not rows:
                continue
            if not row.startswith("|"):
                break
            rows.append([cell.strip() for cell in row.strip().strip("|").split("|")])
        assert rows, f"the {family!r} line is not followed by a table"
        header, _, *body = rows
        assert header == ["Signal", "Part", "Granularity", "Cell"], header
        cells: Cells = {}
        for signal, part, granularity, cell in body:
            key = (signal, part, _GRANULARITY[granularity])
            assert key not in cells, f"{family!r} lists {key} twice"
            cells[key] = cell.rstrip("¹²³")  # a footnote mark is not part of the cell
        tables[family] = (match["models"], cells)
    return tables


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
def _guide_tables() -> dict[str, tuple[str, Cells]]:
    """Return the guide's tables, read once, inside a test so a malformed guide fails one."""
    return _tables(GUIDE.read_text(encoding="utf-8"))


def test_the_guide_has_one_table_per_family_each_naming_its_models():
    tables = _guide_tables()
    assert sorted(tables) == sorted(FAMILIES)
    for family, (models, _) in tables.items():
        assert models.strip(), f"the {family!r} table names no models"


@pytest.mark.parametrize("family", FAMILIES)
def test_a_familys_table_is_the_cells_its_dialect_enforces(family):
    _, cells = _guide_tables()[family]
    assert _disagreements(family, cells) == []


def test_a_cell_changed_in_the_docs_alone_is_caught():
    _, cells = _guide_tables()["vela2"]
    changed = {**cells, ("unsafe", "answer", "score"): "trained"}
    assert _disagreements("vela2", changed) == [
        "('unsafe', 'answer', 'score'): docs say trained, the vela2 dialect says unsupported"
    ]


def test_a_missing_row_is_caught():
    _, cells = _guide_tables()["audit"]
    dropped = {k: v for k, v in cells.items() if k != ("attack", "source", "span")}
    assert _disagreements("audit", dropped) == [
        "('attack', 'source', 'span'): docs say None, the audit dialect says trained"
    ]
