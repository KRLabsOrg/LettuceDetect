"""Read the support matrix tables of the docs, for the tests that check them against the code.

A table starts with a line that names its family and models, ``**`vela2`**: Vela 2.0 0.3B ...``,
followed by a ``Signal | Part | Granularity | Cell`` table. A maintainers' evidence file adds an
Evidence column (a grade and the numbers of its notes) and the numbered notes under the table.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable

from lettucedetect.detectors.vela_dialects import Scan

_HEADER = ["Signal", "Part", "Granularity", "Cell"]
_FAMILY_LINE = re.compile(r"^\*\*`(?P<family>\w+)`\*\*: (?P<models>\S.*)$")
_GRANULARITY = {"span": "span", "request score": "score"}
# The Evidence column: a grade and its notes, "file, via base model (8)", or "—", with or without notes.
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


def section(text: str, heading: str) -> str:
    """Return the ``## heading`` section of a Markdown file, up to the next ``##`` heading."""
    lines = text.splitlines()
    start = lines.index(f"## {heading}")
    end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith("## ")), len(lines))
    return "\n".join(lines[start:end])


def tables(text: str, with_evidence: bool) -> dict[str, Table]:
    """Return each family's table, keyed by family, as a file gives it.

    :param with_evidence: whether the tables carry the Evidence column and notes under them.
    """
    found: dict[str, Table] = {}
    lines = text.splitlines()
    for i, line in enumerate(lines):
        match = _FAMILY_LINE.match(line)
        if match is None:
            continue
        family = match["family"]
        assert family not in found, f"the file has two tables for {family!r}"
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
            graded = _EVIDENCE.match(grades[0])
            assert graded is not None, f"{family!r} {key}: unreadable evidence {grades[0]!r}"
            numbers = tuple(int(n) for n in graded["notes"].split(", ")) if graded["notes"] else ()
            evidence[key] = (graded["grade"], numbers)
        notes = []
        for note in lines[after:] if with_evidence else []:
            if not note.strip():
                continue
            numbered = _NOTE.match(note)
            if numbered is None:
                break
            notes.append(int(numbered["number"]))
        found[family] = Table(match["models"], cells, evidence, notes)
    return found


def evidence_problems(table: Table) -> list[str]:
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


def disagreements(
    name: str, cells: Cells, support: Callable[[Scan], str], askable: Iterable[Scan]
) -> list[str]:
    """Return each cell where a table and the code differ, and each row a config cannot ask.

    :param name: what enforces the cells, for the messages, for example ``the vela2 dialect``.
    :param support: the code's cell of a scan.
    :param askable: every signal, part and granularity a config can ask.
    """
    problems = []
    scans = {(s.signal, s.part, s.granularity): s for s in askable}
    for key, scan in scans.items():
        documented = cells.get(key)
        enforced = support(scan)
        if documented != enforced:
            problems.append(f"{key}: docs say {documented}, {name} says {enforced}")
    problems.extend(f"{key}: not a combination a config can ask" for key in cells.keys() - scans)
    return problems
