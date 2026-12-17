"""What a pilot model's training data says about a group of pilot rows.

The support matrix says whether a model was trained to answer a question on a part; this module
answers a separate question: whether the model's training data covered the rows of a group. The
answer is one of four values:

* ``rows seen (n of N)``: a contamination check found n of the group's N rows in the model's
  training data. The other rows are its unseen rows, scored apart.
* ``same source``: a record of what the model was trained on says the group's test set is
  in-domain for it, or its card names a dataset the rows come from, under the signal asked.
* ``families held out``: the model's training pools are listed, and the group's families are not
  in them.
* ``unknown``: nothing above says either way.

Evidence is ranked from the most specific: the row check, then the training pools, then the
record of the whole test set, then the card. The first that says something gives the value, and a
lower one that says otherwise is named beside it. ``rows seen`` and ``same source`` agree: rows of
the same source are expected to be seen.

What each model's evidence is, and where it is written, is kept in a local file
(:data:`STANDING_FILE`), never in this source: the evidence comes from in-house records. Without
that file every group is unknown and no row is checked.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from scripts.safety_pilot.sample import DEFAULT_LAYOUT, DEFAULT_OUT

STANDING_FILE = Path(".data/safety-pilot/standing.json")

ROWS_SEEN = "rows seen"
SAME_SOURCE = "same source"
FAMILIES_HELD_OUT = "families held out"
UNKNOWN = "unknown"

# The kinds of evidence, the most specific first, with the name a disagreement is reported under.
KINDS = {"rows": "row check", "pools": "training pools", "record": "record", "card": "card"}
_RECORD_VALUES = {"in-domain": SAME_SOURCE, "unknown": UNKNOWN}


@dataclass(frozen=True)
class Evidence:
    """One thing that is written about a model's training data and a group of rows."""

    kind: str
    value: str
    reason: str
    source: str


@dataclass(frozen=True)
class TrainingData:
    """What the model's training data says about one group of rows, for one signal.

    :param value: the value, with the count for ``rows seen``.
    :param reason: the reason as the evidence words it, verbatim.
    :param source: where the evidence is written. It names in-house files: show it only locally.
    :param disagrees: the lower-ranked evidence that says otherwise, as "record says same source".
    :param seen: the ids of the group's rows found in the model's training data, or ``None`` when
        the model's training data was never checked against these rows.
    """

    value: str
    reason: str
    source: str = ""
    disagrees: tuple[str, ...] = ()
    seen: frozenset[str] | None = None

    @property
    def label(self) -> str:
        """The value, with any disagreement in brackets."""
        if not self.disagrees:
            return self.value
        return f"{self.value} ({'; '.join(self.disagrees)})"


def _agrees(winner: str, other: str) -> bool:
    return other == winner or (winner.startswith(ROWS_SEEN) and other == SAME_SOURCE)


class Standing:
    """The training-data evidence of every pilot model, read from the local standing file."""

    def __init__(
        self,
        test_sets: Mapping[str, str],
        record: Mapping[str, tuple[str, str]],
        evidence: Sequence[Mapping[str, Any]],
        seen: Mapping[str, frozenset[str]],
        checked: Mapping[str, frozenset[str]],
        row_check_source: str = "",
    ) -> None:
        """Hold the evidence.

        :param test_sets: the test set of each group.
        :param record: the record's value and reason, by ``"<model>|<test set>"``.
        :param evidence: the pool and card entries, as the standing file gives them.
        :param seen: by model, the ids of the pilot rows found in its training data.
        :param checked: by model, the test sets its training data was checked against.
        :param row_check_source: where the row check is written.
        """
        self.test_sets = dict(test_sets)
        self.record = dict(record)
        self.evidence = list(evidence)
        self.seen = dict(seen)
        self.checked = dict(checked)
        self.row_check_source = row_check_source

    @classmethod
    def empty(cls) -> Standing:
        """Return a standing with no evidence: every group unknown, no row checked."""
        return cls({}, {}, [], {}, {})

    def of(self, model: str, group: str, signal: str, row_ids: Iterable[str]) -> TrainingData:
        """Return what the model's training data says about a group's rows, for a signal."""
        ids = frozenset(row_ids)
        found: list[Evidence] = []
        test_set = self.test_sets.get(group)
        seen: frozenset[str] | None = None
        if test_set is not None and test_set in self.checked.get(model, frozenset()):
            seen = ids & self.seen.get(model, frozenset())
            if seen:
                found.append(
                    Evidence(
                        "rows",
                        f"{ROWS_SEEN} ({len(seen)} of {len(ids)})",
                        f"{len(seen)} of the {len(ids)} rows are in the model's training data",
                        self.row_check_source,
                    )
                )
        for entry in self.evidence:
            if entry["kind"] == "pools" and _matches(entry, model, group, signal):
                found.append(_entry(entry))
        if test_set is not None and f"{model}|{test_set}" in self.record:
            value, reason = self.record[f"{model}|{test_set}"]
            found.append(Evidence("record", value, reason, f"record, {model}|{test_set}"))
        for entry in self.evidence:
            if entry["kind"] == "card" and _matches(entry, model, group, signal):
                found.append(_entry(entry))
        known = [item for item in found if item.value != UNKNOWN]
        if not known:
            said = next((item for item in found if item.value == UNKNOWN), None)
            if said is not None:
                return TrainingData(UNKNOWN, said.reason, said.source, seen=seen)
            return TrainingData(UNKNOWN, "nothing written says either way", seen=seen)
        winner, *rest = known
        disagrees = tuple(
            f"{KINDS[item.kind]} says {item.value}"
            for item in rest
            if not _agrees(winner.value, item.value)
        )
        return TrainingData(winner.value, winner.reason, winner.source, disagrees, seen)


def _matches(entry: Mapping[str, Any], model: str, group: str, signal: str) -> bool:
    signals = entry.get("signals")
    return (
        model in entry["models"]
        and group in entry["groups"]
        and (signals is None or signal in signals)
    )


def _entry(entry: Mapping[str, Any]) -> Evidence:
    return Evidence(entry["kind"], entry["value"], entry["reason"], entry["source"])


def _flagged(path: Path) -> set[str]:
    """Return the test-set ids a flag file lists: the first field of each line."""
    if not path.exists():
        return set()
    return {
        line.split("\t", 1)[0]
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }


def load(
    path: Path = STANDING_FILE, pilot: Path = DEFAULT_OUT, layout: Path = DEFAULT_LAYOUT
) -> Standing:
    """Read the standing file, the record and the row check it points to.

    The pilot's manifest maps each pilot row to its id in the test set, which is the id the flag
    files of the row check list; a pilot without one has no row checked. Paths in the file are
    read from the working directory.

    :raises ValueError: the record gives a value this module does not know.
    """
    if not path.exists():
        return Standing.empty()
    data = json.loads(path.read_text(encoding="utf-8"))
    test_sets: dict[str, str] = json.loads(layout.read_text(encoding="utf-8"))["test_sets"]
    record: dict[str, tuple[str, str]] = {}
    spec = data.get("record")
    if spec:
        values = json.loads(Path(spec["values"]).read_text(encoding="utf-8"))
        reasons = json.loads(Path(spec["reasons"]).read_text(encoding="utf-8"))
        for model, key in spec["models"].items():
            for test_set in set(test_sets.values()):
                given = values.get(f"{key}|{test_set}")
                if given is None:
                    continue
                if given not in _RECORD_VALUES:
                    raise ValueError(f"the record says {given!r} for {key}|{test_set}")
                reason = str(reasons.get(f"{key}|{test_set}", ""))
                record[f"{model}|{test_set}"] = (_RECORD_VALUES[given], reason)
    seen: dict[str, frozenset[str]] = {}
    checked: dict[str, frozenset[str]] = {}
    check = data.get("row_check")
    manifest = pilot / "manifest.json"
    if check and manifest.exists() and (pilot / "pilot.jsonl").exists():
        summary = json.loads(Path(check["summary"]).read_text(encoding="utf-8"))["sets"]
        ids = json.loads(manifest.read_text(encoding="utf-8"))["ids"]
        # A test-set id is only unique within its set, so each row is looked up in its group's set.
        rows_set = {
            row["id"]: test_sets[row["group"]]
            for row in map(json.loads, (pilot / "pilot.jsonl").read_text("utf-8").splitlines())
            if row["group"] in test_sets
        }
        flags = Path(check["flags"])
        for model, families in check["families"].items():
            sets = frozenset(
                test_set
                for test_set in set(test_sets.values())
                if all(family in summary.get(test_set, {}) for family in families)
            )
            flagged = {
                (test_set, test_id)
                for family in families
                for test_set in sets
                for test_id in _flagged(flags / f"flag_{family}__{test_set}.txt")
            }
            checked[model] = sets
            seen[model] = frozenset(
                pilot_id
                for pilot_id, test_id in ids.items()
                if (rows_set.get(pilot_id), test_id) in flagged
            )
    return Standing(
        test_sets,
        record,
        data.get("evidence", []),
        seen,
        checked,
        str(check.get("summary", "")) if check else "",
    )


_pilot = DEFAULT_OUT
_loaded: dict[Path, Standing] = {}


def use_pilot(folder: Path) -> None:
    """Say which pilot :func:`default` maps rows of: the one a report or page is built from."""
    global _pilot
    _pilot = Path(folder)


def default() -> Standing:
    """Return the standing of the local standing file over the pilot in use, read once a pilot."""
    if _pilot not in _loaded:
        _loaded[_pilot] = load(pilot=_pilot)
    return _loaded[_pilot]
