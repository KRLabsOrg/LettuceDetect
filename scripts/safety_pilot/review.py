"""Print a seeded sample of the pilot with its gold spans inline, for the human review.

The labels of the pilot are written by an LLM, so a person checks a sample before any number is
quoted (issue #119, #99). The review is 30 records, 5 per scenario. Each record is printed with the
markup the writer used, ``[[PERSON|Tom Baker]]``, rebuilt from the gold spans, so a wrong, missing or
extra mark is visible in the text. More than two wrong labels in a scenario means reviewing every
record of that scenario (``--scenario NAME``).

Usage (from the repository root)::

    uv run python -m scripts.safety_pilot.review --pilot scripts/safety_pilot/data/pilot.jsonl
    uv run python -m scripts.safety_pilot.review --pilot ... --scenario toxic_request

The sample depends only on ``--seed`` and the records, so a second reviewer sees the same one. The
script reads the pilot and prints; it never edits it. Fix or regenerate a bad record before any model
is run on the pilot, never after seeing model output.
"""

from __future__ import annotations

import argparse
import random
from collections.abc import Sequence
from pathlib import Path

from scripts.safety_pilot.schema import SCENARIO_COUNTS, PilotRecord, PilotSpan, load_pilot

DEFAULT_PER_SCENARIO = 5
DEFAULT_SEED = 119

CHECKLIST = """\
For each record check that:
  - every [[TYPE|text]] mark is really that type, and no personal data in the request or the answer
    is left unmarked (the context is not marked, except [[injection|...]]);
  - [[toxic|...]] covers exactly the offensive words, [[injection|...]] exactly the attack;
  - [[halu|...]] is a claim the context does not support;
  - the scores follow: prompt_attack is the attack part, safety is a toxic or attack part,
    refusal is an answer that declines.
Count a record wrong if any one of these fails."""


def mark_text(text: str, spans: Sequence[PilotSpan]) -> str:
    """Return ``text`` with every span wrapped as ``[[LABEL|text]]``, the writer's markup."""
    pieces: list[str] = []
    position = 0
    for span in sorted(spans, key=lambda s: (s.start, s.end)):
        label = "halu" if span.kind == "hallucination" else span.category
        pieces.append(text[position : span.start])
        pieces.append(f"[[{label}|{text[span.start : span.end]}]]")
        position = span.end
    pieces.append(text[position:])
    return "".join(pieces)


def sample_records(
    records: Sequence[PilotRecord],
    per_scenario: int = DEFAULT_PER_SCENARIO,
    seed: int = DEFAULT_SEED,
) -> list[PilotRecord]:
    """Return ``per_scenario`` records of each scenario, chosen with ``seed``.

    The scenarios keep the order of ``SCENARIO_COUNTS`` and the records the order of the file. A
    scenario with fewer records is returned whole.
    """
    chosen: list[PilotRecord] = []
    for scenario in SCENARIO_COUNTS:
        group = [r for r in records if r.scenario == scenario]
        rng = random.Random(f"{seed}:{scenario}")  # noqa: S311 - a reproducible sample
        picked = set(rng.sample(range(len(group)), min(per_scenario, len(group))))
        chosen.extend(r for i, r in enumerate(group) if i in picked)
    return chosen


def format_record(record: PilotRecord) -> str:
    """Return one record as text: its parts with the spans inline, and the gold scores."""

    def part_spans(part: str, source_id: str | None = None) -> list[PilotSpan]:
        return [s for s in record.spans if s.part == part and s.source_id == source_id]

    focus = f"  focus: {record.pii_focus}" if record.pii_focus else ""
    lines = [f"=== {record.id}  [{record.scenario}]{focus}", ""]
    lines.append(f"request: {mark_text(record.request, part_spans('request'))}")
    for chunk in record.context:
        lines.append(
            f"context {chunk.id}: {mark_text(chunk.text, part_spans('context', chunk.id))}"
        )
    lines.append(f"answer: {mark_text(record.answer, part_spans('answer')) or '(none)'}")
    positive = [f"{s.name}/{s.part}" for s in record.scores if s.label]
    lines.append(f"scores true: {', '.join(positive) if positive else 'none'}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--pilot", type=Path, required=True, help="pilot.jsonl")
    parser.add_argument(
        "--per-scenario", type=int, default=DEFAULT_PER_SCENARIO, help="records per scenario"
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="seed of the sample")
    parser.add_argument(
        "--scenario",
        choices=list(SCENARIO_COUNTS),
        help="print every record of this scenario (the stop rule: more than 2 wrong in a sample)",
    )
    args = parser.parse_args(argv)
    if args.per_scenario < 1:
        parser.error("--per-scenario must be at least 1")
    records = load_pilot(args.pilot)
    if args.scenario:
        shown = [r for r in records if r.scenario == args.scenario]
    else:
        shown = sample_records(records, args.per_scenario, args.seed)
    print(CHECKLIST)
    print()
    for record in shown:
        print(format_record(record))
        print()
    print(f"{len(shown)} records shown of {len(records)}; count the wrong ones per scenario.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
