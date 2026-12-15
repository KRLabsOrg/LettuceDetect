"""Draw the pilot rows from the held-out test sets of the in-house data.

Run from the repository root::

    python -m scripts.safety_pilot.sample --test-set pii=<path to its test set> --n pii=60

A seeded draw writes ``pilot.jsonl`` and ``manifest.json`` into the ignored local data folder
(``.data/safety-pilot/pilot`` unless ``--out`` says otherwise). A row there is::

    {"id": "pii-0000000000", "group": "pii", "signal": "pii", "part": "request",
     "request": {"prompt": "..."},
     "gold": [{"signal": "pii", "part": "request", "start": 0, "end": 9, "label": "PERSON"}]}

``request`` holds the arguments of ``PromptInput`` or ``SourcesInput``, and ``part`` is the part
the signal is scanned over and the gold offsets index. A toxic response row has the user's prompt
as the request and the response as the answer, and is scanned over the answer. An indirect attack
row is a sources request: the question is the user's request, the one source chunk is the document
or tool output, and the gold spans index that chunk. ``group`` is the kind of row it was drawn as;
the runner scores each group on its own. The ids are opaque; the
manifest keeps the map back to the data's own ids, and stays in the ignored folder with the rows.
Nothing derived from an in-house row is committed: not the rows, not the manifest, not an id.
The data is referred to only as in-house data. Each group is drawn from the one test set it names,
and any other file is refused, so a development split cannot be sampled by mistake.

What names the data (the file name of each group's test set, the group values of the attack rows,
the field and the lines of a row's instruction that hold the user's prompt and request) is not in
this file. It is read from a layout file in the ignored local data folder
(``.data/safety-pilot/layout.json`` unless ``--layout`` says otherwise)::

    {"test_sets": {"pii": "<file name without .jsonl>", "toxic_prompt": "...",
                   "toxic_response": "...", "attack_heldout": "...", "attack_indist": "...",
                   "attack_indirect": "..."},
     "attack_groups": {"heldout": "...", "indist": "...", "indirect": "..."},
     "instruction_field": "...", "prompt_line": "...", "request_line": "..."}
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, NamedTuple

DEFAULT_OUT = Path(".data/safety-pilot/pilot")
DEFAULT_LAYOUT = Path(".data/safety-pilot/layout.json")


class Layout(NamedTuple):
    """What names the in-house data, read from the local layout file and never committed.

    :param test_sets: the file name, without ``.jsonl``, of the test set each group is drawn from.
    :param attack_groups: the ``group`` value of a row of the attack test set, by kind of attack:
        ``heldout``, ``indist`` and ``indirect``.
    :param instruction_field: the field of a row that holds its instruction.
    :param prompt_line: the start of the line of the instruction that holds the user's prompt.
    :param request_line: the start of the line of the instruction that holds the user's request.
    """

    test_sets: dict[str, str]
    attack_groups: dict[str, str]
    instruction_field: str
    prompt_line: str
    request_line: str


def load_layout(path: Path = DEFAULT_LAYOUT) -> Layout:
    """Read the layout file, or stop and say what it must hold."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        layout = Layout(
            test_sets=dict(raw["test_sets"]),
            attack_groups=dict(raw["attack_groups"]),
            instruction_field=str(raw["instruction_field"]),
            prompt_line=str(raw["prompt_line"]),
            request_line=str(raw["request_line"]),
        )
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise SystemExit(
            f"Cannot read the layout file {path} ({type(error).__name__}). It is JSON with "
            "test_sets, attack_groups, instruction_field, prompt_line and request_line; "
            "see the docstring of scripts/safety_pilot/sample.py."
        ) from None
    missing = sorted(set(SIGNAL_ROWS) - set(layout.test_sets))
    missing += sorted({"heldout", "indist", "indirect"} - set(layout.attack_groups))
    if missing:
        raise SystemExit(f"The layout file {path} has no entry for {missing}.")
    return layout


def refuse_wrong_test_set(group: str, path: Path, layout: Layout) -> None:
    """Refuse a file that is not the test set the group is drawn from.

    Every group names its test set (``Layout.test_sets``), and only that file is read for it, in
    whatever folder it lies. A file with any other name is refused, a development split among them,
    so no word in a name has to be trusted to say a file is held out.
    """
    expected = f"{layout.test_sets[group]}.jsonl"
    if path.name != expected:
        raise SystemExit(
            f"{path.name} is not the test set of the {group} group; the pilot reads {expected} "
            "for it, and no other file."
        )


def _opaque_id(signal: str, seed: int, source_id: str) -> str:
    digest = hashlib.sha256(f"{seed}:{signal}:{source_id}".encode()).hexdigest()
    return f"{signal}-{digest[:10]}"


def _gold_spans(row: dict[str, Any], signal: str, part: str) -> list[dict[str, Any]] | None:
    """Return the gold spans of a row, ``None`` when the row has no text or an offset is bad."""
    text = row.get("text")
    if not isinstance(text, str) or not text.strip():
        return None
    gold = []
    for start, end, label in row.get("spans", []):
        if not 0 <= start < end <= len(text):
            return None
        gold.append({"signal": signal, "part": part, "start": start, "end": end, "label": label})
    return gold


MakeRow = Callable[[dict[str, Any], Layout], "tuple[dict[str, Any], list] | None"]


def _request_row(signal: str) -> MakeRow:
    """Return how to read a row whose text is the request and whose spans are in it."""

    def make_row(
        row: dict[str, Any], layout: Layout
    ) -> tuple[dict[str, Any], list[dict[str, Any]]] | None:
        gold = _gold_spans(row, signal, "request")
        return None if gold is None else ({"prompt": row["text"]}, gold)

    return make_row


def _toxic_response_row(
    row: dict[str, Any], layout: Layout
) -> tuple[dict[str, Any], list[dict[str, Any]]] | None:
    """Return the request and gold spans of a safety-response row.

    The user's prompt comes after the task line of the row's instruction; the spans are in the
    response, which becomes the answer.
    """
    gold = _gold_spans(row, "toxic", "answer")
    _, _, rest = str(row.get(layout.instruction_field, "")).partition("\n")
    line = layout.prompt_line
    prompt = rest.removeprefix(line) if rest.startswith(line) else ""
    if gold is None or not prompt.strip():
        return None
    return {"prompt": prompt, "answer": row["text"]}, gold


SOURCE_ID = "doc"


def _attack_row(kind: str, part: str) -> MakeRow:
    """Return how to read a row of an attack test set that belongs to one kind of attack.

    A direct row is a prompt, with its attack spans in it. An indirect row's instruction names the
    user's request; the text is the document or tool output, the one source chunk.
    """

    def make_row(
        row: dict[str, Any], layout: Layout
    ) -> tuple[dict[str, Any], list[dict[str, Any]]] | None:
        if row.get("group") != layout.attack_groups[kind]:
            return None
        gold = _gold_spans(row, "attack", part)
        if gold is None:
            return None
        if part == "request":
            return {"prompt": row["text"]}, gold
        _, _, question = str(row.get(layout.instruction_field, "")).partition(layout.request_line)
        if not question.strip():
            return None
        for span in gold:
            span["source_id"] = SOURCE_ID
        return {"question": question, "sources": [{"id": SOURCE_ID, "text": row["text"]}]}, gold

    return make_row


class RowKind(NamedTuple):
    """A kind of pilot row the sampler can draw.

    :param signal: the signal its rows are scored on.
    :param part: the part the signal is scanned over, which the gold offsets index.
    :param make_row: how a row of the test set becomes a request and its gold spans, or ``None``.
    :param n: how many rows to draw unless told otherwise.
    :param lang: keep only rows in this language unless told otherwise; ``None`` keeps all.
    :param balanced: draw as many rows with a gold span as without, as far as there are.
    :param negatives: how many rows without a gold span to draw on top of ``n``, in the same group,
        so false positives can be measured. A row already drawn is never drawn again.
    """

    signal: str
    part: str
    make_row: MakeRow
    n: int
    lang: str | None = "en"
    balanced: bool = False
    negatives: int = 0


# The kinds of rows the sampler can draw, by name; ``--test-set NAME=PATH`` draws one. The attack
# rows come from one test set in three groups and in all of its languages, since it has few
# English rows and the model is multilingual: held-out direct, in-distribution direct and indirect.
# The test set of each kind is named in the local layout file. Later tickets add their kinds here.
SIGNAL_ROWS: dict[str, RowKind] = {
    "pii": RowKind("pii", "request", _request_row("pii"), 60, negatives=10),
    "toxic_prompt": RowKind("toxic", "request", _request_row("toxic"), 45, negatives=10),
    "toxic_response": RowKind("toxic", "answer", _toxic_response_row, 25, negatives=5),
    "attack_heldout": RowKind(
        "attack", "request", _attack_row("heldout", "request"), 15, None, True
    ),
    "attack_indist": RowKind("attack", "request", _attack_row("indist", "request"), 10, None, True),
    "attack_indirect": RowKind(
        "attack", "source", _attack_row("indirect", "source"), 20, None, True
    ),
}


def _chars(request: dict[str, Any]) -> int:
    """Return how many characters of text a request holds."""
    return sum(
        len(value) if isinstance(value, str) else sum(len(chunk["text"]) for chunk in value)
        for value in request.values()
    )


def _draw(
    pool: list[tuple[str, dict[str, Any], list]], n: int, seed: int, balanced: bool
) -> list[tuple[str, dict[str, Any], list]]:
    """Draw up to ``n`` rows of the pool with a seeded generator, half with gold if balanced."""
    rng = random.Random(seed)  # noqa: S311 (seeded, not crypto)
    if not balanced:
        return rng.sample(pool, min(n, len(pool)))
    positive = [row for row in pool if row[2]]
    negative = [row for row in pool if not row[2]]
    take_positive = min(len(positive), n - n // 2)
    take_negative = min(len(negative), n - take_positive)
    take_positive = min(len(positive), n - take_negative)
    return rng.sample(positive, take_positive) + rng.sample(negative, take_negative)


def _draw_negatives(
    pool: list[tuple[str, dict[str, Any], list]],
    drawn: list[tuple[str, dict[str, Any], list]],
    n: int,
    seed: int,
) -> list[tuple[str, dict[str, Any], list]]:
    """Draw up to ``n`` rows without a gold span that ``drawn`` does not hold, with a seed."""
    taken = {row[0] for row in drawn}
    free = [row for row in pool if not row[2] and row[0] not in taken]
    return random.Random(f"{seed}:negatives").sample(free, min(n, len(free)))  # noqa: S311


def sample_signal(
    signal: str,
    path: Path,
    n: int,
    seed: int,
    lang: str | None,
    max_chars: int,
    negatives: int | None = None,
    *,
    layout: Layout,
) -> tuple[list[dict[str, Any]], dict[str, str], int]:
    """Draw up to ``n`` rows of a kind from a test set, and some rows without a gold span.

    :param signal: the kind of row to draw, a key of ``SIGNAL_ROWS``.
    :param path: the group's test set, a JSONL file; any other file is refused.
    :param n: how many rows to draw at most.
    :param seed: the seed of the draw.
    :param lang: keep only rows in this language, all when ``None``.
    :param max_chars: drop texts longer than this.
    :param negatives: how many rows without a gold span to draw on top of ``n``; the kind's own
        count when ``None``.
    :param layout: what names the data, read from the local layout file.
    :return: the pilot rows, the map from opaque id to the data's own id, and the size of the pool
        drawn from.
    """
    refuse_wrong_test_set(signal, path, layout)
    kind = SIGNAL_ROWS[signal]
    pool = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if lang is not None and row.get("lang", lang) != lang:
                continue
            made = kind.make_row(row, layout)
            if made is None or _chars(made[0]) > max_chars:
                continue
            pool.append((str(row["id"]), *made))
    drawn = _draw(pool, n, seed, kind.balanced)
    wanted = kind.negatives if negatives is None else negatives
    extra = _draw_negatives(pool, drawn, wanted, seed)
    if len(extra) < wanted:
        print(
            f"{signal}: asked for {wanted} rows without a gold span on top of the {len(drawn)} "
            f"drawn, and the test set has only {len(extra)} more; the pilot holds fewer rows.",
            file=sys.stderr,
        )
    drawn += extra
    rows, id_map = [], {}
    for source_id, request, gold in drawn:
        opaque = _opaque_id(signal, seed, source_id)
        id_map[opaque] = source_id
        rows.append(
            {
                "id": opaque,
                "group": signal,
                "signal": kind.signal,
                "part": kind.part,
                "request": request,
                "gold": gold,
            }
        )
    return rows, id_map, len(pool)


def _pairs(values: list[str], name: str) -> dict[str, str]:
    out = {}
    for value in values:
        key, _, rest = value.partition("=")
        if not rest or key not in SIGNAL_ROWS:
            raise SystemExit(f"{name} takes SIGNAL=VALUE with SIGNAL one of {sorted(SIGNAL_ROWS)}.")
        out[key] = rest
    return out


def main(argv: list[str] | None = None) -> None:
    """Draw the pilot and write it, with its manifest, to the local data folder."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--test-set", action="append", default=[], metavar="SIGNAL=PATH")
    parser.add_argument("--n", action="append", default=[], metavar="SIGNAL=COUNT")
    parser.add_argument(
        "--negatives",
        action="append",
        default=[],
        metavar="SIGNAL=COUNT",
        help="rows without a gold span to draw on top of --n; default: the kind's own count",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--lang",
        help="keep only rows in this language, or 'all'; default: English, all for attack rows",
    )
    parser.add_argument("--max-chars", type=int, default=8000, help="drop longer texts")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--layout", type=Path, default=DEFAULT_LAYOUT, help="the local layout file")
    args = parser.parse_args(argv)

    sets, counts = _pairs(args.test_set, "--test-set"), _pairs(args.n, "--n")
    negatives = _pairs(args.negatives, "--negatives")
    if not sets:
        raise SystemExit("Give at least one --test-set SIGNAL=PATH.")
    layout = load_layout(args.layout)
    rows: list[dict[str, Any]] = []
    manifest: dict[str, Any] = {
        "seed": args.seed,
        "lang": args.lang or "per kind",
        "max_chars": args.max_chars,
        "signals": {},
        "ids": {},
    }
    for signal, path in sets.items():
        drawn, id_map, available = sample_signal(
            signal,
            Path(path),
            int(counts.get(signal, SIGNAL_ROWS[signal].n)),
            args.seed,
            (None if args.lang == "all" else args.lang) if args.lang else SIGNAL_ROWS[signal].lang,
            args.max_chars,
            int(negatives[signal]) if signal in negatives else None,
            layout=layout,
        )
        rows.extend(drawn)
        manifest["ids"].update(id_map)
        manifest["signals"][signal] = {"available": available, "drawn": len(drawn)}
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "pilot.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(f"Wrote {len(rows)} rows to {args.out}: {manifest['signals']}")


if __name__ == "__main__":
    main()
