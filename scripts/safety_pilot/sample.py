"""Draw the pilot rows from the held-out test sets of the in-house data.

Run from the repository root::

    python -m scripts.safety_pilot.sample --test-set pii=<path to a held-out test set> --n pii=60

A seeded draw writes ``pilot.jsonl`` and ``manifest.json`` into the ignored local data folder
(``.data/safety-pilot/pilot`` unless ``--out`` says otherwise). A row there is::

    {"id": "pii-0000000000", "signal": "pii", "part": "request", "request": {"prompt": "..."},
     "gold": [{"signal": "pii", "part": "request", "start": 0, "end": 9, "label": "PERSON"}]}

``request`` holds the arguments of ``PromptInput`` or ``SourcesInput``, and ``part`` is the part
the signal is scanned over and the gold offsets index. A toxic response row has the user's prompt
as the request and the response as the answer, and is scanned over the answer. The ids are opaque; the
manifest keeps the map back to the data's own ids, and stays in the ignored folder with the rows.
Nothing derived from an in-house row is committed: not the rows, not the manifest, not an id.
The data is referred to only as in-house data. It is never sampled from a development split, so
a path that points into one is refused.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections.abc import Callable
from pathlib import Path
from typing import Any

DEFAULT_OUT = Path(".data/safety-pilot/pilot")


def refuse_development_split(path: Path) -> None:
    """Refuse a path into a development split: the pilot is drawn from held-out test sets only."""
    if any(name.lower().startswith("dev") for name in (path.name, path.parent.name)):
        raise SystemExit(f"{path} looks like a development split; the pilot uses test sets only.")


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


def _request_row(signal: str) -> Callable[[dict[str, Any]], tuple[dict[str, Any], list] | None]:
    """Return how to read a row whose text is the request and whose spans are in it."""

    def make_row(row: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]] | None:
        gold = _gold_spans(row, signal, "request")
        return None if gold is None else ({"prompt": row["text"]}, gold)

    return make_row


_PROMPT_LINE = "Prompt: "


def _toxic_response_row(row: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]] | None:
    """Return the request and gold spans of a safety-response row.

    The user's prompt comes after the task line of the row's instruction; the spans are in the
    response, which becomes the answer.
    """
    gold = _gold_spans(row, "toxic", "answer")
    _, _, rest = str(row.get("instruction", "")).partition("\n")
    prompt = rest.removeprefix(_PROMPT_LINE) if rest.startswith(_PROMPT_LINE) else ""
    if gold is None or not prompt.strip():
        return None
    return {"prompt": prompt, "answer": row["text"]}, gold


# The kinds of rows the sampler can draw, each with its signal, the part the signal is scanned
# over, how a row of the data becomes a pilot row, and how many to draw unless told otherwise.
# Later tickets add their signals here.
SIGNAL_ROWS = {
    "pii": ("pii", "request", _request_row("pii"), 60),
    "toxic_prompt": ("toxic", "request", _request_row("toxic"), 45),
    "toxic_response": ("toxic", "answer", _toxic_response_row, 25),
}


def sample_signal(
    signal: str, path: Path, n: int, seed: int, lang: str | None, max_chars: int
) -> tuple[list[dict[str, Any]], dict[str, str], int]:
    """Draw up to ``n`` rows of a signal from a test set.

    :param signal: the kind of row to draw, a key of ``SIGNAL_ROWS``.
    :param path: the held-out test set, a JSONL file; a development split is refused.
    :param n: how many rows to draw at most.
    :param seed: the seed of the draw.
    :param lang: keep only rows in this language, all when ``None``.
    :param max_chars: drop texts longer than this.
    :return: the pilot rows, the map from opaque id to the data's own id, and the size of the pool
        drawn from.
    """
    refuse_development_split(path)
    pilot_signal, part, make_row, _ = SIGNAL_ROWS[signal]
    pool = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if lang is not None and row.get("lang", lang) != lang:
                continue
            made = make_row(row)
            if made is None or sum(len(text) for text in made[0].values()) > max_chars:
                continue
            pool.append((str(row["id"]), *made))
    drawn = random.Random(seed).sample(pool, min(n, len(pool)))  # noqa: S311 (seeded, not crypto)
    rows, id_map = [], {}
    for source_id, request, gold in drawn:
        opaque = _opaque_id(signal, seed, source_id)
        id_map[opaque] = source_id
        rows.append(
            {"id": opaque, "signal": pilot_signal, "part": part, "request": request, "gold": gold}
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
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lang", default="en", help="keep only rows in this language")
    parser.add_argument("--max-chars", type=int, default=8000, help="drop longer texts")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)

    sets, counts = _pairs(args.test_set, "--test-set"), _pairs(args.n, "--n")
    if not sets:
        raise SystemExit("Give at least one --test-set SIGNAL=PATH.")
    rows: list[dict[str, Any]] = []
    manifest: dict[str, Any] = {
        "seed": args.seed,
        "lang": args.lang,
        "max_chars": args.max_chars,
        "signals": {},
        "ids": {},
    }
    for signal, path in sets.items():
        drawn, id_map, available = sample_signal(
            signal,
            Path(path),
            int(counts.get(signal, SIGNAL_ROWS[signal][3])),
            args.seed,
            args.lang,
            args.max_chars,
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
