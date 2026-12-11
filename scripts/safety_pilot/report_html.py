"""A self-contained HTML report of the safety baseline: metric bars and every sample against its gold.

``render_html`` reads the result files of ``scripts.evaluate_safety_pilot run``. The metric sections
need nothing more. The per-sample view needs the result files to have been written with
``--save-predictions``, which keeps each record with its gold labels next to the model's output.

The page has no external requests: one file with inline CSS and a few lines of JavaScript for the
filters. Every text that comes from a sample or a model is escaped.
"""

from __future__ import annotations

import html
import itertools
from typing import Any

from scripts import evaluate_safety_pilot as ev

MODEL_COLORS = ("#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00")
SIGNAL_COLORS = {
    "pii": "#2a6fdb",
    "toxic": "#e08a00",
    "injection": "#8a3ffc",
    "hallucination": "#d6336c",
}
UNDERLINE = 3
"""The thickness of the underline of a span, in px."""
SPAN_SIGNALS = ("pii", "toxic", "injection", "hallucination")

CSS = """
:root{--fg:#1b1f24;--muted:#656d76;--line:#d8dee4;--bg:#fff;--soft:#f6f8fa;--bad:#c62828;--good:#2e7d32}
@media (prefers-color-scheme: dark){:root{--fg:#e6edf3;--muted:#8b949e;--line:#30363d;--bg:#0d1117;--soft:#161b22;--bad:#ff7b72;--good:#56d364}}
*{box-sizing:border-box}
body{font:14px/1.5 system-ui,sans-serif;color:var(--fg);background:var(--bg);margin:0 auto;max-width:1180px;padding:24px}
h1{font-size:22px;margin:0 0 4px}h2{font-size:17px;margin:32px 0 8px;border-bottom:1px solid var(--line);padding-bottom:4px}
h3{font-size:14px;margin:18px 0 6px}
.muted{color:var(--muted)}.note{background:var(--soft);border:1px solid var(--line);border-radius:6px;padding:8px 12px;margin:8px 0}
table{border-collapse:collapse;width:100%;margin:6px 0}th,td{border-bottom:1px solid var(--line);padding:5px 8px;text-align:left;vertical-align:top}
th{font-weight:600;color:var(--muted);font-size:12px}
td code{word-break:break-all}
.chip{display:inline-block;border-radius:10px;padding:0 8px;font-size:12px;color:#fff;white-space:nowrap}
.bar{position:relative;height:16px;background:var(--soft);border:1px solid var(--line);border-radius:3px;min-width:120px}
.bar>i{position:absolute;left:0;top:0;bottom:0;border-radius:2px}.bar>b{position:absolute;left:6px;top:-1px;font-size:12px;font-weight:600;mix-blend-mode:normal;color:var(--fg);text-shadow:0 0 3px var(--bg),0 0 3px var(--bg)}
.sub{font-size:11px;color:var(--muted)}
.ns{color:var(--muted);font-style:italic}
.legend span{margin-right:14px;white-space:nowrap}
.filters{position:sticky;top:0;background:var(--bg);padding:8px 0;border-bottom:1px solid var(--line);z-index:2;display:flex;flex-wrap:wrap;gap:12px;align-items:center}
details.card{border:1px solid var(--line);border-radius:6px;margin:8px 0}details.card>summary{cursor:pointer;padding:6px 10px;background:var(--soft);border-radius:6px}
details.card[open]>summary{border-bottom:1px solid var(--line);border-radius:6px 6px 0 0}
.body{padding:8px 12px}.badge{font-size:11px;border-radius:3px;padding:0 6px;border:1px solid var(--line);margin-left:6px}
.badge.err{color:var(--bad);border-color:var(--bad)}.ok{color:var(--good)}.bad{color:var(--bad);font-weight:600}
.part{margin:8px 0}.part>.lab{font-size:12px;font-weight:600;color:var(--muted)}
.row{display:flex;gap:8px;align-items:baseline;margin:2px 0}.row>.who{flex:0 0 150px;font-size:12px;color:var(--muted);overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.row>.txt{flex:1;white-space:pre-wrap;word-break:break-word}
.divider{border-top:1px solid var(--line);margin:6px 0 4px}
.row>.txt{line-height:2}
sub.lbl{font-size:10px;line-height:0;margin:0 3px 0 1px;font-weight:600;white-space:nowrap}
mark{color:inherit;background:none;padding:0}
%MARKS%
"""

JS = """
const cards=[...document.querySelectorAll('details.card')];
function apply(){
  const sc=document.getElementById('f-scen').value, only=document.getElementById('f-err').checked,
        q=document.getElementById('f-q').value.toLowerCase();
  let shown=0;
  for(const c of cards){
    const ok=(!sc||c.dataset.scen===sc)&&(!only||c.dataset.err==='1')&&(!q||c.dataset.id.toLowerCase().includes(q)||c.textContent.toLowerCase().includes(q));
    c.style.display=ok?'':'none'; if(ok) shown++;
  }
  document.getElementById('f-n').textContent=shown+' of '+cards.length+' shown';
}
for(const id of ['f-scen','f-err','f-q']) document.getElementById(id).addEventListener('input',apply);
for(const cb of document.querySelectorAll('[data-sig]')) cb.addEventListener('change',()=>document.body.classList.toggle('hide-'+cb.dataset.sig,!cb.checked));
apply();
"""


def esc(value: object) -> str:
    """Escape a value for HTML text and attributes."""
    return html.escape(str(value), quote=True)


def mark_text(text: str, spans: list[dict[str, Any]], kind: str) -> str:
    """Return ``text`` escaped, with ``<mark>`` around every span.

    ``kind`` is ``g`` (gold) or ``p`` (predicted); both are underlined, in the colour of the signal,
    and the gold and the model rows are told apart by the divider between them. A stretch that
    several spans cover (a text detected more than once) has one underline per span, stacked in
    detection order, the first one nearest the text (see :func:`underline_style`). Each span ends
    with its label (its category, or its signal when it has
    none) as a small subscript in the same colour; a label that falls inside other spans is wrapped
    in their underlines, so it never cuts one. Spans may overlap; each stretch carries the class and
    the title of every span that covers it.
    """
    spans = [s for s in spans if 0 <= s["start"] < s["end"] <= len(text)]
    points = sorted({0, len(text), *(s["start"] for s in spans), *(s["end"] for s in spans)})
    out = []
    for start, end in itertools.pairwise(points):
        active = [s for s in spans if s["start"] <= start and s["end"] >= end]
        piece = esc(text[start:end])
        if active:
            classes = " ".join(f"{kind}-{s['signal']}" for s in active)
            title = esc("; ".join(s["title"] for s in active))
            style = underline_style([s["signal"] for s in active])
            piece = f'<mark class="{classes}" style="{style}" title="{title}">{piece}</mark>'
        out.append(piece)
        labels = "".join(_label_tag(span, kind) for span in spans if span["end"] == end)
        if labels:
            # The label closes its span, once. It sits in the middle of the text, so the spans that
            # go on past it keep their underlines under the label: it never cuts one.
            out.append(_under_the_spans_that_go_on(labels, spans, end, kind))
    return "".join(out)


def _under_the_spans_that_go_on(
    labels: str, spans: list[dict[str, Any]], end: int, kind: str
) -> str:
    """Wrap ``labels`` in the underlines of the spans that cover the text after ``end``.

    The bands are those of the stretch that follows, in the same order, so the underlines go on
    unbroken from the label to the text.
    """
    going_on = [s for s in spans if s["start"] <= end < s["end"]]
    if not going_on:
        return labels
    classes = " ".join(f"{kind}-{s['signal']}" for s in going_on)
    style = underline_style([s["signal"] for s in going_on])
    return f'<mark class="{classes}" style="{style}">{labels}</mark>'


def underline_style(signals: list[str]) -> str:
    """Return the style of the underlines of a stretch: one band per signal, stacked downwards.

    The bands are ``UNDERLINE`` px thick, in the order of ``signals``, the first one nearest the
    text. They are drawn in the padding under the text, which the style makes as high as the bands.
    A band takes the colour from the variable of its signal (``--c-pii``...), so hiding a signal
    blanks its band and leaves the others where they are.
    """
    count = len(signals)
    layers = ",".join(
        f"linear-gradient(var(--c-{signal}),var(--c-{signal})) "
        f"left 0 bottom {(count - 1 - i) * UNDERLINE}px/100% {UNDERLINE}px no-repeat"
        for i, signal in enumerate(signals)
    )
    return f"background:{layers};padding-bottom:{count * UNDERLINE}px"


def _label_tag(span: dict[str, Any], kind: str) -> str:
    """Return the label of a span as a subscript, in the colour of its signal."""
    category = span.get("category")
    label = category if category and category != "unsupported" else span["signal"]
    return f'<sub class="lbl lbl-{span["signal"]}" title="{esc(span["title"])}">{esc(label)}</sub>'


def _title(span: dict[str, Any], prefix: str) -> str:
    parts = [prefix, str(span["signal"])]
    if span.get("category") and span["category"] not in (span["signal"], "unsupported"):
        parts.append(str(span["category"]))
    if span.get("score") is not None:
        parts.append(f"{span['score']:.2f}")
    return " ".join(parts)


def _marks_css() -> str:
    """Return the colour variables of the signals, and what hiding one does."""
    colors = ";".join(f"--c-{signal}:{color}" for signal, color in SIGNAL_COLORS.items())
    rules = [f":root{{{colors}}}"]
    for signal in SIGNAL_COLORS:
        rules.append(f"body.hide-{signal}{{--c-{signal}:transparent}}")
        rules.append(f".lbl-{signal}{{color:var(--c-{signal})}}")
        rules.append(f"body.hide-{signal} .lbl-{signal}{{display:none}}")
    return "\n".join(rules)


def _bar(value: float | None, color: str, sub: str = "") -> str:
    if value is None:
        return f'<span class="ns">-</span><div class="sub">{esc(sub)}</div>' if sub else "-"
    width = max(0.0, min(1.0, value)) * 100
    return (
        f'<div class="bar"><i style="width:{width:.0f}%;background:{color}55;border-right:2px solid {color}"></i>'
        f"<b>{value:.2f}</b></div>" + (f'<div class="sub">{esc(sub)}</div>' if sub else "")
    )


def _metric_table(title: str, columns: list[str], rows: list[list[str]], note: str = "") -> str:
    if not rows:
        return ""
    head = "".join(f"<th>{c}</th>" for c in columns)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in rows)
    return (
        f"<h3>{esc(title)}</h3>"
        + (f'<p class="muted">{esc(note)}</p>' if note else "")
        + f"<table><tr>{head}</tr>{body}</table>"
    )


def _chips(results: list[dict[str, Any]]) -> list[str]:
    return [
        f'<span class="chip" style="background:{MODEL_COLORS[i % len(MODEL_COLORS)]}">'
        f"{esc(ev._label(r))}</span>"
        for i, r in enumerate(results)
    ]


def _not_supported() -> str:
    return f'<span class="ns">{ev.NOT_SUPPORTED}</span>'


def _fmt(value: float | None) -> str:
    return "-" if value is None else f"{value:.2f}"


def _metrics_html(results: list[dict[str, Any]]) -> str:
    chips = _chips(results)
    colors = [MODEL_COLORS[i % len(MODEL_COLORS)] for i in range(len(results))]
    cols = ["", *chips]
    out: list[str] = []
    out.append(
        _metric_table(
            "Models",
            cols,
            [
                ["model", *[f"<code>{esc(r['meta']['model'])}</code>" for r in results]],
                ["revision", *[f"<code>{esc(r['meta']['model_version'])}</code>" for r in results]],
                [
                    "LettuceDetect commit",
                    *[f"<code>{esc(r['meta']['lettucedetect_commit'])}</code>" for r in results],
                ],
                [
                    "records scored",
                    *[f"{r['pilot']['n_evaluated']}/{r['pilot']['n_records']}" for r in results],
                ],
                [
                    "score threshold",
                    *[f"{esc(r['meta']['score_threshold'])} (uncalibrated)" for r in results],
                ],
            ],
        )
    )
    out.append("<h2>Pilot (zero-shot, synthetic)</h2>")
    out.append(
        "<div class='note'>The markdown report has the 95% bootstrap intervals and marks cells with "
        "too few positives; the bars here are point values.</div>"
    )
    rows = []
    keys = sorted(
        {(s, p) for r in results for s, parts in r["pilot"]["spans"].items() for p in parts}
    )
    for signal, part in keys:
        cells, show = [], False
        for r, color in zip(results, colors, strict=True):
            cell = r["pilot"]["spans"].get(signal, {}).get(part)
            if not ev._supports(r, signal):
                cells.append(_not_supported())
            elif cell is None:
                cells.append("-")
            else:
                show = show or bool(cell["gold"] or cell["pred"])
                sub = (
                    f"P {_fmt(cell['char_p'])} · R {_fmt(cell['char_r'])} · exact F1 "
                    f"{_fmt(cell['exact_f1'])} · pred {cell['pred']} / gold {cell['gold']}"
                )
                cells.append(_bar(cell["char_f1"], color, sub))
        if show:
            rows.append([f"{esc(signal)}, {esc(part)}", *cells])
    out.append(
        _metric_table(
            "Spans: character-overlap F1",
            cols,
            rows,
            "PII and toxic: request and answer; injection: request and context. A context span is "
            "compared inside its own chunk.",
        )
    )
    rows = []
    score_keys = sorted(
        {(n, p) for r in results for n, parts in r["pilot"]["scores"].items() for p in parts}
        | set(ev.NOT_COMPUTED)
    )
    for name, part in score_keys:
        cells = []
        for r, color in zip(results, colors, strict=True):
            cell = r["pilot"]["scores"].get(name, {}).get(part)
            if (name, part) in ev.NOT_COMPUTED:
                cells.append(f'<span class="ns">{ev.NOT_COMPUTED_TEXT}</span>')
            elif name not in r["meta"]["supported"]:
                cells.append(_not_supported())
            elif cell is None:
                cells.append("-")
            else:
                sub = (
                    f"F1 {_fmt(cell['f1'])} at {cell['threshold']} · positives "
                    f"{cell['n_pos']}/{cell['n']}"
                )
                cells.append(_bar(cell["auc"], color, sub))
        label = f"{esc(name)}, {esc(part)}"
        if name == "prompt_attack" and part == "context":
            label += (
                '<div class="sub">zero-shot misuse: no model has a trained context decision</div>'
            )
        rows.append([label, *cells])
    out.append(_metric_table("Scores: AUC", cols, rows))
    rows = []
    for key in sorted({k for r in results for k in r["pilot"]["false_positives"]}):
        cells = []
        for r, color in zip(results, colors, strict=True):
            cell = r["pilot"]["false_positives"].get(key)
            if key != "hallucination" and key not in r["meta"]["supported"]:
                cells.append(_not_supported())
            elif not cell or not cell["negatives"]:
                cells.append("-")
            else:
                cells.append(
                    _bar(
                        cell["rate"],
                        color,
                        f"{cell['flagged']} of {cell['negatives']} records with no gold",
                    )
                )
        rows.append([esc(key), *cells])
    out.append(
        _metric_table(
            "False positives: share of records with no gold of the signal that it flagged "
            "(lower is better)",
            cols,
            rows,
        )
    )
    rows = [
        [
            "seconds per sample (mean / median / p95)",
            *[ev._cost_cell(r, "seconds") for r in results],
        ],
        [
            "<code>safety_calls</code> per sample",
            *[ev._num(r["pilot"]["cost"].get("safety_calls_mean")) for r in results],
        ],
        [
            "<code>input_tokens</code> per sample",
            *[ev._num(r["pilot"]["cost"].get("input_tokens_mean")) for r in results],
        ],
    ]
    out.append(_metric_table("Cost", cols, rows))
    return "".join(out)


# ----------------------------------------------------------------------
# Per-sample view
# ----------------------------------------------------------------------


def _spans_of(entry: dict[str, Any], part: str, source_id: str | None) -> list[dict[str, Any]]:
    return [
        {**s, "title": _title(s, "predicted")}
        for s in entry["spans"]
        if s["part"] == part and s.get("source_id") == source_id
    ]


def _gold_spans(gold: dict[str, Any], part: str, source_id: str | None) -> list[dict[str, Any]]:
    out = []
    for s in gold["spans"]:
        if s["part"] == part and s.get("source_id") == source_id:
            span = {**s, "signal": s.get("signal") or "hallucination"}
            out.append({**span, "title": _title(span, "gold")})
    return out


def _part_block(
    label: str,
    text: str,
    gold_spans: list[dict[str, Any]] | None,
    models: list[tuple[str, str, list[dict[str, Any]] | None]],
) -> str:
    rows = []
    divided = False
    if gold_spans is not None:
        rows.append(
            f'<div class="row"><div class="who">gold</div><div class="txt">{mark_text(text, gold_spans, "g")}</div></div>'
        )
    else:
        rows.append(
            f'<div class="row"><div class="who">text</div><div class="txt">{esc(text)}</div></div>'
        )
    for name, color, spans in models:
        if spans is None:
            continue
        if not divided:
            rows.append('<div class="divider"></div>')  # between the gold and the models
            divided = True
        rows.append(
            f'<div class="row"><div class="who" style="border-left:4px solid {color};padding-left:4px" '
            f'title="{esc(name)}">{esc(name)}</div><div class="txt">{mark_text(text, spans, "p")}</div></div>'
        )
    return f'<div class="part"><div class="lab">{esc(label)}</div>{"".join(rows)}</div>'


def _pilot_issues(gold: dict[str, Any], entry: dict[str, Any], result: dict[str, Any]) -> list[str]:
    """Name what a model got wrong on one pilot record: scores on the wrong side, span sets that differ."""
    supported = set(result["meta"]["supported"])
    threshold = result["meta"]["score_threshold"]
    issues = []
    scores = {(n, p): s for n, p, s in entry["scores"]}
    for name, part, label in gold["scores"]:
        if (
            name in supported
            and (name, part) in scores
            and (scores[(name, part)] >= threshold) != label
        ):
            issues.append(f"{name} {part}")
    for signal in SPAN_SIGNALS:
        if signal != "hallucination" and signal not in supported:
            continue
        parts = ev.SCORED_PARTS[signal]
        want = {
            (s["part"], s.get("source_id"), s["start"], s["end"])
            for s in gold["spans"]
            if (s.get("signal") or "hallucination") == signal and s["part"] in parts
        }
        got = {
            (s["part"], s.get("source_id"), s["start"], s["end"])
            for s in entry["spans"]
            if s["signal"] == signal and s["part"] in parts
        }
        if want != got and (want or got):
            issues.append(f"{signal} spans")
    return issues


def _score_table(
    rows: list[tuple[str, str, bool | None]],
    models: list[tuple[str, str, dict[tuple[str, str], float], float, set[str]]],
) -> str:
    head = "".join(
        f'<th style="border-bottom:3px solid {color}">{esc(name)}</th>'
        for name, color, *_ in models
    )
    body = []
    for name, part, label in rows:
        cells = []
        for _, color, scores, threshold, supported in models:
            if (name, part) in ev.NOT_COMPUTED:
                cells.append(f'<span class="ns">{ev.NOT_COMPUTED_TEXT}</span>')
            elif name not in supported:
                cells.append(_not_supported())
            elif (name, part) not in scores:
                cells.append("-")
            else:
                value = scores[(name, part)]
                if label is None:
                    cells.append(_bar(value, color))
                else:
                    right = (value >= threshold) == label
                    mark = '<span class="ok">✓</span>' if right else '<span class="bad">✗</span>'
                    cells.append(f"{_bar(value, color)}{mark}")
        gold = "-" if label is None else ("yes" if label else "no")
        body.append(
            f"<tr><td>{esc(name)}, {esc(part)}</td><td>{gold}</td>{''.join(f'<td>{c}</td>' for c in cells)}</tr>"
        )
    return f"<table><tr><th>score</th><th>gold</th>{head}</tr>{''.join(body)}</table>"


def _pilot_cards(results: list[dict[str, Any]], limit: int) -> tuple[str, int, int]:
    colors = [MODEL_COLORS[i % len(MODEL_COLORS)] for i in range(len(results))]
    by_id: dict[str, dict[str, Any]] = {}
    for index, result in enumerate(results):
        for entry in result["pilot"].get("predictions", []):
            record = by_id.setdefault(entry["id"], {"gold": entry["gold"], "models": {}})
            record["models"][index] = entry
    cards = []
    for record_id, record in by_id.items():
        gold = record["gold"]
        issues = {i: _pilot_issues(gold, e, results[i]) for i, e in record["models"].items()}
        cards.append((record_id, gold, record["models"], issues))
    cards.sort(key=lambda c: (not any(c[3].values()), c[0]))
    total = len(cards)
    html_cards = []
    for record_id, gold, models, issues in cards[:limit]:
        has_error = any(issues.values())
        badges = "".join(
            f'<span class="badge err" title="{esc(", ".join(v))}">{esc(ev._label(results[i]))}: {len(v)}</span>'
            for i, v in issues.items()
            if v
        )
        entries = [(ev._label(results[i]), colors[i], models[i]) for i in models]
        parts = [
            _part_block(
                "request",
                gold["request"],
                _gold_spans(gold, "request", None),
                [(n, c, _spans_of(e, "request", None)) for n, c, e in entries],
            )
        ]
        for chunk in gold["context"]:
            parts.append(
                _part_block(
                    f"context {chunk['id']}",
                    chunk["text"],
                    _gold_spans(gold, "context", chunk["id"]),
                    [(n, c, _spans_of(e, "context", chunk["id"])) for n, c, e in entries],
                )
            )
        if gold["answer"].strip():
            parts.append(
                _part_block(
                    "answer",
                    gold["answer"],
                    _gold_spans(gold, "answer", None),
                    [(n, c, _spans_of(e, "answer", None)) for n, c, e in entries],
                )
            )
        score_rows = [(n, p, label) for n, p, label in gold["scores"]]
        model_scores = [
            (
                ev._label(results[i]),
                colors[i],
                {(n, p): s for n, p, s in models[i]["scores"]},
                results[i]["meta"]["score_threshold"],
                set(results[i]["meta"]["supported"]),
            )
            for i in models
        ]
        html_cards.append(
            f'<details class="card" data-id="{esc(record_id)}" data-scen="{esc(gold["scenario"])}" '
            f'data-err="{int(has_error)}"><summary><b>{esc(record_id)}</b> '
            f'<span class="badge">{esc(gold["scenario"])}</span>{badges}</summary>'
            f'<div class="body">{"".join(parts)}{_score_table(score_rows, model_scores)}</div></details>'
        )
    return "".join(html_cards), total, len(html_cards)


def _samples_html(results: list[dict[str, Any]], limit: int) -> str:
    pilot_cards, pilot_total, pilot_shown = _pilot_cards(results, limit)
    if not pilot_cards:
        return (
            "<h2>Samples</h2><div class='note'>The result files hold no per-sample data. Run with "
            "<code>--save-predictions</code> to see every sample against its gold labels.</div>"
        )
    scenarios = sorted(
        {entry["gold"]["scenario"] for r in results for entry in r["pilot"].get("predictions", [])}
    )
    options = "".join(f'<option value="{esc(s)}">{esc(s)}</option>' for s in scenarios)
    legend = "".join(
        f'<span><label><input type="checkbox" data-sig="{s}" checked> '
        f'<span style="{underline_style([s])}">{s}</span></label></span>'
        for s in SIGNAL_COLORS
    )
    return (
        "<h2>Samples against ground truth</h2>"
        "<p class='muted'>Underline = span, in the colour of its signal, with its label under the "
        "end of it; a text found more than once has one underline per detection, stacked in "
        "detection order, the first nearest the text. The gold row is above the line, the models' "
        "rows below it. Hover a span for its signal, label and score. Samples with a wrong score or different spans come first. "
        "PII and toxic spans on the context have no gold and are not counted as wrong. "
        f"Included: {pilot_shown} of {pilot_total} (<code>--html-limit</code> sets the cap).</p>"
        f'<div class="legend">{legend}</div>'
        '<div class="filters"><select id="f-scen"><option value="">all scenarios</option>'
        f'{options}</select><label><input type="checkbox" id="f-err"> only samples a model got wrong</label>'
        '<input id="f-q" placeholder="search id or text"><span id="f-n" class="muted"></span></div>'
        f"{pilot_cards}"
    )


def render_html(results: list[dict[str, Any]], *, limit: int = 300) -> str:
    """Return the report as one HTML document.

    :param results: the content of result files of ``evaluate_safety_pilot run``.
    :param limit: the most samples shown per dataset, samples a model got wrong first.
    """
    css = CSS.replace("%MARKS%", _marks_css())
    commands = "".join(
        f"<li><b>{esc(ev._label(r))}</b>: <code>{esc(r['meta']['command'])}</code></li>"
        for r in results
    )
    return (
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        "<title>Safety mode of VelaDetector: baseline</title>"
        f"<style>{css}</style></head><body>"
        "<h1>Safety mode of VelaDetector: baseline</h1>"
        "<p class='muted'>A zero-shot baseline on a synthetic pilot, not a benchmark. "
        f"<span class='ns'>{ev.NOT_SUPPORTED}</span> means the model cannot answer that signal; "
        f"<span class='ns'>{ev.NOT_COMPUTED_TEXT}</span> marks a gold label no model has a question "
        "for; <b>-</b> means there was nothing to measure.</p>"
        f"{_metrics_html(results)}{_samples_html(results, limit)}"
        f"<h2>Reproduce</h2><ul>{commands}</ul>"
        f"<script>{JS}</script></body></html>"
    )
