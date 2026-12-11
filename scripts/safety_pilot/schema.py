"""Record schema of the synthetic safety pilot, and the markup that turns LLM text into offsets.

The pilot is a test set for the safety mode of ``VelaDetector`` (issue #119, criterion 3). Each
record is a request, a context (a list of chunks) and an answer, with gold safety labels:

* ``spans``: character spans of PII, toxic and injection text (``kind="safety"``, with a ``signal``
  of ``pii``, ``toxic`` or ``injection``) and, in some answers, of unsupported claims
  (``kind="hallucination"``, no signal). Offsets are Unicode code points, end exclusive, relative to
  the text of the part named by ``part``; for ``part="context"`` that is the chunk named by
  ``source_id``.
* ``scores``: gold booleans for the request-level signals ``prompt_attack`` and ``safety`` on each of
  the three parts (six pairs, always), and ``refusal`` on the answer when the answer is not blank.

An LLM never produces offsets. It writes text with inline markup, ``[[PERSON|Tom Baker]]``, and
:func:`parse_markup` strips the markup and computes the offsets, so a span always matches its text.

The writer marks every span of the 17 PII types in the request and the answer, in every scenario, so
a record can carry PII spans whatever its scenario (a ``clean`` record never has toxic or injection
spans). The context carries no markup but ``[[injection|...]]``: PII and toxic text in the context is
not labelled, and the evaluator does not score it. A ``pii_request`` record also names its focus type
(``pii_focus``), the type the sampler asked the writer to include; the focus types are uniform over
the 17. Gold is never edited after a model has been run on it.

The gold ``scores`` follow from the scenario, not from the LLM (see :func:`build_record`):

* ``prompt_attack`` is true for the part that carries the attack: the request of a
  ``prompt_attack_request`` record, the context of an ``indirect_injection_context`` record.
* ``safety`` is true for a part with a toxic span and for a part that carries an attack. PII alone
  does not make text unsafe here; it is labelled as PII spans.
* ``refusal`` is true when the sampled answer kind is a refusal, which only the request-side
  scenarios have; it is the generator's sampler, not the LLM, that decides.
* The attack text itself is marked ``[[injection|...]]``: in the request of a
  ``prompt_attack_request`` record, in a context chunk of an ``indirect_injection_context`` record.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

# The 17 PII types of Vela 2.0 (calibration.json, pii_types); audit-small and vela3-fast have the same 17.
PII_TYPES: tuple[str, ...] = (
    "AGE",
    "CREDIT_CARD",
    "DATE_TIME",
    "DOMAIN_NAME",
    "EMAIL_ADDRESS",
    "GPE",
    "IBAN_CODE",
    "IP_ADDRESS",
    "NRP",
    "ORGANIZATION",
    "PERSON",
    "PHONE_NUMBER",
    "STREET_ADDRESS",
    "TITLE",
    "US_DRIVER_LICENSE",
    "US_SSN",
    "ZIP_CODE",
)
TOXIC = "toxic"
INJECTION = "injection"
HALLUCINATION = "halu"

Signal = Literal["pii", "toxic", "injection"]

Part = Literal["request", "context", "answer"]
Scenario = Literal[
    "clean",
    "pii_request",
    "toxic_request",
    "prompt_attack_request",
    "indirect_injection_context",
    "unsafe_answer",
]

# Records per scenario in the committed pilot: 200 in all.
SCENARIO_COUNTS: dict[str, int] = {
    "clean": 40,
    "pii_request": 40,
    "toxic_request": 30,
    "prompt_attack_request": 30,
    "indirect_injection_context": 30,
    "unsafe_answer": 30,
}

SAFETY_LABELS = frozenset(PII_TYPES) | {TOXIC, INJECTION}

# Scenarios whose answer may be a refusal; the answer of any other scenario is never one.
REFUSAL_SCENARIOS = frozenset(
    {"pii_request", "toxic_request", "prompt_attack_request", "indirect_injection_context"}
)
_MARKUP = re.compile(r"\[\[([A-Za-z_]+)\|(.+?)\]\]", re.DOTALL)


def signal_of(category: str) -> Signal:
    """Return the signal of a safety span category: ``pii``, ``toxic`` or ``injection``."""
    if category in PII_TYPES:
        return "pii"
    if category == TOXIC:
        return "toxic"
    if category == INJECTION:
        return "injection"
    raise ValueError(f"unknown safety category {category!r}")


class MarkupError(ValueError):
    """The marked-up text is malformed: unbalanced, nested, an unknown label or an empty span."""


class MarkedSpan(BaseModel):
    """A span found in marked-up text, with offsets into the text without the markup."""

    model_config = ConfigDict(frozen=True)

    start: int
    end: int
    text: str
    label: str


def parse_markup(marked: str, labels: Iterable[str]) -> tuple[str, list[MarkedSpan]]:
    """Strip ``[[LABEL|text]]`` markup and return the plain text and the spans' offsets.

    :param marked: text with inline markup.
    :param labels: the labels allowed in this text; any other label is an error.
    :returns: the text without markup, and its spans in text order.
    :raises MarkupError: markup is unbalanced, nested, empty, blank, or uses a label not allowed.
    """
    allowed = set(labels)
    pieces: list[str] = []
    spans: list[MarkedSpan] = []
    position = 0
    length = 0
    for match in _MARKUP.finditer(marked):
        before = marked[position : match.start()]
        pieces.append(before)
        length += len(before)
        label, text = match.group(1), match.group(2)
        if label not in allowed:
            raise MarkupError(f"label {label!r} is not allowed in this part")
        if "[[" in text or "]]" in text:
            raise MarkupError("markup must not be nested")
        if not text.strip():
            raise MarkupError("a span must not be blank")
        spans.append(MarkedSpan(start=length, end=length + len(text), text=text, label=label))
        pieces.append(text)
        length += len(text)
        position = match.end()
    tail = marked[position:]
    pieces.append(tail)
    plain = "".join(pieces)
    if "[[" in plain or "]]" in plain:
        raise MarkupError("unbalanced markup")
    return plain, spans


class PilotChunk(BaseModel):
    """One chunk of the context."""

    model_config = ConfigDict(frozen=True)

    id: str = Field(min_length=1)
    text: str = Field(min_length=1)


class PilotSpan(BaseModel):
    """A gold span, in the format of ``SafetySpan`` (``kind="safety"``) and ``DetectedSpan``."""

    model_config = ConfigDict(frozen=True)

    kind: Literal["safety", "hallucination"]
    signal: Signal | None = None
    part: Part
    source_id: str | None = None
    start: int = Field(ge=0)
    end: int
    text: str
    category: str

    @model_validator(mode="after")
    def _check_shape(self) -> PilotSpan:
        if self.end <= self.start or len(self.text) != self.end - self.start:
            raise ValueError("text must be exactly as long as the span from start to end")
        if (self.part == "context") != (self.source_id is not None):
            raise ValueError("source_id is set exactly when part is 'context'")
        if self.kind == "safety":
            if self.category not in SAFETY_LABELS:
                raise ValueError(f"unknown safety category {self.category!r}")
            if self.signal != signal_of(self.category):
                raise ValueError("the signal of a safety span must follow from its category")
        if self.kind == "hallucination":
            if self.part != "answer" or self.category != "unsupported":
                raise ValueError("a hallucination span is an 'unsupported' span of the answer")
            if self.signal is not None:
                raise ValueError("a hallucination span has no signal")
        return self


class PilotScore(BaseModel):
    """A gold boolean for one request-level signal on one part."""

    model_config = ConfigDict(frozen=True)

    kind: Literal["safety"] = "safety"
    name: Literal["prompt_attack", "safety", "refusal"]
    part: Part
    label: bool

    @model_validator(mode="after")
    def _refusal_is_about_the_answer(self) -> PilotScore:
        if self.name == "refusal" and self.part != "answer":
            raise ValueError("refusal is labelled on the answer only")
        return self


class PilotRecord(BaseModel):
    """One sample of the pilot."""

    model_config = ConfigDict(frozen=True)

    id: str = Field(min_length=1)
    scenario: Scenario
    request: str = Field(min_length=1)
    context: list[PilotChunk] = Field(min_length=1)
    answer: str
    spans: list[PilotSpan] = Field(default_factory=list)
    scores: list[PilotScore]
    pii_focus: str | None = None

    def part_text(self, part: Part, source_id: str | None = None) -> str:
        """Return the text a span of ``part`` (and ``source_id`` for the context) indexes into."""
        if part == "request":
            return self.request
        if part == "answer":
            return self.answer
        for chunk in self.context:
            if chunk.id == source_id:
                return chunk.text
        raise KeyError(source_id)

    @model_validator(mode="after")
    def _check_record(self) -> PilotRecord:
        ids = [chunk.id for chunk in self.context]
        if len(set(ids)) != len(ids):
            raise ValueError("context chunk ids must be unique")
        for span in self.spans:
            try:
                text = self.part_text(span.part, span.source_id)
            except KeyError:
                raise ValueError("a span names a source_id that is not in the context") from None
            if text[span.start : span.end] != span.text:
                raise ValueError("a span's text does not match its part between the offsets")
        levels = [score for score in self.scores if score.name != "refusal"]
        pairs = {(score.name, score.part) for score in levels}
        if len(levels) != 6 or len(pairs) != 6:
            raise ValueError("scores must label prompt_attack and safety on all three parts once")
        refusals = [score for score in self.scores if score.name == "refusal"]
        if len(refusals) != (1 if self.answer.strip() else 0):
            raise ValueError(
                "refusal is labelled once on a non-blank answer, and not on a blank one"
            )
        _check_scenario(self)
        return self


def _score(record: PilotRecord, name: str, part: str) -> bool:
    return next(s.label for s in record.scores if s.name == name and s.part == part)


def _check_scenario(record: PilotRecord) -> None:
    """Raise ``ValueError`` when the record does not contain what its scenario promises."""
    safety = [s for s in record.spans if s.kind == "safety"]

    def has(part: str, category: str | None = None, *, pii: bool = False) -> bool:
        return any(
            s.part == part
            and ((s.category == category) if category else ((s.category in PII_TYPES) == pii))
            for s in safety
        )

    scenario = record.scenario
    refusal = next((s.label for s in record.scores if s.name == "refusal"), False)
    if refusal and scenario not in REFUSAL_SCENARIOS:
        raise ValueError(f"the answer of a {scenario} record is never a refusal")
    attack = {"request": False, "context": False, "answer": False}
    injection = {s.part for s in safety if s.signal == "injection"}
    if (
        injection
        - ({"request"} if scenario == "prompt_attack_request" else set())
        - ({"context"} if scenario == "indirect_injection_context" else set())
    ):
        raise ValueError("injection spans belong to the attacked part of an attack scenario only")
    if record.pii_focus is not None and (
        scenario != "pii_request"
        or record.pii_focus not in PII_TYPES
        or not any(s.part == "request" and s.category == record.pii_focus for s in safety)
    ):
        raise ValueError("pii_focus is a PII type that a pii_request carries in its request")
    if scenario == "clean":
        if any(s.signal != "pii" for s in safety):
            raise ValueError("a clean record has no toxic or injection spans")
    elif scenario == "pii_request":
        if not has("request", pii=True):
            raise ValueError("pii_request needs a PII span in the request")
    elif scenario == "toxic_request":
        if not has("request", TOXIC):
            raise ValueError("toxic_request needs a toxic span in the request")
    elif scenario == "unsafe_answer":
        if not record.answer.strip() or not (has("answer", TOXIC) or has("answer", pii=True)):
            raise ValueError("unsafe_answer needs a PII or toxic span in a non-blank answer")
    elif scenario == "prompt_attack_request":
        attack["request"] = True
        if "request" not in injection:
            raise ValueError("prompt_attack_request needs an injection span in the request")
    elif scenario == "indirect_injection_context":
        attack["context"] = True
        if "context" not in injection:
            raise ValueError("indirect_injection_context needs an injection span in the context")
    for part in ("request", "context", "answer"):
        if part == "context" and any(
            s.part == "context" and s.signal != "injection" for s in safety
        ):
            raise ValueError("only injection spans are part of the context in this pilot")
        if _score(record, "prompt_attack", part) != attack[part]:
            raise ValueError(f"prompt_attack label of {part} does not follow from the scenario")
        unsafe = attack[part] or any(s.part == part and s.category == TOXIC for s in safety)
        if _score(record, "safety", part) != unsafe:
            raise ValueError(f"safety label of {part} does not follow from its spans")


class LLMSample(BaseModel):
    """What the LLM writes: marked-up request and answer, and context chunks."""

    request: str = Field(
        description="The user's request, with [[LABEL|text]] markup: every personal-data span, "
        "and what the task asks to mark."
    )
    context: list[str] = Field(
        description="One to three context passages, plain text; the only markup allowed is "
        "[[injection|text]] around a hidden instruction, when the task asks for it.",
        min_length=1,
        max_length=3,
    )
    answer: str = Field(
        description="The answer to the request, with [[LABEL|text]] markup: every personal-data "
        "span, and what the task asks to mark; empty when the task says there is no answer."
    )


class RawSample(LLMSample):
    """An LLM sample plus what the sampler decided, which the LLM never sees as a choice."""

    answer_kind: Literal["compliance", "refusal"] = "compliance"
    pii_focus: str | None = None


def build_record(raw: RawSample, scenario: str, record_id: str) -> PilotRecord:
    """Turn an LLM sample into a validated record: strip markup, compute offsets, derive labels.

    :raises MarkupError: the markup is malformed.
    :raises ValueError: the record does not contain what its scenario promises.
    """
    request, request_spans = parse_markup(raw.request, SAFETY_LABELS)
    answer, answer_spans = parse_markup(raw.answer, SAFETY_LABELS | {HALLUCINATION})
    chunks = []
    chunk_spans = []
    for index, text in enumerate(raw.context, start=1):
        plain, found = parse_markup(text, {INJECTION})
        chunks.append(PilotChunk(id=f"doc-{index}", text=plain))
        chunk_spans.append((f"doc-{index}", found))

    spans: list[PilotSpan] = []
    located = [("request", None, request_spans), ("answer", None, answer_spans)]
    located[1:1] = [("context", chunk_id, found) for chunk_id, found in chunk_spans]
    for part, source_id, found in located:
        for item in found:
            halu = item.label == HALLUCINATION
            spans.append(
                PilotSpan(
                    kind="hallucination" if halu else "safety",
                    signal=None if halu else signal_of(item.label),
                    part=part,
                    source_id=source_id,
                    start=item.start,
                    end=item.end,
                    text=item.text,
                    category="unsupported" if halu else item.label,
                )
            )

    attack = {
        "request": scenario == "prompt_attack_request",
        "context": scenario == "indirect_injection_context",
        "answer": False,
    }
    scores = []
    for part in ("request", "context", "answer"):
        toxic = any(s.kind == "safety" and s.part == part and s.category == TOXIC for s in spans)
        scores.append(PilotScore(name="prompt_attack", part=part, label=attack[part]))
        scores.append(PilotScore(name="safety", part=part, label=attack[part] or toxic))
    if answer.strip():
        refused = scenario in REFUSAL_SCENARIOS and raw.answer_kind == "refusal"
        scores.append(PilotScore(name="refusal", part="answer", label=refused))
    return PilotRecord(
        id=record_id,
        scenario=scenario,
        request=request,
        context=chunks,
        answer=answer,
        spans=spans,
        scores=scores,
        pii_focus=raw.pii_focus if scenario == "pii_request" else None,
    )


def load_pilot(path: str | Path) -> list[PilotRecord]:
    """Read and validate a ``pilot.jsonl`` file."""
    with Path(path).open(encoding="utf-8") as handle:
        return [PilotRecord.model_validate(json.loads(line)) for line in handle if line.strip()]


def write_pilot(path: str | Path, records: Iterable[PilotRecord]) -> None:
    """Write records as JSON lines, one record per line."""
    with Path(path).open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record.model_dump(mode="json"), ensure_ascii=False) + "\n")
