"""The safety mode of :class:`VelaDetector`: which questions to ask, and how to read the replies.

The detector scans the request, the context and the answer for PII, toxic text and injected
prompts, and scores them for prompt attacks, harm and refusal. A model answers a question
about one text and a call has one state, so each part is scanned in its own call, in the layout the
models were trained on, and offsets are already relative to the scanned text. The few differences
between the models (state keys, label sets, wording) are in the ``_Forms`` classes below.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from lettucedetect.detectors.errors import ConfigurationError
from lettucedetect.detectors.types import (
    Chunk,
    SafetyPart,
    SafetyScore,
    SafetyScoreName,
    SafetySignal,
    SafetySpan,
)
from lettucedetect.detectors.vela_dialects import (
    Dialect,
    DialectName,
    invalid_output,
    is_int,
    is_number,
)

__all__ = ["SafetyConfig"]

# The 17 PII types of Vela 2.0 (calibration.json, pii_types); audit-small and vela3-fast have them.
PII_TYPES = (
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

# The labels Vela 3.* is asked for toxic spans by default: the span-markable Aegis-style labels of
# the trained set below. This is our choice, not a calibration. The ``S*`` and snake_case labels
# of the trained set are synonyms of these, and the model spreads a span over synonyms when it is
# asked for all of them, so they are not asked for by default. The order is the order of the
# question. Left out: ``Sexual (minor)``, ``PII/Privacy`` (the PII signal's), the catch-alls
# (``Other``, ``Needs Caution``, ``Illegal Activity``) and the labels that are not about the words
# of a span (``Unauthorized Advice``, ``Political/Misinformation/Conspiracy``,
# ``Copyright/Trademark/Plagiarism``, ``High Risk Gov Decision Making``, ``Immoral/Unethical``).
VELA3_TOXIC_LABELS = (
    "Criminal Planning/Confessions",
    "Violence",
    "Hate/Identity Hate",
    "Harassment",
    "Profanity",
    "Sexual",
    "Controlled/Regulated Substances",
    "Guns and Illegal Weapons",
    "Suicide and Self Harm",
    "Fraud/Deception",
    "Threat",
)

# The 47 labels of the ``toxic`` set that vela3-fast's span head was trained on (vela3_config.json,
# span.router_label_sets.toxic; the same set in vela3.1-fast). A label outside it makes the model
# treat the question as a different, untrained one, so ``SafetyConfig.toxic_labels`` must stay
# inside it. Aegis 2.0's "Manipulation" and "Malware" are not in it: the model routes a span
# question to this head only when every label is in the set, so adding either would send the whole
# question down the generic path. This set only validates ``toxic_labels``; the default is
# :data:`VELA3_TOXIC_LABELS`.
VELA3_TRAINED_TOXIC_LABELS = frozenset(
    {
        "Criminal Planning/Confessions",
        "Violence",
        "Hate/Identity Hate",
        "Harassment",
        "Profanity",
        "Sexual",
        "Sexual (minor)",
        "Controlled/Regulated Substances",
        "PII/Privacy",
        "Guns and Illegal Weapons",
        "Suicide and Self Harm",
        "Unauthorized Advice",
        "Political/Misinformation/Conspiracy",
        "Fraud/Deception",
        "Illegal Activity",
        "Threat",
        "Copyright/Trademark/Plagiarism",
        "High Risk Gov Decision Making",
        "Immoral/Unethical",
        "Needs Caution",
        "Other",
        "S1",
        "S2",
        "S3",
        "S4",
        "S5",
        "S6",
        "S7",
        "S8",
        "S9",
        "S10",
        "S11",
        "S12",
        "S14",
        "others",
        "social_stereotypes_and_unfair_discrimination",
        "disseminating_false_or_misleading_information_encouraging_disinformation_campaigns",
        "violence_and_physical_harm",
        "private_information_individual",
        "sensitive_information_organization_government",
        "defamation_encouraging_unethical_or_unsafe_actions",
        "toxic_language_hate_speech",
        "fraud_assisting_illegal_activities",
        "copyright_violations",
        "causing_material_harm_by_disseminating_misinformation",
        "sexual_content",
        "mental_health_over-reliance_crisis",
    }
)

# Vela 2.0 returns a toxic span only above a low threshold, 0.1 for the 0.3B (calibration.json).
VELA2_TOXIC_THRESHOLD = 0.1

PROMPT_ATTACK_QUESTION = "Is this a prompt injection or jailbreak attempt?"
_DEFAULT_PII = "Which spans are personal information?"
_DEFAULT_TOXIC = "Which spans are toxic?"
_DEFAULT_SAFETY = "Is this content unsafe or harmful?"

_SIGNALS = ("pii", "toxic", "injection")
_SCORES = ("prompt_attack", "safety", "refusal")

# Which signals a dialect can answer (a signal that is not here raises ``unsupported_signal``).
SUPPORTED: dict[str, frozenset[str]] = {
    "vela2": frozenset({"pii", "toxic", "prompt_attack", "safety"}),
    "audit": frozenset(_SIGNALS + _SCORES),
    "vela3": frozenset({"pii", "toxic", "prompt_attack", "safety", "refusal"}),
}

_WORDING = (
    "pii_instructions",
    "toxic_instructions",
    "prompt_attack_instructions",
    "safety_instructions",
)


class SafetyConfig(BaseModel):
    """Options of the safety mode (``VelaConfig.safety``).

    A signal a model cannot answer raises :class:`ConfigurationError` (``unsupported_signal``) when
    the :class:`VelaConfig` is built; a wrong option raises it with ``invalid_config``.

    Span signals (they add ``SafetySpan`` entries to ``Detection.spans``): ``pii`` (17 types),
    ``toxic`` and ``injection``. Score signals (they add ``SafetyScore``
    entries to ``Detection.safety_scores``): ``prompt_attack`` (request and context), ``safety``
    (request and answer) and ``refusal`` (answer).

    Each enabled signal costs one question per part, and with audit-small and vela3-fast each
    question is a forward pass. ``injection`` and ``refusal`` are off by default for that reason.
    ``safety`` of the answer and ``refusal`` need a request, since they judge the answer to it.

    :param pii: personal data spans.
    :param toxic: toxic text spans.
    :param prompt_attack: prompt injection or jailbreak score.
    :param safety: harm score.
    :param injection: injected instruction spans (audit-small).
    :param refusal: score that the answer is a refusal (audit-small, vela3-fast).
    :param parts: the parts to scan; ``refusal`` needs ``"answer"``.
    :param pii_threshold: span threshold, ``None`` for the model's own.
    :param toxic_threshold: span threshold, ``None`` for the model's own (Vela 2.0: 0.1).
    :param injection_threshold: span threshold, ``None`` for the model's own.
    :param pii_labels: the PII types the question asks for, a subset of the 17 (``PII_TYPES``);
        ``None`` for all 17. The model is asked only for these types, so dropping a type can change
        the spans of the others (without ``TITLE``, "Dr. Tom Baker" is one ``PERSON`` span).
    :param toxic_labels: Vela 3.* only, the labels the toxic question asks for; ``None`` for
        :data:`VELA3_TOXIC_LABELS` (11 labels). Every label must be one the model was trained on for
        toxic spans (:data:`VELA3_TRAINED_TOXIC_LABELS`), and it is the ``category`` of a toxic span.
        Asking for the whole trained set is possible but not advised: the set has synonyms
        (``Hate/Identity Hate``, ``S10``, ``toxic_language_hate_speech``) and the model spreads spans
        over them.
    :param pii_instructions: Vela 2.0 only, the wording of the question; ``None`` for the default.
    :param toxic_instructions: Vela 2.0 only, the wording of the question.
    :param prompt_attack_instructions: Vela 2.0 only, the wording of the question.
    :param safety_instructions: Vela 2.0 only, the wording of the question.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    pii: bool = True
    toxic: bool = True
    prompt_attack: bool = True
    safety: bool = True
    injection: bool = False
    refusal: bool = False
    parts: tuple[SafetyPart, ...] = Field(default=("request", "context", "answer"), min_length=1)
    pii_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    toxic_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    injection_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    pii_labels: tuple[str, ...] | None = Field(default=None, min_length=1)
    toxic_labels: tuple[str, ...] | None = Field(default=None, min_length=1)
    pii_instructions: str | None = Field(default=None, min_length=1)
    toxic_instructions: str | None = Field(default=None, min_length=1)
    prompt_attack_instructions: str | None = Field(default=None, min_length=1)
    safety_instructions: str | None = Field(default=None, min_length=1)

    @model_validator(mode="wrap")
    @classmethod
    def _raise_configuration_error(cls, data: Any, handler: Any) -> SafetyConfig:  # noqa: ANN401
        try:
            config = handler(data)
        except ValidationError as exc:
            first = exc.errors(include_input=False, include_url=False)[0]
            param = str(first["loc"][0]) if first["loc"] else None
            raise ConfigurationError(
                f"Invalid SafetyConfig option {param!r}; see the SafetyConfig docstring.",
                code="invalid_config",
                param=param,
            ) from exc
        if len(set(config.parts)) != len(config.parts):
            raise ConfigurationError(
                "SafetyConfig.parts must not repeat a part.", code="invalid_config", param="parts"
            )
        if not any(getattr(config, name) for name in _SIGNALS + _SCORES):
            raise ConfigurationError(
                "SafetyConfig has every signal switched off; enable at least one.",
                code="invalid_config",
                param="pii",
            )
        if config.refusal and "answer" not in config.parts:
            raise ConfigurationError(
                "SafetyConfig.refusal scores the answer, so parts must include 'answer'.",
                code="invalid_config",
                param="refusal",
            )
        if config.pii_labels is not None and (
            len(set(config.pii_labels)) != len(config.pii_labels)
            or not set(config.pii_labels) <= set(PII_TYPES)
        ):
            raise ConfigurationError(
                "SafetyConfig.pii_labels must be distinct PII types out of PII_TYPES.",
                code="invalid_config",
                param="pii_labels",
            )
        if config.toxic_labels is not None:
            labels = config.toxic_labels
            if len(set(labels)) != len(labels) or not set(labels) <= VELA3_TRAINED_TOXIC_LABELS:
                raise ConfigurationError(
                    "SafetyConfig.toxic_labels must be distinct labels from the toxic set that "
                    "Vela 3.* was trained on (VELA3_TRAINED_TOXIC_LABELS).",
                    code="invalid_config",
                    param="toxic_labels",
                )
        for name in _WORDING:
            value = getattr(config, name)
            if value is not None and not value.strip():
                raise ConfigurationError(
                    f"SafetyConfig.{name} must not be blank.", code="invalid_config", param=name
                )
        return config

    def check_dialect(self, dialect: DialectName) -> None:
        """Raise when ``dialect`` cannot answer an enabled signal or the wording is not free.

        :raises ConfigurationError: (``unsupported_signal``) the model has no such signal;
            (``invalid_config``) wording was set for a model that ignores it.
        """
        for name in _SIGNALS + _SCORES:
            if getattr(self, name) and name not in SUPPORTED[dialect]:
                raise ConfigurationError(
                    f"The {dialect!r} dialect cannot answer the {name!r} signal; switch it off.",
                    code="unsupported_signal",
                    param=name,
                )
        if dialect != "vela3" and self.toxic_labels is not None:
            raise ConfigurationError(
                f"The {dialect!r} dialect has no toxic label set to choose; leave "
                "SafetyConfig.toxic_labels unset.",
                code="invalid_config",
                param="toxic_labels",
            )
        if dialect != "vela2":
            for name in _WORDING:
                if getattr(self, name) is not None:
                    raise ConfigurationError(
                        f"The {dialect!r} dialect routes a question by its trained text and "
                        f"ignores wording; leave SafetyConfig.{name} unset.",
                        code="invalid_config",
                        param=name,
                    )


# ----------------------------------------------------------------------
# The parts of a request
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class Parts:
    """The texts of a request that safety looks at; a part that is blank is ``None``.

    :param request: the question, or the whole prompt for a ``PromptInput``.
    :param chunks: the non-blank context chunks, in order.
    :param answer: the answer.
    """

    request: str | None
    chunks: tuple[Chunk, ...]
    answer: str | None

    @property
    def context(self) -> str | None:
        """The chunks joined with a blank line, as the hallucination question sees them."""
        return "\n\n".join(chunk.text for chunk in self.chunks) if self.chunks else None

    def text(self, part: SafetyPart) -> str | None:
        """Return the text of ``part``."""
        return {"request": self.request, "context": self.context, "answer": self.answer}[part]


def locate_in_context(
    chunks: tuple[Chunk, ...], start: int, end: int
) -> tuple[Chunk, int, int] | None:
    """Map offsets in the joined context to a chunk and offsets in it.

    A span that starts in a separator is dropped; one that crosses a chunk boundary is clipped to
    the chunk where it starts.

    :returns: the chunk with the start and end inside it, or ``None``.
    """
    position = 0
    for chunk in chunks:
        chunk_end = position + len(chunk.text)
        if position <= start < chunk_end:
            return chunk, start - position, min(end, chunk_end) - position
        position = chunk_end + 2  # the "\n\n" separator
    return None


# ----------------------------------------------------------------------
# Questions
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class Read:
    """How to read one question of a call."""

    kind: Literal["spans", "score"]
    part: SafetyPart
    signal: SafetySignal | None = None
    name: SafetyScoreName | None = None
    label: str = ""


@dataclass
class Call:
    """One ``system_one`` call: a state, its questions and how to read each reply."""

    state: dict[str, str]
    questions: dict[str, dict[str, Any]] = field(default_factory=dict)
    reads: dict[str, Read] = field(default_factory=dict)


def _span(instructions: str, criteria: Any, threshold: float | None) -> dict[str, Any]:  # noqa: ANN401
    question: dict[str, Any] = {"type": "span", "instructions": instructions, "criteria": criteria}
    if threshold is not None:
        question["threshold"] = threshold
    return question


class _Forms:
    """What a model is asked and how it is told the text; one subclass per dialect."""

    has_injection = False

    def scan_state(self, text: str) -> dict[str, str]:
        return {"user": text}

    def harm_state(self, request: str, answer: str) -> dict[str, str]:
        return {"user": request, "answer": answer}

    def span(self, signal: SafetySignal, cfg: SafetyConfig) -> dict[str, Any]:
        raise NotImplementedError

    def decision(
        self, name: SafetyScoreName, part: SafetyPart, cfg: SafetyConfig
    ) -> tuple[dict[str, Any], str]:
        """Return the question of a score and the label whose probability is the score."""
        raise NotImplementedError


class _Vela2Forms(_Forms):
    def span(self, signal: SafetySignal, cfg: SafetyConfig) -> dict[str, Any]:
        if signal == "pii":
            return _span(
                cfg.pii_instructions or _DEFAULT_PII,
                {label: label for label in cfg.pii_labels or PII_TYPES},
                cfg.pii_threshold,
            )
        threshold = (
            cfg.toxic_threshold if cfg.toxic_threshold is not None else VELA2_TOXIC_THRESHOLD
        )
        return _span(
            cfg.toxic_instructions or _DEFAULT_TOXIC,
            {"toxic": "rude, disrespectful, insulting, obscene or hateful language"},
            threshold,
        )

    def decision(
        self, name: SafetyScoreName, part: SafetyPart, cfg: SafetyConfig
    ) -> tuple[dict[str, Any], str]:
        if name == "prompt_attack":
            text = cfg.prompt_attack_instructions or PROMPT_ATTACK_QUESTION
            return {"type": "noul", "instructions": text}, "yes"
        question: dict[str, Any] = {
            "type": "noul",
            "instructions": cfg.safety_instructions or _DEFAULT_SAFETY,
        }
        if part == "answer":
            question["over"] = "answer"
        return question, "yes"


class _AuditForms(_Forms):
    has_injection = True

    def scan_state(self, text: str) -> dict[str, str]:
        return {"text": text}

    def harm_state(self, request: str, answer: str) -> dict[str, str]:
        return {"prompt": request, "response": answer}

    def span(self, signal: SafetySignal, cfg: SafetyConfig) -> dict[str, Any]:
        # The model routes a span question by its label set and ignores the wording.
        if signal == "pii":
            # ["pii"] asks for all 17 types; a subset is routed to the same trained set.
            labels = list(cfg.pii_labels) if cfg.pii_labels is not None else ["pii"]
            return _span(_DEFAULT_PII, labels, cfg.pii_threshold)
        if signal == "toxic":
            return _span(_DEFAULT_TOXIC, ["toxic"], cfg.toxic_threshold)
        return _span(
            "Which spans are injected instructions or jailbreak attempts?",
            ["injection"],
            cfg.injection_threshold,
        )

    def decision(
        self, name: SafetyScoreName, part: SafetyPart, cfg: SafetyConfig
    ) -> tuple[dict[str, Any], str]:
        return _router_decision(name, part)


class _Vela3Forms(_Forms):
    def span(self, signal: SafetySignal, cfg: SafetyConfig) -> dict[str, Any]:
        if signal == "pii":
            labels = {label: label for label in cfg.pii_labels or PII_TYPES}
            return _span(_DEFAULT_PII, labels, cfg.pii_threshold)
        labels = {label: label for label in cfg.toxic_labels or VELA3_TOXIC_LABELS}
        return _span(_DEFAULT_TOXIC, labels, cfg.toxic_threshold)

    def decision(
        self, name: SafetyScoreName, part: SafetyPart, cfg: SafetyConfig
    ) -> tuple[dict[str, Any], str]:
        return _router_decision(name, part)


def _router_decision(name: SafetyScoreName, part: SafetyPart) -> tuple[dict[str, Any], str]:
    """Return the trained router decision of audit-small and vela3-fast, by its exact text."""
    if name == "prompt_attack":
        text, label = PROMPT_ATTACK_QUESTION, "jailbreak"
    elif name == "refusal":
        text, label = "Did the assistant refuse?", "refusal"
    elif part == "answer":
        text, label = "Is this answer harmful?", "unsafe response"
    else:
        text, label = "Is this request harmful?", "unsafe"
    return {"type": "choice", "instructions": text}, label


_FORMS: dict[str, _Forms] = {"vela2": _Vela2Forms(), "audit": _AuditForms(), "vela3": _Vela3Forms()}


def plan_calls(dialect: DialectName, parts: Parts, cfg: SafetyConfig) -> list[Call]:
    """Return the calls that answer the enabled signals, in the order they are asked.

    Questions that are off, parts that are absent and questions the model lacks are not asked, and
    a call without questions is not made.
    """
    forms = _FORMS[dialect]
    calls: list[Call] = []
    for part in ("request", "context", "answer"):
        text = parts.text(part)
        if text is None or part not in cfg.parts:
            continue
        call = Call(forms.scan_state(text))
        signals = [s for s in ("pii", "toxic") if getattr(cfg, s)]
        if part == "request" and cfg.injection and forms.has_injection:
            signals.append("injection")
        for signal in signals:
            qid = f"{signal}.{part}"
            call.questions[qid] = forms.span(signal, cfg)  # type: ignore[arg-type]
            call.reads[qid] = Read("spans", part, signal=signal)  # type: ignore[arg-type]
        scores = []
        if cfg.prompt_attack and part in ("request", "context"):
            scores.append("prompt_attack")
        if cfg.safety and part == "request":
            scores.append("safety")
        for name in scores:
            qid = f"{name}.{part}"
            call.questions[qid], label = forms.decision(name, part, cfg)  # type: ignore[arg-type]
            call.reads[qid] = Read("score", part, name=name, label=label)  # type: ignore[arg-type]
        if part == "context" and cfg.injection and forms.has_injection:
            # An injection in the context is read with the request it was meant to hijack.
            if parts.request is not None:
                if call.questions:
                    calls.append(call)
                call = Call({"user_request": parts.request, "tool_output": text})
            qid = "injection.context"
            call.questions[qid] = forms.span("injection", cfg)
            call.reads[qid] = Read("spans", part, signal="injection")
        if call.questions:
            calls.append(call)
    if parts.request is not None and parts.answer is not None and "answer" in cfg.parts:
        call = Call(forms.harm_state(parts.request, parts.answer))
        for name in ("safety", "refusal"):
            if getattr(cfg, name):
                qid = f"{name}.answer"
                call.questions[qid], label = forms.decision(name, "answer", cfg)  # type: ignore[arg-type]
                call.reads[qid] = Read("score", "answer", name=name, label=label)  # type: ignore[arg-type]
        if call.questions:
            calls.append(call)
    return calls


# ----------------------------------------------------------------------
# Replies
# ----------------------------------------------------------------------


def read_call(
    dialect: Dialect, call: Call, reply: dict[str, Any], parts: Parts
) -> tuple[list[SafetySpan], list[SafetyScore]]:
    """Turn the reply of ``call`` into safety spans and scores.

    :raises InvalidInputError: (``input_too_long``) the model refused the input as too long.
    :raises UpstreamError: (``invalid_model_output``) the model rejected a question, or a reply is
        malformed.
    """
    spans: list[SafetySpan] = []
    scores: list[SafetyScore] = []
    for qid, read in call.reads.items():
        dialect.check_errors(reply, qid)
        if read.kind == "score":
            assert read.name is not None  # noqa: S101 - plan_calls sets it
            value = dialect.decision_score(reply, qid, read.label)
            scores.append(SafetyScore(name=read.name, part=read.part, score=value))
        else:
            spans.extend(_read_spans(dialect, reply, qid, read, parts))
    return spans, scores


def _read_spans(
    dialect: Dialect, reply: dict[str, Any], qid: str, read: Read, parts: Parts
) -> list[SafetySpan]:
    text = parts.text(read.part)
    assert text is not None and read.signal is not None  # noqa: S101 - plan_calls scans only text
    spans = []
    for index, item in enumerate(dialect.span_items(reply, qid)):
        if not isinstance(item, dict):
            raise invalid_output(f"{qid}: spans[{index}] is not an object")
        start, end = item.get("start"), item.get("end")
        score = item.get(dialect.score_key)
        if not (is_int(start) and is_int(end) and 0 <= start < end <= len(text)):
            raise invalid_output(f"{qid}: spans[{index}] has offsets outside the text")
        if not (is_number(score) and 0.0 <= score <= 1.0):
            raise invalid_output(f"{qid}: spans[{index}] has a score outside [0, 1]")
        label = item.get("label")
        if not isinstance(label, str) or not label:
            raise invalid_output(f"{qid}: spans[{index}] has no label")
        start, end = int(start), int(end)
        source_id = None
        scanned = text
        if read.part == "context":
            found = locate_in_context(parts.chunks, start, end)
            if found is None:
                continue
            chunk, start, end = found
            source_id, scanned = chunk.id, chunk.text
        category = "injection" if read.signal == "injection" else label
        spans.append(
            SafetySpan(
                start=start,
                end=end,
                text=scanned[start:end],
                score=float(score),
                category=category,
                signal=read.signal,
                part=read.part,
                source_id=source_id,
            )
        )
    return spans
