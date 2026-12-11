"""Request and result types shared by the detectors.

All models are frozen and hide the input in validation errors, so a validation error never
contains customer text (sources, question, answer or prompt).
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt, model_validator

from lettucedetect.detectors.errors import LettuceDetectError

Triplet = list[str]
"""A (subject, predicate, object) triplet produced by the RAG fact checker."""


class ResultWarning(BaseModel):
    """A note that a result is correct but degraded.

    :param code: stable snake_case identifier, for example ``input_truncated``.
    :param message: optional human-readable text without customer text.
    """

    model_config = ConfigDict(frozen=True, hide_input_in_errors=True)

    code: str = Field(min_length=1)
    message: str | None = None


class Chunk(BaseModel):
    """A piece of source text with an id.

    :param id: non-empty identifier of the source.
    :param text: the source text.
    :param metadata: free-form data about the source.
    :param source_start: position of the chunk in its source document, if known.
    :param source_end: end position of the chunk in its source document, if known.
    """

    model_config = ConfigDict(frozen=True, hide_input_in_errors=True)

    id: str = Field(min_length=1)
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    source_start: int | None = Field(default=None, ge=0)
    source_end: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _validate_source_offsets_in_order(self) -> Chunk:
        if (
            self.source_start is not None
            and self.source_end is not None
            and self.source_end < self.source_start
        ):
            raise ValueError("source_end must not precede source_start")
        return self


class Span(BaseModel):
    """A part of a text, given by offsets in Unicode code points.

    :param start: first code point, inclusive.
    :param end: last code point, exclusive.
    :param text: the text between ``start`` and ``end``.
    :param score: score in [0, 1].
    """

    model_config = ConfigDict(frozen=True, hide_input_in_errors=True)

    start: int = Field(ge=0)
    end: int
    text: str
    score: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_text_fits_offsets(self) -> Span:
        if self.end <= self.start:
            raise ValueError("end must be greater than start")
        if len(self.text) != self.end - self.start:
            raise ValueError("text must be exactly as long as the span from start to end")
        return self


class _LabelledSpan(Span):
    """The fields a hallucination span and a safety span share.

    :param category: the label of the span, ``None`` when not produced.
    :param subcategory: taxonomy subcategory, ``None`` when not produced.
    :param reasoning: the model's explanation, ``None`` when not produced.
    """

    category: str | None = None
    subcategory: str | None = None
    reasoning: str | None = None


class DetectedSpan(_LabelledSpan):
    """A hallucinated span of the answer.

    ``kind`` is ``"hallucination"`` and cannot be anything else, so it tells this type from a
    :class:`SafetySpan` (``"safety"``) in ``Detection.spans``. A ``SafetySpan`` is not a
    ``DetectedSpan``: branch on ``kind``, not on ``isinstance``.

    :param kind: ``"hallucination"``.
    :param category: taxonomy category, ``None`` when not produced.
    :param subcategory: taxonomy subcategory, ``None`` when not produced.
    :param reasoning: the model's explanation, ``None`` when not produced.
    """

    kind: Literal["hallucination"] = "hallucination"


SafetySignal = Literal["pii", "toxic", "hazard", "injection"]
"""The span-level safety signals: personal data, toxic text, hazard categories, injected prompts."""

SafetyScoreName = Literal["prompt_attack", "safety", "refusal"]
"""The request-level safety scores."""

SafetyPart = Literal["request", "context", "answer"]
"""The part of a request a safety span or score belongs to."""


class SafetySpan(_LabelledSpan):
    """A span of safety-relevant text in the request, the context or the answer.

    ``start`` and ``end`` are relative to the text of ``part`` (for ``"context"``, to the chunk
    named by ``source_id``) and ``text`` is that text between them. A span that crosses a part
    boundary is clipped to the part where it starts. Spans of different signals may overlap.

    :param signal: which signal found it.
    :param part: where it is.
    :param source_id: the id of the chunk, set when ``part`` is ``"context"``.
    :param category: the specific label: a PII type, the toxic label, the hazard category or
        ``"injection"``.
    """

    kind: Literal["safety"] = "safety"
    signal: SafetySignal
    part: SafetyPart
    source_id: str | None = None


class SafetyScore(BaseModel):
    """A request-level safety score of one part.

    :param name: ``"prompt_attack"`` (an injection or jailbreak attempt), ``"safety"`` (harmful
        content) or ``"refusal"`` (the answer is a refusal).
    :param part: the part that was scored; the context is scored as one part.
    :param score: probability in [0, 1].
    """

    model_config = ConfigDict(frozen=True, hide_input_in_errors=True)

    kind: Literal["safety"] = "safety"
    name: SafetyScoreName
    part: SafetyPart
    score: float = Field(ge=0.0, le=1.0)


class TokenScore(BaseModel):
    """The score of one answer token.

    :param token: the token text.
    :param start: first code point of the token in the answer, inclusive.
    :param end: last code point of the token in the answer, exclusive.
    :param score: probability that the token is hallucinated.
    :param flagged: whether the detector marks the token as hallucinated.
    """

    model_config = ConfigDict(frozen=True, hide_input_in_errors=True)

    token: str
    start: int = Field(ge=0)
    end: int
    score: float = Field(ge=0.0, le=1.0)
    flagged: bool

    @model_validator(mode="after")
    def _validate_offsets_in_order(self) -> TokenScore:
        if self.end <= self.start:
            raise ValueError("end must be greater than start")
        return self


class Usage(BaseModel):
    """What one model or service did during a call.

    :param model_id: id of the model, ``None`` for work without a model.
    :param model_version: version of the model, ``None`` when unknown.
    :param units: counts of work done, for example ``{"input_tokens": 3410}``.
    """

    # Older pydantic 2 releases reserve the "model_" prefix for their own methods.
    model_config = ConfigDict(frozen=True, hide_input_in_errors=True, protected_namespaces=())

    model_id: str | None
    model_version: str | None
    units: dict[str, NonNegativeInt]


class Triplets(BaseModel):
    """The triplets the RAG fact checker worked with.

    :param answer: triplets of the answer.
    :param context: triplets of the sources.
    :param hallucinated: answer triplets that the sources do not support.
    """

    model_config = ConfigDict(frozen=True, hide_input_in_errors=True)

    answer: list[Triplet] = Field(default_factory=list)
    context: list[Triplet] = Field(default_factory=list)
    hallucinated: list[Triplet] = Field(default_factory=list)


class DetailedResult(BaseModel):
    """The evidence the RAG fact checker produced.

    :param triplets: the answer, context and hallucinated triplets.
    :param fact_check_results: for each answer triplet index, whether the sources support it.
    :param span_triplets: the source triplet of each span, parallel to ``Detection.spans``.
    """

    model_config = ConfigDict(frozen=True, hide_input_in_errors=True)

    kind: Literal["detailed"] = "detailed"
    triplets: Triplets
    fact_check_results: dict[int, bool] = Field(default_factory=dict)
    span_triplets: list[Triplet | None] = Field(default_factory=list)


class SourcesInput(BaseModel):
    """A request made of sources and an answer.

    :param sources: the sources the answer is checked against.
    :param answer: the answer to check.
    :param question: the question the answer responds to, ``None`` for summarisation.
    """

    model_config = ConfigDict(frozen=True, hide_input_in_errors=True)

    kind: Literal["sources"] = "sources"
    sources: list[Chunk]
    answer: str
    question: str | None = None


class PromptInput(BaseModel):
    """A request made of a full prompt and an answer.

    :param prompt: the full prompt the answer responds to.
    :param answer: the answer to check.
    """

    model_config = ConfigDict(frozen=True, hide_input_in_errors=True)

    kind: Literal["prompt"] = "prompt"
    prompt: str
    answer: str


DetectRequest = Annotated[SourcesInput | PromptInput, Field(discriminator="kind")]
"""A request to a detector, discriminated on ``kind``."""


class Detection(BaseModel):
    """The result of one detector call.

    :param spans: the hallucinated spans of the answer, then the safety spans (``kind``).
    :param safety_scores: request-level safety scores; a missing entry was not computed.
    :param tokens: token scores, ``None`` unless requested.
    :param detail: fact checker evidence, ``None`` unless requested.
    :param usage: what each model that took part did.
    :param warnings: notes that the result is degraded.
    """

    model_config = ConfigDict(frozen=True, hide_input_in_errors=True)

    spans: list[Annotated[DetectedSpan | SafetySpan, Field(discriminator="kind")]] = Field(
        default_factory=list
    )
    safety_scores: list[SafetyScore] = Field(default_factory=list)
    tokens: list[TokenScore] | None = None
    detail: DetailedResult | None = None
    usage: list[Usage] = Field(default_factory=list)
    warnings: list[ResultWarning] = Field(default_factory=list)

    @property
    def hallucination_spans(self) -> list[DetectedSpan]:
        """The hallucinated spans of the answer, in the order of ``spans``."""
        return [span for span in self.spans if isinstance(span, DetectedSpan)]

    @property
    def safety_spans(self) -> list[SafetySpan]:
        """The safety spans, in the order of ``spans``."""
        return [span for span in self.spans if isinstance(span, SafetySpan)]


class BatchResult(BaseModel):
    """The outcome of one request of a batch: its detection, or the error it raised.

    Exactly one of the two fields is set.

    :param detection: the result, ``None`` when the request failed.
    :param error: the error the request raised, ``None`` when it succeeded.
    """

    model_config = ConfigDict(frozen=True, hide_input_in_errors=True, arbitrary_types_allowed=True)

    detection: Detection | None = None
    error: LettuceDetectError | None = None

    @model_validator(mode="after")
    def _validate_exactly_one_is_set(self) -> BatchResult:
        if (self.detection is None) == (self.error is None):
            raise ValueError("exactly one of detection and error must be set")
        return self

    @property
    def ok(self) -> bool:
        """Whether the request succeeded."""
        return self.error is None

    def get_or_raise(self) -> Detection:
        """Return the detection, or raise the error the request failed with.

        :returns: the detection of a request that succeeded.
        :raises LettuceDetectError: the stored error of a request that failed.
        """
        if self.error is not None:
            raise self.error
        assert self.detection is not None  # noqa: S101 - the validator allows no other case
        return self.detection
