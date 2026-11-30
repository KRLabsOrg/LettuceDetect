"""Pytest tests for the LLM client abstraction and LLMDetector backend wiring.

These tests never touch the network or require API keys. The OpenAI and Bedrock
backends are exercised by injecting fakes (or by monkeypatching the underlying
SDK client), and ``LLMDetector`` is exercised by injecting a fake
:class:`LLMClient`. ``boto3`` is an optional dependency that may be absent, so
Bedrock construction paths are guarded / faked rather than importing it.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import types

import httpx
import openai
import pytest

from lettucedetect.datasets.taxonomy import CATEGORY_DEFINITIONS
from lettucedetect.detectors.errors import ConfigurationError, UpstreamError
from lettucedetect.detectors.llm import LLMDetector
from lettucedetect.detectors.llm_client import (
    BedrockClient,
    LLMClient,
    OpenAIClient,
    build_hallucination_schema,
    build_verification_schema,
    make_llm_client,
)

pytestmark = pytest.mark.filterwarnings(
    "ignore::lettucedetect.detectors._deprecation.LettuceDetectDeprecationWarning"
)

PLAIN_SCHEMA = build_hallucination_schema()


class FakeClient(LLMClient):
    """An :class:`LLMClient` that returns a canned response and records calls."""

    def __init__(self, response: str = '{"hallucination_list": []}') -> None:
        """Store the canned response and prepare a call log."""
        self.response = response
        self.calls: list[dict] = []

    def complete(
        self,
        system: str,
        user: str,
        model: str,
        temperature: float,
        schema: dict,
    ) -> str:
        """Record the call arguments and return the canned response."""
        self.calls.append(
            {
                "system": system,
                "user": user,
                "model": model,
                "temperature": temperature,
                "schema": schema,
            }
        )
        return self.response


@pytest.fixture
def cache_file(tmp_path):
    """Return a temporary cache file path so tests never pollute the repo cache dir."""
    return str(tmp_path / "cache.json")


def make_detector(client: LLMClient, cache_file: str, **kwargs) -> LLMDetector:
    """Build an LLMDetector with an injected client and a temp cache."""
    return LLMDetector(client=client, cache_file=cache_file, **kwargs)


class TestMakeLLMClient:
    """Tests for the ``make_llm_client`` factory."""

    def test_returns_openai_client_for_openai(self):
        """Provider 'openai' yields an OpenAIClient."""
        client = make_llm_client("openai")
        assert isinstance(client, OpenAIClient)

    def test_returns_bedrock_client_for_bedrock(self, monkeypatch):
        """``make_llm_client('bedrock')`` returns a BedrockClient.

        boto3 may be absent, so inject a fake ``boto3`` module exposing a
        ``client`` factory rather than relying on the real SDK.
        """
        fake_boto3 = types.ModuleType("boto3")
        recorded = {}

        def fake_client(service, **kwargs):
            recorded["service"] = service
            recorded["kwargs"] = kwargs
            return object()

        fake_boto3.client = fake_client
        monkeypatch.setitem(sys.modules, "boto3", fake_boto3)

        client = make_llm_client("bedrock", region_name="us-east-1")
        assert isinstance(client, BedrockClient)
        assert recorded["service"] == "bedrock-runtime"
        assert recorded["kwargs"]["region_name"] == "us-east-1"

    def test_unknown_provider_raises_value_error(self):
        """An unknown provider raises ValueError."""
        with pytest.raises(ValueError):
            make_llm_client("anthropic")


class TestBuildHallucinationSchema:
    """Tests for the response-schema builder."""

    def test_plain_schema_lists_strings(self):
        """Without options the hallucination list holds plain strings."""
        schema = build_hallucination_schema()
        assert schema["properties"]["hallucination_list"]["items"]["type"] == "string"

    def test_reasoning_schema_orders_reasoning_before_confidence_and_verdict(self):
        """include_reasoning generates reasoning first, then confidence, then the verdict."""
        items = build_hallucination_schema(include_reasoning=True)["properties"][
            "hallucination_list"
        ]["items"]
        assert items["required"] == ["text", "reasoning", "confidence", "is_hallucination"]
        assert items["properties"]["is_hallucination"]["type"] == "boolean"

    def test_reasoning_schema_adds_top_level_analysis_first(self):
        """include_reasoning opens the response with an analysis scratchpad."""
        schema = build_hallucination_schema(include_reasoning=True)
        assert schema["required"] == ["analysis", "hallucination_list"]
        assert schema["properties"]["analysis"]["type"] == "string"

    def test_non_reasoning_schemas_have_no_analysis(self):
        """The plain and taxonomy-only schemas keep a single top-level key and no verdict."""
        assert build_hallucination_schema()["required"] == ["hallucination_list"]
        taxonomy = build_hallucination_schema(categories=["a", "b"])
        assert taxonomy["required"] == ["hallucination_list"]
        assert taxonomy["properties"]["hallucination_list"]["items"]["required"] == [
            "text",
            "category",
        ]

    def test_build_verification_schema_shape(self):
        """The verification schema judges each candidate with reasoning before a boolean verdict."""
        schema = build_verification_schema()
        assert schema["required"] == ["verifications"]
        items = schema["properties"]["verifications"]["items"]
        assert items["required"] == ["text", "reasoning", "is_hallucination"]
        assert items["properties"]["is_hallucination"]["type"] == "boolean"

    def test_categories_become_an_enum(self):
        """Passing categories adds a category field constrained to those values."""
        items = build_hallucination_schema(categories=["a", "b"])["properties"][
            "hallucination_list"
        ]["items"]
        assert items["required"] == ["text", "category"]
        assert items["properties"]["category"]["enum"] == ["a", "b"]


class TestLLMDetectorWithInjectedClient:
    """Tests for LLMDetector routing through an injected LLMClient."""

    def test_predict_spans_returns_character_offsets(self, cache_file):
        """predict() maps the hallucination list to character-offset spans."""
        answer = "The capital of France is Paris and it is sunny."
        client = FakeClient('{"hallucination_list": ["Paris"]}')
        detector = make_detector(client, cache_file)

        spans = detector.predict(
            context=["France is a country in Europe."],
            answer=answer,
            question="What is the capital of France?",
            output_format="spans",
        )

        assert spans == [
            {
                "start": answer.index("Paris"),
                "end": answer.index("Paris") + len("Paris"),
                "text": "Paris",
                "confidence": 1.0,
            }
        ]

    def test_client_receives_expected_model_temperature_and_schema(self, cache_file):
        """The client receives the configured model, temperature, and shared schema."""
        client = FakeClient('{"hallucination_list": []}')
        detector = make_detector(client, cache_file, model="my-model", temperature=0.7)

        detector.predict(["ctx"], "an answer", "a question", output_format="spans")

        assert len(client.calls) == 1
        call = client.calls[0]
        assert call["model"] == "my-model"
        assert call["temperature"] == 0.7
        assert call["schema"] == PLAIN_SCHEMA
        assert "hallucination_list" in call["schema"]["properties"]
        assert call["schema"]["required"] == ["hallucination_list"]

    def test_predict_prompt_routes_through_client(self, cache_file):
        """predict_prompt() routes through the client and returns spans."""
        answer = "Lisbon is the capital of Spain."
        client = FakeClient('{"hallucination_list": ["Spain"]}')
        detector = make_detector(client, cache_file)

        spans = detector.predict_prompt("some prompt", answer, output_format="spans")

        assert len(client.calls) == 1
        assert spans == [
            {
                "start": answer.index("Spain"),
                "end": answer.index("Spain") + len("Spain"),
                "text": "Spain",
                "confidence": 1.0,
            }
        ]

    def test_predict_prompt_batch_returns_one_result_per_input(self, cache_file):
        """predict_prompt_batch() returns one span list per input pair."""
        client = FakeClient('{"hallucination_list": ["X"]}')
        detector = make_detector(client, cache_file)

        prompts = ["prompt one", "prompt two", "prompt three"]
        answers = ["answer X here", "no match", "trailing X"]

        results = detector.predict_prompt_batch(prompts, answers, output_format="spans")

        assert len(results) == 3
        assert all(isinstance(r, list) for r in results)
        # First answer contains "X", second does not.
        assert results[0] == [{"start": 7, "end": 8, "text": "X", "confidence": 1.0}]
        assert results[1] == []
        assert client.calls and len(client.calls) == 3

    def test_caching_invokes_client_only_once(self, cache_file):
        """Repeated identical predictions hit the cache and call the client once."""
        client = FakeClient('{"hallucination_list": ["Paris"]}')
        detector = make_detector(client, cache_file)

        first = detector.predict(["ctx"], "Paris is here", "q?", output_format="spans")
        second = detector.predict(["ctx"], "Paris is here", "q?", output_format="spans")

        assert first == second
        assert len(client.calls) == 1

    def test_invalid_output_format_raises_value_error(self, cache_file):
        """predict() rejects an unsupported output format."""
        client = FakeClient()
        detector = make_detector(client, cache_file)

        with pytest.raises(ValueError):
            detector.predict(["ctx"], "answer", "q?", output_format="bogus")

    def test_invalid_output_format_predict_prompt_raises(self, cache_file):
        """predict_prompt() rejects an unsupported output format."""
        client = FakeClient()
        detector = make_detector(client, cache_file)

        with pytest.raises(ValueError):
            detector.predict_prompt("prompt", "answer", output_format="bogus")

    def test_invalid_output_format_predict_prompt_batch_raises(self, cache_file):
        """predict_prompt_batch() rejects an unsupported output format."""
        client = FakeClient()
        detector = make_detector(client, cache_file)

        with pytest.raises(ValueError):
            detector.predict_prompt_batch(["p"], ["a"], output_format="bogus")

    def test_empty_client_output_raises_unparseable_response(self, cache_file):
        """An empty client response raises instead of reading as no hallucination."""
        client = FakeClient("")
        detector = make_detector(client, cache_file)

        with pytest.raises(UpstreamError) as exc:
            detector.predict(["ctx"], "answer", "q?", output_format="spans")
        assert exc.value.code == "unparseable_response"

    def test_non_json_client_output_raises_unparseable_response(self, cache_file):
        """A non-JSON client response raises instead of reading as no hallucination."""
        client = FakeClient("not valid json at all")
        detector = make_detector(client, cache_file)

        with pytest.raises(UpstreamError) as exc:
            detector.predict(["ctx"], "answer", "q?", output_format="spans")
        assert exc.value.code == "unparseable_response"

    def test_include_reasoning_returns_confidence_and_reasoning_in_spans(self, cache_file):
        """With include_reasoning=True, spans carry the LLM's confidence and reasoning."""
        answer = "The capital of France is Paris and it is sunny."
        response = json.dumps(
            {
                "hallucination_list": [
                    {
                        "text": "it is sunny",
                        "confidence": 0.85,
                        "reasoning": "The source says nothing about the weather.",
                    }
                ]
            }
        )
        client = FakeClient(response)
        detector = make_detector(client, cache_file, include_reasoning=True)

        spans = detector.predict(
            context=["France is a country in Europe."],
            answer=answer,
            question="What is the capital of France?",
            output_format="spans",
        )

        assert spans == [
            {
                "start": answer.index("it is sunny"),
                "end": answer.index("it is sunny") + len("it is sunny"),
                "text": "it is sunny",
                "confidence": 0.85,
                "reasoning": "The source says nothing about the weather.",
            }
        ]

    def test_include_reasoning_sends_reasoning_schema_and_prompt(self, cache_file):
        """include_reasoning=True switches the schema and the prompt's format instructions."""
        client = FakeClient('{"hallucination_list": []}')
        detector = make_detector(client, cache_file, include_reasoning=True)

        detector.predict(["ctx"], "an answer", "a question", output_format="spans")

        call = client.calls[0]
        assert call["schema"] == build_hallucination_schema(include_reasoning=True)
        assert '"confidence"' in call["user"]
        assert '"reasoning"' in call["user"]

    def test_include_reasoning_off_keeps_plain_schema_and_spans(self, cache_file):
        """The default keeps the plain string-list schema and spans without extra keys."""
        answer = "Paris is sunny."
        client = FakeClient('{"hallucination_list": ["sunny"]}')
        detector = make_detector(client, cache_file)

        spans = detector.predict(["ctx"], answer, "q?", output_format="spans")

        assert client.calls[0]["schema"] == PLAIN_SCHEMA
        assert spans == [{"start": 9, "end": 14, "text": "sunny", "confidence": 1.0}]

    def test_include_taxonomy_returns_category_and_subcategory_in_spans(self, cache_file):
        """With include_taxonomy=True, spans carry category and subcategory."""
        answer = "The capital of France is Paris and it is sunny."
        response = json.dumps(
            {
                "hallucination_list": [
                    {
                        "text": "it is sunny",
                        "category": "unsupported_addition",
                        "subcategory": "entity",
                    }
                ]
            }
        )
        client = FakeClient(response)
        detector = make_detector(client, cache_file, include_taxonomy=True)

        spans = detector.predict(
            context=["France is a country in Europe."],
            answer=answer,
            question="What is the capital of France?",
            output_format="spans",
        )

        assert spans == [
            {
                "start": answer.index("it is sunny"),
                "end": answer.index("it is sunny") + len("it is sunny"),
                "text": "it is sunny",
                "confidence": 1.0,
                "category": "unsupported_addition",
                "subcategory": "entity",
            }
        ]

    def test_include_taxonomy_sends_category_schema_and_prompt(self, cache_file):
        """include_taxonomy=True adds a category enum to the schema and prompt instructions."""
        client = FakeClient('{"hallucination_list": []}')
        detector = make_detector(client, cache_file, include_taxonomy=True)

        detector.predict(["ctx"], "an answer", "a question", output_format="spans")

        call = client.calls[0]
        category = call["schema"]["properties"]["hallucination_list"]["items"]["properties"][
            "category"
        ]
        assert category["enum"] == list(CATEGORY_DEFINITIONS)
        assert '"category"' in call["user"]
        for name, definition in CATEGORY_DEFINITIONS.items():
            assert name in call["user"]
            assert definition in call["user"]
        assert '"confidence"' not in call["user"]

    def test_include_taxonomy_accepts_custom_categories(self, cache_file):
        """A list of category names replaces the unified taxonomy in schema and prompt."""
        client = FakeClient('{"hallucination_list": []}')
        detector = make_detector(client, cache_file, include_taxonomy=["minor", "major"])

        detector.predict(["ctx"], "an answer", "a question", output_format="spans")

        call = client.calls[0]
        category = call["schema"]["properties"]["hallucination_list"]["items"]["properties"][
            "category"
        ]
        assert category["enum"] == ["minor", "major"]
        assert '"minor"' in call["user"]
        assert '"major"' in call["user"]
        for name in CATEGORY_DEFINITIONS:
            assert name not in call["user"]

    def test_include_taxonomy_with_reasoning_combines_all_fields(self, cache_file):
        """Both flags together yield spans with confidence, reasoning, and category."""
        answer = "Lisbon is the capital of Spain."
        response = json.dumps(
            {
                "hallucination_list": [
                    {
                        "text": "Spain",
                        "confidence": 0.9,
                        "reasoning": "The source says Lisbon is in Portugal.",
                        "category": "contradiction",
                        "subcategory": "entity",
                    }
                ]
            }
        )
        client = FakeClient(response)
        detector = make_detector(client, cache_file, include_reasoning=True, include_taxonomy=True)

        spans = detector.predict(["ctx"], answer, "q?", output_format="spans")

        assert spans == [
            {
                "start": answer.index("Spain"),
                "end": answer.index("Spain") + len("Spain"),
                "text": "Spain",
                "confidence": 0.9,
                "reasoning": "The source says Lisbon is in Portugal.",
                "category": "contradiction",
                "subcategory": "entity",
            }
        ]
        items = client.calls[0]["schema"]["properties"]["hallucination_list"]["items"]
        assert items["required"] == [
            "text",
            "reasoning",
            "category",
            "subcategory",
            "confidence",
            "is_hallucination",
        ]

    def test_missing_key_in_client_output_raises_unparseable_response(self, cache_file):
        """A response missing the expected key raises instead of reading as no hallucination."""
        client = FakeClient('{"something_else": []}')
        detector = make_detector(client, cache_file)

        with pytest.raises(UpstreamError) as exc:
            detector.predict(["ctx"], "answer", "q?", output_format="spans")
        assert exc.value.code == "unparseable_response"


def _reasoning_response(items: list[dict]) -> str:
    """Wrap reasoning-mode span objects in a full response payload."""
    return json.dumps({"analysis": "...", "hallucination_list": items})


class TestVerdictAndConfidenceFiltering:
    """Tests for the self-verdict and ``min_confidence`` filters in ``_to_spans``."""

    def test_self_rejected_span_is_dropped(self, cache_file):
        """A span the model marks is_hallucination=false is removed; a true one is kept."""
        answer = "Alpha and Beta are claims."
        response = _reasoning_response(
            [
                {"text": "Alpha", "reasoning": "r", "confidence": 0.9, "is_hallucination": True},
                {
                    "text": "Beta",
                    "reasoning": "actually supported",
                    "confidence": 0.9,
                    "is_hallucination": False,
                },
            ]
        )
        detector = make_detector(FakeClient(response), cache_file, include_reasoning=True)

        spans = detector.predict(["ctx"], answer, "q?", output_format="spans")

        assert [s["text"] for s in spans] == ["Alpha"]
        assert "is_hallucination" not in spans[0]

    def test_missing_verdict_is_kept(self, cache_file):
        """A span without an is_hallucination key is kept (back-compatible)."""
        answer = "Alpha is a claim."
        response = _reasoning_response([{"text": "Alpha", "reasoning": "r", "confidence": 0.9}])
        detector = make_detector(FakeClient(response), cache_file, include_reasoning=True)

        spans = detector.predict(["ctx"], answer, "q?", output_format="spans")

        assert [s["text"] for s in spans] == ["Alpha"]

    def test_min_confidence_filters_low_confidence_spans(self, cache_file):
        """Spans scored below min_confidence are dropped; those at or above are kept."""
        answer = "Alpha and Beta are claims."
        response = _reasoning_response(
            [
                {"text": "Alpha", "reasoning": "r", "confidence": 0.9, "is_hallucination": True},
                {"text": "Beta", "reasoning": "r", "confidence": 0.5, "is_hallucination": True},
            ]
        )
        detector = make_detector(
            FakeClient(response), cache_file, include_reasoning=True, min_confidence=0.7
        )

        spans = detector.predict(["ctx"], answer, "q?", output_format="spans")

        assert [s["text"] for s in spans] == ["Alpha"]


class RoutingClient(LLMClient):
    """A fake client returning a detection or verification response based on the schema."""

    def __init__(self, detect_response: str, verify_response: str) -> None:
        """Store both canned responses and prepare a call log."""
        self.detect_response = detect_response
        self.verify_response = verify_response
        self.calls: list[dict] = []

    def complete(self, system, user, model, temperature, schema):
        """Route on the schema: verification schema → verify response, else detection."""
        self.calls.append({"schema": schema, "user": user})
        if "verifications" in schema.get("properties", {}):
            return self.verify_response
        return self.detect_response


class TestVerificationPass:
    """Tests for the optional second-opinion verification pass (``verify=True``)."""

    def test_verify_drops_unconfirmed_spans(self, cache_file):
        """The verifier's is_hallucination=false verdict removes the corresponding span."""
        answer = "Alpha and Beta are claims."
        detect = '{"hallucination_list": ["Alpha", "Beta"]}'
        verify = json.dumps(
            {
                "verifications": [
                    {"text": "Alpha", "reasoning": "r", "is_hallucination": True},
                    {"text": "Beta", "reasoning": "supported", "is_hallucination": False},
                ]
            }
        )
        client = RoutingClient(detect, verify)
        detector = make_detector(client, cache_file, verify=True)

        spans = detector.predict(["ctx"], answer, "q?", output_format="spans")

        assert [s["text"] for s in spans] == ["Alpha"]
        assert len(client.calls) == 2

    def test_verify_skipped_when_no_spans(self, cache_file):
        """With no first-pass spans the verifier is never called."""
        client = RoutingClient('{"hallucination_list": []}', '{"verifications": []}')
        detector = make_detector(client, cache_file, verify=True)

        spans = detector.predict(["ctx"], "Alpha and Beta are claims.", "q?", output_format="spans")

        assert spans == []
        assert len(client.calls) == 1

    def test_verify_fail_open_on_unparseable_response(self, cache_file):
        """A malformed verification response keeps the original spans rather than dropping them."""
        answer = "Alpha and Beta are claims."
        client = RoutingClient('{"hallucination_list": ["Alpha", "Beta"]}', "not valid json")
        detector = make_detector(client, cache_file, verify=True)

        spans = detector.predict(["ctx"], answer, "q?", output_format="spans")

        assert sorted(s["text"] for s in spans) == ["Alpha", "Beta"]
        assert len(client.calls) == 2


class _StubMessage:
    """Stub for an OpenAI chat message."""

    def __init__(self, content: str) -> None:
        """Store the message content."""
        self.content = content


class _StubChoice:
    """Stub for an OpenAI choice wrapping a message."""

    def __init__(self, content: str) -> None:
        """Wrap the content in a stub message."""
        self.message = _StubMessage(content)


class _StubResponse:
    """Stub for an OpenAI chat completion response."""

    def __init__(self, content: str) -> None:
        """Wrap the content in a single stub choice."""
        self.choices = [_StubChoice(content)]


class TestOpenAIClientComplete:
    """Tests for OpenAIClient.complete without real network access."""

    def test_complete_returns_message_content_with_strict_schema(self):
        """complete() returns the message content and sends the strict JSON schema."""
        client = OpenAIClient(api_key="test-key")

        captured = {}

        def fake_create(**kwargs):
            captured.update(kwargs)
            return _StubResponse('{"hallucination_list": ["Paris"]}')

        client._client.chat.completions.create = fake_create

        result = client.complete(
            system="sys prompt",
            user="user prompt",
            model="gpt-test",
            temperature=0.3,
            schema=PLAIN_SCHEMA,
        )

        assert result == '{"hallucination_list": ["Paris"]}'
        assert captured["model"] == "gpt-test"
        assert captured["temperature"] == 0.3
        assert captured["messages"] == [
            {"role": "system", "content": "sys prompt"},
            {"role": "user", "content": "user prompt"},
        ]
        response_format = captured["response_format"]
        assert response_format["type"] == "json_schema"
        json_schema = response_format["json_schema"]
        assert json_schema["name"] == "hallucination_detection"
        assert json_schema["strict"] is True
        assert json_schema["schema"] is PLAIN_SCHEMA


def _openai_status_error(
    cls: type, status: int, code: str | None = None, headers: dict[str, str] | None = None
) -> Exception:
    """Build an OpenAI status error as the SDK does, from a response and its body."""
    response = httpx.Response(
        status, headers=headers, request=httpx.Request("POST", "http://test/v1")
    )
    return cls("provider message", response=response, body={"code": code})


_REQUEST = httpx.Request("POST", "http://test/v1")

# (error raised by the SDK, expected class, expected code)
OPENAI_ERRORS = [
    (
        _openai_status_error(openai.AuthenticationError, 401),
        ConfigurationError,
        "authentication_failed",
    ),
    (
        _openai_status_error(openai.RateLimitError, 429, "insufficient_quota"),
        ConfigurationError,
        "quota_exceeded",
    ),
    (
        _openai_status_error(openai.RateLimitError, 429, "rate_limit_exceeded"),
        UpstreamError,
        "upstream_unavailable",
    ),
    (openai.APITimeoutError(request=_REQUEST), UpstreamError, "upstream_unavailable"),
    (openai.APIConnectionError(request=_REQUEST), UpstreamError, "upstream_unavailable"),
    (
        _openai_status_error(openai.InternalServerError, 500),
        UpstreamError,
        "upstream_unavailable",
    ),
    (_openai_status_error(openai.APIStatusError, 408), UpstreamError, "upstream_unavailable"),
    (_openai_status_error(openai.BadRequestError, 400), UpstreamError, "request_rejected"),
    (
        _openai_status_error(openai.BadRequestError, 400, "context_length_exceeded"),
        UpstreamError,
        "request_rejected",
    ),
    (_openai_status_error(openai.PermissionDeniedError, 403), UpstreamError, "request_rejected"),
    (_openai_status_error(openai.NotFoundError, 404), UpstreamError, "request_rejected"),
    (
        _openai_status_error(openai.UnprocessableEntityError, 422),
        UpstreamError,
        "request_rejected",
    ),
    (_openai_status_error(openai.APIStatusError, 418), UpstreamError, "request_rejected"),
    (openai.APIError("provider message", _REQUEST, body=None), UpstreamError, "upstream_error"),
]


class TestOpenAIClientErrors:
    """OpenAIClient.complete turns the SDK's errors into typed errors."""

    @pytest.mark.parametrize(("raised", "expected", "code"), OPENAI_ERRORS)
    def test_sdk_error_is_mapped_and_chained(self, raised, expected, code):
        """Each SDK error class maps to its class and code, with the SDK error as the cause."""
        client = OpenAIClient(api_key="test-key")

        def fake_create(**kwargs):
            raise raised

        client._client.chat.completions.create = fake_create

        with pytest.raises(expected) as exc:
            client.complete("sys", "user", "gpt-test", 0.0, PLAIN_SCHEMA)
        assert type(exc.value) is expected
        assert exc.value.code == code
        assert exc.value.__cause__ is raised
        assert "provider message" not in str(exc.value)
        if expected is UpstreamError:
            assert exc.value.service == "openai"
            assert exc.value.retryable is (code == "upstream_unavailable")

    @pytest.mark.parametrize(
        ("headers", "retry_after"),
        [
            ({"retry-after": "7"}, 7.0),
            ({"retry-after": "1.5"}, 1.5),
            ({"retry-after": "0"}, 0.0),
            ({}, None),
            ({"retry-after": "-5"}, None),
            ({"retry-after": "nan"}, None),
            ({"retry-after": "inf"}, None),
            ({"retry-after": "Wed, 21 Oct 2026 07:28:00 GMT"}, None),
        ],
    )
    def test_rate_limit_carries_a_usable_retry_after_header(self, headers, retry_after):
        """A 429 sets ``retry_after`` from the header when it is a finite, non-negative number."""
        client = OpenAIClient(api_key="test-key")
        raised = _openai_status_error(openai.RateLimitError, 429, headers=headers)

        def fake_create(**kwargs):
            raise raised

        client._client.chat.completions.create = fake_create

        with pytest.raises(UpstreamError) as exc:
            client.complete("sys", "user", "gpt-test", 0.0, PLAIN_SCHEMA)
        assert exc.value.retryable is True
        assert exc.value.retry_after == retry_after

    def test_reply_without_content_raises_empty_response(self):
        """A reply whose content is ``None`` (a refusal) raises ``empty_response``."""
        client = OpenAIClient(api_key="test-key")
        client._client.chat.completions.create = lambda **kwargs: _StubResponse(None)

        with pytest.raises(UpstreamError) as exc:
            client.complete("sys", "user", "gpt-test", 0.0, PLAIN_SCHEMA)
        assert exc.value.code == "empty_response"
        assert exc.value.service == "openai"
        assert exc.value.retryable is False


def _make_bedrock_client_with_fake(fake_runtime) -> BedrockClient:
    """Build a BedrockClient bypassing __init__ (which imports boto3)."""
    client = BedrockClient.__new__(BedrockClient)
    client._client = fake_runtime
    return client


class _FakeBedrockRuntime:
    """Fake bedrock-runtime client recording the converse() call."""

    def __init__(self, response: dict) -> None:
        """Store the canned converse() response."""
        self.response = response
        self.converse_kwargs: dict | None = None

    def converse(self, **kwargs):
        """Record the call kwargs and return the canned response."""
        self.converse_kwargs = kwargs
        return self.response


_BOTOCORE_ERRORS = (
    "BotoCoreError",
    "ClientError",
    "ConnectionError",
    "CredentialRetrievalError",
    "HTTPClientError",
    "NoCredentialsError",
    "PartialCredentialsError",
)


@pytest.fixture
def botocore_exceptions(monkeypatch):
    """Stand in for ``botocore.exceptions``, which ``complete`` imports, when boto3 is absent."""
    if importlib.util.find_spec("botocore") is not None:
        return
    exceptions = types.ModuleType("botocore.exceptions")
    for name in _BOTOCORE_ERRORS:
        setattr(exceptions, name, type(name, (Exception,), {}))
    package = types.ModuleType("botocore")
    package.exceptions = exceptions
    monkeypatch.setitem(sys.modules, "botocore", package)
    monkeypatch.setitem(sys.modules, "botocore.exceptions", exceptions)


@pytest.mark.usefixtures("botocore_exceptions")
class TestBedrockClientComplete:
    """Tests for BedrockClient.complete without real network access."""

    def test_complete_returns_tool_input_as_json(self):
        """complete() serialises the forced tool input to a JSON string."""
        response = {
            "output": {
                "message": {"content": [{"toolUse": {"input": {"hallucination_list": ["X"]}}}]}
            }
        }
        fake = _FakeBedrockRuntime(response)
        client = _make_bedrock_client_with_fake(fake)

        result = client.complete(
            system="sys",
            user="user",
            model="anthropic.claude-3",
            temperature=0.0,
            schema=PLAIN_SCHEMA,
        )

        assert json.loads(result) == {"hallucination_list": ["X"]}
        assert fake.converse_kwargs["modelId"] == "anthropic.claude-3"
        tool_config = fake.converse_kwargs["toolConfig"]
        assert tool_config["toolChoice"] == {"tool": {"name": "record_hallucinations"}}
        assert tool_config["tools"][0]["toolSpec"]["inputSchema"]["json"] is PLAIN_SCHEMA

    def test_complete_with_text_block_before_tool_use(self):
        """complete() finds the toolUse block even after a leading text block."""
        response = {
            "output": {
                "message": {
                    "content": [
                        {"text": "Here you go"},
                        {"toolUse": {"input": {"hallucination_list": ["Y"]}}},
                    ]
                }
            }
        }
        client = _make_bedrock_client_with_fake(_FakeBedrockRuntime(response))

        result = client.complete("s", "u", "m", 0.0, PLAIN_SCHEMA)
        assert json.loads(result) == {"hallucination_list": ["Y"]}

    def test_complete_without_tool_use_raises_empty_response(self):
        """complete() raises UpstreamError (empty_response) when no toolUse block is present."""
        response = {"output": {"message": {"content": [{"text": "no tool call here"}]}}}
        client = _make_bedrock_client_with_fake(_FakeBedrockRuntime(response))

        with pytest.raises(UpstreamError) as exc:
            client.complete("s", "u", "m", 0.0, PLAIN_SCHEMA)
        assert exc.value.code == "empty_response"
        assert "no tool call here" not in str(exc.value)


def _client_error(aws_code: str, status: int):
    """Return a builder of the error botocore raises for an error reply of the service."""
    response = {
        "Error": {"Code": aws_code, "Message": "provider message"},
        "ResponseMetadata": {"HTTPStatusCode": status},
    }
    return lambda aws: aws.ClientError(response, "Converse")


# (builder of the error botocore raises, expected class, expected code)
BEDROCK_ERRORS = [
    (_client_error("ThrottlingException", 429), UpstreamError, "upstream_unavailable"),
    (_client_error("ModelTimeoutException", 408), UpstreamError, "upstream_unavailable"),
    (_client_error("ServiceUnavailableException", 503), UpstreamError, "upstream_unavailable"),
    (
        lambda aws: aws.ReadTimeoutError(endpoint_url="http://test"),
        UpstreamError,
        "upstream_unavailable",
    ),
    (
        lambda aws: aws.ConnectTimeoutError(endpoint_url="http://test"),
        UpstreamError,
        "upstream_unavailable",
    ),
    (
        lambda aws: aws.EndpointConnectionError(endpoint_url="http://test"),
        UpstreamError,
        "upstream_unavailable",
    ),
    (_client_error("ValidationException", 400), UpstreamError, "request_rejected"),
    (_client_error("AccessDeniedException", 403), UpstreamError, "request_rejected"),
    (_client_error("ResourceNotFoundException", 404), UpstreamError, "request_rejected"),
    (
        lambda aws: aws.ParamValidationError(report="provider message"),
        UpstreamError,
        "upstream_error",
    ),
    (
        _client_error("UnrecognizedClientException", 403),
        ConfigurationError,
        "authentication_failed",
    ),
    (_client_error("ExpiredTokenException", 403), ConfigurationError, "authentication_failed"),
    (lambda aws: aws.NoCredentialsError(), ConfigurationError, "authentication_failed"),
    (
        lambda aws: aws.PartialCredentialsError(provider="env", cred_var="secret_key"),
        ConfigurationError,
        "authentication_failed",
    ),
]


class _RaisingBedrockRuntime:
    """Fake bedrock-runtime client whose converse() raises a fixed error."""

    def __init__(self, error: Exception) -> None:
        """Keep the error to raise."""
        self.error = error

    def converse(self, **kwargs):
        """Raise the error."""
        raise self.error


class TestBedrockClientErrors:
    """BedrockClient.complete turns botocore's errors into typed errors."""

    @pytest.mark.parametrize(("build", "expected", "code"), BEDROCK_ERRORS)
    def test_botocore_error_is_mapped_and_chained(self, build, expected, code):
        """Each botocore error maps to its class and code, with the botocore error as the cause."""
        raised = build(pytest.importorskip("botocore.exceptions"))
        client = _make_bedrock_client_with_fake(_RaisingBedrockRuntime(raised))

        with pytest.raises(expected) as exc:
            client.complete("s", "u", "m", 0.0, PLAIN_SCHEMA)
        assert type(exc.value) is expected
        assert exc.value.code == code
        assert exc.value.__cause__ is raised
        assert "provider message" not in str(exc.value)
        if expected is UpstreamError:
            assert exc.value.service == "bedrock"
            assert exc.value.retryable is (code == "upstream_unavailable")
