"""LLM client abstraction for the LLM-based hallucination detector.

The detector only needs one capability from a backend: given a system prompt,
a user prompt, and a JSON schema, return a JSON string that conforms to the
schema. :class:`LLMClient` defines that contract; :class:`OpenAIClient` and
:class:`BedrockClient` implement it for the OpenAI API and AWS Bedrock.
"""

from __future__ import annotations

import json
import logging
import math
import os
from abc import ABC, abstractmethod
from collections.abc import Mapping

from lettucedetect.detectors.errors import ConfigurationError, UpstreamError

logger = logging.getLogger(__name__)


def build_hallucination_schema(
    include_reasoning: bool = False,
    categories: list[str] | None = None,
    subcategories: list[str] | None = None,
) -> dict:
    """Build the JSON schema for the hallucination-detection response.

    With no options the response is a plain list of hallucinated substrings;
    enabling either option switches to a list of objects carrying the extra fields.

    Field order matters: the model generates the object keys left-to-right, so
    ``reasoning`` precedes ``confidence`` and the final ``is_hallucination``
    verdict, letting each judgement be conditioned on the reasoning that precedes
    it. With ``include_reasoning`` the response also opens with a top-level
    ``analysis`` scratchpad, generated before any span is listed.

    :param include_reasoning: Add a top-level ``analysis`` field plus per-span
        ``reasoning``, ``confidence``, and ``is_hallucination`` fields.
    :param categories: Allowed values for a per-span ``category`` field; omitted when None.
    :returns: JSON schema the response object must conform to.
    """
    if not include_reasoning and not categories and not subcategories:
        items: dict = {
            "type": "string",
            "description": "Exact text span from the answer that is hallucinated",
        }
    else:
        properties: dict = {
            "text": {
                "type": "string",
                "description": "Exact text span from the answer that is hallucinated",
            }
        }
        if include_reasoning:
            properties["reasoning"] = {
                "type": "string",
                "description": "Comparison of the span against the source, written before the verdict",
            }
        if categories:
            properties["category"] = {
                "type": "string",
                "enum": list(categories),
                "description": "Hallucination category of the span",
            }
        if subcategories:
            properties["subcategory"] = {
                "type": "string",
                "enum": list(subcategories),
                "description": "Hallucination subcategory of the span",
            }
        if include_reasoning:
            properties["confidence"] = {
                "type": "number",
                "description": "Confidence between 0 and 1 that the span is hallucinated",
            }
            properties["is_hallucination"] = {
                "type": "boolean",
                "description": (
                    "Final verdict: true only if the span is genuinely unsupported by or "
                    "contradicts the source; false if the reasoning concludes it is supported"
                ),
            }
        items = {
            "type": "object",
            "properties": properties,
            "required": list(properties),
            "additionalProperties": False,
        }
    top_properties: dict = {}
    if include_reasoning:
        top_properties["analysis"] = {
            "type": "string",
            "description": "Claim-by-claim comparison of the answer against the source, written first",
        }
    top_properties["hallucination_list"] = {
        "type": "array",
        "items": items,
        "description": "List of hallucinated spans from the answer",
    }
    return {
        "type": "object",
        "properties": top_properties,
        "required": list(top_properties),
        "additionalProperties": False,
    }


def build_generative_schema(
    explain: bool = False,
    categories: list[str] | None = None,
    subcategories: list[str] | None = None,
) -> dict:
    """Build the JSON schema for the fine-tuned span detectors' ``hallucinated_spans`` output.

    Distinct from :func:`build_hallucination_schema` (the LLM-judge contract): this
    matches what ``lettucedect-v2-*`` generative models were trained to emit ---
    a typed span object with ``category`` and ``subcategory`` drawn from the unified
    taxonomy, and an optional ``explanation``. Enums come from the frozen
    :mod:`lettucedetect.prompts.generative` label set.

    :param explain: Require a per-span ``explanation`` field.
    :param categories: Replace the frozen category enum (``None`` keeps the default).
    :param subcategories: Replace the frozen subcategory enum (``None`` keeps the default).
    :returns: JSON schema for ``{"hallucinated_spans": [...]}``.
    """
    from lettucedetect.prompts.generative import (
        CATEGORY_DESCRIPTIONS,
        SUBCATEGORY_DESCRIPTIONS,
    )

    properties: dict = {
        "text": {"type": "string", "description": "Exact hallucinated substring of the answer"},
        "category": {"type": "string", "enum": categories or list(CATEGORY_DESCRIPTIONS)},
        "subcategory": {
            "type": "string",
            "enum": subcategories or list(SUBCATEGORY_DESCRIPTIONS),
        },
    }
    if explain:
        properties["explanation"] = {
            "type": "string",
            "description": "Short explanation of why the span is unsupported by the context",
        }
    item = {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {
            "hallucinated_spans": {
                "type": "array",
                "items": item,
                "description": "List of hallucinated spans from the answer",
            }
        },
        "required": ["hallucinated_spans"],
        "additionalProperties": False,
    }


def build_verification_schema() -> dict:
    """Build the JSON schema for the verification (second-opinion) response.

    Each candidate span flagged by the first pass is re-judged with a binary
    verdict; ``reasoning`` precedes ``is_hallucination`` so the verdict is
    conditioned on it.

    :returns: JSON schema the verification response object must conform to.
    """
    return {
        "type": "object",
        "properties": {
            "verifications": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "text": {
                            "type": "string",
                            "description": "The exact candidate span being re-judged",
                        },
                        "reasoning": {
                            "type": "string",
                            "description": "Why the span is or is not supported by the source",
                        },
                        "is_hallucination": {
                            "type": "boolean",
                            "description": "True only if the span genuinely contradicts or is unsupported by the source",
                        },
                    },
                    "required": ["text", "reasoning", "is_hallucination"],
                    "additionalProperties": False,
                },
                "description": "Verdict for each candidate span",
            }
        },
        "required": ["verifications"],
        "additionalProperties": False,
    }


class LLMClient(ABC):
    """Backend that turns a prompt into a schema-conforming JSON string."""

    @abstractmethod
    def complete(
        self,
        system: str,
        user: str,
        model: str,
        temperature: float,
        schema: dict,
    ) -> str:
        """Run a single completion and return the raw JSON string response.

        :param system: System prompt.
        :param user: User prompt (context + answer already formatted).
        :param model: Provider-specific model identifier.
        :param temperature: Sampling temperature.
        :param schema: JSON schema the response object must conform to.
        :returns: JSON string conforming to ``schema``.
        """
        ...


def _openai_unavailable(reason: str, retry_after: float | None = None) -> UpstreamError:
    """Build the error for an OpenAI call that may succeed when retried."""
    return UpstreamError(
        f"The OpenAI API did not answer: {reason}. Retry later.",
        code="upstream_unavailable",
        service="openai",
        retryable=True,
        retry_after=retry_after,
    )


def _retry_after(headers: Mapping[str, str]) -> float | None:
    """Return the ``retry-after`` header in seconds, or ``None`` when it is not a usable number."""
    try:
        seconds = float(headers["retry-after"])
    except (KeyError, ValueError):
        return None
    return seconds if math.isfinite(seconds) and seconds >= 0 else None


# Error codes AWS returns when it does not accept the credentials of the request.
_BEDROCK_CREDENTIAL_CODES = frozenset(
    {
        "ExpiredTokenException",
        "InvalidClientTokenId",
        "InvalidSignatureException",
        "MissingAuthenticationTokenException",
        "UnrecognizedClientException",
    }
)


def _bedrock_credentials_rejected() -> ConfigurationError:
    """Build the error for a Bedrock call made without credentials AWS accepts."""
    return ConfigurationError(
        "AWS has no valid credentials for the Bedrock call; check the AWS credentials.",
        code="authentication_failed",
    )


def _bedrock_unavailable(reason: str) -> UpstreamError:
    """Build the error for a Bedrock call that may succeed when retried."""
    return UpstreamError(
        f"Bedrock did not answer: {reason}. Retry later.",
        code="upstream_unavailable",
        service="bedrock",
        retryable=True,
    )


class OpenAIClient(LLMClient):
    """LLM client backed by the OpenAI chat completions API."""

    def __init__(self, api_key: str | None = None, base_url: str | None = None) -> None:
        """Initialize the OpenAI client.

        :param api_key: API key; falls back to ``OPENAI_API_KEY``.
        :param base_url: API base URL; falls back to ``OPENAI_API_BASE`` then the OpenAI default.
        """
        from openai import OpenAI

        self._client = OpenAI(
            api_key=api_key or os.getenv("OPENAI_API_KEY") or "EMPTY",
            base_url=base_url or os.getenv("OPENAI_API_BASE") or "https://api.openai.com/v1",
        )

    def complete(
        self,
        system: str,
        user: str,
        model: str,
        temperature: float,
        schema: dict,
    ) -> str:
        """Run a completion via ``chat.completions`` with a strict JSON schema.

        :raises ConfigurationError: (``authentication_failed``) the API key was rejected;
            (``quota_exceeded``) the account has no quota left.
        :raises UpstreamError: (``upstream_unavailable``, retryable) the request timed out, the
            connection failed, the rate limit was hit or the server failed, with ``retry_after``
            from the ``retry-after`` header of a rate-limit reply; (``request_rejected``) the API
            answered with another status, for example 400 for a prompt over the context window;
            (``upstream_error``) the SDK failed in another way; (``empty_response``) the reply
            has no content.
        """
        import openai

        try:
            resp = self._client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "hallucination_detection",
                        "schema": schema,
                        "strict": True,
                    },
                },
                temperature=temperature,
            )
        except openai.AuthenticationError as exc:
            raise ConfigurationError(
                "The OpenAI API rejected the credentials; check the API key.",
                code="authentication_failed",
            ) from exc
        except openai.RateLimitError as exc:
            # OpenAI reports an exhausted quota as a 429 with this code; waiting does not fix it.
            if exc.code == "insufficient_quota":
                raise ConfigurationError(
                    "The OpenAI account has no quota left; check its plan and billing.",
                    code="quota_exceeded",
                ) from exc
            raise _openai_unavailable(
                "the rate limit was hit", _retry_after(exc.response.headers)
            ) from exc
        except openai.APITimeoutError as exc:
            raise _openai_unavailable("the request timed out") from exc
        except openai.APIConnectionError as exc:
            raise _openai_unavailable("the connection failed") from exc
        except openai.APIStatusError as exc:
            if exc.status_code >= 500:
                raise _openai_unavailable("the server failed") from exc
            if exc.status_code == 408:
                raise _openai_unavailable("the request timed out") from exc
            raise UpstreamError(
                f"The OpenAI API rejected the request (HTTP {exc.status_code}); "
                "check the model name and the size of the input.",
                code="request_rejected",
                service="openai",
            ) from exc
        except openai.APIError as exc:
            raise UpstreamError(
                f"The OpenAI call failed ({type(exc).__name__}).", service="openai"
            ) from exc
        content = resp.choices[0].message.content
        if content is None:
            raise UpstreamError(
                "The OpenAI reply has no content; retry, or use another model.",
                code="empty_response",
                service="openai",
            )
        return content


class BedrockClient(LLMClient):
    """LLM client backed by the AWS Bedrock ``converse`` API.

    Structured output is obtained by exposing the schema as a single tool and
    forcing the model to call it; the tool input is the schema-conforming object.
    """

    _TOOL_NAME = "record_hallucinations"
    _MAX_TOKENS = 8192

    def __init__(self, region_name: str | None = None, **client_kwargs) -> None:
        """Initialize the Bedrock runtime client.

        :param region_name: AWS region; falls back to ``AWS_REGION`` then boto3 defaults.
        :param client_kwargs: Extra keyword arguments forwarded to ``boto3.client``.
        """
        import boto3

        self._client = boto3.client(
            "bedrock-runtime",
            region_name=region_name or os.getenv("AWS_REGION"),
            **client_kwargs,
        )

    def complete(
        self,
        system: str,
        user: str,
        model: str,
        temperature: float,
        schema: dict,
    ) -> str:
        """Run a completion via ``converse`` with a forced tool call for structured output.

        :raises ConfigurationError: (``authentication_failed``) AWS has no credentials, or does
            not accept them.
        :raises UpstreamError: (``upstream_unavailable``, retryable) the request was throttled or
            timed out, the connection failed or the service failed; (``request_rejected``) AWS
            answered with another error, for example a validation error; (``upstream_error``)
            botocore failed in another way; (``empty_response``) the reply has no tool call.
        """
        from botocore import exceptions as aws

        try:
            resp = self._client.converse(
                modelId=model,
                system=[{"text": system}],
                messages=[{"role": "user", "content": [{"text": user}]}],
                inferenceConfig={"temperature": temperature, "maxTokens": self._MAX_TOKENS},
                toolConfig={
                    "tools": [
                        {
                            "toolSpec": {
                                "name": self._TOOL_NAME,
                                "description": "Record the hallucinated spans found in the answer.",
                                "inputSchema": {"json": schema},
                            }
                        }
                    ],
                    "toolChoice": {"tool": {"name": self._TOOL_NAME}},
                },
            )
        except aws.ClientError as exc:
            aws_code = exc.response.get("Error", {}).get("Code")
            status = exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode", 0)
            if aws_code in _BEDROCK_CREDENTIAL_CODES:
                raise _bedrock_credentials_rejected() from exc
            # 408 is a model timeout and 429 is throttling or a model that is not ready.
            if status in (408, 429) or status >= 500:
                raise _bedrock_unavailable(f"the service answered HTTP {status}") from exc
            raise UpstreamError(
                f"Bedrock rejected the request (HTTP {status}); "
                "check the model id, its access and the size of the input.",
                code="request_rejected",
                service="bedrock",
            ) from exc
        except (
            aws.NoCredentialsError,
            aws.PartialCredentialsError,
            aws.CredentialRetrievalError,
        ) as exc:
            raise _bedrock_credentials_rejected() from exc
        except (aws.HTTPClientError, aws.ConnectionError) as exc:
            raise _bedrock_unavailable("the request timed out or the connection failed") from exc
        except aws.BotoCoreError as exc:
            raise UpstreamError(
                f"The Bedrock call failed ({type(exc).__name__}).", service="bedrock"
            ) from exc
        if resp.get("stopReason") == "max_tokens":
            logger.warning("Bedrock response truncated at maxTokens=%s", self._MAX_TOKENS)
        for block in resp["output"]["message"]["content"]:
            if "toolUse" in block:
                return json.dumps(block["toolUse"]["input"])
        raise UpstreamError(
            "The Bedrock reply has no tool call; retry, or use a model that supports tool use.",
            code="empty_response",
            service="bedrock",
        )


def make_llm_client(provider: str, **kwargs) -> LLMClient:
    """Create an :class:`LLMClient` for the requested provider.

    :param provider: ``"openai"`` or ``"bedrock"``.
    :param kwargs: Passed to the concrete client constructor.
    :returns: A concrete :class:`LLMClient` instance.
    :raises ValueError: If the provider is not supported.
    """
    if provider == "openai":
        return OpenAIClient(**kwargs)
    if provider == "bedrock":
        return BedrockClient(**kwargs)
    raise ValueError(f"Unknown LLM provider: {provider}. Use one of: openai, bedrock")
