"""HTTP client for a SystemOne server, so :class:`VelaDetector` can use a served Vela model.

A SystemOne server, such as the ``vela2_serve.py`` script in each Vela 2.0 model repository or the
``vela3_server.py`` script of a Vela 3 package, answers
``POST /v1/systemone`` with the reply a local model's ``system_one`` returns. :class:`SystemOneClient`
has that same ``system_one(state=..., questions=...)`` method, so the detector uses it in place of
a model. Every failure of the call is raised as a typed error from :mod:`.errors`.
"""

from __future__ import annotations

import logging
import math
import re
from typing import Any

import httpx

from lettucedetect.detectors.errors import ConfigurationError, InvalidInputError, UpstreamError

logger = logging.getLogger(__name__)

__all__ = ["SystemOneClient"]

_PATH = "/v1/systemone"
_SERVICE = "vela"
# What the Vela 3 server's 422 says when a question's input is over its limit.
_TOO_LONG = "longer than the maximum model length"
# The server lists only the package's message for a failed question, not its error code, so the
# reasons that say the question or its labels are not supported are told apart by their words:
# the package's own ("unsupported question type", "need criteria", "another type than trained")
# and a label the model does not know ("unknown label"). Any other reason, even one that says
# "invalid" or "label", is a fault of the model or the server.
_UNSUPPORTED_REASON = re.compile(
    r"unsupported|not supported|need criteria|another type than trained|unknown label",
    re.IGNORECASE,
)


def _retry_after(response: httpx.Response) -> float | None:
    """Return the ``Retry-After`` header in seconds.

    ``None`` when it is absent, a date, negative or not finite.
    """
    try:
        seconds = float(response.headers["retry-after"])
    except (KeyError, ValueError):
        return None
    return seconds if math.isfinite(seconds) and seconds >= 0 else None


def _rejected_field(response: httpx.Response) -> str | None:
    """Return the field a 422 reply names, the last item of ``detail[0].loc`` (``["body", "model"]``)."""
    try:
        return str(response.json()["detail"][0]["loc"][-1])
    except (ValueError, KeyError, IndexError, TypeError):
        return None


def _detail(response: httpx.Response) -> object:
    """Return the ``detail`` of a reply body, ``None`` when there is none."""
    try:
        return response.json()["detail"]
    except (ValueError, KeyError, TypeError):
        return None


def _unprocessable_error(
    response: httpx.Response,
) -> ConfigurationError | InvalidInputError | UpstreamError | None:
    """Build the error for a 422 that the Vela 3 server (``vela3_server.py``) sends, if it is one.

    The server answers a question over its input limit with a string detail that says the input is
    "longer than the maximum model length", and any other failed question with
    ``{"invalid_questions": {"<question id>": "<reason>"}}``. The reasons are the package's own
    messages and may quote the input, so they are read here and never repeated. A reason that says
    the question or its labels are not supported is a :class:`ConfigurationError`; any other
    reason is a fault of the server or the model, an :class:`UpstreamError`
    (``invalid_model_output``), as for a failed question of a local package.
    """
    detail = _detail(response)
    reasons: list[object] = []
    if isinstance(detail, str):
        too_long = _TOO_LONG in detail
    elif isinstance(detail, dict) and isinstance(detail.get("invalid_questions"), dict):
        reasons = list(detail["invalid_questions"].values())
        too_long = any(isinstance(reason, str) and "longer than" in reason for reason in reasons)
    else:
        return None
    if too_long:
        return InvalidInputError(
            "The input does not fit the model's token window; pass a shorter input.",
            code="input_too_long",
            param="request",
        )
    if not isinstance(detail, dict):
        return None
    if any(isinstance(reason, str) and _UNSUPPORTED_REASON.search(reason) for reason in reasons):
        return ConfigurationError(
            "The SystemOne server cannot answer a question of this request: it is not a "
            "question or a label set the model supports; check the signals and labels.",
            code="unsupported_signal",
            param="signals",
        )
    return UpstreamError(
        "The SystemOne server failed a question of this request for a reason that is not an "
        "unsupported question or label: it returned an unreadable reply.",
        code="invalid_model_output",
        service=_SERVICE,
    )


def _status_error(
    response: httpx.Response,
) -> ConfigurationError | InvalidInputError | UpstreamError:
    """Build the error for a reply whose status is not 2xx.

    The message names the status only: the server's body can echo the request, so it never
    goes into the error.
    """
    status = response.status_code
    if status in (401, 403):
        return ConfigurationError(
            f"The SystemOne server rejected the API key (HTTP {status}); check api_key.",
            code="invalid_api_key",
            param="api_key",
        )
    if status == 413:
        # The server's "too_long": the same error as a local model that cannot fit the input.
        return InvalidInputError(
            "The input does not fit the model's token window; pass shorter sources.",
            code="input_too_long",
            param="request",
        )
    if status == 422 and _rejected_field(response) == "model":
        return ConfigurationError(
            "The SystemOne server does not serve this model; check model.",
            code="model_not_served",
            param="model",
        )
    if status == 422 and (error := _unprocessable_error(response)) is not None:
        return error
    if status == 429:
        return UpstreamError(
            "The SystemOne server is rate limiting requests (HTTP 429); retry later.",
            code="rate_limited",
            service=_SERVICE,
            retryable=True,
            retry_after=_retry_after(response),
        )
    if status >= 500:
        return UpstreamError(
            f"The SystemOne server failed (HTTP {status}); retry later.",
            code="server_error",
            service=_SERVICE,
            retryable=True,
            retry_after=_retry_after(response),
        )
    return UpstreamError(
        f"The SystemOne server rejected the request (HTTP {status}).",
        code="request_rejected",
        service=_SERVICE,
    )


class SystemOneClient:
    """Call a SystemOne server with the ``system_one`` method of a local Vela model.

    The caller passes everything: the client reads no environment variable, including the proxy
    and certificate settings httpx would otherwise pick up. One client is safe to share between
    threads, so :class:`VelaDetector` does not serialize calls through it.

    :param base_url: the server's base URL, for example ``http://127.0.0.1:8001``. It must start
        with ``http://`` or ``https://``.
    :param model: the model name the server serves, sent with every request.
    :param api_key: sent as ``Authorization: Bearer <api_key>``; ``None`` sends no header.
    :param timeout: seconds to wait for the server, per request.
    :param http_client: an ``httpx.Client`` to use instead of building one, for example with a
        custom transport. Its base URL, headers and timeout are the caller's to set, so
        ``base_url`` and ``timeout`` are not applied to it, and passing ``api_key`` with it raises
        :class:`ConfigurationError`: set the ``Authorization`` header on the client instead.
        :meth:`close` leaves it open: the caller closes it.
    """

    # Read by VelaDetector: calls through this client need no scoring lock.
    thread_safe = True

    def __init__(
        self,
        base_url: str,
        *,
        model: str,
        api_key: str | None = None,
        timeout: float = 30.0,
        http_client: httpx.Client | None = None,
    ) -> None:
        """Build the client; no request is sent."""
        if not base_url.strip():
            raise ConfigurationError(
                "base_url must not be blank.", code="invalid_config", param="base_url"
            )
        try:
            url = httpx.URL(base_url)
        except httpx.InvalidURL as exc:
            raise ConfigurationError(
                "base_url is not a valid URL.", code="invalid_config", param="base_url"
            ) from exc
        if url.scheme not in ("http", "https") or not url.host:
            raise ConfigurationError(
                "base_url must start with http:// or https:// and name a host.",
                code="invalid_config",
                param="base_url",
            )
        if not model.strip():
            raise ConfigurationError(
                "model must not be blank.", code="invalid_config", param="model"
            )
        if timeout <= 0:
            raise ConfigurationError(
                "timeout must be greater than 0.", code="invalid_config", param="timeout"
            )
        if http_client is not None and api_key is not None:
            # The key would not reach a client the caller built, and the server would answer
            # 401 with no hint why.
            raise ConfigurationError(
                "api_key is not applied to a given http_client; set the Authorization header "
                "on the http_client instead.",
                code="invalid_config",
                param="api_key",
            )
        self.model = model
        self._owns_http = http_client is None
        if http_client is None:
            headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
            http_client = httpx.Client(
                base_url=base_url, headers=headers, timeout=timeout, trust_env=False
            )
        self._http = http_client

    def system_one(self, *, state: dict[str, str], questions: dict[str, Any]) -> dict[str, Any]:
        """Send one SystemOne request and return the server's reply.

        :param state: the SystemOne state, for example ``request``, ``source`` and ``answer``.
        :param questions: the SystemOne questions by id.
        :returns: the reply object, in the shape a local model's ``system_one`` returns.
        :raises ConfigurationError: (``invalid_api_key``) the server rejected the key;
            (``model_not_served``) the server does not serve ``model``; (``unsupported_signal``)
            a Vela 3 server lists a question it cannot answer.
        :raises InvalidInputError: (``input_too_long``) the input does not fit the model's window:
            HTTP 413, or the Vela 3 server's 422 that says "longer than the maximum model length".
        :raises UpstreamError: (``timeout``, ``connection_failed``, ``rate_limited``,
            ``server_error``, ``request_rejected``) the call failed; (``invalid_model_output``)
            the reply cannot be decoded or is not a JSON object.
        """
        body = {"state": state, "model": self.model, "questions": questions}
        try:
            response = self._http.post(_PATH, json=body)
        except httpx.TimeoutException as exc:
            raise UpstreamError(
                "The SystemOne server did not answer in time; retry or raise timeout.",
                code="timeout",
                service=_SERVICE,
                retryable=True,
            ) from exc
        except httpx.TransportError as exc:
            raise UpstreamError(
                "Could not connect to the SystemOne server; check base_url and the network.",
                code="connection_failed",
                service=_SERVICE,
                retryable=True,
            ) from exc
        except httpx.DecodingError as exc:
            raise UpstreamError(
                "The SystemOne server returned a reply that could not be decoded.",
                code="invalid_model_output",
                service=_SERVICE,
            ) from exc
        except httpx.RequestError as exc:
            # What is left is a redirect loop.
            raise UpstreamError(
                "The request to the SystemOne server did not complete; check base_url.",
                code="request_rejected",
                service=_SERVICE,
            ) from exc
        if not response.is_success:
            logger.debug("systemone request failed: status=%d", response.status_code)
            raise _status_error(response)
        try:
            reply = response.json()
        except ValueError as exc:
            raise UpstreamError(
                "The SystemOne server returned a reply that is not JSON.",
                code="invalid_model_output",
                service=_SERVICE,
            ) from exc
        if not isinstance(reply, dict):
            raise UpstreamError(
                "The SystemOne server returned a reply that is not a JSON object.",
                code="invalid_model_output",
                service=_SERVICE,
            )
        return reply

    def close(self) -> None:
        """Close the HTTP connections, unless the caller passed the ``http_client``."""
        if self._owns_http:
            self._http.close()

    def __enter__(self) -> SystemOneClient:
        """Return the client, for use in a ``with`` block."""
        return self

    def __exit__(self, *exc_info: object) -> None:
        """Call :meth:`close` at the end of a ``with`` block."""
        self.close()
