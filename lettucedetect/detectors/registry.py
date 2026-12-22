"""Build the detector of a KR Labs model from its model id."""

from __future__ import annotations

from typing import Any, Protocol

from pydantic import BaseModel

from lettucedetect.detectors.base import BaseDetector
from lettucedetect.detectors.encoder import EncoderConfig, EncoderDetector
from lettucedetect.detectors.errors import ConfigurationError, InvalidInputError
from lettucedetect.detectors.generative import GenerativeConfig, GenerativeDetector
from lettucedetect.detectors.llm_client import LLMClient
from lettucedetect.detectors.safespans import MATRIX, SafeSpansConfig, SafeSpansDetector
from lettucedetect.detectors.vela import (
    AUDIT_MODELS,
    VELA_MODELS,
    AuditDetector,
    VelaConfig,
    VelaDetector,
)
from lettucedetect.detectors.vela_dialects import AuditDialect, Scan, Support, get_dialect

__all__ = ["SAFESPANS_MODELS", "load_detector", "support_matrix"]

# The registry's safespans ids, each with whether loading it runs the model's own code
# (``trust_remote_code``). mmBERT is a standard ModernBERT token classifier and needs none;
# UltraBERT ships its own modeling code. The caller cannot change it.
SAFESPANS_MODELS: dict[str, bool] = {
    "KRLabsOrg/safespans-mmbert-base": False,
    "KRLabsOrg/safespans-ultrabert-380m": True,
}

# The prompt language of every encoder id: the default of ``lang``. The multilingual
# ``lettucedect-v2-mmbert-base`` uses the English template.
_ENCODER_LANG: dict[str, str] = {
    "KRLabsOrg/lettucedect-base-modernbert-en-v1": "en",
    "KRLabsOrg/lettucedect-large-modernbert-en-v1": "en",
    "KRLabsOrg/lettucedect-v2-mmbert-base": "en",
    "KRLabsOrg/lettucedect-mmbert-base-hu-v1": "hu",
    "KRLabsOrg/lettucedect-mmbert-small-hu-v1": "hu",
    "KRLabsOrg/lettucedect-210m-eurobert-de-v1": "de",
    "KRLabsOrg/lettucedect-210m-eurobert-pl-v1": "pl",
    "KRLabsOrg/lettucedect-210m-eurobert-it-v1": "it",
    "KRLabsOrg/lettucedect-210m-eurobert-fr-v1": "fr",
    "KRLabsOrg/lettucedect-210m-eurobert-es-v1": "es",
    "KRLabsOrg/lettucedect-210m-eurobert-cn-v1": "cn",
    "KRLabsOrg/lettucedect-610m-eurobert-de-v1": "de",
    "KRLabsOrg/lettucedect-610m-eurobert-pl-v1": "pl",
    "KRLabsOrg/lettucedect-610m-eurobert-it-v1": "it",
    "KRLabsOrg/lettucedect-610m-eurobert-fr-v1": "fr",
    "KRLabsOrg/lettucedect-610m-eurobert-es-v1": "es",
    "KRLabsOrg/lettucedect-610m-eurobert-cn-v1": "cn",
    "KRLabsOrg/tinylettuce-ettin-17m-en": "en",
    "KRLabsOrg/tinylettuce-ettin-32m-en": "en",
    "KRLabsOrg/tinylettuce-ettin-68m-en": "en",
    "KRLabsOrg/tinylettuce-ettin-17m-en-bioasq": "en",
    "KRLabsOrg/tinylettuce-ettin-32m-en-bioasq": "en",
    "KRLabsOrg/tinylettuce-ettin-68m-en-bioasq": "en",
}

# Every model id the library knows, with the detector class that runs it.
_REGISTRY: dict[str, type[BaseDetector]] = {
    **dict.fromkeys(_ENCODER_LANG, EncoderDetector),
    "KRLabsOrg/lettucedect-v2-qwen-2b": GenerativeDetector,
    **dict.fromkeys(VELA_MODELS, VelaDetector),
    **dict.fromkeys(AUDIT_MODELS, AuditDetector),
    **dict.fromkeys(SAFESPANS_MODELS, SafeSpansDetector),
}


class SupportMatrix(Protocol):
    """The support matrix of a model: its cell for each signal, part and granularity."""

    def support(self, scan: Scan) -> Support:
        """Return the cell: trained, untrained or unsupported."""
        ...


def support_matrix(model_id: str) -> SupportMatrix:
    """Return the support matrix of a registered Vela, audit or safespans id.

    :raises InvalidInputError: (``unknown_model_id``) the id is not one of those.
    """
    if model_id in VELA_MODELS:
        return get_dialect(VELA_MODELS[model_id])
    if model_id in AUDIT_MODELS:
        return get_dialect(AuditDialect.name)
    if model_id in SAFESPANS_MODELS:
        return MATRIX
    raise InvalidInputError(
        "Only a Vela, audit or safespans id has a support matrix.",
        code="unknown_model_id",
        param="model_id",
    )


def _not_accepted(model_id: str, argument: str) -> ConfigurationError:
    return ConfigurationError(
        f"{_REGISTRY[model_id].__name__} ({model_id}) does not accept {argument!r}; "
        "remove the argument.",
        code="invalid_config",
        param=argument,
    )


def _pop_config(config_class: type[BaseModel], options: dict[str, Any]) -> Any:  # noqa: ANN401
    """Remove the config from ``options`` and return it.

    The config is the ``config`` option, or one built from the options that are fields of
    ``config_class``; ``None`` when neither is given.

    :raises ConfigurationError: (``invalid_config``) both forms are given, or a field is invalid.
    """
    fields = {name: options.pop(name) for name in config_class.model_fields if name in options}
    config = options.pop("config", None)
    if not fields:
        return config
    if config is not None:
        raise ConfigurationError(
            f"Pass the {config_class.__name__} options either in 'config' or as keyword "
            "arguments, not both.",
            code="invalid_config",
            param="config",
        )
    return config_class(**fields)


def load_detector(
    model_id: str,
    *,
    client: LLMClient | None = None,
    device: Any = None,  # noqa: ANN401
    model_version: str | None = None,
    **options: Any,  # noqa: ANN401
) -> BaseDetector:
    """Build the detector for a KR Labs model id.

    The id is looked up in the registry of the models the library knows; nothing is inferred
    from the name. For any other model build the detector class directly, for example
    ``EncoderDetector.from_pretrained`` for a local directory.

    An encoder id loads through :meth:`EncoderDetector.from_pretrained`, which may download.
    Its ``options`` are the fields of :class:`EncoderConfig` (or ``config``), ``taxonomy_head``,
    ``include_taxonomy`` and the keyword arguments of the Hugging Face loaders. ``lang`` defaults
    to the language of the model, for example ``"de"`` for a German model; a ``lang`` the caller
    sets, as an option or in ``config``, is kept.

    A generative id builds a :class:`GenerativeDetector` on ``client``. Its ``options`` are the
    fields of :class:`GenerativeConfig` (or ``config``) and ``cache``.

    A Vela id (``vllm-sr/...``) loads through :meth:`VelaDetector.from_pretrained` with the
    dialect the registry holds for it: ``vela2`` for Vela 2.0 0.3B, 0.8B, 4B and 9B; ``vela3``
    for Vela 3 fast, Vela 3.1 fast and Vela 3.1 pico; ``vela3_d3`` for Vela 3 lite, mini, flash
    and turbo. An audit id (``KRLabsOrg/audit-small``, ``audit-large``, ``audit-9b``) loads
    through :meth:`AuditDetector.from_pretrained`. Both download the model into ``local_dir``
    (see the loading rule there). Their ``options`` are ``revision``, ``local_dir``, the fields of
    :class:`VelaConfig` (or ``config``) and the loader's keyword arguments; ``client`` and
    ``dialect`` are not accepted. A Vela server is not in the registry: build it with
    :meth:`VelaDetector.from_server`.

    A safespans id (``KRLabsOrg/safespans-mmbert-base``, ``KRLabsOrg/safespans-ultrabert-380m``)
    loads through :meth:`SafeSpansDetector.from_pretrained`, with ``trust_remote_code`` fixed per
    id by the registry: off for mmBERT, on for UltraBERT. **The UltraBERT model's own Python code
    runs in your process**, as a Vela model's does, so pin ``revision`` to a commit you have
    reviewed. Its ``options`` are ``revision``, the fields of :class:`SafeSpansConfig` (or
    ``config``) and the loaders' keyword arguments; ``client`` and ``trust_remote_code`` are not
    accepted.

    Example::

        detector = load_detector("KRLabsOrg/lettucedect-v2-qwen-2b", client=client)

    :param model_id: one of the registered model ids.
    :param client: the LLM client of a generative model; not accepted by any other id.
    :param device: device of a local model; not accepted by a generative id.
    :param model_version: version reported in ``usage``.
    :param options: options of the detector class of the id, see above.
    :returns: an :class:`EncoderDetector`, a :class:`GenerativeDetector`, a
        :class:`VelaDetector`, an :class:`AuditDetector` or a :class:`SafeSpansDetector`.
    :raises InvalidInputError: (``unknown_model_id``) ``model_id`` is not in the registry.
    :raises ConfigurationError: (``client_required``) a generative id without ``client``;
        (``invalid_config``) an argument the detector class of the id does not accept.
    """
    detector_class = _REGISTRY.get(model_id)
    if detector_class is None:
        raise InvalidInputError(
            f"Unknown model id; the known ids are: {', '.join(_REGISTRY)}. "
            "For any other model build the detector class directly.",
            code="unknown_model_id",
            param="model_id",
        )
    if detector_class is VelaDetector or detector_class is AuditDetector:
        if client is not None:
            raise _not_accepted(model_id, "client")
        if "dialect" in options:
            raise _not_accepted(model_id, "dialect")
        config = _pop_config(VelaConfig, options)
        if detector_class is VelaDetector:
            options["dialect"] = VELA_MODELS[model_id]
        return detector_class.from_pretrained(
            model_id, device=device, model_version=model_version, config=config, **options
        )
    if detector_class is SafeSpansDetector:
        if client is not None:
            raise _not_accepted(model_id, "client")
        if "trust_remote_code" in options:
            raise _not_accepted(model_id, "trust_remote_code")
        config = _pop_config(SafeSpansConfig, options)
        return SafeSpansDetector.from_pretrained(
            model_id,
            device=device,
            model_version=model_version,
            config=config,
            trust_remote_code=SAFESPANS_MODELS[model_id],
            **options,
        )
    if detector_class is EncoderDetector:
        if client is not None:
            raise _not_accepted(model_id, "client")
        config = _pop_config(EncoderConfig, options) or EncoderConfig()
        lang = _ENCODER_LANG[model_id]
        if "lang" not in config.model_fields_set and config.lang != lang:
            config = config.model_copy(update={"lang": lang})
        return EncoderDetector.from_pretrained(
            model_id,
            device=device,
            model_version=model_version,
            config=config,
            **options,
        )
    if client is None:
        raise ConfigurationError(
            f"{model_id} is a generative model and needs an LLM client; pass client=.",
            code="client_required",
            param="client",
        )
    if device is not None:
        raise _not_accepted(model_id, "device")
    config = _pop_config(GenerativeConfig, options)
    cache = options.pop("cache", None)
    if options:
        raise _not_accepted(model_id, next(iter(options)))
    return GenerativeDetector(
        client, model_id, config=config, cache=cache, model_version=model_version
    )
