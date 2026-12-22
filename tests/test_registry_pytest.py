"""Tests for ``load_detector`` and the model registry: offline, with fake loaders and clients."""

from __future__ import annotations

import socket
from unittest.mock import MagicMock, patch

import pytest
import torch

import lettucedetect.detectors as detectors
from lettucedetect.detectors import (
    AuditDetector,
    EncoderConfig,
    EncoderDetector,
    GenerativeConfig,
    GenerativeDetector,
    InMemoryCache,
    RAGFactCheckerDetector,
    SafeSpansDetector,
    VelaConfig,
    VelaDetector,
    load_detector,
    registry,
)
from lettucedetect.detectors.errors import ConfigurationError, InvalidInputError
from tests.test_encoder_detector_pytest import _stub_model
from tests.test_llm_judge_detector_pytest import FakeClient

ENCODER_LANGS = {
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
ENCODER_IDS = list(ENCODER_LANGS)
GENERATIVE_IDS = ["KRLabsOrg/lettucedect-v2-qwen-2b"]
# The dialect of each Vela id, as issue #232 lists it.
VELA_DIALECTS = {
    "vllm-sr/Vela-2.0-0.3B": "vela2",
    "vllm-sr/Vela-2.0-0.8B": "vela2",
    "vllm-sr/Vela-2.0-4B": "vela2",
    "vllm-sr/Vela-2.0-9B": "vela2",
    "vllm-sr/vela3-fast": "vela3",
    "vllm-sr/vela3.1-fast": "vela3",
    "vllm-sr/vela3.1-pico-150m": "vela3",
    "vllm-sr/vela3.1-pico-380m": "vela3",
    "vllm-sr/vela3-lite": "vela3_d3",
    "vllm-sr/vela3-mini": "vela3_d3",
    "vllm-sr/vela3-flash": "vela3_d3",
    "vllm-sr/vela3-turbo": "vela3_d3",
}
AUDIT_IDS = ["KRLabsOrg/audit-small", "KRLabsOrg/audit-large", "KRLabsOrg/audit-9b"]
SAFESPANS_IDS = ["KRLabsOrg/safespans-mmbert-base", "KRLabsOrg/safespans-ultrabert-380m"]
ENCODER_ID = ENCODER_IDS[0]
GENERATIVE_ID = GENERATIVE_IDS[0]


@pytest.fixture(autouse=True)
def no_network(tmp_path, monkeypatch):
    """Block the network, clear the API key and point the Hugging Face cache at an empty one."""

    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("network used")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_CACHE", str(tmp_path / "hub"))


@pytest.fixture
def loaders(local_wordpiece_tokenizer):
    """Fake ``from_pretrained`` loaders; yields both mocks."""
    tok_loader = MagicMock(return_value=local_wordpiece_tokenizer)
    model_loader = MagicMock(return_value=_stub_model())
    with (
        patch("transformers.AutoTokenizer.from_pretrained", tok_loader),
        patch("transformers.AutoModelForTokenClassification.from_pretrained", model_loader),
    ):
        yield tok_loader, model_loader


def test_the_registry_holds_exactly_the_known_ids():
    assert sorted(registry._REGISTRY) == sorted(
        ENCODER_IDS + GENERATIVE_IDS + list(VELA_DIALECTS) + AUDIT_IDS + SAFESPANS_IDS
    )


@pytest.fixture
def vela_loaders():
    """Fake the Vela and audit ``from_pretrained``; yields both mocks."""
    vela = MagicMock(return_value="vela detector")
    audit = MagicMock(return_value="audit detector")
    with (
        patch.object(VelaDetector, "from_pretrained", vela),
        patch.object(AuditDetector, "from_pretrained", audit),
    ):
        yield vela, audit


@pytest.mark.parametrize(("model_id", "dialect"), VELA_DIALECTS.items())
def test_a_vela_id_loads_a_vela_detector_with_its_registered_dialect(
    model_id, dialect, vela_loaders
):
    vela, audit = vela_loaders
    assert load_detector(model_id) == "vela detector"
    vela.assert_called_once()
    assert vela.call_args.args == (model_id,)
    assert vela.call_args.kwargs["dialect"] == dialect
    audit.assert_not_called()


@pytest.mark.parametrize("model_id", AUDIT_IDS)
def test_an_audit_id_loads_an_audit_detector(model_id, vela_loaders):
    vela, audit = vela_loaders
    assert load_detector(model_id) == "audit detector"
    assert audit.call_args.args == (model_id,)
    assert "dialect" not in audit.call_args.kwargs
    vela.assert_not_called()


@pytest.mark.parametrize("model_id", ["vllm-sr/Vela-2.0-0.3B", "KRLabsOrg/audit-large"])
def test_vela_and_audit_options_reach_from_pretrained_and_the_config(model_id, vela_loaders):
    load_detector(
        model_id,
        revision="r" * 40,
        local_dir="/models",
        device="cpu",
        model_version="v-test",
        signals=("pii",),
        token="t",  # noqa: S106
    )
    (call,) = [m.call_args for m in vela_loaders if m.called]
    assert call.kwargs["revision"] == "r" * 40
    assert call.kwargs["local_dir"] == "/models"
    assert call.kwargs["device"] == "cpu"
    assert call.kwargs["model_version"] == "v-test"
    assert call.kwargs["config"] == VelaConfig(signals=("pii",))
    assert call.kwargs["token"] == "t"  # noqa: S105


@pytest.mark.parametrize("model_id", ["vllm-sr/vela3-fast", "KRLabsOrg/audit-small"])
@pytest.mark.parametrize("argument", ["client", "dialect"])
def test_a_vela_or_audit_id_refuses_a_client_and_a_dialect(model_id, argument, vela_loaders):
    value = FakeClient("{}") if argument == "client" else "vela2"
    with pytest.raises(ConfigurationError) as exc:
        load_detector(model_id, **{argument: value})
    assert exc.value.code == "invalid_config"
    assert exc.value.param == argument
    assert not any(m.called for m in vela_loaders)


@pytest.mark.parametrize("model_id", ENCODER_IDS)
def test_an_encoder_id_loads_an_encoder_detector(model_id, loaders):
    tok_loader, model_loader = loaders
    detector = load_detector(model_id, device="cpu", model_version="v-test")
    assert type(detector) is EncoderDetector
    assert detector.model_id == model_id
    assert detector.model_version == "v-test"
    assert detector.device == torch.device("cpu")
    tok_loader.assert_called_once_with(model_id)
    model_loader.assert_called_once_with(model_id)


@pytest.mark.parametrize("model_id", GENERATIVE_IDS)
def test_a_generative_id_builds_a_generative_detector_on_the_client(model_id):
    client = FakeClient("{}")
    detector = load_detector(model_id, client=client, model_version="v-test")
    assert type(detector) is GenerativeDetector
    assert detector.client is client
    assert detector.model_id == model_id
    assert detector.model_version == "v-test"
    assert detector.config == GenerativeConfig()


@pytest.mark.parametrize(("model_id", "lang"), ENCODER_LANGS.items())
def test_an_encoder_id_defaults_to_the_language_of_its_model(model_id, lang, loaders):
    assert load_detector(model_id).config.lang == lang
    assert load_detector(model_id, batch_size=2).config == EncoderConfig(batch_size=2, lang=lang)
    config = EncoderConfig(max_length=256)
    assert load_detector(model_id, config=config).config == EncoderConfig(max_length=256, lang=lang)


def test_a_language_the_caller_sets_is_kept(loaders):
    german = "KRLabsOrg/lettucedect-210m-eurobert-de-v1"
    assert load_detector(german, lang="en").config.lang == "en"
    config = EncoderConfig(lang="en")
    assert load_detector(german, config=config).config is config


def test_encoder_options_reach_from_pretrained_and_the_config(loaders):
    tok_loader, model_loader = loaders
    typer_class = MagicMock()
    with patch("lettucedetect.detectors.taxonomy_head.TaxonomyTyper", typer_class):
        detector = load_detector(
            ENCODER_ID,
            device="cpu",
            taxonomy_head="org/head",
            include_taxonomy={"Fabricated": "Made up facts"},
            max_length=256,
            lang="de",
            revision="v1",
        )
    typer_class.from_pretrained.assert_called_once_with(
        "org/head",
        device=torch.device("cpu"),
        categories={"Fabricated": "Made up facts"},
        subcategories=None,
    )
    assert detector.typer is typer_class.from_pretrained.return_value
    assert detector.config == EncoderConfig(max_length=256, lang="de")
    tok_loader.assert_called_once_with(ENCODER_ID, revision="v1")
    model_loader.assert_called_once_with(ENCODER_ID, revision="v1")


def test_an_encoder_config_object_is_passed_through(loaders):
    config = EncoderConfig(batch_size=2)
    assert load_detector(ENCODER_ID, config=config).config is config


def test_generative_options_reach_the_config_and_the_constructor():
    cache = InMemoryCache()
    detector = load_detector(
        GENERATIVE_ID,
        client=FakeClient("{}"),
        include_reasoning=True,
        include_taxonomy=["minor", "major"],
        cache=cache,
    )
    assert detector.config == GenerativeConfig(
        include_reasoning=True, include_taxonomy=["minor", "major"]
    )
    assert detector.cache is cache
    config = GenerativeConfig(verify=True)
    assert load_detector(GENERATIVE_ID, client=FakeClient("{}"), config=config).config is config


@pytest.mark.parametrize("model_id", ["KRLabsOrg/lettucedect-v2-qwen-2", "gpt-4.1-mini", ""])
def test_unknown_id_lists_the_known_ids_and_loads_nothing(model_id, loaders):
    tok_loader, model_loader = loaders
    with pytest.raises(InvalidInputError) as exc:
        load_detector(model_id, client=FakeClient("{}"))
    assert exc.value.code == "unknown_model_id"
    assert exc.value.param == "model_id"
    for known in ENCODER_IDS + GENERATIVE_IDS:
        assert known in exc.value.message
    tok_loader.assert_not_called()
    model_loader.assert_not_called()


def test_generative_id_without_a_client_raises_client_required():
    with pytest.raises(ConfigurationError) as exc:
        load_detector(GENERATIVE_ID)
    assert exc.value.code == "client_required"
    assert exc.value.param == "client"


def test_client_for_an_encoder_id_is_rejected_before_loading(loaders):
    tok_loader, model_loader = loaders
    with pytest.raises(ConfigurationError) as exc:
        load_detector(ENCODER_ID, client=FakeClient("{}"))
    assert (exc.value.code, exc.value.param) == ("invalid_config", "client")
    tok_loader.assert_not_called()
    model_loader.assert_not_called()


@pytest.mark.parametrize(
    ("arguments", "param"),
    [
        ({"device": "cpu"}, "device"),
        ({"taxonomy_head": "org/head"}, "taxonomy_head"),
        ({"zero_shot": True}, "zero_shot"),
        ({"temperature": "hot"}, "config.temperature"),
        ({"config": GenerativeConfig(), "verify": True}, "config"),
    ],
)
def test_arguments_a_generative_id_does_not_accept_raise_invalid_config(arguments, param):
    with pytest.raises(ConfigurationError) as exc:
        load_detector(GENERATIVE_ID, client=FakeClient("{}"), **arguments)
    assert (exc.value.code, exc.value.param) == ("invalid_config", param)


def test_invalid_encoder_options_raise_before_loading(loaders):
    tok_loader, _ = loaders
    with pytest.raises(ConfigurationError) as exc:
        load_detector(ENCODER_ID, max_length=0)
    assert (exc.value.code, exc.value.param) == ("invalid_config", "max_length")
    with pytest.raises(ConfigurationError) as exc:
        load_detector(ENCODER_ID, config=EncoderConfig(), lang="de")
    assert (exc.value.code, exc.value.param) == ("invalid_config", "config")
    tok_loader.assert_not_called()


def test_there_is_no_public_way_to_register_and_no_rag_fact_checker_entry():
    assert registry.__all__ == ["SAFESPANS_MODELS", "load_detector", "support_matrix"]
    assert [name for name in vars(registry) if "register" in name.lower()] == []
    assert [name for name in detectors.__all__ if "regist" in name.lower()] == []
    assert RAGFactCheckerDetector not in registry._REGISTRY.values()
    assert set(registry._REGISTRY.values()) == {
        EncoderDetector,
        GenerativeDetector,
        VelaDetector,
        AuditDetector,
        SafeSpansDetector,
    }
