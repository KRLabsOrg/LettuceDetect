"""Tests for ``VelaDetector.from_pretrained``: offline with a fake loader, plus one real-model test."""

from __future__ import annotations

import logging
import socket
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import torch

from lettucedetect.detectors.errors import ConfigurationError, UpstreamError
from lettucedetect.detectors.types import Chunk, PromptInput, SourcesInput
from lettucedetect.detectors.vela import VelaConfig, VelaDetector
from tests.test_vela_detector_pytest import FakeVela

REQUEST = PromptInput(prompt="The capital of France is Paris.", answer="It is Berlin.")
SHA_MAIN = "a" * 40
SHA_V1 = "b" * 40
SECRET_PROMPT = "ZEBRA-PROMPT-TEXT"  # noqa: S105
SECRET_ANSWER = "ZEBRA-ANSWER-TEXT Berlin"  # noqa: S105

# The Vela 2.0 0.3B commit the real-model test runs against.
VELA_03B = "vllm-sr/Vela-2.0-0.3B"
VELA_03B_REVISION = "d6f03aa9baca4f9017fa8f8e9c2764d3bed3f409"


@pytest.fixture
def loader():
    """Patch ``AutoModel.from_pretrained`` to return a fake model; yield the model and the mock."""
    model = MagicMock()
    model.system_one.side_effect = FakeVela().system_one
    model_loader = MagicMock(return_value=model)
    with patch("lettucedetect.detectors.vela.AutoModel.from_pretrained", model_loader):
        yield model, model_loader


@pytest.fixture
def offline_cache(tmp_path, monkeypatch):
    """Build a Hugging Face cache with ``org/name`` at two revisions, with the network blocked."""
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")

    def no_network(*args: object, **kwargs: object) -> None:
        raise AssertionError("network used")

    monkeypatch.setattr(socket.socket, "connect", no_network)
    repo = tmp_path / "hub" / "models--org--name"
    for sha in (SHA_MAIN, SHA_V1):
        (repo / "snapshots" / sha).mkdir(parents=True)
        (repo / "snapshots" / sha / "config.json").write_text("{}")
    (repo / "refs").mkdir()
    (repo / "refs" / "main").write_text(SHA_MAIN)
    (repo / "refs" / "v1").write_text(SHA_V1)
    return tmp_path / "hub"


def test_loads_with_trust_remote_code_and_revision_and_moves_the_model(loader):
    model, model_loader = loader
    detector = VelaDetector.from_pretrained(
        "org/name",
        revision="v1",
        device="cpu",
        config=VelaConfig(threshold=0.4),
        local_files_only=True,
        trust_remote_code=False,
    )
    model_loader.assert_called_once_with(
        "org/name", local_files_only=True, revision="v1", trust_remote_code=True
    )
    model.to.assert_called_once_with(torch.device("cpu"))
    model.eval.assert_called_once_with()
    assert detector.model is model
    assert detector.model_id == "org/name"
    assert detector.config.threshold == 0.4
    assert [s.text for s in detector.detect(REQUEST).spans] == ["Berlin"]


def _codes(detector: VelaDetector) -> list[str]:
    return [warning.code for warning in detector.detect(REQUEST).warnings]


@pytest.mark.parametrize("revision", [None, "main", "v1", "a" * 7])
def test_a_hub_model_not_pinned_to_a_commit_says_so_in_every_result(loader, revision):
    detector = VelaDetector.from_pretrained("org/name", revision=revision)

    assert "unpinned_revision" in _codes(detector)


def test_a_hub_model_pinned_to_a_commit_carries_no_pinning_warning(loader):
    detector = VelaDetector.from_pretrained("org/name", revision=SHA_V1)

    assert "unpinned_revision" not in _codes(detector)


def test_a_commit_hash_in_capitals_is_a_commit(loader):
    detector = VelaDetector.from_pretrained("org/name", revision=SHA_V1.upper())

    assert "unpinned_revision" not in _codes(detector)


def test_the_pinning_warning_says_what_to_do_and_never_quotes_the_request(loader):
    detector = VelaDetector.from_pretrained("org/name", revision="main")

    warning = next(w for w in detector.detect(REQUEST).warnings if w.code == "unpinned_revision")
    assert "revision" in warning.message
    assert SECRET_PROMPT not in warning.message


def test_a_local_folder_is_pinned_by_the_version_the_caller_gives(loader, tmp_path):
    _model_folder(tmp_path)
    unpinned = VelaDetector.from_pretrained(str(tmp_path), model_version="v1")
    pinned = VelaDetector.from_pretrained(str(tmp_path), model_version=SHA_V1)

    assert "unpinned_revision" in _codes(unpinned)
    assert "unpinned_revision" not in _codes(pinned)


def test_a_detector_built_from_a_loaded_model_has_nothing_to_pin():
    detector = VelaDetector(FakeVela())

    assert "unpinned_revision" not in _codes(detector)


def test_hub_id_reports_the_resolved_commit(loader, offline_cache):
    detector = VelaDetector.from_pretrained("org/name", cache_dir=str(offline_cache))
    assert detector.model_version == SHA_MAIN
    assert detector.detect(REQUEST).usage[0].model_version == SHA_MAIN


def test_hub_id_follows_the_requested_revision(loader, offline_cache):
    detector = VelaDetector.from_pretrained(
        "org/name", revision="v1", model_version="mine", cache_dir=str(offline_cache)
    )
    assert detector.model_version == SHA_V1


def test_callers_version_is_the_fallback_when_nothing_is_cached(loader, offline_cache):
    kwargs: dict[str, Any] = {"cache_dir": str(offline_cache)}
    assert VelaDetector.from_pretrained("other/model", **kwargs).model_version is None
    assert (
        VelaDetector.from_pretrained("other/model", model_version="v7", **kwargs).model_version
        == "v7"
    )


def test_local_path_uses_the_callers_version_and_no_cache_lookup(loader, tmp_path):
    _model_folder(tmp_path)
    boom = MagicMock(side_effect=AssertionError("cache consulted"))
    with patch("lettucedetect.detectors.encoder.try_to_load_from_cache", boom):
        detector = VelaDetector.from_pretrained(str(tmp_path), model_version="2026-11")
    assert detector.model_version == "2026-11"
    boom.assert_not_called()


def test_model_loaded_is_logged_exactly_once_at_info(loader, offline_cache, caplog):
    caplog.set_level(logging.DEBUG)
    detector = VelaDetector.from_pretrained("org/name", device="cpu", cache_dir=str(offline_cache))
    detector.detect(PromptInput(prompt=SECRET_PROMPT, answer=SECRET_ANSWER))
    loud = [r for r in caplog.records if r.levelno >= logging.INFO]
    assert len(loud) == 1
    record = loud[0]
    assert (record.name, record.event) == ("lettucedetect.detectors.vela", "model_loaded")
    assert record.args[:3] == ("org/name", SHA_MAIN, torch.device("cpu"))
    assert SECRET_PROMPT not in caplog.text
    assert SECRET_ANSWER not in caplog.text


def test_old_transformers_raises_missing_dependency(loader):
    _, model_loader = loader
    with (
        patch("lettucedetect.detectors.vela._transformers_version", return_value="4.48.3"),
        pytest.raises(ConfigurationError) as exc,
    ):
        VelaDetector.from_pretrained("org/name")
    assert exc.value.code == "missing_dependency"
    assert "lettucedetect[vela]" in exc.value.message
    model_loader.assert_not_called()


# The transformers each Vela 2.0 size needs: the 0.3B encoder keeps 4.57, the decoders need 5.17.
ENCODER_SIZES = ["vllm-sr/Vela-2.0-0.3B"]
DECODER_SIZES = ["vllm-sr/Vela-2.0-0.8B", "vllm-sr/Vela-2.0-4B", "vllm-sr/Vela-2.0-9B"]


def _model_folder(folder: Path) -> None:
    """Make ``folder`` look like a saved encoder: a ``config.json`` naming its model type."""
    (folder / "config.json").write_text('{"model_type": "vela2-unified"}')


def _load_with_transformers(version: str, model_id: str) -> VelaDetector:
    with patch("lettucedetect.detectors.vela._transformers_version", return_value=version):
        return VelaDetector.from_pretrained(model_id)


@pytest.mark.parametrize("model_id", ENCODER_SIZES)
def test_the_03b_encoder_keeps_its_transformers_minimum(loader, model_id):
    assert _load_with_transformers("4.57.0", model_id).model_id == model_id
    with pytest.raises(ConfigurationError) as exc:
        _load_with_transformers("4.56.2", model_id)
    assert exc.value.code == "missing_dependency"
    assert "transformers>=4.57" in exc.value.message
    assert "lettucedetect[vela]" in exc.value.message


@pytest.mark.parametrize("model_id", DECODER_SIZES)
def test_a_decoder_needs_transformers_5_17(loader, model_id):
    _, model_loader = loader
    assert _load_with_transformers("5.17.0", model_id).model_id == model_id
    model_loader.reset_mock()
    with pytest.raises(ConfigurationError) as exc:
        _load_with_transformers("5.16.9", model_id)
    assert exc.value.code == "missing_dependency"
    assert "transformers>=5.17" in exc.value.message
    assert model_id.rsplit("/", 1)[1] in exc.value.message
    assert "lettucedetect[vela]" in exc.value.message
    model_loader.assert_not_called()


@pytest.mark.parametrize(
    "model_id",
    [
        "vllm-sr/Vela-2.0-4B/",
        "org/vela-2.0-9b",
        "org/Vela-2-0.8B",
        "org/vela_2.0_4b",
        "Vela-2.0-9B",
    ],
)
def test_a_mirror_or_a_variant_of_a_decoder_name_is_still_a_decoder(loader, model_id):
    with pytest.raises(ConfigurationError) as exc:
        _load_with_transformers("5.16.0", model_id)
    assert "transformers>=5.17" in exc.value.message


@pytest.mark.parametrize(
    "model_id", ["org/foo-Vela-2.0-0.3B", "org/vela-2.0-0.3b-4bit", "org/name"]
)
def test_any_other_name_keeps_the_encoder_minimum(loader, model_id):
    assert _load_with_transformers("4.57.0", model_id).model_id == model_id


def test_a_decoder_is_recognised_by_its_model_type_in_a_local_folder(loader, tmp_path):
    (tmp_path / "config.json").write_text('{"model_type": "vela2-decoder"}')
    with pytest.raises(ConfigurationError) as exc:
        _load_with_transformers("4.57.0", str(tmp_path))
    assert "transformers>=5.17" in exc.value.message
    assert _load_with_transformers("5.17.0", str(tmp_path)).model_id == str(tmp_path)


def test_an_encoder_in_a_local_folder_keeps_the_encoder_minimum(loader, tmp_path):
    (tmp_path / "config.json").write_text('{"model_type": "vela2-unified"}')
    assert _load_with_transformers("4.57.0", str(tmp_path)).model_id == str(tmp_path)


@pytest.mark.parametrize("config", [None, "folder", "not json", "[]"])
def test_a_local_folder_without_a_readable_config_is_refused_before_loading(
    loader, tmp_path, config
):
    if config == "folder":
        (tmp_path / "config.json").mkdir()  # there, but not a file that can be read
    elif config is not None:
        (tmp_path / "config.json").write_text(config)
    _, model_loader = loader

    with pytest.raises(ConfigurationError) as exc:
        _load_with_transformers("5.17.0", str(tmp_path))

    assert exc.value.code == "invalid_config"
    assert exc.value.param == "model_id"
    assert "config.json" in exc.value.message
    model_loader.assert_not_called()


def test_missing_runtime_package_raises_missing_dependency(loader):
    with (
        patch("lettucedetect.detectors.vela.importlib.util.find_spec", return_value=None),
        pytest.raises(ConfigurationError) as exc,
    ):
        VelaDetector.from_pretrained("org/name")
    assert exc.value.code == "missing_dependency"
    assert "lettucedetect[vela]" in exc.value.message


def test_import_error_from_the_model_code_raises_missing_dependency(loader):
    _, model_loader = loader
    model_loader.side_effect = ImportError("requires the following packages: fla")
    with pytest.raises(ConfigurationError) as exc:
        VelaDetector.from_pretrained("org/name")
    assert exc.value.code == "missing_dependency"
    assert "lettucedetect[vela]" in exc.value.message
    assert isinstance(exc.value.__cause__, ImportError)


def test_loader_failure_for_a_hub_id_is_an_upstream_error(loader):
    _, model_loader = loader
    model_loader.side_effect = OSError("not found")
    with pytest.raises(UpstreamError) as exc:
        VelaDetector.from_pretrained("org/name")
    assert exc.value.code == "model_load_failed"


def test_loader_failure_for_a_local_path_is_a_configuration_error(loader, tmp_path):
    _model_folder(tmp_path)
    _, model_loader = loader
    model_loader.side_effect = OSError("no weights")
    with pytest.raises(ConfigurationError) as exc:
        VelaDetector.from_pretrained(str(tmp_path))
    assert exc.value.code == "model_load_failed"


@pytest.mark.model_download
def test_real_vela_03b_flags_the_unsupported_day():
    detector = VelaDetector.from_pretrained(VELA_03B, revision=VELA_03B_REVISION, device="cpu")
    request = SourcesInput(
        question="When does it ship?",
        sources=[Chunk(id="doc-1", text="Ships Friday.")],
        answer="Ships Monday.",
    )
    result = detector.detect(request, min_score=0.5)
    assert any("Monday" in span.text for span in result.spans)
    for span in result.spans:
        assert request.answer is not None
        assert request.answer[span.start : span.end] == span.text
    usage = result.usage[0]
    assert (usage.model_id, usage.model_version) == (VELA_03B, VELA_03B_REVISION)
    assert usage.units["sources"] == 1
    assert usage.units["input_tokens"] > 0
    assert result.warnings == []
