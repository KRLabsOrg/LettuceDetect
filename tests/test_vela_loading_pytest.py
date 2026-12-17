"""Tests for the one loading rule of the Vela and audit models: offline, with a fake hub.

A hub id is downloaded as real files into ``local_dir``, one folder per repo, and the model is
loaded from that folder. The fake hub writes the files a download would and records each call;
the model library and the package runtimes are fakes too. Nothing is recorded from a real model.
"""

from __future__ import annotations

import json
import socket
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from lettucedetect.detectors import AuditDetector, VelaConfig, VelaDetector
from lettucedetect.detectors.errors import ConfigurationError, UpstreamError
from lettucedetect.detectors.types import PromptInput
from lettucedetect.detectors.vela import DEFAULT_MODELS_DIR
from tests.test_vela_detector_pytest import FakeVela

# An autouse fixture: forget a fake package's modules after each test.
from tests.test_vela_local_package_pytest import (
    clean_modules,  # noqa: F401
    make_package,
)

SHA = "e" * 40
VELA_03B = "vllm-sr/Vela-2.0-0.3B"
REQUEST = PromptInput(prompt="The capital of France is Paris.", answer="It is Berlin.")


class FakeHub:
    """Stand-in for ``snapshot_download``: writes a repo's files into ``local_dir`` as real files.

    ``files`` maps a repo id to its files, by name; a repo that is not there is a hub error. The
    commit of every download is ``commit``, recorded the way the hub records it in the folder.
    """

    def __init__(self) -> None:
        """Start with no repos and no calls."""
        self.files: dict[str, dict[str, str]] = {}
        self.calls: list[dict[str, Any]] = []
        self.commit = SHA

    def __call__(self, repo_id: str, **kwargs: Any) -> str:  # noqa: ANN401
        """Download ``repo_id`` into ``local_dir``, or fail as the hub does for an unknown repo."""
        self.calls.append({"repo_id": repo_id, **kwargs})
        if repo_id not in self.files:
            raise OSError(f"{repo_id} is not on the hub")
        folder = Path(kwargs["local_dir"])
        meta = folder / ".cache" / "huggingface" / "download"
        meta.mkdir(parents=True, exist_ok=True)
        for name, text in self.files[repo_id].items():
            (folder / name).parent.mkdir(parents=True, exist_ok=True)
            (folder / name).write_text(text, encoding="utf-8")
            (meta / f"{name}.metadata").parent.mkdir(parents=True, exist_ok=True)
            (meta / f"{name}.metadata").write_text(f"{self.commit}\netag\n1.0\n")
        return str(folder)


@pytest.fixture
def hub(monkeypatch):
    """Serve a fake hub with the network blocked; yield it."""

    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("the network was used")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    fake = FakeHub()
    fake.files[VELA_03B] = {"config.json": '{"model_type": "vela2-unified"}'}
    with patch("lettucedetect.detectors.vela_package.snapshot_download", fake):
        yield fake


@pytest.fixture
def auto_model():
    """Patch ``AutoModel.from_pretrained`` to return a fake Vela 2.0 model; yield the mock."""
    model = MagicMock()
    model.system_one.side_effect = FakeVela().system_one
    loader = MagicMock(return_value=model)
    with patch("lettucedetect.detectors.vela.AutoModel.from_pretrained", loader):
        yield loader


# -- the loading rule ----------------------------------------------------------------------------


def test_a_hub_id_is_downloaded_as_real_files_into_local_dir_and_loaded_from_there(
    hub, auto_model, tmp_path
):
    detector = VelaDetector.from_pretrained(VELA_03B, revision=SHA, local_dir=tmp_path)

    folder = tmp_path / "vllm-sr" / "Vela-2.0-0.3B"
    (call,) = hub.calls
    assert call["repo_id"] == VELA_03B
    assert Path(call["local_dir"]) == folder
    assert call["revision"] == SHA
    assert (folder / "config.json").is_file()
    assert not (folder / "config.json").is_symlink()
    assert auto_model.call_args.args == (str(folder),)
    assert auto_model.call_args.kwargs["trust_remote_code"] is True
    assert detector.model_id == VELA_03B
    assert [s.text for s in detector.detect(REQUEST).spans] == ["Berlin"]


def test_each_repo_gets_its_own_folder_under_the_same_local_dir(hub, auto_model, tmp_path):
    hub.files["vllm-sr/Vela-2.0-0.8B"] = {"config.json": '{"model_type": "vela2-decoder"}'}

    VelaDetector.from_pretrained(VELA_03B, local_dir=tmp_path)
    VelaDetector.from_pretrained("vllm-sr/Vela-2.0-0.8B", local_dir=tmp_path)

    assert [Path(c["local_dir"]) for c in hub.calls] == [
        tmp_path / "vllm-sr" / "Vela-2.0-0.3B",
        tmp_path / "vllm-sr" / "Vela-2.0-0.8B",
    ]


def test_local_dir_defaults_to_a_folder_under_the_user_cache(hub, auto_model, tmp_path):
    assert DEFAULT_MODELS_DIR == Path.home() / ".cache" / "lettucedetect" / "models"
    with patch("lettucedetect.detectors.vela_package.DEFAULT_MODELS_DIR", tmp_path):
        VelaDetector.from_pretrained(VELA_03B, revision=SHA)

    assert Path(hub.calls[0]["local_dir"]) == tmp_path / "vllm-sr" / "Vela-2.0-0.3B"


def test_an_existing_folder_is_handed_to_the_hub_to_bring_up_to_date_and_is_reused(
    hub, auto_model, tmp_path
):
    VelaDetector.from_pretrained(VELA_03B, local_dir=tmp_path)
    hub.files[VELA_03B] = {}  # the hub writes nothing new: the folder is up to date

    detector = VelaDetector.from_pretrained(VELA_03B, local_dir=tmp_path)

    assert len(hub.calls) == 2
    assert auto_model.call_args.args == (str(tmp_path / "vllm-sr" / "Vela-2.0-0.3B"),)
    assert detector.model_version == SHA


def test_the_usage_carries_the_commit_the_folder_was_downloaded_at(hub, auto_model, tmp_path):
    detector = VelaDetector.from_pretrained(
        VELA_03B, revision="main", local_dir=tmp_path, model_version="mine"
    )

    assert detector.detect(REQUEST).usage[0].model_version == SHA


@pytest.mark.parametrize(("revision", "warned"), [(None, True), ("main", True), (SHA, False)])
def test_a_hub_id_not_pinned_to_a_full_commit_says_so_in_every_result(
    hub, auto_model, tmp_path, revision, warned
):
    detector = VelaDetector.from_pretrained(VELA_03B, revision=revision, local_dir=tmp_path)

    codes = [w.code for w in detector.detect(REQUEST).warnings]
    assert ("unpinned_revision" in codes) is warned


def test_the_hub_options_reach_the_download_and_the_rest_only_the_model_loader(
    hub, auto_model, tmp_path
):
    VelaDetector.from_pretrained(
        VELA_03B,
        local_dir=tmp_path,
        token="secret",  # noqa: S106
        local_files_only=True,
        torch_dtype="auto",
    )

    call = hub.calls[0]
    assert call["token"] == "secret"  # noqa: S105
    assert call["local_files_only"] is True
    assert "torch_dtype" not in call
    assert auto_model.call_args.kwargs["torch_dtype"] == "auto"


def test_a_local_folder_is_loaded_in_place_and_nothing_is_downloaded(hub, auto_model, tmp_path):
    (tmp_path / "config.json").write_text('{"model_type": "vela2-unified"}')

    detector = VelaDetector.from_pretrained(str(tmp_path), model_version=SHA)

    assert hub.calls == []
    assert auto_model.call_args.args == (str(tmp_path),)
    assert detector.model_version == SHA


def test_local_dir_with_a_local_folder_is_refused(hub, auto_model, tmp_path):
    (tmp_path / "config.json").write_text('{"model_type": "vela2-unified"}')

    with pytest.raises(ConfigurationError) as info:
        VelaDetector.from_pretrained(str(tmp_path), local_dir=tmp_path / "elsewhere")

    assert info.value.param == "local_dir"
    auto_model.assert_not_called()


def test_a_download_that_fails_is_an_upstream_error_and_loads_nothing(hub, auto_model, tmp_path):
    with pytest.raises(UpstreamError) as info:
        VelaDetector.from_pretrained("org/missing", local_dir=tmp_path)

    assert info.value.code == "model_load_failed"
    auto_model.assert_not_called()


def test_a_malformed_hub_id_is_a_configuration_error_before_any_download(hub, auto_model):
    with pytest.raises(ConfigurationError) as info:
        VelaDetector.from_pretrained("a/b/c")

    assert info.value.code == "model_load_failed"
    assert hub.calls == []


# -- the dialect of a registered id --------------------------------------------------------------


def test_a_registered_id_loads_with_its_registered_dialect(hub, auto_model, tmp_path):
    hub.files["vllm-sr/vela3-lite"] = _d3_files()
    with patch("lettucedetect.detectors.vela.importlib.util.find_spec", return_value=object()):
        detector = VelaDetector.from_pretrained(
            "vllm-sr/vela3-lite", local_dir=tmp_path, device="cpu"
        )

    assert detector.dialect == "vela3_d3"


def test_a_mirror_names_its_dialect_and_otherwise_is_vela_2(hub, auto_model, tmp_path):
    hub.files["me/mirror"] = _d3_files()
    hub.files["me/other"] = {"config.json": "{}"}
    with patch("lettucedetect.detectors.vela.importlib.util.find_spec", return_value=object()):
        mirror = VelaDetector.from_pretrained(
            "me/mirror", local_dir=tmp_path, device="cpu", dialect="vela3_d3"
        )
    other = VelaDetector.from_pretrained("me/other", local_dir=tmp_path)

    assert (mirror.dialect, other.dialect) == ("vela3_d3", "vela2")


@pytest.mark.parametrize("call", ["dialect", "id"])
def test_vela_detector_refuses_the_audit_dialect_and_points_to_audit_detector(hub, call):
    with pytest.raises(ConfigurationError) as info:
        if call == "dialect":
            VelaDetector.from_pretrained("org/name", dialect="audit")
        else:
            VelaDetector.from_pretrained("KRLabsOrg/audit-small")

    assert info.value.code == "invalid_config"
    assert info.value.param == {"dialect": "dialect", "id": "model_id"}[call]
    assert "AuditDetector" in str(info.value)
    assert hub.calls == []


def test_vela_detector_built_on_a_model_refuses_the_audit_dialect():
    with pytest.raises(ConfigurationError) as info:
        VelaDetector(FakeVela(), dialect="audit")

    assert info.value.param == "dialect"
    assert "AuditDetector" in str(info.value)


def test_from_local_package_is_gone():
    assert not hasattr(VelaDetector, "from_local_package")


# -- a Vela 3 package by its hub id --------------------------------------------------------------


def test_a_vela3_package_is_downloaded_and_loaded_by_its_own_runtime(hub, tmp_path, monkeypatch):

    source = make_package(tmp_path / "src", "vela3-fast")
    hub.files["vllm-sr/vela3-fast"] = {
        p.name: p.read_text(encoding="utf-8") for p in source.iterdir()
    }
    monkeypatch.setattr("lettucedetect.detectors.vela._transformers_version", lambda: "5.17.0")
    monkeypatch.setattr(
        "lettucedetect.detectors.vela.importlib.util.find_spec", lambda name: object()
    )

    detector = VelaDetector.from_pretrained("vllm-sr/vela3-fast", local_dir=tmp_path / "models")

    assert detector.dialect == "vela3"
    assert detector.model_id == "vllm-sr/vela3-fast"
    assert detector.model_version == SHA
    assert detector.model.path == tmp_path / "models" / "vllm-sr" / "vela3-fast"


# -- AuditDetector -------------------------------------------------------------------------------


def test_audit_detector_has_from_pretrained_and_no_server():
    assert callable(AuditDetector.from_pretrained)
    assert not hasattr(AuditDetector, "from_server")


def test_audit_detector_reuses_vela_config():
    detector = AuditDetector(MagicMock(), config=VelaConfig(signals=("pii",)))

    assert detector.dialect == "audit"
    assert detector.config.signals == ("pii",)


def _d3_files() -> dict[str, str]:
    """Return the files of a made-up d3 package that hold its wording."""
    from tests.test_vela3_d3_pytest import _package_files

    return {name: json.dumps(content) for name, content in _package_files().items()}
