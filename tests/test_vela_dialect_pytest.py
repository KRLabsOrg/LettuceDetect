"""Tests for the ``dialect`` argument of the Vela detector constructors: offline."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from lettucedetect.detectors import VelaDetector
from lettucedetect.detectors.errors import ConfigurationError
from tests.test_vela_detector_pytest import SOURCES, FakeVela


def test_plain_constructor_defaults_to_vela2_and_detects():
    detector = VelaDetector(FakeVela())
    assert detector.dialect == "vela2"
    assert detector.detect(SOURCES).spans


def test_plain_constructor_accepts_vela2_by_name():
    assert VelaDetector(FakeVela(), dialect="vela2").dialect == "vela2"


def test_from_server_defaults_to_vela2():
    with VelaDetector.from_server("http://127.0.0.1:8001", model="m") as detector:
        assert detector.dialect == "vela2"


def test_from_pretrained_defaults_to_vela2(tmp_path):
    with (
        patch("lettucedetect.detectors.vela.AutoModel.from_pretrained", return_value=MagicMock()),
        patch("lettucedetect.detectors.vela._check_decoder_runtime"),
        patch("lettucedetect.detectors.vela.download_model", return_value=(tmp_path, None)),
    ):
        assert VelaDetector.from_pretrained("org/name").dialect == "vela2"


@pytest.mark.parametrize("name", ["vela9", "", "VELA2"])
def test_unknown_dialect_raises_invalid_config_on_the_constructor(name):
    with pytest.raises(ConfigurationError) as info:
        VelaDetector(FakeVela(), dialect=name)
    assert info.value.code == "invalid_config"
    assert info.value.param == "dialect"


def test_unknown_dialect_raises_on_from_server():
    with pytest.raises(ConfigurationError) as info:
        VelaDetector.from_server("http://127.0.0.1:8001", model="m", dialect="vela9")
    assert info.value.param == "dialect"


def test_unknown_dialect_raises_on_from_pretrained_before_loading():
    loader = MagicMock()
    with (
        patch("lettucedetect.detectors.vela.AutoModel.from_pretrained", loader),
        patch("lettucedetect.detectors.vela._check_decoder_runtime"),
        pytest.raises(ConfigurationError) as info,
    ):
        VelaDetector.from_pretrained("org/name", dialect="vela9")
    assert info.value.param == "dialect"
    loader.assert_not_called()
