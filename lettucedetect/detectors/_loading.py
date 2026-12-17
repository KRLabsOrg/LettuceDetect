"""Steps shared by the detectors that load a model in process: placing it, its load error, its log."""

from __future__ import annotations

import logging
import time
from typing import Any

import torch
from huggingface_hub.errors import HFValidationError
from huggingface_hub.utils import validate_repo_id

from lettucedetect.detectors.errors import ConfigurationError, UpstreamError


def default_device(device: torch.device | str | None) -> torch.device:
    """Return ``device``, or CUDA when available and else CPU when it is ``None``."""
    return torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))


def place_model(model: Any, device: torch.device | str | None) -> torch.device:  # noqa: ANN401
    """Move the model to the device, set eval mode and return the device it is on."""
    placed = default_device(device)
    model.to(placed)
    model.eval()
    return placed


def model_load_error(model_id: str, is_local: bool) -> ConfigurationError | UpstreamError:
    """Build the error for a model that could not be loaded; the caller chains the cause.

    A local path is the caller's configuration, a hub id is an upstream failure. A ``model_id``
    that is not a directory and cannot be a hub id is a local path that does not exist. The
    message never carries the loader's own text, which may hold paths or tokens.
    """
    if not is_local:
        try:
            validate_repo_id(model_id)
        except HFValidationError:
            is_local = True
    if is_local:
        return ConfigurationError(
            "The model could not be loaded from the local path. Check that model_id "
            "is an existing directory with a saved model and tokenizer.",
            code="model_load_failed",
            param="model_id",
        )
    return UpstreamError(
        f"The model {model_id!r} could not be loaded. Check the id, the network or "
        "HF_HUB_OFFLINE setting and your access to the repository. If model_id is a local "
        "path, check that the directory exists.",
        code="model_load_failed",
        service="huggingface",
    )


def log_model_loaded(
    logger: logging.Logger,
    model_id: str,
    version: str | None,
    device: torch.device,
    started: float,
) -> None:
    """Log the ``model_loaded`` event on the caller's logger: ids and timing only, never customer text."""
    logger.info(
        "model loaded: model_id=%s model_version=%s device=%s load_seconds=%.1f",
        model_id,
        version,
        device,
        time.perf_counter() - started,
        extra={"event": "model_loaded"},
    )
