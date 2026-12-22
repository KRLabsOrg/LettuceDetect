"""Steps shared by the detectors that load a model in process.

Placing the model, its load error and its log; the commit a hub model resolved to; the scoring
lock of a tokenizer; the error of unreadable model output; and the errors of an invalid option.
"""

from __future__ import annotations

import logging
import threading
import time
import weakref
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from huggingface_hub import try_to_load_from_cache
from huggingface_hub.errors import HFValidationError
from huggingface_hub.utils import validate_repo_id
from pydantic import ValidationError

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


def _resolved_commit(model_id: str, loader_kwargs: dict[str, Any]) -> str | None:
    """Return the Hugging Face commit that is cached for ``model_id``, or ``None``.

    Reads the snapshot directory name from the local cache, so it needs no network and
    names the revision that was just loaded (``revision`` and ``cache_dir`` are honoured).
    """
    cached = try_to_load_from_cache(
        model_id,
        "config.json",
        cache_dir=loader_kwargs.get("cache_dir"),
        revision=loader_kwargs.get("revision"),
    )
    return Path(cached).parent.name if isinstance(cached, str) else None


# Makes two racing first calls get the same scoring lock.
_LOCK_GUARD = threading.Lock()
# One scoring lock per tokenizer, by id(tokenizer). A fast tokenizer fails with "Already borrowed"
# when two threads use it at once, also through two detectors or a detector and a typer. An entry
# lives as long as a detector or typer holds its lock, and that holder holds the tokenizer, so an
# id is never reused.
_TOKENIZER_LOCKS: weakref.WeakValueDictionary[int, threading.RLock] = weakref.WeakValueDictionary()


def _tokenizer_lock(holder: Any) -> threading.RLock:  # noqa: ANN401
    """Return the scoring lock of a detector or typer, taking it on first use (not in ``__init__``).

    Detectors and typers built on the same tokenizer share one lock. The holder keeps it in
    ``_scoring_lock``.
    """
    lock = vars(holder).get("_scoring_lock")
    if lock is None:
        with _LOCK_GUARD:
            lock = vars(holder).get("_scoring_lock")
            if lock is None:
                lock = _TOKENIZER_LOCKS.get(id(holder.tokenizer))
                if lock is None:
                    lock = threading.RLock()
                    _TOKENIZER_LOCKS[id(holder.tokenizer)] = lock
                holder._scoring_lock = lock
    return lock


def _state_without_lock(holder: Any) -> dict[str, Any]:  # noqa: ANN401
    """Return the state to pickle or copy: a lock cannot be pickled, and a copy takes its own."""
    state = vars(holder).copy()
    state.pop("_scoring_lock", None)
    return state


def _invalid_output_error() -> UpstreamError:
    """Build the error for model output that is no valid result; the caller chains the cause."""
    return UpstreamError(
        "The model returned scores or offsets that do not form a valid result. Check that "
        "the model is a token classifier for this tokenizer and that its weights are intact.",
        code="invalid_model_output",
        service="encoder",
    )


def config_error(
    exc: ValidationError, config: str, codes: Mapping[str, str] | None = None
) -> ConfigurationError:
    """Build the error of a config's first invalid option; the caller chains ``exc``.

    :param exc: what pydantic raised for the config.
    :param config: the config class's name, which the message names.
    :param codes: the code of an option whose error is not ``invalid_config``; an unknown option
        is always ``invalid_config``.
    """
    first = exc.errors(include_input=False, include_url=False)[0]
    param = str(first["loc"][0]) if first["loc"] else None
    code = (codes or {}).get(param or "", "invalid_config")
    if first["type"] == "extra_forbidden":
        code = "invalid_config"
    return ConfigurationError(
        f"Invalid {config} option {param!r}; see the {config} docstring.", code=code, param=param
    )


def invalid_option(message: str, param: str) -> ConfigurationError:
    """Build the error for an option that is not valid together with the others."""
    return ConfigurationError(message, code="invalid_config", param=param)
