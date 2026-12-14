"""Load a local Vela 3 package: its wording from its own files, its runtime from its own code.

A Vela 3 package (Vela 3 fast, Vela 3.1 fast, Vela 3.1 pico) is a folder. Its runtime,
``vela3_encoder.Vela3Encoder``, imports the folder's other Python files by bare module name, and
those names are the same in every package with different code behind them. Python keeps one module
per name, so a second, different package in a process would silently run on the first one's
modules. It is refused here instead, and the caller is pointed to a server for the second.

Nothing here downloads, reads the environment or writes a file. What does run is the package's own
Python code, so load a copy you have reviewed.
"""

from __future__ import annotations

import contextlib
import importlib
import json
import sys
import threading
from pathlib import Path
from typing import Any

from lettucedetect.detectors.errors import ConfigurationError
from lettucedetect.detectors.vela_dialects import (
    VELA3_POSITIVE_OPTIONS,
    SpanSchema,
    Vela3Wording,
)

__all__ = ["LOCAL_FAMILIES", "load_runtime", "read_package"]

# The families a local package can belong to, which name the dialect that talks to them.
LOCAL_FAMILIES = ("vela3",)

# The Python files of a package that import each other by bare module name.
_BARE_MODULES = ("vela3_encoder", "vela3_schema", "ub_d3_common", "render31", "pico_schema")
_REQUIRED_FILES = ("vela3_encoder.py", "vela3_config.json", "router_questions.json")

# The router question of each score, by the id the package's ``router_questions.json`` gives it.
_ROUTER_IDS = {
    "attack": ("attack", VELA3_POSITIVE_OPTIONS[("attack", "request")]),
    "unsafe_request": ("p_harm", VELA3_POSITIVE_OPTIONS[("unsafe", "request")]),
    "unsafe_answer": ("r_harm", VELA3_POSITIVE_OPTIONS[("unsafe", "answer")]),
}

_load_lock = threading.Lock()


def _not_a_package(reason: str) -> ConfigurationError:
    """Build the error for a folder that is not a loadable Vela 3 package."""
    return ConfigurationError(
        f"The folder is not a Vela 3 package: {reason}.", code="model_load_failed", param="path"
    )


def _read_json(folder: Path, name: str) -> dict[str, Any]:
    """Return the JSON object in ``folder / name``."""
    try:
        data = json.loads((folder / name).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise _not_a_package(f"{name} is missing or is not JSON") from exc
    if not isinstance(data, dict):
        raise _not_a_package(f"{name} is not a JSON object")
    return data


def _schema(config: dict[str, Any], key: str) -> SpanSchema:
    """Return the span schema ``span.schemas.<key>`` of ``vela3_config.json``."""
    span = config.get("span")
    schemas = span.get("schemas") if isinstance(span, dict) else None
    schema = schemas.get(key) if isinstance(schemas, dict) else None
    question = schema.get("question") if isinstance(schema, dict) else None
    labels = schema.get("labels") if isinstance(schema, dict) else None
    if not (
        isinstance(question, str)
        and question
        and isinstance(labels, dict)
        and labels
        and all(isinstance(k, str) and isinstance(v, str) for k, v in labels.items())
    ):
        raise _not_a_package(
            f"vela3_config.json has no span.schemas.{key} with a question and labels"
        )
    return SpanSchema(question, dict(labels))


def _router_question(questions: dict[str, Any], key: str) -> str:
    """Return the text of the router question ``key`` of ``router_questions.json``."""
    ident, option = _ROUTER_IDS[key]
    for text, entry in questions.items():
        options = entry.get("options") if isinstance(entry, dict) else None
        if (
            isinstance(entry, dict)
            and entry.get("id") == ident
            and entry.get("type") == "choice"
            and isinstance(options, dict)
            and option in options
        ):
            return text
    raise _not_a_package(
        f"router_questions.json has no choice question {ident!r} with the option {option!r}"
    )


def read_package(folder: Path) -> tuple[str, Vela3Wording]:
    """Return the name and the wording of the package in ``folder``, read from its own files.

    :param folder: the package folder.
    :return: the package's name (``vela3_config.json``) and its wording.
    :raises ConfigurationError: (``model_load_failed``) ``folder`` is not a folder, a file is
        missing or unreadable, or the files lack a question or a label set that a signal needs.
    """
    if not folder.is_dir():
        raise _not_a_package("it is not a folder")
    for name in _REQUIRED_FILES:
        if not (folder / name).is_file():
            raise _not_a_package(f"{name} is missing")
    config = _read_json(folder, "vela3_config.json")
    name = config.get("name")
    if not isinstance(name, str) or not name:
        raise _not_a_package("vela3_config.json has no name")
    questions = _read_json(folder, "router_questions.json").get("questions")
    if not isinstance(questions, dict):
        raise _not_a_package("router_questions.json has no questions")
    return name, Vela3Wording(
        pii=_schema(config, "pii"),
        toxic=_schema(config, "toxic"),
        halu=_schema(config, "halu"),
        attack=_router_question(questions, "attack"),
        unsafe_request=_router_question(questions, "unsafe_request"),
        unsafe_answer=_router_question(questions, "unsafe_answer"),
    )


def _refuse_a_second_package(folder: Path) -> None:
    """Raise if a module a package imports by bare name was loaded from another folder."""
    here = folder.resolve()
    for name in _BARE_MODULES:
        file = getattr(sys.modules.get(name), "__file__", None)
        if file and Path(file).parent.resolve() != here:
            raise ConfigurationError(
                "Another Vela package is already loaded in this process, and two packages cannot "
                "share one: their modules have the same names. Serve this package and call it "
                "with VelaDetector.from_server instead.",
                code="invalid_config",
                param="path",
            )


def load_runtime(folder: Path, device: object | None = None) -> Any:  # noqa: ANN401
    """Import the package's ``Vela3Encoder`` and load it from ``folder``.

    The folder is on the import path only while the package loads. This runs the package's own
    Python code.

    :param folder: the package folder.
    :param device: passed to the package as text; its own default (CUDA if there is one, else
        CPU) when ``None``.
    :raises ConfigurationError: (``invalid_config``) another package's modules are loaded.
    :raises ImportError: the package's code imports something that is not installed.
    :raises OSError: a file of the package cannot be read.
    """
    options = {} if device is None else {"device": str(device)}
    with _load_lock:
        _refuse_a_second_package(folder)
        sys.path.insert(0, str(folder))
        try:
            module = importlib.import_module("vela3_encoder")
            return module.Vela3Encoder.load(str(folder), **options)
        finally:
            with contextlib.suppress(ValueError):
                sys.path.remove(str(folder))
