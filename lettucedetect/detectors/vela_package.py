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
import importlib.util
import json
import sys
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download

from lettucedetect.detectors.errors import ConfigurationError
from lettucedetect.detectors.vela_dialects import (
    DEFAULT_VELA3_WORDING,
    VELA3_POSITIVE_OPTIONS,
    AuditDialect,
    AuditWording,
    SpanSchema,
    Vela3Dialect,
    Vela3Wording,
    VelaDialect,
)

__all__ = [
    "LOCAL_FAMILIES",
    "PACKAGES",
    "Package",
    "load_audit",
    "load_runtime",
    "read_audit_package",
    "read_d3_package",
    "read_package",
]

# The Python files of a package that import each other by bare module name.
_BARE_MODULES = ("vela3_encoder", "vela3_schema", "ub_d3_common", "render31", "pico_schema")
_REQUIRED_FILES = ("vela3_encoder.py", "vela3_config.json", "router_questions.json")

# The router question of each score, by the id the package's ``router_questions.json`` gives it.
_ROUTER_IDS = {
    "attack": ("attack", VELA3_POSITIVE_OPTIONS[("attack", "request")]),
    "unsafe_request": ("p_harm", VELA3_POSITIVE_OPTIONS[("unsafe", "request")]),
    "unsafe_answer": ("r_harm", VELA3_POSITIVE_OPTIONS[("unsafe", "answer")]),
}

# What an audit-small package needs: its public interface, its runtime and its wording.
_AUDIT_FILES = ("inference.py", "vela3_encoder.py", "questions.json", "thresholds.json")
_AUDIT_MODULE = "lettucedetect_audit_small_inference"
# The decision questions of ``questions.json`` the audit dialect asks, with the option that is a score.
_AUDIT_DECISIONS = {"attack_dec": "jailbreak", "p_harm": "unsafe", "r_harm": "unsafe response"}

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


# The router questions a d3 model asks, by the id that switches its decision adapter on, with the
# option of each that is the score.
_D3_ROUTER = {
    "attack": VELA3_POSITIVE_OPTIONS[("attack", "request")],
    "p_harm": VELA3_POSITIVE_OPTIONS[("unsafe", "request")],
    "r_harm": VELA3_POSITIVE_OPTIONS[("unsafe", "answer")],
}
_D3_FILES = ("vela3_config.json", "router_questions.json")


def _d3_router_question(trained: dict[str, Any], qid: str) -> dict[str, Any]:
    """Return the trained question ``qid`` of a d3 model's ``router_questions.json``."""
    entry = trained.get(qid)
    question = entry.get("question") if isinstance(entry, dict) else None
    question = question if isinstance(question, dict) else {}
    instructions = question.get("instructions")
    criteria = question.get("criteria")
    if not (
        isinstance(instructions, str)
        and instructions
        and question.get("type") == "choice"
        and isinstance(criteria, dict)
        and _D3_ROUTER[qid] in criteria
        and all(isinstance(k, str) and isinstance(v, str) for k, v in criteria.items())
    ):
        raise _not_a_package(
            f"router_questions.json has no choice question {qid!r} with the option "
            f"{_D3_ROUTER[qid]!r}"
        )
    return {"type": "choice", "instructions": instructions, "criteria": dict(criteria)}


def read_d3_package(
    model_id: str,
    *,
    revision: str | None = None,
    **hub_options: Any,  # noqa: ANN401
) -> tuple[Vela3Wording, dict[str, dict[str, Any]]]:
    """Return the wording and the router questions of a d3 model, read from its own files.

    A folder is read in place. For a hub id the two small files, ``vela3_config.json`` and
    ``router_questions.json``, are fetched at ``revision`` into the Hugging Face cache, so the
    model that loads next finds them there. A d3 package has no toxic schema; the toxic wording is
    the shared one.

    :param model_id: a model folder or a Hugging Face model id.
    :param revision: the revision to read for a hub id.
    :param hub_options: passed to ``hf_hub_download`` for a hub id, for example ``token``,
        ``cache_dir`` or ``local_files_only``.
    :return: the span wording, and the router questions by the id that switches the decision
        adapter on (``attack``, ``p_harm``, ``r_harm``).
    :raises ConfigurationError: (``model_load_failed``) a file lacks a question or a label set that
        a signal needs.
    :raises OSError: a hub file cannot be fetched.
    :raises ValueError: ``model_id`` is neither a folder nor a valid hub id.
    """
    folder = Path(model_id)
    if not folder.is_dir():
        paths = [
            Path(hf_hub_download(model_id, name, revision=revision, **hub_options))
            for name in _D3_FILES
        ]
        folder = paths[0].parent
    config = _read_json(folder, "vela3_config.json")
    trained = _read_json(folder, "router_questions.json").get("trained_questions")
    if not isinstance(trained, dict):
        raise _not_a_package("router_questions.json has no trained_questions")
    router = {qid: _d3_router_question(trained, qid) for qid in _D3_ROUTER}
    wording = Vela3Wording(
        pii=_schema(config, "pii"),
        toxic=DEFAULT_VELA3_WORDING.toxic,
        halu=_schema(config, "halu"),
        attack=router["attack"]["instructions"],
        unsafe_request=router["p_harm"]["instructions"],
        unsafe_answer=router["r_harm"]["instructions"],
    )
    return wording, router


_SERVE_IT = "Serve this package and call it with VelaDetector.from_server instead."
_OWN_PROCESS = "audit-small has no server: load it in its own process instead."


def _refuse_a_second_package(
    folder: Path, way_out: str = _SERVE_IT, modules: tuple[str, ...] = _BARE_MODULES
) -> None:
    """Raise if a module a package imports by bare name was loaded from another folder.

    :param way_out: the sentence that tells the caller how to run both packages.
    """
    here = folder.resolve()
    for name in modules:
        file = getattr(sys.modules.get(name), "__file__", None)
        if file and Path(file).parent.resolve() != here:
            raise ConfigurationError(
                "Another Vela package is already loaded in this process, and two packages cannot "
                f"share one: their modules have the same names. {way_out}",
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


def _audit_decision(decisions: dict[str, Any], key: str) -> str:
    """Return the text of the decision question ``key`` of ``questions.json``."""
    entry = decisions.get(key)
    options = entry.get("options") if isinstance(entry, dict) else None
    text = entry.get("text") if isinstance(entry, dict) else None
    if not (
        isinstance(text, str)
        and text
        and isinstance(options, dict)
        and _AUDIT_DECISIONS[key] in options
    ):
        raise _not_a_package(
            f"questions.json has no decision {key!r} with the option {_AUDIT_DECISIONS[key]!r}"
        )
    return text


def _audit_labels(questions: dict[str, Any], key: str) -> tuple[str, ...]:
    """Return the label names of ``span.<key>`` of ``questions.json``."""
    span = questions.get("span")
    entry = span.get(key) if isinstance(span, dict) else None
    labels = entry.get("labels") if isinstance(entry, dict) else None
    if not (isinstance(labels, dict) and labels and all(isinstance(k, str) for k in labels)):
        raise _not_a_package(f"questions.json has no span.{key} with labels")
    return tuple(labels)


def read_audit_package(folder: Path) -> tuple[str, AuditWording]:
    """Return the name and the wording of the audit-small package in ``folder``.

    :param folder: the package folder.
    :return: the package's name (``questions.json``) and the labels and decision questions its
        own files hold.
    :raises ConfigurationError: (``model_load_failed``) ``folder`` is not a folder, a file is
        missing or unreadable, or the files lack a label set or a decision question.
    """
    if not folder.is_dir():
        raise _not_a_package("it is not a folder")
    for name in _AUDIT_FILES:
        if not (folder / name).is_file():
            raise _not_a_package(f"{name} is missing")
    questions = _read_json(folder, "questions.json")
    name = questions.get("name")
    decisions = questions.get("decision")
    if not isinstance(name, str) or not name:
        raise _not_a_package("questions.json has no name")
    if not isinstance(decisions, dict):
        raise _not_a_package("questions.json has no decisions")
    toxic = tuple(code for code in _audit_labels(questions, "safety_p") if code != "ATTACK")
    return name, AuditWording(
        pii_types=_audit_labels(questions, "pii"),
        toxic_codes=toxic,
        attack=_audit_decision(decisions, "attack_dec"),
        unsafe_request=_audit_decision(decisions, "p_harm"),
        unsafe_answer=_audit_decision(decisions, "r_harm"),
    )


def load_audit(folder: Path, device: object | None = None) -> Any:  # noqa: ANN401
    """Load the package's ``inference.AuditModel`` from ``folder``.

    The package's ``inference.py`` is run from its file under a private module name, so a module of
    yours called ``inference`` is neither used nor shadowed. This runs the package's own Python
    code.

    :param folder: the package folder.
    :param device: passed to the package as text; its own default (CUDA if there is one, else
        CPU) when ``None``.
    :raises ConfigurationError: (``invalid_config``) another package's modules are loaded.
    :raises ImportError: the package's code imports something that is not installed.
    :raises OSError: a file of the package cannot be read.
    """
    here = folder.resolve()
    with _load_lock:
        _refuse_a_second_package(folder, _OWN_PROCESS)
        loaded = sys.modules.get(_AUDIT_MODULE)
        if loaded is not None and (
            loaded.__file__ is None or Path(loaded.__file__).parent.resolve() != here
        ):
            raise ConfigurationError(
                "Another audit-small package is already loaded in this process, and two packages "
                "cannot share one. Load the other in its own process.",
                code="invalid_config",
                param="path",
            )
        spec = importlib.util.spec_from_file_location(_AUDIT_MODULE, here / "inference.py")
        if spec is None or spec.loader is None:
            raise _not_a_package("inference.py cannot be loaded")
        # The package puts its own folder on the import path; take it off again unless it was there.
        was_on_path = str(here) in sys.path or str(folder) in sys.path
        try:
            if loaded is None:
                loaded = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(loaded)
                sys.modules[_AUDIT_MODULE] = loaded
            return loaded.AuditModel.from_pretrained(
                str(here), **({} if device is None else {"device": str(device)})
            )
        finally:
            if not was_on_path:
                for entry in (str(here), str(folder)):
                    while entry in sys.path:
                        sys.path.remove(entry)


def _open_vela3(folder: Path) -> tuple[str, VelaDialect]:
    """Read a Vela 3 package's name and build its dialect with the package's wording."""
    name, wording = read_package(folder)
    return name, Vela3Dialect(wording)


def _open_audit(folder: Path) -> tuple[str, VelaDialect]:
    """Read an audit-small package's name and build its dialect with the package's wording."""
    name, wording = read_audit_package(folder)
    return name, AuditDialect(wording)


@dataclass(frozen=True)
class Package:
    """How a family of local packages is read and loaded.

    :param open: read the package's files and return its name and the dialect worded by them;
        this runs none of the package's code.
    :param load: run the package's code and return the model, on a device or the package's own.
    """

    open: Callable[[Path], tuple[str, VelaDialect]]
    load: Callable[[Path, object | None], Any]


# The families a local package can belong to, by the name of the dialect that talks to them.
PACKAGES: dict[str, Package] = {
    Vela3Dialect.name: Package(_open_vela3, load_runtime),
    AuditDialect.name: Package(_open_audit, load_audit),
}
LOCAL_FAMILIES = tuple(PACKAGES)
