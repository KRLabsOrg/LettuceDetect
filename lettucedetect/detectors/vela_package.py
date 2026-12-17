"""Fetch a Vela or audit model's folder, and load a package's wording and runtime.

A package's wording comes from its own files and its runtime from its own code.

Every model follows one loading rule: a hub id is downloaded as real files (not the symlinked hub
cache) into a folder of its own under ``local_dir``, and the model is loaded from that folder.

A Vela 3 package (Vela 3 fast, Vela 3.1 fast, Vela 3.1 pico) is a folder. Its runtime,
``vela3_encoder.Vela3Encoder``, imports the folder's other Python files by bare module name, and
those names are the same in every package with different code behind them. Python keeps one module
per name, so a second, different package in a process would silently run on the first one's
modules. It is refused here instead, and the caller is pointed to a server for the second.

Apart from :func:`download_model`, nothing here downloads, reads the environment or writes a file.
What does run is the package's own Python code, so load a copy you have reviewed.
"""

from __future__ import annotations

import contextlib
import importlib
import importlib.util
import json
import re
import sys
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from huggingface_hub import snapshot_download
from huggingface_hub.utils import validate_repo_id

from lettucedetect.detectors.errors import ConfigurationError
from lettucedetect.detectors.vela_dialects import (
    D3_ROUTER_QUESTIONS,
    DEFAULT_AUDIT_WORDING,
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
    "DEFAULT_MODELS_DIR",
    "HUB_OPTIONS",
    "PACKAGES",
    "Package",
    "download_model",
    "load_audit",
    "load_runtime",
    "open_audit",
    "read_audit_adapters_package",
    "read_audit_package",
    "read_d3_package",
    "read_package",
]

# Where a hub id is downloaded when the caller gives no ``local_dir``: one folder per repo.
DEFAULT_MODELS_DIR = Path.home() / ".cache" / "lettucedetect" / "models"
# The options of a download that also say where and how to fetch from the hub.
HUB_OPTIONS = (
    "token",
    "cache_dir",
    "local_files_only",
    "force_download",
    "endpoint",
    "max_workers",
)
_COMMIT = re.compile(r"[0-9a-f]{40}", re.IGNORECASE)


def _downloaded_commit(folder: Path) -> str | None:
    """Return the commit the files of ``folder`` were last downloaded at, ``None`` if unknown.

    The hub records, for every file it writes into a ``local_dir``, the commit and the time in
    ``.cache/huggingface/download/<file>.metadata``. The latest is the commit of the last download.
    """
    latest: tuple[float, str] | None = None
    for record in (folder / ".cache" / "huggingface" / "download").rglob("*.metadata"):
        try:
            commit, _, when = record.read_text(encoding="utf-8").splitlines()[:3]
            stamp = float(when)
        except (OSError, ValueError):
            continue
        if _COMMIT.fullmatch(commit.strip()) and (latest is None or stamp > latest[0]):
            latest = (stamp, commit.strip())
    return latest[1] if latest else None


def download_model(
    model_id: str,
    *,
    revision: str | None = None,
    local_dir: str | Path | None = None,
    **hub_options: Any,  # noqa: ANN401
) -> tuple[Path, str | None]:
    """Return the folder a model loads from, and the commit it holds for a hub id.

    A folder is used in place. A hub id is downloaded as real files, not links into the hub cache,
    into ``<local_dir>/<org>/<name>``; a folder already there is brought up to date and reused,
    and the hub fetches only what changed.

    :param model_id: a model folder or a Hugging Face model id.
    :param revision: the revision to download; pin a full commit hash.
    :param local_dir: the folder the repos are downloaded into; :data:`DEFAULT_MODELS_DIR`
        when ``None``.
    :param hub_options: passed to the download, from :data:`HUB_OPTIONS`.
    :return: the folder, and the commit of the download (``None`` for a folder, or when it cannot
        be read).
    :raises ConfigurationError: (``invalid_config``, ``param="local_dir"``) ``local_dir`` is given
        with a folder.
    :raises ValueError: ``model_id`` is neither a folder nor a valid hub id.
    :raises OSError: the download failed.
    """
    folder = Path(model_id)
    if folder.is_dir():
        if local_dir is not None:
            raise ConfigurationError(
                "local_dir is where a hub id is downloaded to; model_id is already a folder, "
                "so leave local_dir out.",
                code="invalid_config",
                param="local_dir",
            )
        return folder, None
    validate_repo_id(model_id)
    target = Path(local_dir if local_dir is not None else DEFAULT_MODELS_DIR).joinpath(
        *model_id.split("/")
    )
    target.mkdir(parents=True, exist_ok=True)
    path = Path(
        snapshot_download(model_id, revision=revision, local_dir=str(target), **hub_options)
    )
    pinned = revision if revision is not None and _COMMIT.fullmatch(revision) else None
    return path, pinned or _downloaded_commit(path)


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


def read_d3_package(folder: Path) -> tuple[Vela3Wording, dict[str, dict[str, Any]]]:
    """Return the wording and the router questions of a d3 model, read from its own files.

    A d3 package has no toxic schema; the toxic wording is the shared one.

    :param folder: the model folder.
    :return: the span wording, and the router questions by the id that switches the decision
        adapter on (``attack``, ``p_harm``, ``r_harm``).
    :raises ConfigurationError: (``model_load_failed``) a file is missing, or lacks a question or a
        label set that a signal needs.
    """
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
_OWN_PROCESS = "An audit model has no server: load it in its own process instead."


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
            raise _second_package(way_out)


def _second_package(way_out: str) -> ConfigurationError:
    """Build the error for a second, different package in one process."""
    return ConfigurationError(
        "Another Vela package is already loaded in this process, and two packages cannot "
        f"share one: their modules have the same names. {way_out}",
        code="invalid_config",
        param="model_id",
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


# What an audit-large or audit-9b package needs: its public interface, its adapters' map and its
# thresholds. Its decisions go to its d3 base model, so it holds no decision wording of its own.
_AUDIT_ADAPTERS_FILES = ("inference.py", "task_map.json", "thresholds.json")
# The thresholds the package picks for the span questions the audit dialect asks.
_AUDIT_ADAPTERS_THRESHOLDS = ("halu", "safety_P", "safety_R", "attack", "pii")


def read_audit_adapters_package(folder: Path) -> tuple[str, AuditWording]:
    """Return the name and the wording of an audit-large or audit-9b package in ``folder``.

    The package routes span questions by their labels as audit-small does, so its span questions
    are audit-small's. Its decision questions go to its d3 base model, so they are the d3 router
    questions, by their ids and with their wording. It reads its own ``thresholds.json``, which
    must hold a threshold for each span question the dialect asks.

    :param folder: the package folder.
    :return: the package's name (``task_map.json``) and its wording.
    :raises ConfigurationError: (``model_load_failed``) ``folder`` is not a folder, a file is
        missing or unreadable, or the thresholds lack a span question's.
    """
    if not folder.is_dir():
        raise _not_a_package("it is not a folder")
    for file in _AUDIT_ADAPTERS_FILES:
        if not (folder / file).is_file():
            raise _not_a_package(f"{file} is missing")
    name = _read_json(folder, "task_map.json").get("model")
    if not isinstance(name, str) or not name:
        raise _not_a_package("task_map.json has no model name")
    thresholds = _read_json(folder, "thresholds.json")
    for key in _AUDIT_ADAPTERS_THRESHOLDS:
        value = thresholds.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise _not_a_package(f"thresholds.json has no number for {key!r}")
    return name, AuditWording(
        pii_types=DEFAULT_AUDIT_WORDING.pii_types,
        toxic_codes=DEFAULT_AUDIT_WORDING.toxic_codes,
        attack=D3_ROUTER_QUESTIONS["attack"]["instructions"],
        unsafe_request=D3_ROUTER_QUESTIONS["p_harm"]["instructions"],
        unsafe_answer=D3_ROUTER_QUESTIONS["r_harm"]["instructions"],
        router=D3_ROUTER_QUESTIONS,
    )


def open_audit(folder: Path) -> tuple[str, AuditDialect]:
    """Read an audit package's name and build its dialect with the package's wording.

    An audit-small package holds its wording in ``questions.json``; a package without one is read
    as audit-large or audit-9b.

    :param folder: the package folder.
    :return: the package's model name and its dialect.
    :raises ConfigurationError: (``model_load_failed``) the folder is not an audit package or its
        files lack the wording.
    """
    if (folder / "questions.json").is_file():
        name, wording = read_audit_package(folder)
    else:
        name, wording = read_audit_adapters_package(folder)
    return name, AuditDialect(wording)


def load_audit(folder: Path, device: object | None = None, **options: Any) -> Any:  # noqa: ANN401
    """Load the package's ``inference.AuditModel`` from ``folder``.

    The package's ``inference.py`` is run from its file under a private module name, so a module of
    yours called ``inference`` is neither used nor shadowed. This runs the package's own Python
    code. One audit package fits one process, as one Vela 3 package does.

    :param folder: the package folder.
    :param device: passed to the package as text; its own default (CUDA if there is one, else
        CPU) when ``None``.
    :param options: passed to the package's ``AuditModel.from_pretrained``.
    :raises ConfigurationError: (``invalid_config``) another package's modules are loaded.
    :raises ImportError: the package's code imports something that is not installed.
    :raises OSError: a file of the package cannot be read.
    """
    here = folder.resolve()
    with _load_lock:
        # audit-small runs on the bare-named Vela 3 runtime; audit-large and audit-9b do not.
        if (folder / "vela3_encoder.py").is_file():
            _refuse_a_second_package(folder, _OWN_PROCESS)
        loaded = sys.modules.get(_AUDIT_MODULE)
        if loaded is not None and (
            loaded.__file__ is None or Path(loaded.__file__).parent.resolve() != here
        ):
            raise _second_package(_OWN_PROCESS)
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
                str(here), **options, **({} if device is None else {"device": str(device)})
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
    AuditDialect.name: Package(open_audit, load_audit),
}
