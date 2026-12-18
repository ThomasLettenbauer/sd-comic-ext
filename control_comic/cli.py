"""Harness-independent ``comic`` control surface.

The CLI is intentionally a thin adapter.  Durable project state, inspection,
verification, evidence, and recovery live in the ``control_comic`` kernel;
this module only translates command-line arguments to those functions and to
the existing :mod:`comic_agent` operation engine.

Every command returns one JSON object on stdout.  Kernel functions are loaded
lazily so that installing the command surface never imports an optional media
or generation provider.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager, redirect_stdout
from dataclasses import asdict, is_dataclass
import hashlib
import importlib
import inspect as pyinspect
import json
import os
from pathlib import Path
import shutil
import stat
import sys
import tempfile
from typing import Any, Callable, Mapping, Sequence
from uuid import UUID


SCHEMA_VERSION = "control-comic/v1"


class ControlCliError(Exception):
    """An expected, structured command failure."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        details: Mapping[str, Any] | None = None,
        exit_code: int = 1,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = dict(details or {})
        self.exit_code = exit_code


class _UsageError(ControlCliError):
    def __init__(self, message: str) -> None:
        super().__init__("invalid_invocation", message, exit_code=1)


class _Dispatch:
    def __init__(self, value: Any, exit_code: int | None = None) -> None:
        self.value = value
        self.exit_code = exit_code


class _JsonArgumentParser(argparse.ArgumentParser):
    """ArgumentParser that lets ``main`` preserve the JSON output contract."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs.setdefault("add_help", False)
        kwargs.setdefault("exit_on_error", False)
        super().__init__(*args, **kwargs)

    def error(self, message: str) -> None:  # pragma: no cover - exercised through main
        raise _UsageError(message)

    def exit(self, status: int = 0, message: str | None = None) -> None:
        if status:
            raise _UsageError((message or "argument parsing failed").strip())
        raise _UsageError(message or "help requested")


def _jsonable(value: Any) -> Any:
    """Convert kernel/Pydantic/dataclass values to JSON-safe primitives."""

    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (Path, UUID)):
        return str(value)
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if hasattr(value, "model_dump"):
        try:
            return _jsonable(value.model_dump(mode="json"))
        except TypeError:
            return _jsonable(value.model_dump())
    if is_dataclass(value):
        return _jsonable(asdict(value))
    if hasattr(value, "as_dict") and callable(value.as_dict):
        return _jsonable(value.as_dict())
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_jsonable(item) for item in value]
    return str(value)


def _emit(value: Any) -> None:
    """Write exactly one compact JSON object to stdout."""

    payload = _jsonable(value)
    if not isinstance(payload, dict):
        payload = {"schema_version": SCHEMA_VERSION, "status": "succeeded", "data": payload}
    sys.stdout.write(json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False))
    sys.stdout.write("\n")
    sys.stdout.flush()


def _error_payload(command: str, error: ControlCliError) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "command": command,
        "status": "failed",
        "summary": error.message,
        "errors": [{"code": error.code, "message": error.message, "details": error.details}],
        "checks": [],
        "recovery": [],
    }


def _wrap(command: str, value: Any, *, status: str = "succeeded", summary: str | None = None) -> dict[str, Any]:
    """Normalize a kernel result without discarding its native fields."""

    value = _jsonable(value)
    if isinstance(value, dict):
        result = dict(value)
    else:
        result = {"data": value}
    result.setdefault("schema_version", SCHEMA_VERSION)
    result.setdefault("command", command)
    result.setdefault("status", status)
    result.setdefault("summary", summary or _default_summary(command, result["status"]))
    result.setdefault("checks", [])
    result.setdefault("errors", [])
    result.setdefault("recovery", [])
    return result


def _default_summary(command: str, status: str) -> str:
    if status in {"succeeded", "passed", "planned", "queued"}:
        return f"{command} {status}"
    if status in {"needs_human", "needs_evaluation", "semantic_review_required"}:
        return f"{command} requires human or semantic evaluation"
    return f"{command} {status}"


def _status_of(value: Any) -> str | None:
    normalized = _jsonable(value)
    return normalized.get("status") if isinstance(normalized, dict) else None


def _fallback_exit_code(result: Any, command: str) -> int:
    normalized = _jsonable(result)
    if not isinstance(normalized, dict):
        return 0
    status = str(normalized.get("status", "succeeded"))
    if status in {"needs_human", "needs_evaluation", "semantic_review_required", "review_required"}:
        return 3
    # A failed deterministic check is a proof failure even for observation
    # commands such as doctor, probe, and cleanup.  Keep provider/IO errors
    # below as ordinary operational failures (1).
    if _has_deterministic_failure(normalized):
        return 2
    if status in {"succeeded", "passed", "pass", "warn", "planned", "queued", "skipped", "available"}:
        return 0
    if command.startswith("verify ") and status in {"failed", "fail", "rejected", "conflict"}:
        return 2
    for error in normalized.get("errors", []):
        if isinstance(error, Mapping) and str(error.get("code", "")).lower() in {
            "deterministic_verification_failed", "verification_failed", "check_failed",
        }:
            return 2
    return 1


def _has_deterministic_failure(value: Mapping[str, Any]) -> bool:
    checks = value.get("checks")
    if isinstance(checks, list):
        for check in checks:
            if not isinstance(check, Mapping):
                continue
            mode = str(check.get("mode", "deterministic")).lower()
            status = str(check.get("status", "")).lower()
            if mode == "deterministic" and status == "fail":
                return True
    return str(value.get("deterministic_status", "")).lower() == "fail"


def _has_operational_error(value: Mapping[str, Any]) -> bool:
    errors = value.get("errors")
    return isinstance(errors, list) and any(isinstance(error, Mapping) for error in errors)


def _contract_exit_code(value: Any, fallback: int, command: str) -> int:
    """Use the shared exit policy when it is available, otherwise our policy."""

    try:
        contracts = importlib.import_module("control_comic.contracts")
        # ``result_exit_code`` is the control-plane name.  Older kernel slices
        # expose ``exit_code`` for model instances; do not use that fallback
        # here because its historical semantic code is 2, while the CLI wire
        # contract reserves 3 for human/semantic evaluation.
        policy = getattr(contracts, "result_exit_code", None)
        if callable(policy):
            normalized = _jsonable(value)
            if isinstance(normalized, Mapping):
                # Semantic handoffs always win, including continuity results
                # whose deterministic checks passed.
                if str(normalized.get("status", "")).lower() in {
                    "needs_human", "needs_evaluation", "semantic_review_required", "review_required",
                } or str(normalized.get("semantic_status", "")).lower() in {"needs_human", "needs_evaluation"}:
                    return 3
                if _has_deterministic_failure(normalized):
                    return 2
                # result_exit_code historically maps any ``error`` result to
                # 2.  An error with no failed deterministic check is an
                # unavailable path/tool/provider and must remain operational
                # failure 1 for every command, including verify/probe/doctor.
                if _has_operational_error(normalized):
                    return 1
            for candidate in (value, normalized, _status_of(value)):
                try:
                    code = policy(candidate)
                except Exception:
                    continue
                if isinstance(code, int) and code in {0, 1, 2, 3}:
                    return code if code != 2 or command.startswith("verify ") else fallback
    except (ImportError, AttributeError):
        pass
    return fallback if fallback in {0, 1, 2, 3} else _fallback_exit_code(value, command)


def _module_function(module_name: str, function_name: str) -> Callable[..., Any]:
    try:
        module = importlib.import_module(module_name)
        function = getattr(module, function_name)
    except (ImportError, AttributeError) as exc:
        raise ControlCliError(
            "capability_unavailable",
            f"{function_name} is not available from {module_name}",
            details={"module": module_name, "function": function_name, "cause": str(exc)},
            exit_code=1,
        ) from exc
    if not callable(function):
        raise ControlCliError(
            "capability_unavailable",
            f"{module_name}.{function_name} is not callable",
            exit_code=1,
        )
    return function


def _call_candidates(function: Callable[..., Any], candidates: Sequence[tuple[tuple[Any, ...], dict[str, Any]]]) -> Any:
    """Call a kernel function using one of its supported public signatures.

    The kernel is intentionally allowed to evolve from positional helpers to
    keyword-only helpers.  We use signature binding to choose a compatible
    call and never retry after a function has actually started running.
    """

    try:
        signature = pyinspect.signature(function)
    except (TypeError, ValueError):
        signature = None
    if signature is not None:
        for args, kwargs in candidates:
            try:
                signature.bind(*args, **kwargs)
            except TypeError:
                continue
            return function(*args, **kwargs)
    # A few extension functions do not expose signatures.  The first candidate
    # is the canonical contract and any resulting error is reported honestly.
    if candidates:
        args, kwargs = candidates[0]
        return function(*args, **kwargs)
    raise ControlCliError("kernel_signature_error", "no compatible kernel call signature", exit_code=1)


def _kernel_call(module_name: str, function_name: str, candidates: Sequence[tuple[tuple[Any, ...], dict[str, Any]]]) -> Any:
    return _call_candidates(_module_function(module_name, function_name), candidates)


def _project_path(args: argparse.Namespace) -> Path:
    value = getattr(args, "project_dir", None)
    if not value:
        raise ControlCliError("project_dir_required", "an explicit --project-dir is required")
    return Path(value).expanduser().resolve()


def _require_project_database(project_dir: Path) -> None:
    """Keep observation commands read-only instead of initializing a project."""

    database = project_dir / "project.sqlite3"
    if not project_dir.is_dir() or not database.is_file():
        raise ControlCliError(
            "project_missing",
            f"project database is unavailable: {database}",
            details={"project_dir": str(project_dir)},
        )


def _target_mapping(value: Any) -> dict[str, Any]:
    """Flatten common resolve_shot return shapes to a target mapping."""

    current = _jsonable(value)
    if isinstance(current, str):
        return {"shot_id": current}
    if not isinstance(current, Mapping):
        return {}
    result = dict(current)
    for key in ("target", "shot", "resolved", "item"):
        nested = result.get(key)
        if isinstance(nested, Mapping):
            merged = _target_mapping(nested)
            for name, item in merged.items():
                result.setdefault(name, item)
    return result


def _project_kernel_call(
    module_name: str,
    function_name: str,
    *,
    engine: Any,
    project_dir: Path,
    candidates: Sequence[tuple[tuple[Any, ...], dict[str, Any]]],
) -> Any:
    """Call a project-scoped kernel function with the right first argument.

    The first implementation slice uses ``engine`` because the existing
    project database is the source of truth.  Keeping the path candidates lets
    the control kernel move to a read-only repository object without changing
    the installed CLI.
    """

    function = _module_function(module_name, function_name)
    try:
        parameters = list(pyinspect.signature(function).parameters.values())
    except (TypeError, ValueError):
        parameters = []
    first_name = parameters[0].name.lower() if parameters else ""
    engine_first = first_name in {"engine", "database", "db"} or first_name.endswith("engine")
    engine_candidates = [
        candidate for candidate in candidates
        if (candidate[0] and candidate[0][0] is engine) or candidate[1].get("engine") is engine
    ]
    path_candidates = [candidate for candidate in candidates if candidate not in engine_candidates]
    # Callers provide both forms; prefer the one named by the first parameter
    # so a path is never accidentally passed as an Engine (or vice versa).
    ordered = (engine_candidates + path_candidates) if engine_first else (path_candidates + engine_candidates)
    return _call_candidates(function, ordered)


def _resolve_shot(project_dir: Path, target: str, engine: Any | None = None) -> dict[str, Any]:
    if engine is None:
        _require_project_database(project_dir)
        from comic_agent.core.engine import Engine
        with Engine.open(project_dir) as opened:
            return _resolve_shot(project_dir, target, opened)
    value = _project_kernel_call(
        "control_comic.project",
        "resolve_shot",
        engine=engine,
        project_dir=project_dir,
        candidates=(
            ((engine, target), {}),
            ((target,), {"engine": engine}),
            ((target,), {"project_dir": str(project_dir)}),
            ((project_dir, target), {}),
            ((target, project_dir), {}),
            ((), {"engine": engine, "identifier": target}),
            ((), {"target": target, "project_dir": str(project_dir)}),
        ),
    )
    mapping = _target_mapping(value)
    # Native project rows call the stable shot identifier ``id``; the control
    # envelope uses the explicit ``shot_id`` spelling so adapters never have
    # to guess which id was resolved.
    if not mapping.get("shot_id") and mapping.get("id") is not None:
        mapping["shot_id"] = mapping["id"]
    if not mapping.get("scene_id") and isinstance(mapping.get("scene"), Mapping):
        mapping["scene_id"] = mapping["scene"].get("id")
    mapping.setdefault("requested_target", target)
    if not mapping.get("shot_id"):
        raise ControlCliError(
            "target_not_resolved",
            f"could not resolve shot target {target!r}",
            details={"target": target, "project_dir": str(project_dir)},
        )
    return mapping


def _inspect_command(args: argparse.Namespace) -> _Dispatch:
    project_dir = _project_path(args)
    target = getattr(args, "target", None)
    with _open_readonly_engine(args) as engine:
        value = _project_kernel_call(
            "control_comic.project",
            "inspect_target",
            engine=engine,
            project_dir=project_dir,
            candidates=(
                ((engine, target), {}),
                ((engine,), {"identifier": target}),
                ((target,), {"engine": engine}),
                ((target,), {"project_dir": str(project_dir)}),
                ((project_dir, target), {}),
                ((), {"engine": engine, "identifier": target}),
                ((), {"project_dir": str(project_dir), "target": target}),
                ((), {"project_dir": str(project_dir)}),
            ),
        )
    return _Dispatch(_wrap("inspect", value))


def _contact_sheet_command(args: argparse.Namespace) -> _Dispatch:
    project_dir = _project_path(args)
    output = Path(args.out).expanduser().resolve()
    # Contact-sheet construction is a first-class kernel operation.  Passing
    # the complete selector through is important: ``FIRST:LAST`` is an
    # inclusive ordered range, not merely an anchor plus one neighbour.
    selector = args.selector.strip()
    if not selector:
        raise ControlCliError("invalid_selector", "contact-sheet selector is empty")
    with _open_engine(args) as engine:
        value = _project_kernel_call(
            "control_comic.evidence",
            "create_contact_sheet",
            engine=engine,
            project_dir=project_dir,
            candidates=(
                ((engine, selector, str(output)), {}),
                ((engine, selector, output), {}),
                ((engine, selector), {"output_path": str(output)}),
                ((engine, selector), {"output_path": output}),
                ((engine, selector), {"out": str(output)}),
                ((engine,), {"selector": selector, "output_path": str(output)}),
                ((selector,), {"engine": engine, "output_path": str(output)}),
                ((), {"engine": engine, "selector": selector, "output_path": str(output)}),
            ),
        )
    result = _wrap("contact-sheet", value)
    data = result.get("data") if isinstance(result.get("data"), Mapping) else {}
    if not output.is_file():
        failure_code = _fallback_exit_code(result, "contact-sheet")
        if failure_code != 0:
            return _Dispatch(result, failure_code)
        raise ControlCliError(
            "contact_sheet_unavailable",
            f"contact-sheet artifact does not exist at requested output: {output}",
            details={"selector": selector, "output": str(output), "result": result},
        )
    result["data"] = {
        **data,
        "selector": selector,
        "requested_output": str(output),
        "contact_sheet_path": str(output),
    }
    return _Dispatch(result)


def _verify_command(args: argparse.Namespace) -> _Dispatch:
    command = f"verify {args.verify_command}"
    project_dir = _project_path(args)
    if args.verify_command == "panel":
        with _open_readonly_engine(args) as engine:
            value = _project_kernel_call(
                "control_comic.verification",
                "verify_panel",
                engine=engine,
                project_dir=project_dir,
                candidates=(
                    ((engine, args.target), {}),
                    ((args.target,), {"engine": engine}),
                    ((args.target,), {"project_dir": str(project_dir)}),
                    ((project_dir, args.target), {}),
                    ((args.target, project_dir), {}),
                    ((), {"engine": engine, "identifier": args.target}),
                    ((), {"target": args.target, "project_dir": str(project_dir)}),
                ),
            )
    elif args.verify_command == "continuity":
        with _open_readonly_engine(args) as engine:
            value = _project_kernel_call(
                "control_comic.verification",
                "verify_continuity",
                engine=engine,
                project_dir=project_dir,
                candidates=(
                    ((engine, args.first, args.second), {}),
                    ((args.first, args.second), {"engine": engine}),
                    ((args.first, args.second), {"project_dir": str(project_dir)}),
                    ((project_dir, args.first, args.second), {}),
                    ((args.first, args.second, project_dir), {}),
                    ((), {"engine": engine, "first": args.first, "second": args.second}),
                    ((), {"first": args.first, "second": args.second, "project_dir": str(project_dir)}),
                ),
            )
    elif args.verify_command == "movie":
        with _open_readonly_engine(args) as engine:
            value = _project_kernel_call(
                "control_comic.verification",
                "verify_movie",
                engine=engine,
                project_dir=project_dir,
                candidates=(
                    ((engine,), {}),
                    ((), {"engine": engine}),
                    ((), {"project_dir": str(project_dir)}),
                    ((project_dir,), {}),
                ),
            )
    elif args.verify_command == "assembly":
        kwargs: dict[str, Any] = {}
        if getattr(args, "ffprobe", None):
            kwargs["ffprobe"] = args.ffprobe
        value = _kernel_call(
            "control_comic.media",
            "verify_assembly",
            (
                ((str(Path(args.path).expanduser().resolve()),), kwargs),
                ((), {"path": str(Path(args.path).expanduser().resolve()), **kwargs}),
            ),
        )
    else:  # pragma: no cover - argparse choices prevent this
        raise _UsageError(f"unknown verification command {args.verify_command}")
    result = _wrap(command, value)
    # Continuity has an intentionally separate semantic dimension.  A
    # deterministic adjacency warning/pass without a persisted semantic review
    # is not a passing continuity verdict; expose the evaluator handoff in the
    # process result while retaining all kernel checks unchanged.
    if (
        args.verify_command == "continuity"
        and result.get("status") in {"pass", "warn", "not_run", "succeeded", "passed"}
        and result.get("semantic_status") in {"not_run", "warn", None}
    ):
        result["status"] = "needs_evaluation"
        result["summary"] = "verify continuity requires semantic evaluation"
    return _Dispatch(result, _fallback_exit_code(result, command))


def _evidence_command(args: argparse.Namespace) -> _Dispatch:
    project_dir = _project_path(args)
    out = str(Path(args.out).expanduser().resolve()) if getattr(args, "out", None) else None
    optional = {"out": out} if out else {}
    output_root = {"output_root": out} if out else {}
    with _open_engine(args) as engine:
        value = _project_kernel_call(
            "control_comic.evidence",
            "create_evidence",
            engine=engine,
            project_dir=project_dir,
            candidates=(
                ((engine, args.target), output_root),
                ((engine, args.target), optional),
                ((engine,), {"target": args.target, **optional}),
                ((args.target,), {"project_dir": str(project_dir), **optional}),
                ((project_dir, args.target), optional),
                ((), {"engine": engine, "target": args.target, **optional}),
                ((), {"project_dir": str(project_dir), "target": args.target, **optional}),
            ),
        )
    return _Dispatch(_wrap("evidence", value))


def _doctor_command(args: argparse.Namespace) -> _Dispatch:
    project_dir = _project_path(args)
    function = _module_function("control_comic.recovery", "run_doctor")
    options = {
        "runtime_config": getattr(args, "runtime_config", None),
        "ffmpeg": getattr(args, "ffmpeg", "ffmpeg"),
        "ffprobe": getattr(args, "ffprobe", "ffprobe"),
    }
    try:
        first_name = next(iter(pyinspect.signature(function).parameters)).lower()
    except (TypeError, StopIteration, ValueError):
        first_name = "project_dir"
    if first_name in {"engine", "database", "db"} or first_name.endswith("engine"):
        with _open_engine(args) as engine:
            value = _call_candidates(function, [
                ((engine,), options), ((), {"engine": engine, **options}),
                ((engine,), {}), ((), {"engine": engine}),
            ])
    else:
        value = _call_candidates(function, [
            ((str(project_dir),), options),
            ((project_dir,), options),
            ((), {"project_dir": str(project_dir), **options}),
            ((str(project_dir),), {}),
            ((project_dir,), {}),
            ((), {"project_dir": str(project_dir)}),
        ])
    return _Dispatch(_wrap("doctor", value))


def _cleanup_command(args: argparse.Namespace) -> _Dispatch:
    project_dir = _project_path(args)
    function = _module_function("control_comic.recovery", "cleanup_staging")
    options = {"apply": bool(args.apply), "min_age_hours": args.min_age_hours}
    try:
        first_name = next(iter(pyinspect.signature(function).parameters)).lower()
    except (TypeError, StopIteration, ValueError):
        first_name = "project_dir"
    if first_name in {"engine", "database", "db"} or first_name.endswith("engine"):
        with _open_engine(args) as engine:
            value = _call_candidates(function, [((engine,), options), ((), {"engine": engine, **options})])
    else:
        value = _call_candidates(function, [((str(project_dir),), options), ((project_dir,), options), ((), {"project_dir": str(project_dir), **options})])
    return _Dispatch(_wrap("cleanup", value))


def _probe_command(args: argparse.Namespace) -> _Dispatch:
    path = str(Path(args.path).expanduser().resolve())
    kwargs: dict[str, Any] = {}
    if getattr(args, "ffprobe", None):
        kwargs["ffprobe"] = args.ffprobe
    value = _kernel_call(
        "control_comic.media",
        "probe_media",
        (
            ((path,), kwargs),
            ((), {"path": path, **kwargs}),
        ),
    )
    return _Dispatch(_wrap("probe", value))


def _script_validate_command(args: argparse.Namespace) -> _Dispatch:
    path = Path(args.script).expanduser().resolve()
    if not path.exists() or not path.is_file():
        raise ControlCliError("script_not_found", f"script does not exist: {path}", details={"path": str(path)})
    try:
        production = importlib.import_module("comic_agent.production")
        bundle = production.load_script(path)
        script = bundle.script
        engines = production.plan(script).get("engines", [])
        pages = script.get("pages", [])
        panel_count = sum(len(page.get("panels", [])) for page in pages if isinstance(page, Mapping))
        checks = [
            {
                "id": "script.parse",
                "check_id": "script.parse", "mode": "deterministic", "status": "pass",
                "message": "production script parsed and resolved",
                "observed": {"path": str(path)},
            },
            {
                "id": "script.refs",
                "check_id": "script.refs", "mode": "deterministic", "status": "pass",
                "message": "script references are confined, present, and hash-valid",
                "observed": {"files": sorted(bundle.files)},
            },
            {
                "id": "script.panels",
                "check_id": "script.panels", "mode": "deterministic", "status": "pass",
                "message": "script pages and panels are available",
                "observed": {"pages": len(pages), "panels": panel_count},
            },
        ]
        return _Dispatch(_wrap("script validate", {
            "status": "succeeded",
            "script": str(path),
            "fingerprint": bundle.fingerprint,
            "deterministic_status": "pass",
            "semantic_status": "not_run",
            "checks": checks,
            "engines": engines,
        }))
    except Exception as production_error:
        # Keep compatibility with the older comic-engine script contract when
        # a script predates the production wrapper.  Neither path mutates a
        # project or starts a provider.
        try:
            authored = json.loads(path.read_text(encoding="utf-8-sig"))
            if isinstance(authored, Mapping) and "production" in authored:
                raise ControlCliError(
                    "script_invalid",
                    f"production contract validation failed: {production_error}",
                    details={"path": str(path)},
                )
            legacy = importlib.import_module("comic.comic_engine")
            script = legacy.load_script(str(path))
            pages = script.get("pages", [])
            panel_count = sum(len(page.get("panels", [])) for page in pages if isinstance(page, Mapping))
            return _Dispatch(_wrap("script validate", {
                "status": "succeeded",
                "script": str(path),
                "compatibility": "legacy-comic-engine",
                "deterministic_status": "pass",
                "semantic_status": "not_run",
                "checks": [{
                    "id": "script.legacy",
                    "check_id": "script.legacy", "mode": "deterministic", "status": "pass",
                    "message": "legacy comic-engine script parsed",
                    "observed": {"pages": len(pages), "panels": panel_count},
                }],
                "warnings": [f"production contract not present: {production_error}"],
            }))
        except Exception as legacy_error:
            raise ControlCliError(
                "script_invalid",
                f"script validation failed: {production_error}",
                details={"path": str(path), "legacy_error": str(legacy_error)},
            ) from legacy_error


@contextmanager
def _open_readonly_engine(args: argparse.Namespace):
    """Open a project view that cannot migrate or write project state.

    Observation/proof commands should never call ``Engine.open`` directly:
    that constructor creates missing directories and may initialize the
    database.  The control kernel owns the read-only facade; this adapter
    accepts either a context manager or a closeable object so the CLI remains
    compatible with small kernel implementations.
    """

    project_dir = _project_path(args)
    _require_project_database(project_dir)
    try:
        opened = _kernel_call(
            "control_comic.project",
            "open_readonly_engine",
            (
                ((project_dir,), {}),
                ((str(project_dir),), {}),
                ((), {"project_dir": project_dir}),
                ((), {"project_dir": str(project_dir)}),
            ),
        )
    except ControlCliError as exc:
        # Keep a useful compatibility path for an older installed kernel.  A
        # current kernel exports the read-only facade; the fallback is only
        # reached when that capability is genuinely absent.
        if exc.code != "capability_unavailable":
            raise
        opened = _open_engine(args)
    if hasattr(opened, "__enter__") and hasattr(opened, "__exit__"):
        with opened as engine:
            yield engine
        return
    try:
        yield opened
    finally:
        close = getattr(opened, "close", None)
        if callable(close):
            close()


def _open_engine(args: argparse.Namespace):
    """Open the existing Engine with configured built-in/runtime adapters."""

    from comic_agent.adapters import ComfyKrea2EditAdapter, ComfyKreaAdapter
    from comic_agent.core.engine import Engine

    project_dir = _project_path(args)
    _require_project_database(project_dir)
    comfy_url = getattr(args, "comfy_url", None) or "http://127.0.0.1:8188"
    adapters = [ComfyKreaAdapter(base_url=comfy_url), ComfyKrea2EditAdapter(base_url=comfy_url)]
    engine = Engine.open(project_dir, generation_adapters=adapters)
    try:
        runtime_config = getattr(args, "runtime_config", None)
        if runtime_config:
            from comic_agent.harnesses import configure_engine
            configure_engine(engine, runtime_config)
        return engine
    except Exception:
        engine.database.close()
        raise


def _operation_target(engine: Any, args: argparse.Namespace, *, required_shot: bool) -> tuple[Any, dict[str, Any]]:
    from comic_agent.schemas import Target

    requested = getattr(args, "target", None)
    if requested:
        resolved = _resolve_shot(_project_path(args), requested)
    else:
        resolved = {}
    project_id = str(resolved.get("project_id") or engine.project_id)
    scene_id = resolved.get("scene_id")
    shot_id = resolved.get("shot_id")
    if required_shot and not shot_id:
        raise ControlCliError("target_not_resolved", "a generation target must resolve to a shot", details={"target": requested})
    return Target(project_id=project_id, scene_id=scene_id, shot_id=shot_id), resolved


def _generation_command(args: argparse.Namespace) -> _Dispatch:
    from comic_agent.schemas import Constraints, OperationEnvelope, RequestedBy, Target

    project_dir = _project_path(args)
    # Resolve before opening the engine so an ambiguous selector cannot create
    # an operation.  The existing engine remains the source of truth for the
    # operation envelope and durable idempotency.
    with _open_engine(args) as engine:
        resolved = _resolve_shot(project_dir, args.target, engine)
        project_id = str(resolved.get("project_id") or engine.project_id)
        target = engine_target = Target(
            project_id=project_id,
            scene_id=resolved.get("scene_id"),
            shot_id=resolved.get("shot_id"),
        )
        if not engine_target.shot_id:
            raise ControlCliError("target_not_resolved", f"could not resolve generation target {args.target!r}")
        params: dict[str, Any] = {
            "mode": args.mode,
            "queue_only": bool(args.queue_only),
        }
        if args.adapter:
            params["adapter"] = args.adapter
        params = {key: value for key, value in params.items() if value is not None}
        operation = OperationEnvelope(
            op="regenerate_panel" if args.regenerate else "generate_panel",
            target=target,
            params=params,
            constraints=Constraints(adapter=args.adapter),
            dry_run=bool(args.dry_run),
            requested_by=RequestedBy(kind="agent", id=args.actor),
        )
        result = engine.apply(operation)
        result_mapping = _jsonable(result)
        result_status = str(result_mapping.get("status", "error")) if isinstance(result_mapping, Mapping) else "error"
        # This wrapper only enqueues a durable job.  A separate worker owns
        # provider execution; make that boundary explicit in the JSON rather
        # than implying that a provider ran because an operation was queued.
        payload = _wrap("regenerate" if args.regenerate else "generate", result)
        payload.setdefault("action", {
            "operation_id": str(operation.operation_id),
            "target": resolved,
            "dispatch": "dry_run" if args.dry_run else ("queue_only" if args.queue_only else "queue"),
            "provider_executed": False,
            "execution_status": "planned" if args.dry_run else result_status,
        })
        return _Dispatch(payload)


def _sha256_path(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def _is_reparse_path(path: Path) -> bool:
    try:
        info = path.lstat()
    except OSError:
        return False
    if stat.S_ISLNK(info.st_mode):
        return True
    return bool(getattr(info, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400))


def _master_artifact(result: Mapping[str, Any]) -> Mapping[str, Any] | None:
    outputs = result.get("outputs")
    if not isinstance(outputs, list):
        return None
    candidates: list[Mapping[str, Any]] = []
    for output in outputs:
        if not isinstance(output, Mapping):
            continue
        artifacts = output.get("artifacts")
        if not isinstance(artifacts, list):
            continue
        for artifact in artifacts:
            if not isinstance(artifact, Mapping):
                continue
            kind = str(artifact.get("kind", "")).lower()
            media_type = str(artifact.get("media_type", "")).lower()
            if kind in {"vertical_master", "master", "movie_master", "assembled_movie"} or (
                "video" in media_type and ("master" in kind or "movie" in kind or "assembly" in kind)
            ):
                candidates.append(artifact)
    return candidates[0] if candidates else None


def _publish_preview(engine: Any, result: Any, destination: Path, *, dry_run: bool) -> dict[str, Any]:
    """Publish a verified master artifact without overwriting a different file."""

    destination = Path(destination).expanduser().absolute()
    rendered_destination = str(destination)
    if dry_run:
        return {"status": "skipped", "reason": "dry_run", "path": rendered_destination}
    result_mapping = _jsonable(result)
    if not isinstance(result_mapping, Mapping) or result_mapping.get("status") not in {"succeeded", "needs_human"}:
        return {
            "status": "skipped",
            "reason": "postproduction_unavailable",
            "path": rendered_destination,
            "operation_status": result_mapping.get("status") if isinstance(result_mapping, Mapping) else None,
        }
    artifact = _master_artifact(result_mapping)
    if artifact is None or not artifact.get("id"):
        return {"status": "skipped", "reason": "master_artifact_unavailable", "path": rendered_destination}
    artifact_id = str(artifact["id"])
    try:
        stored = engine.artifacts.verify(artifact_id)
        source = Path(engine.artifacts.path_for(artifact_id)).expanduser().absolute()
        if not source.is_file() or _is_reparse_path(source):
            raise RuntimeError(f"verified master artifact is unavailable: {source}")
        source_digest = str(getattr(stored, "sha256", "")) or _sha256_path(source)[0]
        source_size = int(getattr(stored, "size", source.stat().st_size))
    except Exception as exc:
        raise ControlCliError(
            "preview_artifact_invalid",
            f"could not verify persisted master artifact {artifact_id}: {exc}",
            details={"artifact_id": artifact_id, "path": rendered_destination},
            exit_code=1,
        ) from exc

    if destination.exists() or _is_reparse_path(destination):
        if _is_reparse_path(destination) or not destination.is_file():
            raise ControlCliError(
                "preview_conflict",
                f"refusing to overwrite non-regular preview path: {destination}",
                details={"path": rendered_destination, "artifact_id": artifact_id},
                exit_code=1,
            )
        existing_digest, existing_size = _sha256_path(destination)
        if existing_digest != source_digest or existing_size != source_size:
            raise ControlCliError(
                "preview_conflict",
                f"preview already exists with different bytes: {destination}",
                details={
                    "path": rendered_destination,
                    "artifact_id": artifact_id,
                    "expected_sha256": source_digest,
                    "observed_sha256": existing_digest,
                },
                exit_code=1,
            )
        return {
            "status": "pass", "path": rendered_destination, "artifact_id": artifact_id,
            "sha256": source_digest, "size": source_size, "copied": False,
            "reason": "already_identical",
        }

    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        if _is_reparse_path(destination.parent):
            raise RuntimeError(f"preview parent is a symlink or reparse point: {destination.parent}")
        temporary_handle = tempfile.NamedTemporaryFile(
            mode="wb", prefix=f".{destination.name}.", suffix=".tmp",
            dir=str(destination.parent), delete=False,
        )
        temporary = Path(temporary_handle.name)
        try:
            with source.open("rb") as source_handle:
                shutil.copyfileobj(source_handle, temporary_handle)
            temporary_handle.flush()
            os.fsync(temporary_handle.fileno())
        finally:
            temporary_handle.close()
        # A same-directory hard link makes publication atomic while refusing
        # to replace a destination that appeared concurrently.  The fallback
        # uses O_EXCL for filesystems without hard-link support; it still never
        # overwrites an existing path.
        try:
            os.link(str(temporary), str(destination))
        except FileExistsError:
            existing_digest, existing_size = _sha256_path(destination)
            if existing_digest != source_digest or existing_size != source_size:
                raise ControlCliError(
                    "preview_conflict",
                    f"preview appeared with different bytes: {destination}",
                    details={"path": rendered_destination, "artifact_id": artifact_id, "expected_sha256": source_digest, "observed_sha256": existing_digest},
                    exit_code=1,
                )
            return {
                "status": "pass", "path": rendered_destination, "artifact_id": artifact_id,
                "sha256": source_digest, "size": source_size, "copied": False,
                "reason": "already_identical",
            }
        except OSError:
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
            if hasattr(os, "O_BINARY"):
                flags |= os.O_BINARY
            try:
                descriptor = os.open(str(destination), flags)
            except FileExistsError:
                existing_digest, existing_size = _sha256_path(destination)
                if existing_digest != source_digest or existing_size != source_size:
                    raise ControlCliError(
                        "preview_conflict",
                        f"preview appeared with different bytes: {destination}",
                        details={"path": rendered_destination, "artifact_id": artifact_id, "expected_sha256": source_digest, "observed_sha256": existing_digest},
                        exit_code=1,
                    )
                return {
                    "status": "pass", "path": rendered_destination, "artifact_id": artifact_id,
                    "sha256": source_digest, "size": source_size, "copied": False,
                    "reason": "already_identical",
                }
            try:
                with os.fdopen(descriptor, "wb") as target_handle, temporary.open("rb") as source_handle:
                    shutil.copyfileobj(source_handle, target_handle)
                    target_handle.flush()
                    os.fsync(target_handle.fileno())
                descriptor = -1
            finally:
                if descriptor >= 0:
                    os.close(descriptor)
        return {
            "status": "pass", "path": rendered_destination, "artifact_id": artifact_id,
            "sha256": source_digest, "size": source_size, "copied": True,
        }
    except ControlCliError:
        raise
    except OSError as exc:
        raise ControlCliError(
            "preview_publish_failed", f"could not publish preview {destination}: {exc}",
            details={"path": rendered_destination, "artifact_id": artifact_id}, exit_code=1,
        ) from exc
    finally:
        try:
            temporary.unlink(missing_ok=True)
        except (UnboundLocalError, OSError):
            pass


def _production_command(args: argparse.Namespace) -> _Dispatch:
    from comic_agent.schemas import OperationEnvelope, RequestedBy, Target

    engine_name = "animation" if args.command == "animate" else "postproduction"
    with _open_engine(args) as engine:
        resolved: dict[str, Any] = {}
        if getattr(args, "target", None):
            resolved = _resolve_shot(_project_path(args), args.target, engine)
        target = Target(
            project_id=str(resolved.get("project_id") or engine.project_id),
            scene_id=resolved.get("scene_id"),
            shot_id=resolved.get("shot_id"),
        )
        params: dict[str, Any] = {"engine": engine_name, "action": "run"}
        if getattr(args, "mode", None) is not None:
            params["mode"] = args.mode
        if getattr(args, "adapter", None) is not None:
            params["adapter"] = args.adapter
        if args.command == "assemble" and getattr(args, "preview", None):
            params["preview_path"] = str(Path(args.preview).expanduser().resolve())
        operation = OperationEnvelope(
            op="run_production_engine",
            target=target,
            params=params,
            dry_run=bool(getattr(args, "dry_run", False)),
            requested_by=RequestedBy(kind="agent", id=args.actor),
        )
        result = engine.apply(operation)
        payload = _wrap(args.command, result)
        result_mapping = _jsonable(result)
        produced_artifacts = False
        if isinstance(result_mapping, Mapping):
            for output in result_mapping.get("outputs", []):
                if isinstance(output, Mapping) and output.get("artifacts"):
                    produced_artifacts = True
                    break
        payload.setdefault("action", {
            "operation_id": str(operation.operation_id), "engine": engine_name,
            "provider_executed": produced_artifacts,
            "execution_status": result_mapping.get("status") if isinstance(result_mapping, Mapping) else None,
        })
        if args.command == "assemble" and getattr(args, "preview", None):
            try:
                preview = _publish_preview(
                    engine, result, Path(args.preview),
                    dry_run=bool(getattr(args, "dry_run", False)),
                )
            except ControlCliError as exc:
                payload["status"] = "failed"
                payload["summary"] = exc.message
                payload.setdefault("errors", []).append({
                    "code": exc.code, "message": exc.message, "details": exc.details,
                })
                payload["preview"] = {"status": "failed", "path": str(Path(args.preview).expanduser().resolve())}
                return _Dispatch(payload, exc.exit_code)
            payload["preview"] = preview
        return _Dispatch(payload)


def _features_command(_: argparse.Namespace) -> _Dispatch:
    path = Path(__file__).with_name("features.json")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ControlCliError("feature_map_unavailable", f"could not load feature map: {exc}") from exc
    if not isinstance(value, dict):
        raise ControlCliError("feature_map_invalid", "feature map must contain a JSON object")
    value = dict(value)
    value.setdefault("schema_version", SCHEMA_VERSION)
    value.setdefault("features", [])
    value.update({"command": "features", "status": "succeeded", "summary": "control-comic feature map"})
    return _Dispatch(value)


def _dispatch(args: argparse.Namespace) -> _Dispatch:
    if getattr(args, "_help", False):
        parser = getattr(args, "_parser", None)
        return _Dispatch(_wrap(getattr(args, "_control_command", "comic"), {
            "status": "succeeded", "help": parser.format_help() if parser else "",
        }))
    command = getattr(args, "command", None)
    if command == "features":
        return _features_command(args)
    if command == "script" and args.script_command == "validate":
        return _script_validate_command(args)
    if command == "inspect":
        return _inspect_command(args)
    if command == "contact-sheet":
        return _contact_sheet_command(args)
    if command == "verify":
        return _verify_command(args)
    if command == "evidence":
        return _evidence_command(args)
    if command == "doctor":
        return _doctor_command(args)
    if command == "cleanup":
        return _cleanup_command(args)
    if command == "generate":
        return _generation_command(args)
    if command in {"animate", "assemble"}:
        return _production_command(args)
    if command == "probe":
        return _probe_command(args)
    raise _UsageError(f"unknown command {command!r}")


def _add_common(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("--json", action="store_true", help="emit the versioned JSON contract (default)")
    parser.add_argument("-h", "--help", action="store_true", dest="_help", help="return command help as JSON")
    return parser


def _project_argument(parser: argparse.ArgumentParser, *, required: bool = False) -> None:
    parser.add_argument("--project-dir", default=None if required else ".", required=required)


def build_parser() -> argparse.ArgumentParser:
    parser = _JsonArgumentParser(prog="comic")
    _add_common(parser)
    commands = parser.add_subparsers(dest="command", required=True)

    features = commands.add_parser("features", add_help=False)
    _add_common(features)
    features.set_defaults(_control_command="features", _parser=features)

    script = commands.add_parser("script", add_help=False)
    _add_common(script)
    script_commands = script.add_subparsers(dest="script_command", required=True)
    validate = script_commands.add_parser("validate", add_help=False)
    _add_common(validate)
    validate.add_argument("script")
    validate.set_defaults(_control_command="script validate", _parser=validate)

    inspect_command = commands.add_parser("inspect", add_help=False)
    _add_common(inspect_command)
    inspect_command.add_argument("target", nargs="?")
    _project_argument(inspect_command)
    inspect_command.set_defaults(_control_command="inspect", _parser=inspect_command)

    contact = commands.add_parser("contact-sheet", add_help=False)
    _add_common(contact)
    contact.add_argument("selector")
    contact.add_argument("--out", required=True)
    _project_argument(contact)
    contact.set_defaults(_control_command="contact-sheet", _parser=contact)

    verify = commands.add_parser("verify", add_help=False)
    _add_common(verify)
    verify_commands = verify.add_subparsers(dest="verify_command", required=True)
    panel = verify_commands.add_parser("panel", add_help=False)
    _add_common(panel)
    panel.add_argument("target")
    _project_argument(panel)
    panel.set_defaults(_control_command="verify panel", _parser=panel)
    continuity = verify_commands.add_parser("continuity", add_help=False)
    _add_common(continuity)
    continuity.add_argument("first")
    continuity.add_argument("second", nargs="?")
    _project_argument(continuity)
    continuity.set_defaults(_control_command="verify continuity", _parser=continuity)
    movie = verify_commands.add_parser("movie", add_help=False)
    _add_common(movie)
    _project_argument(movie)
    movie.set_defaults(_control_command="verify movie", _parser=movie)
    assembly = verify_commands.add_parser("assembly", add_help=False)
    _add_common(assembly)
    assembly.add_argument("path")
    assembly.add_argument("--ffprobe")
    _project_argument(assembly)
    assembly.set_defaults(_control_command="verify assembly", _parser=assembly)

    evidence = commands.add_parser("evidence", add_help=False)
    _add_common(evidence)
    evidence.add_argument("target")
    evidence.add_argument("--out")
    _project_argument(evidence)
    evidence.set_defaults(_control_command="evidence", _parser=evidence)

    doctor = commands.add_parser("doctor", add_help=False)
    _add_common(doctor)
    _project_argument(doctor)
    doctor.add_argument("--runtime-config", "--runtime", dest="runtime_config")
    doctor.add_argument("--ffmpeg", default="ffmpeg")
    doctor.add_argument("--ffprobe", default="ffprobe")
    doctor.set_defaults(_control_command="doctor", _parser=doctor)

    cleanup = commands.add_parser("cleanup", add_help=False)
    _add_common(cleanup)
    _project_argument(cleanup, required=True)
    cleanup.add_argument("--apply", action="store_true")
    cleanup.add_argument("--min-age-hours", type=float, default=24.0)
    cleanup.set_defaults(_control_command="cleanup", _parser=cleanup)

    generate = commands.add_parser("generate", add_help=False)
    _add_common(generate)
    generate.add_argument("target")
    _project_argument(generate, required=True)
    generate.add_argument("--regenerate", action="store_true")
    generate.add_argument("--dry-run", action="store_true")
    generate.add_argument("--queue-only", action="store_true")
    generate.add_argument("--runtime-config", "--runtime", dest="runtime_config")
    generate.add_argument("--adapter")
    generate.add_argument("--mode", choices=("local", "cloud"))
    generate.add_argument("--comfy-url", default="http://127.0.0.1:8188")
    generate.add_argument("--actor", default="control-comic")
    generate.set_defaults(_control_command="generate", _parser=generate)

    for name in ("animate", "assemble"):
        production = commands.add_parser(name, add_help=False)
        _add_common(production)
        production.add_argument("target", nargs="?")
        _project_argument(production, required=True)
        production.add_argument("--dry-run", action="store_true")
        production.add_argument("--runtime-config", "--runtime", dest="runtime_config")
        production.add_argument("--adapter")
        production.add_argument("--mode", choices=("local", "cloud"))
        if name == "assemble":
            production.add_argument("--preview")
        production.add_argument("--comfy-url", default="http://127.0.0.1:8188")
        production.add_argument("--actor", default="control-comic")
        production.set_defaults(_control_command=name, _parser=production)

    probe = commands.add_parser("probe", add_help=False)
    _add_common(probe)
    probe.add_argument("path")
    probe.add_argument("--ffprobe")
    probe.set_defaults(_control_command="probe", _parser=probe)
    return parser


def _requested_help(parser: argparse.ArgumentParser, argv: Sequence[str]) -> tuple[str, argparse.ArgumentParser]:
    """Select the deepest command parser named before a JSON help request."""

    current = parser
    command: list[str] = []
    remaining = list(argv)
    while True:
        subparsers = next(
            (action for action in current._actions if isinstance(action, argparse._SubParsersAction)),
            None,
        )
        if subparsers is None:
            break
        selected_index = next(
            (index for index, token in enumerate(remaining) if token in subparsers.choices),
            None,
        )
        if selected_index is None:
            break
        selected = remaining[selected_index]
        command.append(selected)
        current = subparsers.choices[selected]
        remaining = remaining[selected_index + 1:]
    return (" ".join(command) or "help", current)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    raw_argv = list(argv) if argv is not None else sys.argv[1:]
    # Help is itself a JSON response so even a partially specified command
    # never leaks argparse's prose to stdout.
    if "--help" in raw_argv or "-h" in raw_argv:
        help_command, help_parser = _requested_help(parser, raw_argv)
        _emit(_wrap(help_command, {"status": "succeeded", "help": help_parser.format_help()}))
        return 0
    try:
        args = parser.parse_args(raw_argv)
        # Kernel/provider diagnostics are redirected so stdout remains one
        # object even when a legacy helper is noisy.
        with redirect_stdout(sys.stderr):
            dispatch = _dispatch(args)
        value = _jsonable(dispatch.value)
        if not isinstance(value, dict):
            value = _wrap(getattr(args, "_control_command", "comic"), value)
        fallback = dispatch.exit_code if dispatch.exit_code is not None else _fallback_exit_code(value, getattr(args, "_control_command", "comic"))
        exit_code = _contract_exit_code(value, fallback, getattr(args, "_control_command", "comic"))
        _emit(value)
        return exit_code
    except ControlCliError as exc:
        command = "comic"
        try:
            command = getattr(locals().get("args", None), "_control_command", command)
        except Exception:
            pass
        _emit(_error_payload(command, exc))
        return exc.exit_code
    except argparse.ArgumentError as exc:
        error = ControlCliError("invalid_invocation", str(exc))
        _emit(_error_payload("comic", error))
        return error.exit_code
    except SystemExit as exc:  # argparse may still use this for malformed nesting
        message = "invalid command invocation"
        _emit(_error_payload("comic", ControlCliError("invalid_invocation", message)))
        return int(exc.code) if isinstance(exc.code, int) and exc.code else 1
    except KeyboardInterrupt:
        _emit(_error_payload("comic", ControlCliError("interrupted", "command interrupted")))
        return 1
    except Exception as exc:  # no traceback on stdout; details remain structured
        command = getattr(locals().get("args", None), "_control_command", "comic")
        error = ControlCliError("operation_failed", f"{type(exc).__name__}: {exc}")
        _emit(_error_payload(command, error))
        return error.exit_code


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
