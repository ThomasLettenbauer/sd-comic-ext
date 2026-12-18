"""Project health diagnostics and conservative staging cleanup."""

from __future__ import annotations

import json
import hashlib
import math
import os
from pathlib import Path
import shutil
import stat
import sqlite3
import time
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

from .contracts import (
    ArtifactRef,
    ControlError,
    RecoveryAction,
    build_result,
    make_check,
    utc_now,
)


_VERIFIER = "control-comic/recovery-v1"
_ACTIVE_JOB_STATUSES = {"queued", "running", "reconciling", "uncertain"}
_ACTIVE_OPERATION_STATUSES = {"planned", "queued", "running"}


def _open_readonly_database(path: Path) -> sqlite3.Connection:
    """Open a project DB without allowing doctor/cleanup to migrate it."""

    connection = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=30)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("PRAGMA query_only = ON")
    return connection


def _db_fetchone(database: Any, sql: str, parameters: tuple[Any, ...] = ()) -> Any:
    fetchone = getattr(database, "fetchone", None)
    if callable(fetchone):
        return fetchone(sql, parameters)
    return database.execute(sql, parameters).fetchone()


def _metadata_from_row(row: Mapping[str, Any]) -> dict[str, Any]:
    raw = row.get("metadata_json")
    if not raw:
        return {}
    try:
        value = json.loads(raw)
    except (TypeError, UnicodeError, json.JSONDecodeError):
        return {"_malformed": str(raw)}
    return value if isinstance(value, dict) else {"value": value}


def _artifact_path(project: Path, relative: str, artifact_id: Any = "unknown") -> Path:
    project_root = project.resolve()
    lexical = Path(os.path.abspath(os.fspath(project_root / Path(relative))))
    if not lexical.is_relative_to(project_root):
        raise RuntimeError(f"artifact path escapes project: {relative}")
    for parent in [*lexical.parents[::-1], lexical]:
        if parent == project_root:
            continue
        if _is_reparse_point(parent):
            raise RuntimeError(f"immutable artifact is redirected: {artifact_id}")
    path = lexical.resolve()
    root = (project_root / "artifacts" / "sha256").resolve()
    if path == root or root not in path.parents:
        raise RuntimeError(f"artifact path escapes content store: {relative}")
    if _is_reparse_point(path) or not path.is_file():
        raise RuntimeError(f"immutable artifact is missing or redirected: {artifact_id}")
    return path


def _verify_artifact(project: Path, row: Mapping[str, Any]) -> tuple[Path, str, int]:
    relative = str(row.get("relative_path") or "")
    path = _artifact_path(project, relative, row.get("id"))
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
            size += len(chunk)
    observed = digest.hexdigest()
    if observed != str(row.get("sha256")) or size != int(row.get("size", -1)):
        raise RuntimeError(
            f"artifact drift detected: expected {row.get('sha256')}/{row.get('size')}, "
            f"found {observed}/{size}"
        )
    return path, observed, size


def _hash_regular_file(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


@dataclass(frozen=True)
class _ReadOnlyStoredArtifact:
    id: str
    sha256: str
    media_type: str
    size: int
    relative_path: str
    metadata: dict[str, Any]


class _ReadOnlyDatabase:
    """Small DB facade shared by doctor and dry-run cleanup.

    It intentionally implements only the query methods used below.  In
    particular, it has no transaction/migration methods and opens SQLite with
    ``mode=ro`` so diagnostics cannot create backups, switch journal modes, or
    otherwise modify project state.
    """

    def __init__(self, project: Path):
        self.project_dir = project
        self.path = project / "project.sqlite3"
        self.connection = _open_readonly_database(self.path)

    def execute(self, sql: str, parameters: tuple[Any, ...] = ()) -> sqlite3.Cursor:
        return self.connection.execute(sql, parameters)

    def fetchone(self, sql: str, parameters: tuple[Any, ...] = ()) -> sqlite3.Row | None:
        return self.connection.execute(sql, parameters).fetchone()

    def fetchall(self, sql: str, parameters: tuple[Any, ...] = ()) -> list[sqlite3.Row]:
        return list(self.connection.execute(sql, parameters).fetchall())

    def project(self) -> sqlite3.Row:
        row = self.fetchone("SELECT * FROM projects LIMIT 1")
        if not row:
            raise RuntimeError("project has not been initialized")
        return row

    def close(self) -> None:
        self.connection.close()


class _ReadOnlyArtifacts:
    def __init__(self, database: _ReadOnlyDatabase):
        self.database = database
        self.project_dir = database.project_dir

    def path_for(self, artifact_id: str) -> Path:
        row = self.database.fetchone("SELECT relative_path FROM artifacts WHERE id=?", (artifact_id,))
        if not row:
            raise KeyError(f"unknown artifact {artifact_id}")
        return _artifact_path(self.project_dir, str(row["relative_path"]), artifact_id)

    def verify(self, artifact_id: str) -> _ReadOnlyStoredArtifact:
        row = self.database.fetchone("SELECT * FROM artifacts WHERE id=?", (artifact_id,))
        if not row:
            raise KeyError(f"unknown artifact {artifact_id}")
        value = dict(row)
        path, digest, size = _verify_artifact(self.project_dir, value)
        return _ReadOnlyStoredArtifact(
            id=str(value["id"]), sha256=digest, media_type=str(value["media_type"]), size=size,
            relative_path=str(value["relative_path"]), metadata=_metadata_from_row(value),
        )


class _ReadOnlyEngine:
    def __init__(self, database: _ReadOnlyDatabase):
        self.database = database
        self.artifacts = _ReadOnlyArtifacts(database)


def _is_reparse_point(path: Path) -> bool:
    try:
        info = path.lstat()
    except OSError:
        return False
    if stat.S_ISLNK(info.st_mode):
        return True
    attributes = getattr(info, "st_file_attributes", 0)
    return bool(attributes & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400))


def _iter_files(root: Path) -> tuple[list[Path], list[dict[str, Any]], list[str]]:
    """Walk regular files without following reparse points or leaving root."""

    files: list[Path] = []
    refused: list[dict[str, Any]] = []
    directories: list[str] = []

    def visit(current: Path) -> None:
        try:
            entries = list(os.scandir(current))
        except OSError as exc:
            refused.append({"path": str(current), "reason": f"scan_failed: {exc}"})
            return
        for entry in entries:
            path = Path(entry.path)
            try:
                resolved = path.resolve()
                if not resolved.is_relative_to(root):
                    refused.append({"path": str(path), "reason": "out_of_root"})
                    continue
            except (OSError, ValueError) as exc:
                refused.append({"path": str(path), "reason": f"resolve_failed: {exc}"})
                continue
            if _is_reparse_point(path):
                refused.append({"path": str(path), "reason": "reparse_point"})
                continue
            try:
                if entry.is_dir(follow_symlinks=False):
                    directories.append(str(path))
                    visit(path)
                elif entry.is_file(follow_symlinks=False):
                    files.append(path)
                else:
                    refused.append({"path": str(path), "reason": "not_regular_file"})
            except OSError as exc:
                refused.append({"path": str(path), "reason": f"stat_failed: {exc}"})

    visit(root)
    return files, refused, directories


def _runtime_check(runtime_config: Any):
    if runtime_config is None:
        return make_check("runtime_config", "deterministic", "not_run", "no runtime configuration was supplied"), None
    if isinstance(runtime_config, Mapping):
        return make_check("runtime_config", "deterministic", "pass", "runtime configuration is an object"), dict(runtime_config)
    path = Path(str(runtime_config)).expanduser()
    if not path.is_file() or _is_reparse_point(path):
        return make_check("runtime_config", "deterministic", "fail", "runtime configuration path is unavailable", observed=str(path)), None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        return make_check("runtime_config", "deterministic", "fail", f"runtime configuration is invalid: {exc}", observed=str(path)), None
    if not isinstance(value, dict):
        return make_check("runtime_config", "deterministic", "fail", "runtime configuration must contain an object", observed=type(value).__name__), None
    return make_check("runtime_config", "deterministic", "pass", "runtime configuration is valid JSON", observed=str(path)), value


def _tool_check(name: str, value: str | os.PathLike[str]):
    rendered = os.fspath(value)
    found = rendered if Path(rendered).is_file() else shutil.which(rendered)
    if found:
        return make_check(f"tool.{name}", "deterministic", "pass", f"{name} is available", observed=found)
    return make_check(f"tool.{name}", "deterministic", "warn", f"{name} is unavailable; media verification may be limited", observed=rendered)


def run_doctor(
    project_dir: str | os.PathLike[str],
    runtime_config: Any = None,
    ffmpeg: str | os.PathLike[str] = "ffmpeg",
    ffprobe: str | os.PathLike[str] = "ffprobe",
):
    """Audit project integrity without deleting or repairing anything."""

    project = Path(project_dir).expanduser().resolve()
    checks = []
    errors: list[ControlError] = []
    artifacts: list[ArtifactRef] = []
    data: dict[str, Any] = {"project_dir": str(project)}
    if not project.is_dir():
        return build_result(
            "doctor", target={"project_dir": str(project)},
            errors=[ControlError(code="project_missing", message=f"project directory does not exist: {project}")],
            provenance={"verifier": _VERIFIER, "checked_at": utc_now()},
        )
    database_path = project / "project.sqlite3"
    if not database_path.is_file() or _is_reparse_point(database_path):
        return build_result(
            "doctor", target={"project_dir": str(project)},
            errors=[ControlError(code="database_missing", message=f"project database is unavailable: {database_path}")],
            provenance={"verifier": _VERIFIER, "checked_at": utc_now()},
        )

    database: _ReadOnlyDatabase | None = None
    try:
        database = _ReadOnlyDatabase(project)
        engine = _ReadOnlyEngine(database)
        project_row = database.project()
        schema_version = int(database.execute("PRAGMA user_version").fetchone()[0])
        checks.append(make_check("project_database", "deterministic", "pass", "project database opened read-only", observed={"schema_version": schema_version, "project_id": project_row["id"]}))
        quick_rows = database.execute("PRAGMA quick_check").fetchall()
        quick_values = [str(row[0]) for row in quick_rows]
        checks.append(make_check(
            "database_quick_check", "deterministic", "pass" if quick_values and all(value.lower() == "ok" for value in quick_values) else "fail",
            "SQLite quick_check reports an intact database" if quick_values and all(value.lower() == "ok" for value in quick_values) else "SQLite quick_check reported corruption or no result",
            expected="ok", observed=quick_values,
        ))
        if schema_version > 2:
            checks.append(make_check("schema_version", "deterministic", "fail", "project schema is newer than this verifier understands", expected=2, observed=schema_version))
            database.close()
            return build_result(
                "doctor", target={"project_dir": str(project), "project_id": str(project_row["id"])},
                checks=checks,
                errors=[ControlError(code="schema_unsupported", message=f"project schema {schema_version} is newer than supported schema 2", details={"schema_version": schema_version, "supported": 2})],
                provenance={"verifier": _VERIFIER, "checked_at": utc_now(), "read_only": True},
                data={"project_dir": str(project), "schema_version": schema_version, "database_quick_check": quick_values},
            )
        else:
            checks.append(make_check("schema_version", "deterministic", "pass", "project schema is supported", expected="<=2", observed=schema_version))
    except Exception as exc:
        if database is not None:
            database.close()
        return build_result(
            "doctor", target={"project_dir": str(project)},
            errors=[ControlError(code="database_open_failed", message=f"cannot open project database read-only: {exc}")],
            provenance={"verifier": _VERIFIER, "checked_at": utc_now()},
        )

    try:
        artifact_rows = database.fetchall("SELECT * FROM artifacts ORDER BY created_at,id")
        artifact_failures: list[dict[str, Any]] = []
        for row in artifact_rows:
            artifact_id = str(row["id"])
            try:
                stored = engine.artifacts.verify(artifact_id)
            except Exception as exc:
                artifact_failures.append({"artifact_id": artifact_id, "error": str(exc)})
            else:
                artifacts.append(ArtifactRef(
                    artifact_id=stored.id, role="stored_artifact", path=str(engine.artifacts.path_for(stored.id)),
                    relative_path=stored.relative_path, sha256=stored.sha256, media_type=stored.media_type,
                    size=stored.size, metadata=stored.metadata,
                ))
        checks.append(make_check(
            "artifact_integrity", "deterministic", "pass" if not artifact_failures else "fail",
            "all registered artifacts match their immutable records" if not artifact_failures else "one or more registered artifacts failed integrity",
            observed={"count": len(artifact_rows), "failures": artifact_failures},
        ))
        version_failures: list[dict[str, Any]] = []
        for row in database.fetchall("SELECT id,shot_id,artifact_id,spec_version_id FROM artifact_versions"):
            if not database.fetchone("SELECT 1 FROM shots WHERE id=?", (row["shot_id"],)):
                version_failures.append({"version_id": row["id"], "reason": "missing_shot"})
            if not database.fetchone("SELECT 1 FROM artifacts WHERE id=?", (row["artifact_id"],)):
                version_failures.append({"version_id": row["id"], "reason": "missing_artifact"})
            if row["spec_version_id"] and not database.fetchone("SELECT 1 FROM shot_spec_versions WHERE id=?", (row["spec_version_id"],)):
                version_failures.append({"version_id": row["id"], "reason": "missing_spec"})
        for row in database.fetchall("SELECT id,working_image_version_id,approved_image_version_id FROM shots"):
            for field in ("working_image_version_id", "approved_image_version_id"):
                value = row[field]
                if value and not database.fetchone("SELECT 1 FROM artifact_versions WHERE id=?", (value,)):
                    version_failures.append({"shot_id": row["id"], "pointer": field, "version_id": value})
        checks.append(make_check(
            "version_pointers", "deterministic", "pass" if not version_failures else "fail",
            "shot pointers and version references are valid" if not version_failures else "shot pointers or version references are broken",
            observed={"failures": version_failures},
        ))
        edge_failures = []
        for row in database.fetchall("SELECT parent_artifact_id,child_artifact_id FROM artifact_edges"):
            for key in ("parent_artifact_id", "child_artifact_id"):
                if not database.fetchone("SELECT 1 FROM artifacts WHERE id=?", (row[key],)):
                    edge_failures.append({"artifact_id": row[key], "relation": "edge_endpoint_missing"})
        checks.append(make_check(
            "artifact_edges", "deterministic", "pass" if not edge_failures else "fail",
            "artifact graph edges resolve" if not edge_failures else "artifact graph contains broken edges",
            observed={"failures": edge_failures},
        ))
        qa_failures = []
        for row in database.fetchall("SELECT id,packet_artifact_id,response_artifact_id,status FROM qa_runs"):
            for field in ("packet_artifact_id", "response_artifact_id"):
                value = row[field]
                if value and not database.fetchone("SELECT 1 FROM artifacts WHERE id=?", (value,)):
                    qa_failures.append({"qa_run_id": row["id"], "field": field, "artifact_id": value})
        checks.append(make_check(
            "qa_artifact_links", "deterministic", "pass" if not qa_failures else "fail",
            "QA packets and responses resolve" if not qa_failures else "QA runs reference missing artifacts",
            observed={"failures": qa_failures},
        ))
        active_jobs = [dict(row) for row in database.fetchall(
            "SELECT id,status,adapter,remote_id FROM jobs WHERE status IN ('queued','running','reconciling','uncertain')"
        )]
        checks.append(make_check(
            "active_jobs", "deterministic", "pass" if not active_jobs else "warn",
            "no active or unresolved jobs" if not active_jobs else "active/unresolved jobs are retained",
            observed=active_jobs,
        ))
        staging = project / "staging"
        if _is_reparse_point(staging):
            checks.append(make_check(
                "staging_scan", "deterministic", "fail",
                "staging directory is a symlink or reparse point; refusing to inspect it",
                observed=str(staging),
            ))
            data["staging"] = {"files": [], "refused": [{"path": str(staging), "reason": "reparse_point"}], "directories": []}
        elif staging.exists():
            files, refused, directories = _iter_files(staging)
            stale = []
            now = time.time()
            for path in files:
                try:
                    stale.append({"path": str(path), "age_hours": round(max(0.0, now - path.stat().st_mtime) / 3600.0, 3)})
                except OSError as exc:
                    refused.append({"path": str(path), "reason": f"stat_failed: {exc}"})
            checks.append(make_check(
                "staging_scan", "deterministic", "pass" if not refused else "warn",
                "staging contains only inspectable in-root entries" if not refused else "staging contains refused or unsafe entries",
                observed={"files": len(files), "directories": len(directories), "refused": refused},
            ))
            data["staging"] = {"files": stale, "refused": refused, "directories": directories}
        else:
            checks.append(make_check("staging_scan", "deterministic", "pass", "staging directory is absent or empty"))
            data["staging"] = {"files": [], "refused": [], "directories": []}
        runtime_check, runtime_value = _runtime_check(runtime_config)
        checks.append(runtime_check)
        if runtime_value is not None:
            data["runtime_config"] = runtime_value
        checks.extend([_tool_check("ffmpeg", ffmpeg), _tool_check("ffprobe", ffprobe)])
        data["counts"] = {
            "artifacts": len(artifact_rows),
            "artifact_versions": int(database.execute("SELECT COUNT(*) FROM artifact_versions").fetchone()[0]),
            "qa_runs": int(database.execute("SELECT COUNT(*) FROM qa_runs").fetchone()[0]),
            "jobs": int(database.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]),
        }
        return build_result(
            "doctor", target={"project_dir": str(project), "project_id": str(project_row["id"])},
            checks=checks, artifacts=artifacts,
            recovery=[RecoveryAction(
                action_id="cleanup_staging", operation="cleanup_staging",
                message="Review staging candidates, then explicitly run cleanup with apply=true.",
                params={"project_dir": str(project), "apply": False, "min_age_hours": 24},
            )],
            provenance={"verifier": _VERIFIER, "checked_at": utc_now(), "project_revision": int(project_row["revision"]), "read_only": True},
            data=data,
        )
    except Exception as exc:
        checks.append(make_check("doctor_execution", "deterministic", "error", "doctor could not complete its read-only checks", observed=str(exc)))
        return build_result(
            "doctor", target={"project_dir": str(project), "project_id": str(project_row["id"])},
            checks=checks, artifacts=artifacts,
            errors=[ControlError(code="doctor_check_failed", message=f"doctor could not complete its checks: {exc}")],
            provenance={"verifier": _VERIFIER, "checked_at": utc_now(), "read_only": True},
            data=data,
        )
    finally:
        database.close()


def _protected_staging_file(database: Any | None, project: Path, path: Path) -> tuple[bool, str | None]:
    if database is None:
        return False, None
    try:
        relative = path.resolve().relative_to((project / "staging").resolve())
    except (OSError, ValueError):
        return True, "out_of_root"
    parts = relative.parts
    if len(parts) >= 2 and parts[0] == "jobs":
        job = database.fetchone("SELECT status FROM jobs WHERE id=?", (parts[1],))
        if job and job["status"] in _ACTIVE_JOB_STATUSES:
            return True, f"active_job:{job['status']}"
    if len(parts) >= 2 and parts[0] == "production":
        operation = database.fetchone("SELECT status FROM operations WHERE id=?", (parts[1],))
        if operation and operation["status"] in _ACTIVE_OPERATION_STATUSES:
            return True, f"active_operation:{operation['status']}"
    return False, None


def cleanup_staging(
    project_dir: str | os.PathLike[str],
    apply: bool = False,
    min_age_hours: int | float = 24,
):
    """Enumerate or unlink old regular staging files; never remove directories."""

    if not isinstance(apply, bool):
        raise TypeError("apply must be a boolean")
    if isinstance(min_age_hours, bool) or not isinstance(min_age_hours, (int, float)) or not math.isfinite(float(min_age_hours)) or float(min_age_hours) < 0:
        raise ValueError("min_age_hours must be a finite nonnegative number")
    project = Path(project_dir).expanduser().resolve()
    staging = project / "staging"
    target = {"project_dir": str(project), "staging_dir": str(staging), "apply": apply, "min_age_hours": float(min_age_hours)}
    checks = []
    errors: list[ControlError] = []
    if not project.is_dir():
        return build_result("cleanup_staging", target=target, errors=[ControlError(code="project_missing", message=f"project directory does not exist: {project}")], provenance={"verifier": _VERIFIER, "checked_at": utc_now()})
    if _is_reparse_point(staging):
        return build_result("cleanup_staging", target=target, checks=[make_check("staging_root", "deterministic", "fail", "refusing a symlink or reparse-point staging directory")], errors=[ControlError(code="staging_redirected", message=f"refusing staging root: {staging}")], provenance={"verifier": _VERIFIER, "checked_at": utc_now()})
    database: _ReadOnlyDatabase | None = None
    database_path = project / "project.sqlite3"
    database_error: str | None = None
    if database_path.is_file() and not _is_reparse_point(database_path):
        try:
            database = _ReadOnlyDatabase(project)
        except Exception as exc:
            database_error = str(exc)
    else:
        database_error = f"project database is unavailable: {database_path}"
    if apply and database_error:
        return build_result(
            "cleanup_staging", target=target,
            checks=[make_check("database_protection", "deterministic", "fail", "apply cleanup requires an open read-only project database", observed=database_error)],
            errors=[ControlError(code="database_required_for_apply", message=f"refusing cleanup without a readable project database: {database_error}")],
            provenance={"verifier": _VERIFIER, "checked_at": utc_now()},
            data={"candidates": [], "removed": [], "refused": [], "directories_retained": []},
        )
    if not staging.exists():
        checks.append(make_check("staging_root", "deterministic", "pass", "staging directory does not exist; no files require cleanup"))
        if database_error:
            checks.append(make_check("database_protection", "deterministic", "warn", "dry-run could not open the project database; active work could not be protected", observed=database_error))
        if database is not None:
            database.close()
        return build_result("cleanup_staging", target=target, checks=checks, provenance={"verifier": _VERIFIER, "checked_at": utc_now()}, data={"candidates": [], "removed": [], "refused": [], "directories_retained": []})

    files, refused, directories = _iter_files(staging)
    if database_error:
        checks.append(make_check("database_protection", "deterministic", "warn", "dry-run could not open the project database; active work could not be protected", observed=database_error))
    now = time.time()
    candidates: list[dict[str, Any]] = []
    removed: list[str] = []
    removal_evidence: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    threshold = float(min_age_hours) * 3600.0
    try:
        for path in files:
            try:
                stat_result = path.stat()
                age_seconds = max(0.0, now - stat_result.st_mtime)
            except OSError as exc:
                refused.append({"path": str(path), "reason": f"stat_failed: {exc}"})
                continue
            if age_seconds < threshold:
                skipped.append({"path": str(path), "reason": "younger_than_min_age", "age_hours": round(age_seconds / 3600.0, 3)})
                continue
            protected, reason = _protected_staging_file(database, project, path)
            item = {"path": str(path), "age_hours": round(age_seconds / 3600.0, 3), "action": "would_remove" if not apply else "remove"}
            if protected:
                item["action"] = "retain"
                item["reason"] = reason
                skipped.append(item)
                continue
            try:
                digest, size = _hash_regular_file(path)
            except OSError as exc:
                refused.append({"path": str(path), "reason": f"hash_failed: {exc}"})
                continue
            item.update({"sha256": digest, "size": size})
            candidates.append(item)
            if apply:
                try:
                    if _is_reparse_point(path) or not path.resolve().is_relative_to(staging.resolve()):
                        refused.append({"path": str(path), "reason": "path_changed_or_redirected"})
                        continue
                    current_digest, current_size = _hash_regular_file(path)
                    if (current_digest, current_size) != (digest, size):
                        refused.append({"path": str(path), "reason": "content_changed_before_delete", "expected_sha256": digest, "observed_sha256": current_digest, "expected_size": size, "observed_size": current_size})
                        continue
                    path.unlink()
                    removed.append(str(path))
                    removal_evidence.append({**item, "removed": True, "removed_at": utc_now()})
                except OSError as exc:
                    errors.append(ControlError(code="cleanup_failed", message=f"could not remove {path}: {exc}", details={"path": str(path)}))
    finally:
        if database is not None:
            database.close()

    checks.append(make_check("staging_root", "deterministic", "pass", "staging root is in scope and was scanned", observed=str(staging)))
    if refused:
        checks.append(make_check("safe_paths", "deterministic", "warn", "some staging entries were refused for safety", observed=refused))
    checks.append(make_check(
        "cleanup_candidates", "deterministic", "pass" if (apply and not errors) or (not apply and not candidates) else "warn",
        "staging cleanup completed" if apply and not errors else ("no eligible staging files found" if not candidates else "eligible files are listed for review; no files were deleted"),
        observed={"candidates": len(candidates), "removed": len(removed), "apply": apply},
    ))
    recovery = []
    if not apply and candidates:
        recovery.append(RecoveryAction(
            action_id="apply_staging_cleanup", operation="cleanup_staging",
            message="Re-run with apply=true only after reviewing the individual file list.",
            params={"project_dir": str(project), "apply": True, "min_age_hours": float(min_age_hours)},
        ))
    return build_result(
        "cleanup_staging", target=target, checks=checks, errors=errors, recovery=recovery,
        provenance={"verifier": _VERIFIER, "checked_at": utc_now()},
        data={"candidates": candidates, "removed": removed, "removal_evidence": removal_evidence, "skipped": skipped, "refused": refused, "directories_retained": directories},
    )


__all__ = ["run_doctor", "cleanup_staging"]
