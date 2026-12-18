"""Read-only project graph helpers used by control-comic commands."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sqlite3
import stat
from typing import Any, Mapping

from comic_agent.core.db import json_value

from .contracts import ArtifactRef, ControlError, build_result, make_check, utc_now


def _as_dict(row: Any) -> dict[str, Any]:
    return dict(row) if row is not None else {}


def _metadata(row: Mapping[str, Any], key: str = "metadata_json") -> dict[str, Any]:
    value = row.get(key)
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return {"_malformed": value}
        return parsed if isinstance(parsed, dict) else {"value": parsed}
    return value if isinstance(value, dict) else {}


def _safe_json_value(value: Any, default: Any = None) -> Any:
    """Decode untrusted database JSON without making inspection crash."""

    if value is None:
        return default
    if isinstance(value, (dict, list, int, float, bool)):
        return value
    try:
        return json.loads(str(value))
    except (TypeError, UnicodeError, json.JSONDecodeError):
        return default


def _reparse(path: Path) -> bool:
    try:
        info = path.lstat()
    except OSError:
        return False
    if stat.S_ISLNK(info.st_mode):
        return True
    return bool(getattr(info, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400))


def _confined_artifact_path(project_dir: Path, relative_path: str, artifact_id: str) -> Path:
    project = project_dir.resolve()
    lexical = Path(os.path.abspath(os.fspath(project / Path(relative_path))))
    if not lexical.is_relative_to(project):
        raise RuntimeError(f"artifact path escapes project: {relative_path}")
    for parent in [*lexical.parents[::-1], lexical]:
        if parent == project:
            continue
        if _reparse(parent):
            raise RuntimeError(f"immutable artifact is redirected: {artifact_id}")
    root = (project / "artifacts" / "sha256").resolve()
    candidate = lexical.resolve()
    if candidate == root or root not in candidate.parents:
        raise RuntimeError(f"artifact path escapes content store: {relative_path}")
    if not candidate.is_file():
        raise RuntimeError(f"immutable artifact is missing: {artifact_id}")
    return candidate


class _ReadOnlyDatabase:
    """Minimal query-only facade; unlike ProjectDatabase it never migrates."""

    def __init__(self, project_dir: str | Path):
        self.project_dir = Path(project_dir).expanduser().resolve()
        self.path = self.project_dir / "project.sqlite3"
        if not self.project_dir.is_dir() or not self.path.is_file() or _reparse(self.path):
            raise FileNotFoundError(self.path)
        self.connection = sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True, timeout=30)
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA foreign_keys=ON")
        self.connection.execute("PRAGMA query_only=ON")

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
        return _confined_artifact_path(self.project_dir, str(row["relative_path"]), artifact_id)

    def get(self, artifact_id: str) -> Any:
        row = self.database.fetchone("SELECT * FROM artifacts WHERE id=?", (artifact_id,))
        if not row:
            raise KeyError(f"unknown artifact {artifact_id}")
        value = dict(row)
        return _ReadOnlyStoredArtifact(
            id=str(value["id"]), sha256=str(value["sha256"]), kind=str(value["kind"]),
            media_type=str(value["media_type"]), size=int(value["size"]),
            relative_path=str(value["relative_path"]), metadata=_metadata(value),
        )

    def verify(self, artifact_id: str) -> Any:
        artifact = self.get(artifact_id)
        path = self.path_for(artifact_id)
        digest = hashlib.sha256()
        size = 0
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
                size += len(chunk)
        if digest.hexdigest() != artifact.sha256 or size != artifact.size:
            raise RuntimeError(f"immutable artifact drift detected: {artifact_id}")
        return artifact


class _ReadOnlyStoredArtifact:
    def __init__(self, *, id: str, sha256: str, kind: str, media_type: str, size: int, relative_path: str, metadata: dict[str, Any]):
        self.id = id
        self.sha256 = sha256
        self.kind = kind
        self.media_type = media_type
        self.size = size
        self.relative_path = relative_path
        self.metadata = metadata


class ReadOnlyEngine:
    """Engine-shaped facade for commands that must not create or migrate state."""

    def __init__(self, database: _ReadOnlyDatabase):
        self.database = database
        self.artifacts = _ReadOnlyArtifacts(database)

    @property
    def project_id(self) -> str:
        return str(self.database.project()["id"])

    def close(self) -> None:
        self.database.close()

    def __enter__(self) -> "ReadOnlyEngine":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


def open_readonly_engine(project_dir: str | Path) -> ReadOnlyEngine:
    """Open an existing project query-only, without migrations, WAL, or mkdir."""

    return ReadOnlyEngine(_ReadOnlyDatabase(project_dir))


def _safe_display_path(project_dir: Path, relative_path: str | None) -> str | None:
    if not relative_path:
        return None
    # Never hand an agent an escaped DB path as if it were a usable local file.
    # The relative value remains available in ArtifactRef.relative_path for
    # doctor/error reporting, while ``path`` is omitted when confinement fails.
    project = project_dir.resolve()
    lexical = Path(os.path.abspath(os.fspath(project / Path(relative_path))))
    if not lexical.is_relative_to(project):
        return None
    for parent in [*lexical.parents[::-1], lexical]:
        if parent == project:
            continue
        if _reparse(parent):
            return None
    resolved = lexical.resolve()
    if not resolved.is_relative_to(project) or not resolved.is_file():
        return None
    return str(resolved)


def _artifact_ref(engine: Any, row: Mapping[str, Any], *, role: str) -> ArtifactRef:
    raw_sha = str(row.get("sha256")) if row.get("sha256") else None
    safe_sha = raw_sha if raw_sha and len(raw_sha) == 64 and all(ch in "0123456789abcdef" for ch in raw_sha) else None
    raw_size = row.get("size")
    try:
        safe_size = int(raw_size) if raw_size is not None and int(raw_size) >= 0 else None
    except (TypeError, ValueError):
        safe_size = None
    return ArtifactRef(
        artifact_id=str(row.get("id")) if row.get("id") is not None else None,
        role=role,
        path=_safe_display_path(engine.database.project_dir, row.get("relative_path")),
        relative_path=str(row.get("relative_path")) if row.get("relative_path") is not None else None,
        sha256=safe_sha,
        media_type=str(row.get("media_type")) if row.get("media_type") else None,
        size=safe_size,
        metadata=_metadata(row),
    )


def _version_record(engine: Any, version_id: str | None, *, role: str) -> tuple[dict[str, Any] | None, ArtifactRef | None]:
    if not version_id:
        return None, None
    row = engine.database.fetchone(
        "SELECT v.*, a.id AS artifact_row_id, a.sha256, a.media_type, a.size, "
        "a.relative_path, a.metadata_json AS artifact_metadata_json "
        "FROM artifact_versions v LEFT JOIN artifacts a ON a.id=v.artifact_id WHERE v.id=?",
        (version_id,),
    )
    if not row:
        return None, None
    value = _as_dict(row)
    value["metadata"] = _metadata(value)
    value["artifact_metadata"] = _metadata(value, "artifact_metadata_json")
    artifact_value = {
        "id": value.get("artifact_id") or value.get("artifact_row_id"),
        "sha256": value.get("sha256"),
        "media_type": value.get("media_type"),
        "size": value.get("size"),
        "relative_path": value.get("relative_path"),
        "metadata_json": value.get("artifact_metadata_json"),
    }
    return value, _artifact_ref(engine, artifact_value, role=role)


def resolve_shot(engine: Any, identifier: Any) -> dict[str, Any]:
    """Resolve a shot by stable id, legacy id, or an unambiguous ordinal.

    The returned mapping contains the DB row plus normalized scene/spec and
    working/approved version records.  No fuzzy title or filename matching is
    performed; an ambiguous ordinal is rejected.
    """

    if isinstance(identifier, Mapping):
        identifier = identifier.get("shot_id", identifier.get("id", identifier.get("legacy_id")))
    if identifier is None or (isinstance(identifier, str) and not identifier.strip()):
        raise KeyError("shot identifier is required")
    rendered = str(identifier).strip()
    row = engine.database.fetchone(
        "SELECT * FROM shots WHERE id=? OR legacy_id=? LIMIT 1", (rendered, rendered)
    )
    if row is None and rendered.isdigit():
        matches = engine.database.fetchall(
            "SELECT * FROM shots WHERE ordinal=? ORDER BY scene_id", (int(rendered),)
        )
        if len(matches) == 1:
            row = matches[0]
        elif len(matches) > 1:
            raise KeyError(f"shot ordinal {rendered!r} is ambiguous; use shot id or legacy id")
    if row is None:
        raise KeyError(f"unknown shot {rendered!r}")

    shot = _as_dict(row)
    shot["metadata"] = _metadata(shot)
    shot.pop("metadata_json", None)
    scene_row = engine.database.fetchone("SELECT * FROM scenes WHERE id=?", (shot["scene_id"],))
    scene = _as_dict(scene_row)
    if scene:
        scene["metadata"] = _metadata(scene)
        scene.pop("metadata_json", None)
    spec_row = engine.database.fetchone(
        "SELECT * FROM shot_spec_versions WHERE id=?", (shot.get("working_spec_version_id"),)
    )
    spec = _as_dict(spec_row)
    if spec:
        spec["spec"] = _safe_json_value(spec.pop("spec_json", None), {})
    working, working_artifact = _version_record(
        engine, shot.get("working_image_version_id"), role="working_panel"
    )
    approved, approved_artifact = _version_record(
        engine, shot.get("approved_image_version_id"), role="approved_panel"
    )
    shot.update({
        "scene": scene,
        "working_spec": spec or None,
        "working_version": working,
        "approved_version": approved,
        "working_artifact": working_artifact,
        "approved_artifact": approved_artifact,
    })
    return shot


def inspect_target(engine: Any, identifier: Any = None):
    """Return a compact, machine-readable view of a project or one shot."""

    target: dict[str, Any] = {"project_id": str(engine.project_id)}
    checks = []
    artifacts: list[ArtifactRef] = []
    data: dict[str, Any]
    errors: list[ControlError] = []
    if identifier is None:
        project = _as_dict(engine.database.project())
        project["metadata"] = _metadata(project)
        project.pop("metadata_json", None)
        scenes = engine.database.fetchall("SELECT id, ordinal, title FROM scenes ORDER BY ordinal")
        shot_count = int(engine.database.execute("SELECT COUNT(*) FROM shots").fetchone()[0])
        artifact_count = int(engine.database.execute("SELECT COUNT(*) FROM artifacts").fetchone()[0])
        target.update({"scope": "project"})
        data = {
            "project": project,
            "scenes": [dict(item) for item in scenes],
            "scene_count": len(scenes),
            "shot_count": shot_count,
            "artifact_count": artifact_count,
            "revision": int(project.get("revision", 0)),
        }
        checks.append(make_check(
            "project_initialized", "deterministic", "pass", "project metadata is available",
            observed={"project_id": project.get("id"), "revision": project.get("revision", 0)},
        ))
        checks.append(make_check(
            "project_has_shots", "deterministic", "pass" if shot_count else "warn",
            "project contains shots" if shot_count else "project has no shots",
            observed=shot_count,
        ))
    else:
        try:
            shot = resolve_shot(engine, identifier)
        except KeyError as exc:
            errors.append(ControlError(code="unknown_shot", message=str(exc)))
            data = {"identifier": str(identifier)}
        else:
            target.update({
                "scope": "shot",
                "scene_id": shot.get("scene_id"),
                "shot_id": shot.get("id"),
                "legacy_id": shot.get("legacy_id"),
            })
            data = {"shot": shot}
            if shot.get("working_artifact"):
                artifacts.append(shot["working_artifact"])
            if shot.get("approved_artifact") and shot.get("approved_artifact") not in artifacts:
                artifacts.append(shot["approved_artifact"])
            checks.append(make_check(
                "shot_resolved", "deterministic", "pass", "shot resolved by exact identifier",
                observed={"shot_id": shot.get("id"), "legacy_id": shot.get("legacy_id")},
            ))
            has_working = bool(shot.get("working_image_version_id"))
            checks.append(make_check(
                "working_version_pointer", "deterministic", "pass" if has_working else "fail",
                "working panel version is selected" if has_working else "shot has no working panel version",
                observed=shot.get("working_image_version_id"),
                evidence_refs=[shot["working_artifact"].artifact_id] if shot.get("working_artifact") else [],
            ))
    return build_result(
        "inspect_target", target=target, checks=checks, artifacts=artifacts,
        errors=errors, provenance={"verifier": "control-comic/project-v1", "checked_at": utc_now()},
        data=data,
    )


__all__ = ["ReadOnlyEngine", "open_readonly_engine", "resolve_shot", "inspect_target"]
