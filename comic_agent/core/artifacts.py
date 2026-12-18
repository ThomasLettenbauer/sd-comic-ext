from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import mimetypes
import os
from pathlib import Path
import re
import shutil
import stat
import tempfile
from typing import Any, BinaryIO, Mapping
from uuid import uuid4

from .db import ProjectDatabase, json_text, json_value, utc_now


_SAFE_KIND = re.compile(r"[^a-z0-9_.-]+")


def _slug(value: str) -> str:
    result = _SAFE_KIND.sub("-", value.lower()).strip("-.")
    return result[:40] or "artifact"


def _sha256_stream(stream: BinaryIO, destination: BinaryIO | None = None) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    while True:
        chunk = stream.read(1024 * 1024)
        if not chunk:
            break
        digest.update(chunk)
        size += len(chunk)
        if destination is not None:
            destination.write(chunk)
    return digest.hexdigest(), size


def _is_reparse_point(path: Path) -> bool:
    info = path.lstat()
    if stat.S_ISLNK(info.st_mode):
        return True
    attributes = getattr(info, "st_file_attributes", 0)
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    return bool(attributes & reparse_flag)


@dataclass(frozen=True)
class StoredArtifact:
    id: str
    sha256: str
    kind: str
    media_type: str
    size: int
    relative_path: str
    metadata: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "sha256": self.sha256,
            "kind": self.kind,
            "media_type": self.media_type,
            "size": self.size,
            "relative_path": self.relative_path,
            "metadata": self.metadata,
        }


class ArtifactStore:
    """Content-addressed immutable files plus logical shot versions."""

    def __init__(self, database: ProjectDatabase):
        self.database = database
        self.project_dir = database.project_dir
        self.root = self.project_dir / "artifacts" / "sha256"
        self.staging = self.project_dir / "staging"
        self.root.mkdir(parents=True, exist_ok=True)
        self.staging.mkdir(parents=True, exist_ok=True)

    def path_for(self, artifact_id: str) -> Path:
        row = self.database.fetchone("SELECT relative_path FROM artifacts WHERE id=?", (artifact_id,))
        if not row:
            raise KeyError(f"unknown artifact {artifact_id}")
        path = (self.project_dir / row["relative_path"]).resolve()
        expected_root = self.root.resolve()
        if path != expected_root and expected_root not in path.parents:
            raise RuntimeError(f"artifact path escapes content store: {row['relative_path']}")
        return path

    def get(self, artifact_id: str) -> StoredArtifact:
        row = self.database.fetchone("SELECT * FROM artifacts WHERE id=?", (artifact_id,))
        if not row:
            raise KeyError(f"unknown artifact {artifact_id}")
        return StoredArtifact(
            id=row["id"], sha256=row["sha256"], kind=row["kind"],
            media_type=row["media_type"], size=int(row["size"]),
            relative_path=row["relative_path"],
            metadata=json_value(row["metadata_json"], {}),
        )

    def verify(self, artifact_id: str) -> StoredArtifact:
        artifact = self.get(artifact_id)
        path = self.path_for(artifact_id)
        if not path.is_file() or _is_reparse_point(path):
            raise RuntimeError(f"immutable artifact is missing or redirected: {artifact_id}")
        with path.open("rb") as handle:
            digest, size = _sha256_stream(handle)
        if digest != artifact.sha256 or size != artifact.size:
            raise RuntimeError(f"immutable artifact drift detected: {artifact_id}")
        return artifact

    def add_json(
        self,
        value: Any,
        *,
        kind: str,
        metadata: Mapping[str, Any] | None = None,
    ) -> StoredArtifact:
        payload = json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8") + b"\n"
        return self.add_bytes(
            payload, kind=kind, media_type="application/json", suffix=".json", metadata=metadata
        )

    def add_text(
        self,
        value: str,
        *,
        kind: str,
        media_type: str = "text/plain",
        suffix: str = ".txt",
        metadata: Mapping[str, Any] | None = None,
    ) -> StoredArtifact:
        return self.add_bytes(
            value.encode("utf-8"), kind=kind, media_type=media_type,
            suffix=suffix, metadata=metadata,
        )

    def add_bytes(
        self,
        payload: bytes,
        *,
        kind: str,
        media_type: str = "application/octet-stream",
        suffix: str = "",
        metadata: Mapping[str, Any] | None = None,
    ) -> StoredArtifact:
        digest = hashlib.sha256(payload).hexdigest()
        temporary = self._new_staging_path(suffix)
        try:
            with temporary.open("xb") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            return self._commit_staged(
                temporary, digest=digest, size=len(payload), kind=kind,
                media_type=media_type, suffix=suffix, metadata=metadata,
            )
        finally:
            temporary.unlink(missing_ok=True)

    def add_file(
        self,
        source: str | Path,
        *,
        kind: str,
        media_type: str | None = None,
        suffix: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> StoredArtifact:
        source_path = Path(source).expanduser()
        if not source_path.exists() or not source_path.is_file():
            raise FileNotFoundError(source_path)
        if _is_reparse_point(source_path):
            raise ValueError(f"refusing symlink or reparse-point source: {source_path}")
        before = source_path.stat()
        chosen_suffix = suffix if suffix is not None else source_path.suffix.lower()
        chosen_media = media_type or mimetypes.guess_type(source_path.name)[0] or "application/octet-stream"
        temporary = self._new_staging_path(chosen_suffix)
        try:
            with source_path.open("rb") as source_handle, temporary.open("xb") as target_handle:
                digest, size = _sha256_stream(source_handle, target_handle)
                target_handle.flush()
                os.fsync(target_handle.fileno())
            after = source_path.stat()
            if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                raise RuntimeError(f"source drifted while being imported: {source_path}")
            combined_metadata = dict(metadata or {})
            combined_metadata.setdefault("source_name", source_path.name)
            return self._commit_staged(
                temporary, digest=digest, size=size, kind=kind,
                media_type=chosen_media, suffix=chosen_suffix, metadata=combined_metadata,
            )
        finally:
            temporary.unlink(missing_ok=True)

    def _new_staging_path(self, suffix: str) -> Path:
        safe_suffix = suffix if suffix.startswith(".") and len(suffix) <= 16 else ""
        return self.staging / f"artifact-{uuid4().hex}{safe_suffix}"

    def _commit_staged(
        self,
        temporary: Path,
        *,
        digest: str,
        size: int,
        kind: str,
        media_type: str,
        suffix: str,
        metadata: Mapping[str, Any] | None,
    ) -> StoredArtifact:
        existing = self.database.fetchone(
            "SELECT * FROM artifacts WHERE sha256=? AND kind=?", (digest, kind)
        )
        if existing:
            return self.get(existing["id"])

        safe_suffix = suffix if suffix.startswith(".") and len(suffix) <= 16 else ""
        relative = Path("artifacts") / "sha256" / digest[:2] / f"{digest}{safe_suffix}"
        destination = self.project_dir / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            with destination.open("rb") as handle:
                found, found_size = _sha256_stream(handle)
            if found != digest or found_size != size:
                raise RuntimeError(f"content-address collision at {destination}")
        else:
            os.replace(temporary, destination)

        artifact_id = f"art_{digest[:24]}_{_slug(kind)}"
        now = utc_now()
        with self.database.transaction() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO artifacts(id,sha256,kind,media_type,size,relative_path,metadata_json,created_at) "
                "VALUES(?,?,?,?,?,?,?,?)",
                (
                    artifact_id, digest, kind, media_type, size, relative.as_posix(),
                    json_text(dict(metadata or {})), now,
                ),
            )
        row = self.database.fetchone(
            "SELECT id FROM artifacts WHERE sha256=? AND kind=?", (digest, kind)
        )
        if not row:
            raise RuntimeError("artifact registration failed")
        return self.get(row["id"])

    def link(self, parent_artifact_id: str, child_artifact_id: str, relation: str) -> None:
        with self.database.transaction() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO artifact_edges(parent_artifact_id,child_artifact_id,relation,created_at) "
                "VALUES(?,?,?,?)",
                (parent_artifact_id, child_artifact_id, relation, utc_now()),
            )

    def add_version(
        self,
        *,
        project_id: str,
        shot_id: str,
        kind: str,
        artifact_id: str,
        spec_version_id: str | None,
        state: str = "candidate",
        parent_id: str | None = None,
        job_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        make_working: bool = False,
    ) -> tuple[str, int, int]:
        if state not in {"candidate", "working", "approved", "rejected"}:
            raise ValueError(f"invalid version state {state}")
        now = utc_now()
        with self.database.transaction() as conn:
            row = conn.execute(
                "SELECT COALESCE(MAX(version),0)+1 FROM artifact_versions WHERE shot_id=? AND kind=?",
                (shot_id, kind),
            ).fetchone()
            logical_version = int(row[0])
            version_id = f"ver_{_slug(shot_id)}_{_slug(kind)}_{logical_version:04d}"
            desired_state = "working" if make_working else state
            conn.execute(
                "INSERT INTO artifact_versions(id,shot_id,kind,version,artifact_id,spec_version_id,state,parent_id,"
                "created_by_job_id,metadata_json,created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                (
                    version_id, shot_id, kind, logical_version, artifact_id, spec_version_id,
                    desired_state, parent_id, job_id, json_text(dict(metadata or {})), now,
                ),
            )
            if make_working and kind == "panel_image":
                self._select_working_in_transaction(conn, shot_id, version_id)
            revision = self.database.bump_revision(conn, project_id)
            self.database.event(
                conn, project_id, "artifact_version_created", version_id,
                {"shot_id": shot_id, "artifact_id": artifact_id, "kind": kind, "working": make_working},
            )
        return version_id, logical_version, revision

    def select_working(
        self,
        *,
        project_id: str,
        shot_id: str,
        version_id: str,
        expected_current: str | None = None,
    ) -> int:
        with self.database.transaction() as conn:
            shot = conn.execute("SELECT * FROM shots WHERE id=?", (shot_id,)).fetchone()
            if not shot:
                raise KeyError(f"unknown shot {shot_id}")
            if expected_current is not None and shot["working_image_version_id"] != expected_current:
                raise ValueError(
                    f"working version conflict: expected {expected_current}, found {shot['working_image_version_id']}"
                )
            self._select_working_in_transaction(conn, shot_id, version_id)
            revision = self.database.bump_revision(conn, project_id)
            self.database.event(conn, project_id, "working_version_selected", version_id, {"shot_id": shot_id})
        return revision

    @staticmethod
    def _select_working_in_transaction(conn: Any, shot_id: str, version_id: str) -> None:
        version = conn.execute(
            "SELECT * FROM artifact_versions WHERE id=? AND shot_id=? AND kind='panel_image'",
            (version_id, shot_id),
        ).fetchone()
        if not version:
            raise KeyError(f"unknown panel image version {version_id} for shot {shot_id}")
        shot = conn.execute("SELECT * FROM shots WHERE id=?", (shot_id,)).fetchone()
        previous = shot["working_image_version_id"] if shot else None
        if previous and previous != version_id:
            conn.execute(
                "UPDATE artifact_versions SET state='candidate' WHERE id=? AND state='working'",
                (previous,),
            )
        if version["state"] != "approved":
            conn.execute("UPDATE artifact_versions SET state='working' WHERE id=?", (version_id,))
        conn.execute("UPDATE shots SET working_image_version_id=? WHERE id=?", (version_id, shot_id))

    def approve_scene(self, *, project_id: str, scene_id: str) -> tuple[list[str], int]:
        approved: list[str] = []
        with self.database.transaction() as conn:
            shots = conn.execute(
                "SELECT * FROM shots WHERE scene_id=? ORDER BY ordinal", (scene_id,)
            ).fetchall()
            if not shots:
                raise KeyError(f"unknown or empty scene {scene_id}")
            missing = [row["id"] for row in shots if not row["working_image_version_id"]]
            if missing:
                raise ValueError(f"cannot approve scene; shots lack working images: {', '.join(missing)}")
            for shot in shots:
                version_id = shot["working_image_version_id"]
                previous = shot["approved_image_version_id"]
                if previous and previous != version_id:
                    conn.execute(
                        "UPDATE artifact_versions SET state='candidate' WHERE id=? AND state='approved'",
                        (previous,),
                    )
                conn.execute("UPDATE artifact_versions SET state='approved' WHERE id=?", (version_id,))
                conn.execute(
                    "UPDATE shots SET approved_image_version_id=? WHERE id=?", (version_id, shot["id"])
                )
                approved.append(version_id)
            revision = self.database.bump_revision(conn, project_id)
            self.database.event(conn, project_id, "scene_approved", scene_id, {"versions": approved})
        return approved, revision
