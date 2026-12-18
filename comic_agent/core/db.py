from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sqlite3
import threading
from typing import Any, Iterator, Mapping, Sequence
from uuid import uuid4


SCHEMA_VERSION = 2

MIGRATION_1 = r"""
CREATE TABLE IF NOT EXISTS projects (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    revision INTEGER NOT NULL DEFAULT 0,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS artifacts (
    id TEXT PRIMARY KEY,
    sha256 TEXT NOT NULL,
    kind TEXT NOT NULL,
    media_type TEXT NOT NULL,
    size INTEGER NOT NULL CHECK(size >= 0),
    relative_path TEXT NOT NULL,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    UNIQUE(sha256, kind)
);
CREATE TABLE IF NOT EXISTS sources (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    kind TEXT NOT NULL,
    artifact_id TEXT NOT NULL REFERENCES artifacts(id),
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS scenes (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    ordinal INTEGER NOT NULL,
    title TEXT NOT NULL,
    legacy_tag TEXT,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    UNIQUE(project_id, ordinal)
);
CREATE TABLE IF NOT EXISTS shots (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    scene_id TEXT NOT NULL REFERENCES scenes(id) ON DELETE CASCADE,
    ordinal INTEGER NOT NULL,
    legacy_id TEXT NOT NULL,
    working_spec_version_id TEXT,
    working_image_version_id TEXT,
    approved_image_version_id TEXT,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    UNIQUE(project_id, legacy_id),
    UNIQUE(scene_id, ordinal)
);
CREATE TABLE IF NOT EXISTS shot_spec_versions (
    id TEXT PRIMARY KEY,
    shot_id TEXT NOT NULL REFERENCES shots(id) ON DELETE CASCADE,
    version INTEGER NOT NULL,
    spec_json TEXT NOT NULL,
    parent_id TEXT REFERENCES shot_spec_versions(id),
    created_by_operation_id TEXT,
    created_at TEXT NOT NULL,
    UNIQUE(shot_id, version)
);
CREATE TABLE IF NOT EXISTS artifact_versions (
    id TEXT PRIMARY KEY,
    shot_id TEXT NOT NULL REFERENCES shots(id) ON DELETE CASCADE,
    kind TEXT NOT NULL,
    version INTEGER NOT NULL,
    artifact_id TEXT NOT NULL REFERENCES artifacts(id),
    spec_version_id TEXT REFERENCES shot_spec_versions(id),
    state TEXT NOT NULL CHECK(state IN ('candidate','working','approved','rejected')),
    parent_id TEXT REFERENCES artifact_versions(id),
    created_by_job_id TEXT,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    UNIQUE(shot_id, kind, version)
);
CREATE TABLE IF NOT EXISTS artifact_edges (
    parent_artifact_id TEXT NOT NULL REFERENCES artifacts(id),
    child_artifact_id TEXT NOT NULL REFERENCES artifacts(id),
    relation TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY(parent_artifact_id, child_artifact_id, relation)
);
CREATE TABLE IF NOT EXISTS context_resources (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    kind TEXT NOT NULL,
    scope_type TEXT NOT NULL CHECK(scope_type IN ('project','scene','shot')),
    scope_id TEXT,
    artifact_id TEXT NOT NULL REFERENCES artifacts(id),
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS operations (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    op TEXT NOT NULL,
    envelope_json TEXT NOT NULL,
    status TEXT NOT NULL,
    job_id TEXT,
    result_json TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    operation_id TEXT NOT NULL REFERENCES operations(id) ON DELETE CASCADE,
    primitive TEXT NOT NULL,
    adapter TEXT NOT NULL,
    status TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    input_hashes_json TEXT NOT NULL DEFAULT '[]',
    max_attempts INTEGER NOT NULL DEFAULT 3,
    attempts INTEGER NOT NULL DEFAULT 0,
    lease_owner TEXT,
    lease_token TEXT,
    lease_expires_at REAL,
    remote_id TEXT,
    result_json TEXT,
    error_json TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS jobs_claim_idx ON jobs(status, adapter, created_at);
CREATE TABLE IF NOT EXISTS job_attempts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id TEXT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
    attempt INTEGER NOT NULL,
    status TEXT NOT NULL,
    remote_id TEXT,
    detail_json TEXT NOT NULL DEFAULT '{}',
    started_at TEXT NOT NULL,
    finished_at TEXT
);
CREATE TABLE IF NOT EXISTS qa_runs (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    scene_id TEXT NOT NULL REFERENCES scenes(id) ON DELETE CASCADE,
    pass_number INTEGER NOT NULL,
    batch_index INTEGER NOT NULL,
    status TEXT NOT NULL,
    packet_artifact_id TEXT REFERENCES artifacts(id),
    response_artifact_id TEXT REFERENCES artifacts(id),
    provider TEXT,
    model TEXT,
    response_id TEXT,
    usage_json TEXT NOT NULL DEFAULT '{}',
    verdict TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS qa_findings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    qa_run_id TEXT NOT NULL REFERENCES qa_runs(id) ON DELETE CASCADE,
    shot_id TEXT REFERENCES shots(id) ON DELETE CASCADE,
    severity TEXT NOT NULL,
    code TEXT NOT NULL,
    finding_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS budgets (
    project_id TEXT PRIMARY KEY REFERENCES projects(id) ON DELETE CASCADE,
    max_regeneration_rounds INTEGER NOT NULL,
    variants_per_failed_shot INTEGER NOT NULL,
    max_generated_variants INTEGER NOT NULL,
    max_batch_passes INTEGER NOT NULL,
    comparison_chunk_size INTEGER NOT NULL,
    generated_variants INTEGER NOT NULL DEFAULT 0,
    qa_passes INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    kind TEXT NOT NULL,
    subject_id TEXT,
    payload_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);
"""

MIGRATION_2 = r"""
CREATE TABLE IF NOT EXISTS workflow_runs (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    operation_id TEXT NOT NULL REFERENCES operations(id) ON DELETE CASCADE,
    scene_id TEXT NOT NULL REFERENCES scenes(id) ON DELETE CASCADE,
    status TEXT NOT NULL,
    round_number INTEGER NOT NULL DEFAULT 0,
    pass_number INTEGER NOT NULL DEFAULT 0,
    state_json TEXT NOT NULL DEFAULT '{}',
    budget_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE(operation_id, scene_id)
);
CREATE UNIQUE INDEX IF NOT EXISTS artifact_versions_job_once_idx
ON artifact_versions(shot_id,kind,created_by_job_id)
WHERE created_by_job_id IS NOT NULL;
"""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def json_text(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def json_value(value: str | None, default: Any = None) -> Any:
    if value is None:
        return default
    return json.loads(value)


class ProjectDatabase:
    """One local, transactional project graph."""

    def __init__(self, project_dir: str | Path):
        self.project_dir = Path(project_dir).expanduser().resolve()
        self.project_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.project_dir / "project.sqlite3"
        self._lock = threading.RLock()
        self.connection = sqlite3.connect(self.path, timeout=30, check_same_thread=False)
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA foreign_keys = ON")
        self.connection.execute("PRAGMA busy_timeout = 30000")
        self.connection.execute("PRAGMA journal_mode = WAL")
        self._migrate()

    def _migrate(self) -> None:
        current = int(self.connection.execute("PRAGMA user_version").fetchone()[0])
        if current > SCHEMA_VERSION:
            raise RuntimeError(f"project schema {current} is newer than supported {SCHEMA_VERSION}")
        if current and current < SCHEMA_VERSION:
            backup = self.path.with_suffix(f".v{current}.backup.sqlite3")
            if not backup.exists():
                self.connection.commit()
                shutil.copy2(self.path, backup)
        if current < 1:
            with self.connection:
                self.connection.executescript(MIGRATION_1)
                self.connection.execute("PRAGMA user_version = 1")
        if current < 2:
            with self.connection:
                self.connection.executescript(MIGRATION_2)
                self.connection.execute("PRAGMA user_version = 2")

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            self.connection.execute("BEGIN IMMEDIATE")
            try:
                yield self.connection
            except BaseException:
                self.connection.rollback()
                raise
            else:
                self.connection.commit()

    def execute(self, sql: str, parameters: Sequence[Any] = ()) -> sqlite3.Cursor:
        return self.connection.execute(sql, parameters)

    def fetchone(self, sql: str, parameters: Sequence[Any] = ()) -> sqlite3.Row | None:
        return self.connection.execute(sql, parameters).fetchone()

    def fetchall(self, sql: str, parameters: Sequence[Any] = ()) -> list[sqlite3.Row]:
        return list(self.connection.execute(sql, parameters).fetchall())

    def ensure_project(self, title: str = "Untitled", project_id: str | None = None) -> sqlite3.Row:
        now = utc_now()
        with self.transaction() as conn:
            existing = conn.execute("SELECT * FROM projects LIMIT 1").fetchone()
            if existing:
                if project_id and existing["id"] != project_id:
                    raise ValueError(f"project directory belongs to {existing['id']}, not {project_id}")
                return existing
            project_id = project_id or f"prj_{uuid4().hex}"
            conn.execute(
                "INSERT INTO projects(id,title,created_at,updated_at) VALUES(?,?,?,?)",
                (project_id, title, now, now),
            )
            conn.execute(
                "INSERT INTO budgets(project_id,max_regeneration_rounds,variants_per_failed_shot,"
                "max_generated_variants,max_batch_passes,comparison_chunk_size,updated_at) "
                "VALUES(?,?,?,?,?,?,?)",
                (project_id, 2, 2, 24, 3, 4, now),
            )
        return self.fetchone("SELECT * FROM projects WHERE id=?", (project_id,))  # type: ignore[return-value]

    def project(self) -> sqlite3.Row:
        row = self.fetchone("SELECT * FROM projects LIMIT 1")
        if not row:
            raise RuntimeError("project has not been initialized")
        return row

    def bump_revision(self, conn: sqlite3.Connection, project_id: str) -> int:
        now = utc_now()
        conn.execute(
            "UPDATE projects SET revision=revision+1,updated_at=? WHERE id=?",
            (now, project_id),
        )
        row = conn.execute("SELECT revision FROM projects WHERE id=?", (project_id,)).fetchone()
        if not row:
            raise RuntimeError(f"unknown project {project_id}")
        return int(row[0])

    def event(
        self,
        conn: sqlite3.Connection,
        project_id: str,
        kind: str,
        subject_id: str | None = None,
        payload: Mapping[str, Any] | None = None,
    ) -> None:
        conn.execute(
            "INSERT INTO events(project_id,kind,subject_id,payload_json,created_at) VALUES(?,?,?,?,?)",
            (project_id, kind, subject_id, json_text(dict(payload or {})), utc_now()),
        )

    def snapshot(self) -> dict[str, Any]:
        project = dict(self.project())
        project["metadata"] = json_value(project.pop("metadata_json"), {})
        scenes: list[dict[str, Any]] = []
        for scene_row in self.fetchall("SELECT * FROM scenes ORDER BY ordinal"):
            scene = dict(scene_row)
            scene["metadata"] = json_value(scene.pop("metadata_json"), {})
            shots: list[dict[str, Any]] = []
            for shot_row in self.fetchall("SELECT * FROM shots WHERE scene_id=? ORDER BY ordinal", (scene["id"],)):
                shot = dict(shot_row)
                shot["metadata"] = json_value(shot.pop("metadata_json"), {})
                spec = self.fetchone(
                    "SELECT * FROM shot_spec_versions WHERE id=?", (shot["working_spec_version_id"],)
                )
                shot["working_spec"] = json_value(spec["spec_json"], {}) if spec else None
                shot["versions"] = [
                    {**dict(row), "metadata": json_value(row["metadata_json"], {})}
                    for row in self.fetchall(
                        "SELECT * FROM artifact_versions WHERE shot_id=? ORDER BY kind,version", (shot["id"],)
                    )
                ]
                for item in shot["versions"]:
                    item.pop("metadata_json", None)
                shots.append(shot)
            scene["shots"] = shots
            scenes.append(scene)
        contexts = []
        for row in self.fetchall("SELECT * FROM context_resources ORDER BY created_at,id"):
            item = dict(row)
            item["metadata"] = json_value(item.pop("metadata_json"), {})
            contexts.append(item)
        return {"project": project, "scenes": scenes, "context_resources": contexts}

    def close(self) -> None:
        self.connection.close()

    def __enter__(self) -> "ProjectDatabase":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()
