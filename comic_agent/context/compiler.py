from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Mapping
from uuid import uuid4

from ..core.artifacts import ArtifactStore, StoredArtifact
from ..core.db import ProjectDatabase, json_text, json_value, utc_now


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


@dataclass(frozen=True)
class CompiledContext:
    prompt: str
    packet: dict[str, Any]
    context_hash: str
    input_hashes: list[str]


class ContextCompiler:
    """Select scoped resources and compile deterministic generation packets."""

    def __init__(self, database: ProjectDatabase, artifacts: ArtifactStore):
        self.database = database
        self.artifacts = artifacts

    def register(
        self,
        *,
        project_id: str,
        kind: str,
        scope_type: str,
        scope_id: str | None,
        content: Any | None = None,
        path: str | Path | None = None,
        media_type: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        resource_id: str | None = None,
    ) -> tuple[str, StoredArtifact, int]:
        if kind not in {"prose", "identity", "direction", "legacy", "reference"}:
            raise ValueError(f"unsupported context kind {kind!r}")
        if scope_type not in {"project", "scene", "shot"}:
            raise ValueError(f"unsupported context scope {scope_type!r}")
        if scope_type == "project":
            scope_id = None
        elif not scope_id:
            raise ValueError(f"{scope_type} context requires scope_id")
        if (content is None) == (path is None):
            raise ValueError("provide exactly one of content or path")
        if path is not None:
            artifact = self.artifacts.add_file(
                path, kind=f"context_{kind}", media_type=media_type, metadata=metadata
            )
        elif isinstance(content, (dict, list)):
            artifact = self.artifacts.add_json(content, kind=f"context_{kind}", metadata=metadata)
        else:
            artifact = self.artifacts.add_text(
                str(content), kind=f"context_{kind}", media_type=media_type or "text/plain",
                metadata=metadata,
            )
        identifier = resource_id or f"ctx_{uuid4().hex}"
        with self.database.transaction() as conn:
            conn.execute(
                "INSERT INTO context_resources(id,project_id,kind,scope_type,scope_id,artifact_id,metadata_json,created_at) "
                "VALUES(?,?,?,?,?,?,?,?)",
                (
                    identifier, project_id, kind, scope_type, scope_id, artifact.id,
                    json_text(dict(metadata or {})), utc_now(),
                ),
            )
            revision = self.database.bump_revision(conn, project_id)
            self.database.event(conn, project_id, "context_registered", identifier, {
                "kind": kind, "scope_type": scope_type, "scope_id": scope_id,
                "artifact_id": artifact.id,
            })
        return identifier, artifact, revision

    def select(
        self,
        *,
        project_id: str,
        scene_id: str,
        shot_id: str,
        explicit_refs: Iterable[str] = (),
    ) -> list[dict[str, Any]]:
        refs = sorted(set(explicit_refs))
        parameters: list[Any] = [project_id, scene_id, shot_id]
        explicit_clause = ""
        if refs:
            explicit_clause = f" OR c.id IN ({','.join('?' for _ in refs)})"
            parameters.extend(refs)
        rows = self.database.fetchall(
            "SELECT c.*,a.sha256,a.media_type,a.relative_path FROM context_resources c "
            "JOIN artifacts a ON a.id=c.artifact_id WHERE c.project_id=? AND ("
            "c.scope_type='project' OR (c.scope_type='scene' AND c.scope_id=?) "
            f"OR (c.scope_type='shot' AND c.scope_id=?){explicit_clause}) "
            "ORDER BY CASE c.scope_type WHEN 'project' THEN 0 WHEN 'scene' THEN 1 ELSE 2 END,c.created_at,c.id",
            tuple(parameters),
        )
        selected: list[dict[str, Any]] = []
        for row in rows:
            self.artifacts.verify(row["artifact_id"])
            path = self.database.project_dir / row["relative_path"]
            item = {
                "id": row["id"], "kind": row["kind"], "scope_type": row["scope_type"],
                "scope_id": row["scope_id"], "artifact_id": row["artifact_id"],
                "sha256": row["sha256"], "media_type": row["media_type"],
                "metadata": json_value(row["metadata_json"], {}),
            }
            if row["media_type"] == "application/json" and path.stat().st_size <= 2_000_000:
                item["content"] = json.loads(path.read_text(encoding="utf-8-sig"))
            elif row["media_type"].startswith("text/") and path.stat().st_size <= 2_000_000:
                item["content"] = path.read_text(encoding="utf-8-sig")
            else:
                item["artifact_path"] = str(path)
            selected.append(item)
        return selected

    def compile_for_shot(
        self,
        *,
        project_id: str,
        shot_id: str,
        explicit_refs: Iterable[str] = (),
        prompt_override: str | None = None,
    ) -> CompiledContext:
        shot = self.database.fetchone(
            "SELECT s.*,v.spec_json,v.id AS spec_id,v.version AS spec_version "
            "FROM shots s JOIN shot_spec_versions v ON v.id=s.working_spec_version_id WHERE s.id=?",
            (shot_id,),
        )
        if not shot:
            raise KeyError(f"unknown shot {shot_id}")
        if shot["project_id"] != project_id:
            raise ValueError(f"shot {shot_id} does not belong to project {project_id}")
        spec = json_value(shot["spec_json"], {})
        contexts = self.select(
            project_id=project_id, scene_id=shot["scene_id"], shot_id=shot_id,
            explicit_refs=explicit_refs,
        )
        packet = {
            "schema_version": 1, "project_id": project_id, "scene_id": shot["scene_id"],
            "shot_id": shot_id, "shot_spec_version_id": shot["spec_id"],
            "shot_spec_version": int(shot["spec_version"]), "spec": spec, "resources": contexts,
        }
        context_hash = hashlib.sha256(canonical_bytes(packet)).hexdigest()
        prompt = prompt_override if prompt_override is not None else self._compile_prompt(spec, contexts)
        hashes = sorted({str(item["sha256"]) for item in contexts})
        return CompiledContext(prompt=prompt, packet=packet, context_hash=context_hash, input_hashes=hashes)

    @staticmethod
    def _compile_prompt(spec: Mapping[str, Any], contexts: list[dict[str, Any]]) -> str:
        authored = spec.get("compiled_prompt") or spec.get("prompt_override")
        if isinstance(authored, str) and authored.strip():
            return authored
        sections: list[str] = []
        generation = spec.get("generation") if isinstance(spec.get("generation"), Mapping) else {}
        base = generation.get("base_positive") or spec.get("base_positive")
        if base:
            sections.append(str(base).strip())
        shot = spec.get("shot") or spec.get("camera")
        if shot:
            sections.append(f"Camera: {str(shot).strip()}.")
        scene = spec.get("scene") or spec.get("description")
        if scene:
            sections.append(str(scene).strip())
        if spec.get("positive_extra"):
            sections.append(str(spec["positive_extra"]).strip())

        for resource in contexts:
            content = resource.get("content")
            if resource["kind"] in {"identity", "direction", "prose"}:
                if isinstance(content, str) and content.strip():
                    sections.append(f"{resource['kind'].title()} context: {content.strip()}")
                elif isinstance(content, Mapping):
                    sections.append(
                        f"{resource['kind'].title()} context: "
                        + json.dumps(content, ensure_ascii=False, sort_keys=True)
                    )
        sections.append(
            "No speech balloons, captions, sound effects, panel borders, readable text, logos, or watermarks."
        )
        return "\n\n".join(section for section in sections if section)
