from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
from typing import Any, Iterable, Mapping
from uuid import uuid4

from ..core.artifacts import ArtifactStore
from ..core.db import ProjectDatabase, json_text, json_value, utc_now


PANEL_FIELDS = {
    "id", "scene", "scene_tag", "shot", "camera", "aspect_ratio", "seed", "character",
    "characters", "no_character", "positive_extra", "negative_extra", "dialogue", "caption",
    "sfx", "reuse", "hires", "hr_scale", "hr_denoise", "animation", "bg_scene", "composite",
    "layout", "_hires_options", "direction", "identity_refs",
}
PAGE_FIELDS = {"layout", "panels", "seed", "title", "scene_tag", "background", "metadata"}


def _slug(value: str, fallback: str) -> str:
    result = re.sub(r"[^A-Za-z0-9_.-]+", "-", value).strip("-.").lower()
    return result[:64] or fallback


def _title_tag(title: str) -> str:
    return re.sub(r"[^\w]", "_", title)[:20]


def _read_object(path: Path) -> dict[str, Any]:
    if path.is_symlink():
        raise ValueError(f"refusing symlink input: {path}")
    with path.open("r", encoding="utf-8-sig") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return value


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".{uuid4().hex}.part")
    try:
        with temporary.open("x", encoding="utf-8", newline="\n") as handle:
            json.dump(value, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


class LegacyImporter:
    def __init__(self, database: ProjectDatabase, artifacts: ArtifactStore):
        self.database = database
        self.artifacts = artifacts

    def import_project(
        self,
        *,
        project_id: str,
        script_path: str | Path,
        image_dirs: Iterable[str | Path] = (),
        prompt_manifest_path: str | Path | None = None,
        reshoot_path: str | Path | None = None,
        direction_paths: Iterable[str | Path] = (),
        created_by_operation_id: str | None = None,
    ) -> dict[str, Any]:
        if self.database.fetchone("SELECT 1 FROM shots LIMIT 1"):
            raise ValueError("legacy import requires a project with no existing shots")
        script_file = Path(script_path).expanduser().resolve()
        from ..production import load_script
        bundle = load_script(script_file)
        script = bundle.script
        pages = script.get("pages")
        if not isinstance(pages, list):
            raise ValueError("legacy script.pages must be an array")
        title = str(script.get("title") or "Untitled")
        raw_artifact = self.artifacts.add_bytes(
            bundle.files[script_file.name], kind="legacy_comic_json", media_type="application/json",
            metadata={"original_path": str(script_file)},
        )
        resolved_artifact = self.artifacts.add_json(script, kind="resolved_production_script")
        lock_artifact = self.artifacts.add_json(bundle.lock(), kind="production_config_lock")
        source_records = [("comic_json", raw_artifact.id, {"original_path": str(script_file)})]
        for name, data in bundle.files.items():
            artifact = self.artifacts.add_bytes(data, kind="production_config", media_type="application/json")
            source_records.append(("production_config", artifact.id, {"relative_path": name}))

        prompt_by_id: dict[str, Any] = {}
        if prompt_manifest_path:
            prompt_path = Path(prompt_manifest_path).expanduser().resolve()
            prompt_value = json.loads(prompt_path.read_text(encoding="utf-8-sig"))
            prompt_artifact = self.artifacts.add_file(
                prompt_path, kind="legacy_prompt_manifest", media_type="application/json",
                metadata={"original_path": str(prompt_path)},
            )
            source_records.append(("prompt_manifest", prompt_artifact.id, {"original_path": str(prompt_path)}))
            entries = prompt_value if isinstance(prompt_value, list) else prompt_value.get("panels", prompt_value)
            if isinstance(entries, list):
                prompt_by_id = {str(item.get("id")): item for item in entries if isinstance(item, Mapping) and item.get("id")}
            elif isinstance(entries, Mapping):
                prompt_by_id = {str(key): value for key, value in entries.items()}

        reshoot: dict[str, Any] | None = None
        reshoot_base: Path | None = None
        if reshoot_path:
            reshoot_file = Path(reshoot_path).expanduser().resolve()
            reshoot_base = reshoot_file.parent
            reshoot = _read_object(reshoot_file)
            reshoot_artifact = self.artifacts.add_file(
                reshoot_file, kind="legacy_reshoot_evidence", media_type="application/json",
                metadata={"original_path": str(reshoot_file)},
            )
            source_records.append(("reshoot", reshoot_artifact.id, {"original_path": str(reshoot_file)}))

        directions: list[tuple[Path, str]] = []
        context_warnings: list[str] = []
        for value in direction_paths:
            path = Path(value).expanduser().resolve()
            artifact = self.artifacts.add_file(path, kind="context_direction", metadata={"original_path": str(path)})
            directions.append((path, artifact.id))

        identity_references: list[tuple[str, Path, str]] = []
        characters = script.get("characters")
        if not isinstance(characters, Mapping):
            single = script.get("character")
            characters = {"character": single} if isinstance(single, Mapping) else {}
        reference_keys = {
            "identity_reference", "identity_image", "reference_image", "image_path", "reference",
        }
        for character_name, character in characters.items():
            if not isinstance(character, Mapping):
                continue
            values: list[str] = []
            for key in reference_keys:
                value = character.get(key)
                if isinstance(value, str):
                    values.append(value)
                elif isinstance(value, list):
                    values.extend(str(item) for item in value if isinstance(item, str))
            for value in values:
                path = Path(value).expanduser()
                if not path.is_absolute():
                    path = script_file.parent / path
                path = path.resolve()
                if not path.is_file() or path.is_symlink():
                    context_warnings.append(
                        f"identity reference for {character_name} is unavailable or redirected: {value}"
                    )
                    continue
                artifact = self.artifacts.add_file(
                    path, kind="context_identity",
                    metadata={"character": str(character_name), "original_path": str(path)},
                )
                identity_references.append((str(character_name), path, artifact.id))

        normalized = self._normalize(script, prompt_by_id)
        context_rows = self._context_rows(script, normalized)
        staged_contexts: list[tuple[dict[str, Any], str]] = []
        for context in context_rows:
            artifact = self.artifacts.add_json(
                context["content"], kind=f"context_{context['kind']}", metadata=context["metadata"]
            )
            staged_contexts.append((context, artifact.id))
        image_roots = [Path(value).expanduser().resolve() for value in image_dirs]
        image_artifacts: dict[str, str] = {}
        image_paths: dict[str, str] = {}
        for shot in normalized["shots"]:
            match = self._find_image(
                shot["panel"], image_roots, title=title, script_dir=script_file.parent
            )
            if match:
                artifact = self.artifacts.add_file(
                    match, kind="panel_image", metadata={"legacy_id": shot["legacy_id"], "original_path": str(match)}
                )
                image_artifacts[shot["id"]] = artifact.id
                image_paths[shot["id"]] = str(match)

        warnings = [*normalized["warnings"], *context_warnings]
        now = utc_now()
        created_versions: dict[str, str] = {}
        with self.database.transaction() as conn:
            conn.execute("UPDATE projects SET title=?,metadata_json=?,updated_at=? WHERE id=?", (
                title,
                json_text({
                    "legacy_source_artifact_id": raw_artifact.id,
                    "resolved_script_artifact_id": resolved_artifact.id,
                    "production_config_lock_artifact_id": lock_artifact.id,
                    "production_fingerprint": bundle.fingerprint,
                    "legacy_source_path": str(script_file),
                    "legacy_top_level_extra": {key: value for key, value in script.items() if key not in {"title", "character", "characters", "generation", "pages"}},
                }), now, project_id,
            ))
            for source_kind, artifact_id, metadata in source_records:
                conn.execute(
                    "INSERT INTO sources(id,project_id,kind,artifact_id,metadata_json,created_at) VALUES(?,?,?,?,?,?)",
                    (f"src_{uuid4().hex}", project_id, source_kind, artifact_id, json_text(metadata), now),
                )
            for scene in normalized["scenes"]:
                conn.execute(
                    "INSERT INTO scenes(id,project_id,ordinal,title,legacy_tag,metadata_json) VALUES(?,?,?,?,?,?)",
                    (scene["id"], project_id, scene["ordinal"], scene["title"], scene["legacy_tag"], json_text(scene["metadata"])),
                )
            for shot in normalized["shots"]:
                spec_id = f"spec_{_slug(shot['id'], 'shot')}_0001"
                conn.execute(
                    "INSERT INTO shots(id,project_id,scene_id,ordinal,legacy_id,working_spec_version_id,metadata_json) "
                    "VALUES(?,?,?,?,?,?,?)",
                    (
                        shot["id"], project_id, shot["scene_id"], shot["ordinal"], shot["legacy_id"],
                        spec_id, json_text(shot["metadata"]),
                    ),
                )
                conn.execute(
                    "INSERT INTO shot_spec_versions(id,shot_id,version,spec_json,created_by_operation_id,created_at) "
                    "VALUES(?,?,?,?,?,?)",
                    (spec_id, shot["id"], 1, json_text(shot["spec"]), created_by_operation_id, now),
                )
                if shot["id"] in image_artifacts:
                    version_id = f"ver_{_slug(shot['id'], 'shot')}_panel_image_0001"
                    conn.execute(
                        "INSERT INTO artifact_versions(id,shot_id,kind,version,artifact_id,spec_version_id,state,metadata_json,created_at) "
                        "VALUES(?,?,?,?,?,?,?,?,?)",
                        (
                            version_id, shot["id"], "panel_image", 1, image_artifacts[shot["id"]], spec_id,
                            "working", json_text({"legacy_source_path": image_paths[shot["id"]]}), now,
                        ),
                    )
                    conn.execute("UPDATE shots SET working_image_version_id=? WHERE id=?", (version_id, shot["id"]))
                    created_versions[shot["id"]] = version_id

            for context, artifact_id in staged_contexts:
                conn.execute(
                    "INSERT INTO context_resources(id,project_id,kind,scope_type,scope_id,artifact_id,metadata_json,created_at) "
                    "VALUES(?,?,?,?,?,?,?,?)",
                    (
                        context["id"], project_id, context["kind"], context["scope_type"],
                        context["scope_id"], artifact_id, json_text(context["metadata"]), now,
                    ),
                )
            for index, (path, artifact_id) in enumerate(directions):
                conn.execute(
                    "INSERT INTO context_resources(id,project_id,kind,scope_type,scope_id,artifact_id,metadata_json,created_at) "
                    "VALUES(?,?,?,?,?,?,?,?)",
                    (
                        f"ctx_direction_{index + 1:04d}", project_id, "direction", "project", None,
                        artifact_id, json_text({"original_path": str(path)}), now,
                    ),
                )
            for index, (character_name, path, artifact_id) in enumerate(identity_references):
                conn.execute(
                    "INSERT INTO context_resources(id,project_id,kind,scope_type,scope_id,artifact_id,metadata_json,created_at) "
                    "VALUES(?,?,?,?,?,?,?,?)",
                    (
                        f"ctx_identity_reference_{index + 1:04d}", project_id, "identity",
                        "project", None, artifact_id,
                        json_text({"character": character_name, "original_path": str(path)}), now,
                    ),
                )
            revision = self.database.bump_revision(conn, project_id)
            self.database.event(conn, project_id, "legacy_project_imported", raw_artifact.id, {
                "scenes": len(normalized["scenes"]), "shots": len(normalized["shots"]),
                "working_images": len(created_versions), "warnings": warnings,
            })

        if reshoot:
            revision, reshoot_warnings = self._apply_reshoot(
                project_id=project_id, config=reshoot, base_dir=reshoot_base or script_file.parent,
                created_by_operation_id=created_by_operation_id
            )
            warnings.extend(reshoot_warnings)
        return {
            "project_id": project_id, "source_artifact_id": raw_artifact.id,
            "scene_count": len(normalized["scenes"]), "shot_count": len(normalized["shots"]),
            "working_versions": created_versions, "project_revision": revision, "warnings": warnings,
        }

    @staticmethod
    def _normalize(script: Mapping[str, Any], prompt_by_id: Mapping[str, Any]) -> dict[str, Any]:
        scenes: list[dict[str, Any]] = []
        shots: list[dict[str, Any]] = []
        warnings: list[str] = []
        used_legacy_ids: set[str] = set()
        current_key: str | None = None
        current_scene: dict[str, Any] | None = None
        scene_shot_count = 0
        global_index = 0
        for page_index, page_value in enumerate(script.get("pages", [])):
            if not isinstance(page_value, Mapping):
                raise ValueError(f"pages[{page_index}] must be an object")
            panels = page_value.get("panels")
            if not isinstance(panels, list):
                raise ValueError(f"pages[{page_index}].panels must be an array")
            page_extra = {key: value for key, value in page_value.items() if key not in PAGE_FIELDS}
            if page_extra:
                warnings.append(f"pages[{page_index}] unknown fields preserved under legacy_extra")
            for panel_index, panel_value in enumerate(panels):
                if not isinstance(panel_value, Mapping):
                    raise ValueError(f"pages[{page_index}].panels[{panel_index}] must be an object")
                global_index += 1
                legacy_id = str(panel_value.get("id") or f"p{page_index + 1:02d}{panel_index + 1:02d}")
                if legacy_id in used_legacy_ids:
                    raise ValueError(f"duplicate legacy panel id {legacy_id!r}")
                used_legacy_ids.add(legacy_id)
                tag_value = panel_value.get("scene_tag") or page_value.get("scene_tag")
                scene_key = str(tag_value).strip() if tag_value else f"page-{page_index + 1}"
                if scene_key != current_key:
                    scene_ordinal = len(scenes)
                    scene_id = f"scene_{scene_ordinal + 1:04d}_{_slug(scene_key, 'scene')}"
                    current_scene = {
                        "id": scene_id, "ordinal": scene_ordinal,
                        "title": str(tag_value or page_value.get("title") or f"Page {page_index + 1}"),
                        "legacy_tag": str(tag_value) if tag_value else None,
                        "metadata": {"first_page": page_index + 1, "legacy_extra": page_extra},
                    }
                    scenes.append(current_scene)
                    current_key = scene_key
                    scene_shot_count = 0
                assert current_scene is not None
                shot_id = f"shot_{global_index:04d}_{_slug(legacy_id, 'panel')}"
                panel_extra = {key: value for key, value in panel_value.items() if key not in PANEL_FIELDS}
                if panel_extra:
                    warnings.append(
                        f"pages[{page_index}].panels[{panel_index}] unknown fields preserved under legacy_extra"
                    )
                spec = {key: copy.deepcopy(value) for key, value in panel_value.items() if key in PANEL_FIELDS and key != "id"}
                spec.update({
                    "legacy_id": legacy_id, "page_index": page_index, "panel_index": panel_index,
                    "page_layout": page_value.get("layout", "two_row"),
                    "generation": copy.deepcopy(script.get("generation", {})),
                    "legacy_extra": panel_extra,
                })
                prompt_record = prompt_by_id.get(legacy_id)
                if isinstance(prompt_record, str):
                    spec["compiled_prompt"] = prompt_record
                elif isinstance(prompt_record, Mapping):
                    compiled = prompt_record.get("prompt") or prompt_record.get("compiled_prompt")
                    if compiled:
                        spec["compiled_prompt"] = str(compiled)
                    spec["prompt_manifest_extra"] = copy.deepcopy(dict(prompt_record))
                shots.append({
                    "id": shot_id, "legacy_id": legacy_id, "scene_id": current_scene["id"],
                    "ordinal": scene_shot_count, "spec": spec, "panel": dict(panel_value),
                    "metadata": {"page_number": page_index + 1, "panel_number": panel_index + 1},
                })
                scene_shot_count += 1
        if not shots:
            raise ValueError("legacy script contains no panels")
        return {"scenes": scenes, "shots": shots, "warnings": warnings}

    @staticmethod
    def _context_rows(script: Mapping[str, Any], normalized: Mapping[str, Any]) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        generation = script.get("generation")
        if isinstance(generation, Mapping):
            rows.append({
                "id": "ctx_legacy_generation", "kind": "direction", "scope_type": "project",
                "scope_id": None, "content": dict(generation), "metadata": {"legacy_field": "generation"},
            })
        characters = script.get("characters") or script.get("character")
        if isinstance(characters, Mapping):
            rows.append({
                "id": "ctx_legacy_characters", "kind": "identity", "scope_type": "project",
                "scope_id": None, "content": dict(characters), "metadata": {"legacy_field": "characters"},
            })
        for field in ("prose", "story", "synopsis", "script_notes"):
            value = script.get(field)
            if isinstance(value, str) and value.strip():
                rows.append({
                    "id": f"ctx_legacy_{field}", "kind": "prose", "scope_type": "project",
                    "scope_id": None, "content": {field: value}, "metadata": {"legacy_field": field},
                })
        for scene in normalized["scenes"]:
            if scene["legacy_tag"]:
                rows.append({
                    "id": f"ctx_{scene['id']}_tag", "kind": "legacy", "scope_type": "scene",
                    "scope_id": scene["id"], "content": {"scene_tag": scene["legacy_tag"]},
                    "metadata": {"legacy_field": "scene_tag"},
                })
        for shot in normalized["shots"]:
            direction = shot["spec"].get("direction")
            if direction:
                rows.append({
                    "id": f"ctx_{shot['id']}_direction", "kind": "direction",
                    "scope_type": "shot", "scope_id": shot["id"],
                    "content": {"direction": direction},
                    "metadata": {"legacy_field": "panel.direction"},
                })
        return rows

    @staticmethod
    def _find_image(
        panel: Mapping[str, Any], roots: list[Path], *, title: str, script_dir: Path
    ) -> Path | None:
        reuse = panel.get("reuse")
        if isinstance(reuse, str) and reuse:
            candidates = [script_dir / reuse, *(root / reuse for root in roots)]
            for candidate in candidates:
                if candidate.is_file() and not candidate.is_symlink():
                    return candidate.resolve()
        legacy_id = str(panel.get("id") or "").lower()
        if not legacy_id:
            return None
        tag = _title_tag(title).lower()
        for root in roots:
            if not root.is_dir():
                continue
            matches = [
                path for path in root.iterdir()
                if path.is_file() and not path.is_symlink() and path.suffix.lower() == ".png"
                and legacy_id in path.name.lower() and tag in path.name.lower()
                and not path.name.lower().endswith(("_bg.png", "_char.png", "_mask.png"))
            ]
            if matches:
                return sorted(matches, key=lambda path: path.name, reverse=True)[0].resolve()
        return None

    def _apply_reshoot(
        self,
        *,
        project_id: str,
        config: Mapping[str, Any],
        base_dir: Path,
        created_by_operation_id: str | None,
    ) -> tuple[int, list[str]]:
        panels = config.get("panels", {})
        if isinstance(panels, list):
            panel_map = {str(item.get("id")): item for item in panels if isinstance(item, Mapping) and item.get("id")}
        elif isinstance(panels, Mapping):
            panel_map = panels
        else:
            return int(self.database.project()["revision"]), ["reshoot panels had unsupported format"]
        warnings: list[str] = []
        revision = int(self.database.project()["revision"])
        for legacy_id, record_value in panel_map.items():
            if not isinstance(record_value, Mapping):
                continue
            shot = self.database.fetchone("SELECT * FROM shots WHERE project_id=? AND legacy_id=?", (project_id, legacy_id))
            if not shot:
                warnings.append(f"reshoot evidence references unknown panel {legacy_id}")
                continue
            override = record_value.get("prompt_override")
            override_text = override.get("text") if isinstance(override, Mapping) else None
            if isinstance(override_text, str) and override_text:
                current = self.database.fetchone(
                    "SELECT * FROM shot_spec_versions WHERE id=?", (shot["working_spec_version_id"],)
                )
                spec = json_value(current["spec_json"], {})
                spec["prompt_override"] = override_text
                spec["legacy_reshoot_override"] = copy.deepcopy(dict(override))
                with self.database.transaction() as conn:
                    number = int(conn.execute(
                        "SELECT COALESCE(MAX(version),0)+1 FROM shot_spec_versions WHERE shot_id=?", (shot["id"],)
                    ).fetchone()[0])
                    spec_id = f"spec_{_slug(shot['id'], 'shot')}_{number:04d}"
                    conn.execute(
                        "INSERT INTO shot_spec_versions(id,shot_id,version,spec_json,parent_id,created_by_operation_id,created_at) "
                        "VALUES(?,?,?,?,?,?,?)",
                        (spec_id, shot["id"], number, json_text(spec), current["id"], created_by_operation_id, utc_now()),
                    )
                    conn.execute("UPDATE shots SET working_spec_version_id=? WHERE id=?", (spec_id, shot["id"]))
                    revision = self.database.bump_revision(conn, project_id)
            candidate_versions: dict[str, str] = {}
            candidates = record_value.get("candidates")
            if isinstance(candidates, list):
                for candidate in candidates:
                    if not isinstance(candidate, Mapping):
                        continue
                    candidate_id = str(candidate.get("candidate_id") or candidate.get("id") or "")
                    image_value = candidate.get("image_path")
                    if not candidate_id or not isinstance(image_value, str) or not image_value:
                        continue
                    path = Path(image_value).expanduser()
                    if not path.is_absolute():
                        source = config.get("source")
                        repo_root = source.get("repo_root") if isinstance(source, Mapping) else None
                        path = (Path(str(repo_root)).expanduser() if repo_root else base_dir) / path
                    path = path.resolve()
                    if not path.is_file() or path.is_symlink():
                        warnings.append(f"reshoot candidate {candidate_id} for {legacy_id} has no safe image")
                        continue
                    artifact = self.artifacts.add_file(
                        path, kind="panel_image",
                        metadata={
                            "legacy_reshoot_candidate": copy.deepcopy(dict(candidate)),
                            "original_path": str(path),
                        },
                    )
                    expected_hash = candidate.get("image_sha256")
                    if expected_hash and str(expected_hash).lower() != artifact.sha256:
                        warnings.append(
                            f"reshoot candidate {candidate_id} for {legacy_id} drifted from recorded SHA-256"
                        )
                        continue
                    refreshed = self.database.fetchone("SELECT * FROM shots WHERE id=?", (shot["id"],))
                    current_version = refreshed["working_image_version_id"]
                    version_id, _, revision = self.artifacts.add_version(
                        project_id=project_id, shot_id=shot["id"], kind="panel_image",
                        artifact_id=artifact.id, spec_version_id=refreshed["working_spec_version_id"],
                        state="candidate", parent_id=current_version,
                        metadata={
                            "legacy_reshoot_candidate_id": candidate_id,
                            "legacy_reshoot_candidate": copy.deepcopy(dict(candidate)),
                        },
                    )
                    candidate_versions[candidate_id] = version_id
                    if current_version:
                        parent = self.database.fetchone(
                            "SELECT artifact_id FROM artifact_versions WHERE id=?", (current_version,)
                        )
                        if parent:
                            self.artifacts.link(parent["artifact_id"], artifact.id, "reshoot_candidate")
            selected = record_value.get("selected_candidate")
            selected_id = (
                str(selected.get("candidate_id") or selected.get("id") or "")
                if isinstance(selected, Mapping) else str(selected or "")
            )
            if selected_id:
                version_id = candidate_versions.get(selected_id)
                if version_id:
                    current = self.database.fetchone(
                        "SELECT working_image_version_id FROM shots WHERE id=?", (shot["id"],)
                    )["working_image_version_id"]
                    revision = self.artifacts.select_working(
                        project_id=project_id, shot_id=shot["id"], version_id=version_id,
                        expected_current=current,
                    )
                else:
                    warnings.append(
                        f"selected reshoot candidate {selected_id} for {legacy_id} could not be imported"
                    )
        return revision, warnings


class LegacyExporter:
    def __init__(self, database: ProjectDatabase, artifacts: ArtifactStore):
        self.database = database
        self.artifacts = artifacts

    def export(
        self,
        *,
        project_id: str,
        output_dir: str | Path | None = None,
        use_working: bool = False,
    ) -> dict[str, Any]:
        project = self.database.project()
        if project["id"] != project_id:
            raise ValueError(f"project mismatch: {project_id}")
        revision = int(project["revision"])
        destination = (
            Path(output_dir).expanduser().resolve()
            if output_dir else self.database.project_dir / "exports" / "legacy" / f"rev-{revision:06d}"
        )
        destination.mkdir(parents=True, exist_ok=True)
        panel_dir = destination / "panels"
        panel_dir.mkdir(parents=True, exist_ok=True)
        metadata = json_value(project["metadata_json"], {})
        source_id = metadata.get("resolved_script_artifact_id") or metadata.get("legacy_source_artifact_id")
        script = json.loads(self.artifacts.path_for(source_id).read_text(encoding="utf-8-sig")) if source_id else {
            "title": project["title"], "characters": {}, "pages": [],
        }
        panel_lookup = {
            str(panel.get("id")): panel
            for page in script.get("pages", []) if isinstance(page, Mapping)
            for panel in page.get("panels", []) if isinstance(panel, dict) and panel.get("id")
        }
        exported: list[dict[str, Any]] = []
        pointer_column = "working_image_version_id" if use_working else "approved_image_version_id"
        for index, shot in enumerate(self.database.fetchall("SELECT * FROM shots ORDER BY rowid"), start=1):
            panel = panel_lookup.get(shot["legacy_id"])
            if panel is None:
                raise RuntimeError(f"legacy source no longer contains panel {shot['legacy_id']}")
            version_id = shot[pointer_column]
            if not version_id:
                raise ValueError(
                    f"shot {shot['id']} has no {'working' if use_working else 'approved'} image version"
                )
            version = self.database.fetchone(
                "SELECT v.*,a.sha256,a.relative_path FROM artifact_versions v JOIN artifacts a ON a.id=v.artifact_id "
                "WHERE v.id=?", (version_id,)
            )
            if not version:
                raise RuntimeError(f"missing artifact version {version_id}")
            spec_version_id = version["spec_version_id"] or shot["working_spec_version_id"]
            spec_row = self.database.fetchone(
                "SELECT spec_json FROM shot_spec_versions WHERE id=?", (spec_version_id,)
            )
            spec = json_value(spec_row["spec_json"], {}) if spec_row else {}
            for key in PANEL_FIELDS - {"id", "reuse"}:
                if key in spec:
                    panel[key] = copy.deepcopy(spec[key])
            safe_legacy_id = _slug(str(shot["legacy_id"]), "panel")
            filename = f"{index:04d}_{_title_tag(project['title'])}_{safe_legacy_id}.png"
            target = panel_dir / filename
            source = self.database.project_dir / version["relative_path"]
            self._copy_immutable(source, target, expected_sha256=version["sha256"])
            panel["reuse"] = filename
            exported.append({
                "shot_id": shot["id"], "legacy_id": shot["legacy_id"], "version_id": version_id,
                "spec_version_id": spec_version_id, "sha256": version["sha256"], "path": str(target),
            })
        script_path = destination / "comic.json"
        if script_path.exists():
            existing = json.loads(script_path.read_text(encoding="utf-8-sig"))
            if existing != script:
                raise FileExistsError(f"refusing to overwrite changed export {script_path}")
        else:
            _atomic_json(script_path, script)
        from ..production import write_modular_export
        modular = write_modular_export(script, destination)
        manifest = {
            "modular_script": str(modular),
            "schema_version": 1, "project_id": project_id, "project_revision": revision,
            "pointer": "working" if use_working else "approved", "script": str(script_path),
            "panels": exported,
        }
        manifest_path = destination / "manifest.json"
        if not manifest_path.exists():
            _atomic_json(manifest_path, manifest)
        return {**manifest, "manifest": str(manifest_path), "output_dir": str(destination)}

    @staticmethod
    def _copy_immutable(source: Path, destination: Path, *, expected_sha256: str) -> None:
        if destination.exists():
            digest = hashlib.sha256(destination.read_bytes()).hexdigest()
            if digest != expected_sha256:
                raise FileExistsError(f"refusing to overwrite changed export {destination}")
            return
        temporary = destination.with_suffix(destination.suffix + f".{uuid4().hex}.part")
        try:
            shutil.copyfile(source, temporary)
            if hashlib.sha256(temporary.read_bytes()).hexdigest() != expected_sha256:
                raise RuntimeError(f"export copy verification failed for {destination}")
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)
