"""Portable production configuration and shared orchestrator read models."""
from __future__ import annotations

from dataclasses import dataclass
import copy
import hashlib
import json
from pathlib import Path, PureWindowsPath
from typing import Any

from .core.db import json_value

ENGINES = ("reference", "script", "image", "qa", "animation", "music", "postproduction")
ACTIONS = {
    "reference": ["register_context"], "script": ["rewrite_shot", "rewrite_prompt"],
    "image": ["generate_panel", "generate_variant", "regenerate_panel", "select_working_version"],
    "qa": ["inspect_batch", "submit_visual_review", "run_visual_qa_workflow", "approve_batch"],
    "animation": [], "music": [], "postproduction": ["project export"],
}


def operation_engine(name: str) -> str | None:
    if name == "import_legacy_project":
        return "script"
    return next((engine for engine, actions in ACTIONS.items() if name in actions), None)


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def requested(value: Any) -> bool:
    return value is not None and value is not False and (not isinstance(value, dict) or value.get("enabled") is not False)


def stage_enabled(script: dict[str, Any], stage: str) -> bool:
    config = script.get("production", {}).get("engines", {}).get(stage, {})
    if config is False or (isinstance(config, dict) and config.get("enabled") is False):
        return False
    if stage == "music":
        return "music" in script and requested(script["music"])
    if stage == "animation":
        return ("movie" in script and requested(script["movie"])) or any(
            "animation" in panel and requested(panel["animation"])
            for page in script.get("pages", []) for panel in page.get("panels", [])
        )
    if stage == "reference":
        return bool(script.get("characters") or script.get("character") or script.get("references") or config)
    return True


@dataclass
class ScriptBundle:
    script: dict[str, Any]
    files: dict[str, bytes]
    fingerprint: str

    def lock(self) -> dict[str, Any]:
        return {"schema_version": 1, "fingerprint": self.fingerprint,
                "files": {name: hashlib.sha256(data).hexdigest() for name, data in self.files.items()}}


def load_script(script_path: str | Path) -> ScriptBundle:
    """Resolve JSON $ref files once; dormant engines never load their configuration."""
    path = Path(script_path).expanduser().resolve()
    root = path.parent
    files: dict[str, bytes] = {}
    parsed: dict[Path, Any] = {}

    def read(file: Path) -> Any:
        if file not in parsed:
            data = file.read_bytes()
            files[file.relative_to(root).as_posix()] = data
            parsed[file] = json.loads(data.decode("utf-8-sig"))
        return copy.deepcopy(parsed[file])

    def resolve(value: Any, base: Path, stack: tuple[Path, ...]) -> Any:
        if isinstance(value, list):
            return [resolve(item, base, stack) for item in value]
        if not isinstance(value, dict):
            return value
        if "$ref" in value:
            if set(value) - {"$ref", "sha256"}:
                raise ValueError("$ref accepts only an optional sha256 pin; overrides must be in the referenced file")
            name = value["$ref"]
            if not isinstance(name, str) or not name or Path(name).is_absolute() or PureWindowsPath(name).drive:
                raise ValueError("$ref must be a relative file path")
            file = (base / name).resolve()
            if not file.is_relative_to(root):
                raise ValueError("$ref must remain within the script directory")
            if file in stack:
                raise ValueError(f"cyclic $ref: {name}")
            if len(stack) >= 32:
                raise ValueError("$ref nesting exceeds 32 files")
            referenced = read(file)
            expected = value.get("sha256")
            if expected is not None and hashlib.sha256(files[file.relative_to(root).as_posix()]).hexdigest() != expected:
                raise ValueError(f"$ref hash mismatch: {name}")
            return resolve(referenced, file.parent, (*stack, file))
        if value.get("enabled") is False:
            return {"enabled": False}
        return {key: resolve(item, base, stack) for key, item in value.items()}

    authored = read(path)
    if not isinstance(authored, dict):
        raise ValueError("script must contain a JSON object")
    # Resolve story intent before engine config. A configured music engine does
    # not request music on its own.
    script = resolve({key: value for key, value in authored.items() if key != "production"}, root, (path,))
    if not isinstance(script.get("pages"), list) or any(
        not isinstance(page, dict) or not isinstance(page.get("panels", []), list)
        or any(not isinstance(panel, dict) for panel in page.get("panels", [])) for page in script["pages"]
    ):
        raise ValueError("script.pages must be an array of pages with panel arrays")
    production = authored.get("production", {})
    if not isinstance(production, dict) or "$ref" in production:
        raise ValueError("production must be an inline object; reference individual engine configs")
    if set(production) - {"schema_version", "orchestrator", "engines"} or production.get("schema_version", 1) != 1:
        raise ValueError("unsupported production contract")
    configs = production.get("engines", {})
    if not isinstance(configs, dict) or set(configs) - set(ENGINES):
        raise ValueError("production.engines contains an unknown engine")
    active_configs = {}
    for stage, config in configs.items():
        if stage in {"music", "animation"} and not stage_enabled(script, stage):
            continue
        resolved = resolve(config, root, (path,))
        if not isinstance(resolved, dict):
            raise ValueError(f"{stage} configuration must be an object")
        active_configs[stage] = resolved
    if "production" in authored:
        orchestrator = resolve(production.get("orchestrator", {}), root, (path,))
        if not isinstance(orchestrator, dict):
            raise ValueError("orchestrator configuration must be an object")
        script["production"] = {"schema_version": 1, "orchestrator": orchestrator, "engines": active_configs}
    return ScriptBundle(script, files, digest({"script": script, "files": {
        name: hashlib.sha256(data).hexdigest() for name, data in files.items()
    }}))


def plan(script: dict[str, Any]) -> dict[str, Any]:
    active = {name: stage_enabled(script, name) for name in ENGINES}
    dependencies = {
        "reference": [], "script": ["reference"], "image": ["script", "reference"],
        "qa": ["image"], "animation": ["qa"], "music": ["script"],
        "postproduction": ["image", "qa", "animation", "music"],
    }
    return {
        "orchestrator": script.get("production", {}).get("orchestrator", {}),
        "engines": [{"engine": name, "enabled": active[name],
                     "status": "pending" if active[name] else "skipped",
                     "reason": None if active[name] else "not requested by the script or explicitly disabled",
                     "depends_on": [dep for dep in dependencies[name] if active[dep]],
                     "access": ["human", "agent"], "operations": ACTIONS[name] + ["run_production_engine"],
                     "review_mode": "human_orchestrator" if name in {"animation", "music", "postproduction"} else "agentic",
                     "config": script.get("production", {}).get("engines", {}).get(name, {}) if active[name] else {}}
                    for name in ENGINES],
    }


def project_script(engine) -> dict[str, Any]:
    metadata = json_value(engine.database.project()["metadata_json"], {})
    source = metadata.get("resolved_script_artifact_id") or metadata.get("legacy_source_artifact_id")
    if not source:
        return {"pages": []}
    engine.artifacts.verify(source)
    script = json.loads(engine.artifacts.path_for(source).read_text(encoding="utf-8-sig"))
    # Live shot specs override the imported snapshot in the orchestrator view.
    specs = {row["legacy_id"]: json_value(row["spec_json"], {}) for row in engine.database.fetchall(
        "SELECT s.legacy_id,v.spec_json FROM shots s JOIN shot_spec_versions v ON v.id=s.working_spec_version_id"
    )}
    for page in script.get("pages", []):
        for panel in page.get("panels", []):
            panel.update(specs.get(panel.get("id"), {}))
    return script


def production_inputs(engine, script):
    panels = [dict(row) for row in engine.database.fetchall(
        "SELECT s.id AS shot_id,s.working_image_version_id,s.approved_image_version_id,"
        "v.id AS version_id,a.id AS artifact_id,a.sha256,a.relative_path "
        "FROM shots s JOIN artifact_versions v ON v.id=s.working_image_version_id OR v.id=s.approved_image_version_id "
        "JOIN artifacts a ON a.id=v.artifact_id ORDER BY s.ordinal,v.id"
    )]
    references = [dict(row) for row in engine.database.fetchall(
        "SELECT c.id,c.kind,c.scope_type,c.scope_id,a.id AS artifact_id,a.sha256,a.relative_path "
        "FROM context_resources c JOIN artifacts a ON a.id=c.artifact_id ORDER BY c.id"
    )]
    signature = digest({"script": script, "panels": panels, "references": references})
    for item in panels + references:
        item["path"] = str(engine.database.project_dir / item.pop("relative_path"))
    return {"panels": panels, "references": references}, signature


def overview(engine) -> dict[str, Any]:
    # The cursor and snapshot must describe the same state so follow(after=cursor)
    # cannot miss an update committed while the snapshot was being assembled.
    with engine.database.transaction():
        return _overview(engine)


def _overview(engine) -> dict[str, Any]:
    script = project_script(engine)
    view = plan(script)
    _, input_fingerprint = production_inputs(engine, script)
    view["input_fingerprint"] = input_fingerprint
    snapshot = engine.inspect()
    shots = [shot for scene in snapshot["scenes"] for shot in scene["shots"]]
    view.update(project=dict(engine.database.project()), cursor=engine.database.fetchone("SELECT COALESCE(MAX(id),0) FROM events")[0],
                scenes=snapshot["scenes"], jobs=snapshot["jobs"], qa_runs=snapshot["qa_runs"],
                workflows=[{**dict(row), "state": json_value(row["state_json"], {})} for row in engine.database.fetchall(
                    "SELECT * FROM workflow_runs ORDER BY created_at,id")])
    latest = {}
    for row in engine.database.fetchall("SELECT id,op,status,updated_at,envelope_json,result_json FROM operations ORDER BY rowid DESC"):
        name = json_value(row["envelope_json"], {}).get("params", {}).get("engine") or operation_engine(row["op"])
        latest.setdefault(name, {**{key: row[key] for key in ("id", "op", "status", "updated_at")},
                                 "result": json_value(row["result_json"], {})})
    stale = any(engine.database.fetchone(
        "SELECT 1 FROM artifact_versions WHERE id=? AND spec_version_id IS NOT ?",
        (shot["working_image_version_id"], shot["working_spec_version_id"])
    ) for shot in shots if shot["working_image_version_id"])
    for stage in view["engines"]:
        name = stage["engine"]
        stage["plugin_available"] = name in engine.production_engines
        if not stage["enabled"]:
            continue
        if name == "script" and shots:
            stage["status"] = "available"
        if name == "image" and shots:
            stage["status"] = "available" if all(s["working_image_version_id"] for s in shots) else "pending"
        if name == "qa" and shots:
            stage["status"] = "approved" if all(s["approved_image_version_id"] == s["working_image_version_id"] and s["working_image_version_id"] for s in shots) else "pending"
        if name in {"image", "qa"} and stale:
            stage["status"] = "stale"
        stage["latest_operation"] = latest.get(name)
        latest_result = latest.get(name, {})
        if latest_result.get("op") == "run_production_engine":
            outputs = latest_result["result"].get("outputs", [])
            stage["status"] = outputs[0].get("status", latest_result["status"]) if outputs else latest_result["status"]
            if outputs and outputs[0].get("input_fingerprint") not in {None, input_fingerprint}:
                stage["status"] = "stale"
        elif latest_result.get("status") in {"running", "queued", "needs_human", "failed", "conflict"}:
            stage["activity_status"] = latest_result["status"]
    return view


def feed(engine, after: int = 0, limit: int = 100) -> dict[str, Any]:
    if after < 0 or not 1 <= limit <= 1000:
        raise ValueError("after must be nonnegative and limit must be between 1 and 1000")
    events = []
    for row in engine.database.fetchall("SELECT * FROM events WHERE id>? ORDER BY id LIMIT ?", (after, limit)):
        item = dict(row)
        item["payload"] = json_value(item.pop("payload_json"), {})
        events.append(item)
    return {"project_id": engine.project_id, "events": events, "cursor": events[-1]["id"] if events else after}


def write_modular_export(script: dict[str, Any], destination: Path) -> Path:
    """Write an editable companion script with portable, pinned JSON modules."""
    from .io.legacy import _atomic_json
    authored = copy.deepcopy(script)
    modules: dict[str, Any] = {}
    for key in ("pages", "characters", "character", "references", "generation", "movie", "music", "postproduction"):
        if key in authored:
            relative = f"production/{key}.json"
            modules[relative] = authored[key]
            authored[key] = {"$ref": relative}
    production = authored.get("production", {})
    for name, config in production.get("engines", {}).items():
        relative = f"production/engines/{name}.json"
        modules[relative] = config
        production["engines"][name] = {"$ref": relative}
    if production.get("orchestrator"):
        relative = "production/orchestrator.json"
        modules[relative] = production["orchestrator"]
        production["orchestrator"] = {"$ref": relative}
    for relative, value in modules.items():
        path = destination / relative
        if path.exists():
            if json.loads(path.read_text(encoding="utf-8-sig")) != value:
                raise FileExistsError(f"refusing to overwrite edited module {path}")
        else:
            _atomic_json(path, value)
    # Pin the saved bytes, allowing re-import to verify exact configuration.
    def pin(value):
        if isinstance(value, dict):
            if "$ref" in value:
                value["sha256"] = hashlib.sha256((destination / value["$ref"]).read_bytes()).hexdigest()
            else:
                for item in value.values():
                    pin(item)
    pin(authored)
    output = destination / "production.json"
    if output.exists():
        if json.loads(output.read_text(encoding="utf-8-sig")) != authored:
            raise FileExistsError(f"refusing to overwrite edited script {output}")
    else:
        _atomic_json(output, authored)
    lock = load_script(output).lock()
    lock_path = destination / "production.lock.json"
    if lock_path.exists():
        if json.loads(lock_path.read_text(encoding="utf-8-sig")) != lock:
            raise FileExistsError(f"refusing to overwrite changed configuration lock {lock_path}")
    else:
        _atomic_json(lock_path, lock)
    return output


def run_engine(engine, operation):
    """One durable plugin call, or explicit human review, through the common API."""
    import importlib
    from .harnesses import AdapterPlugin
    from .schemas import AdapterResult, OperationError, OperationResult

    name = operation.params.get("engine")
    if name not in ENGINES:
        raise ValueError(f"unknown production engine: {name}")
    script = project_script(engine)
    stage = next(stage for stage in plan(script)["engines"] if stage["engine"] == name)
    assets, basis = production_inputs(engine, script)
    def result(status, outputs, code=None, message=None):
        return OperationResult(operation_id=operation.operation_id, status=status,
                               project_revision=int(engine.database.project()["revision"]), outputs=outputs,
                               errors=[OperationError(code=code, message=message)] if code else [])
    if not stage["enabled"]:
        return result("succeeded", [{"engine": name, "status": "skipped", "reason": stage["reason"]}])
    if operation.params.get("action", "run") == "review":
        if operation.requested_by.kind != "human":
            raise ValueError("production output approval requires a human reviewer")
        row = engine.database.fetchone("SELECT envelope_json,result_json FROM operations WHERE id=?",
                                       (operation.params.get("result_operation_id"),))
        if not row or not row["result_json"]:
            raise ValueError("unknown production result")
        original = json_value(row["envelope_json"], {})
        previous = json_value(row["result_json"], {})
        if original.get("target") != operation.target.model_dump():
            raise ValueError("review must target the same project/scene/shot scope")
        if original.get("op") != "run_production_engine" or original.get("params", {}).get("action", "run") != "run" or original.get("params", {}).get("engine") != name:
            raise ValueError("review must target a run of the same engine")
        outputs = previous.get("outputs", [])
        if previous.get("status") != "needs_human" or not outputs or not outputs[0].get("review_required"):
            raise ValueError("result is not awaiting production review")
        output = outputs[0]
        if output.get("input_fingerprint") != basis:
            raise ValueError("production result is stale against the current script or assets")
        for artifact in output.get("artifacts", []):
            engine.artifacts.verify(artifact["id"])
        verdict = operation.params.get("verdict")
        if verdict not in {"approve", "revise"}:
            raise ValueError("review verdict must be approve or revise")
        return result("succeeded", [{**output, "review_required": False, "status": "approved" if verdict == "approve" else "revision_requested",
                                     "reviewed_operation_id": operation.params["result_operation_id"],
                                     "reviewer": operation.requested_by.model_dump()}])
    if operation.params.get("action", "run") != "run":
        raise ValueError("production action must be run or review")
    plugin = engine.production_engines.get(name)
    if plugin is None:
        return result("needs_human", [{"engine": name, "config": stage["config"], "operations": stage["operations"]}],
                      "engine_unavailable", f"{name} needs a configured production plugin or its listed native operations")
    if name == "animation" and engine.database.fetchone(
        "SELECT 1 FROM shots s LEFT JOIN artifact_versions v ON v.id=s.working_image_version_id "
        "WHERE s.approved_image_version_id IS NULL OR s.working_image_version_id IS NULL "
        "OR s.approved_image_version_id != s.working_image_version_id "
        "OR v.spec_version_id IS NOT s.working_spec_version_id LIMIT 1"
    ):
        return result("needs_human", [{"engine": name}], "still_approval_required", "approve current stills before animation")
    for item in assets["panels"] + assets["references"]:
        engine.artifacts.verify(item["artifact_id"])
    engine._store_result(result("running", [{"engine": name, "input_fingerprint": basis}]))
    runtime_fingerprint = digest(plugin.model_dump()) if isinstance(plugin, AdapterPlugin) else digest({
        "class": f"{type(plugin).__module__}.{type(plugin).__qualname__}", "version": getattr(plugin, "version", None),
    })
    if isinstance(plugin, AdapterPlugin):
        module, separator, factory = plugin.factory.partition(":")
        if not separator or not module or not factory:
            raise ValueError("production factory must be module:callable")
        plugin = getattr(importlib.import_module(module), factory)(**plugin.settings)
        if not callable(getattr(plugin, "execute", None)):
            raise ValueError("production plugin must implement execute(request, *, staging_dir)")
    staging = engine.database.project_dir / "staging" / "production" / str(operation.operation_id)
    staging.mkdir(parents=True, exist_ok=True)
    request = {"engine": name, "operation": operation.model_dump(mode="json"), "script": script,
               "config": stage["config"], "script_fingerprint": digest(script), "input_fingerprint": basis,
               "runtime_fingerprint": runtime_fingerprint, "assets": assets}
    response = plugin.execute(request, staging_dir=staging)
    response = response if isinstance(response, AdapterResult) else AdapterResult.model_validate(response)
    artifacts = []
    for item in response.artifacts:
        source = Path(item["path"]).resolve()
        if not source.is_relative_to(staging.resolve()):
            raise ValueError("production outputs must be written inside the operation staging directory")
        artifact = engine.artifacts.add_file(source, kind=item.get("kind", f"{name}_output"),
                                             media_type=item.get("media_type"), metadata={"engine": name, "operation_id": str(operation.operation_id)})
        artifacts.append(artifact.as_dict())
    human_review = response.status == "succeeded" and stage["review_mode"] == "human_orchestrator"
    status = "needs_human" if human_review or response.status == "uncertain" else response.status
    output = {"engine": name, "status": "awaiting_review" if human_review else response.status,
              "script_fingerprint": digest(script), "input_fingerprint": basis, "runtime_fingerprint": runtime_fingerprint,
              "artifacts": artifacts, "provenance": response.provenance,
              "remote_id": response.remote_id, "review_required": human_review}
    return result(status, [output], response.error.code if response.error else None, response.error.message if response.error else None)
