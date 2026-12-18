from __future__ import annotations

from contextlib import AbstractContextManager
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Mapping
from uuid import UUID

from ..adapters.base import (
    DecisionProvider, DecisionResponse, GenerationAdapter, PreSubmitFailure, ReviewRequired,
    SubmissionUncertain,
)
from ..adapters.comfy_krea import COMFY_EXCLUSIVE_ADAPTERS, workflow_fingerprint
from ..context import ContextCompiler
from ..io import LegacyExporter, LegacyImporter
from ..qa import ReviewPackager
from ..schemas import BatchReview, JobEnvelope, OperationEnvelope, OperationError, OperationResult
from .artifacts import ArtifactStore
from .db import ProjectDatabase, json_text, json_value, utc_now
from .jobs import ClaimedJob, JobQueue


class ConflictError(RuntimeError):
    pass


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def copy_mapping(value: Mapping[str, Any]) -> dict[str, Any]:
    return json.loads(json.dumps(value, ensure_ascii=False))


class Engine(AbstractContextManager["Engine"]):
    """Public operation surface for one explicit local project directory."""

    def __init__(
        self,
        database: ProjectDatabase,
        *,
        generation_adapters: Iterable[GenerationAdapter] = (),
        decision_provider: DecisionProvider | None = None,
    ):
        self.database = database
        self.artifacts = ArtifactStore(database)
        self.jobs = JobQueue(database)
        self.contexts = ContextCompiler(database, self.artifacts)
        self.importer = LegacyImporter(database, self.artifacts)
        self.exporter = LegacyExporter(database, self.artifacts)
        self.reviews = ReviewPackager(database, self.artifacts, self.contexts)
        self.generation_adapters = {adapter.name: adapter for adapter in generation_adapters}
        self.decision_provider = decision_provider
        self.stage_providers: dict[str, DecisionProvider] = {}
        from ..harnesses import AdapterPlugin
        self.production_engines: dict[str, Any] = {
            "music": AdapterPlugin(factory="comic_agent.music:create"),
        }

    @classmethod
    def open(
        cls,
        project_dir: str | Path,
        *,
        title: str = "Untitled",
        project_id: str | None = None,
        generation_adapters: Iterable[GenerationAdapter] = (),
        decision_provider: DecisionProvider | None = None,
    ) -> "Engine":
        if not str(project_dir).strip():
            raise ValueError("an explicit project_dir is required")
        database = ProjectDatabase(project_dir)
        database.ensure_project(title=title, project_id=project_id)
        for directory in ("context", "reviews", "exports", "staging"):
            (database.project_dir / directory).mkdir(parents=True, exist_ok=True)
        return cls(
            database,
            generation_adapters=generation_adapters,
            decision_provider=decision_provider,
        )

    @property
    def project_id(self) -> str:
        return str(self.database.project()["id"])

    def register_generation_adapter(self, adapter: GenerationAdapter) -> None:
        self.generation_adapters[adapter.name] = adapter

    def set_decision_provider(self, provider: DecisionProvider | None) -> None:
        self.decision_provider = provider

    def inspect(self) -> dict[str, Any]:
        snapshot = self.database.snapshot()
        snapshot["jobs"] = [self.jobs.get(row["id"]) for row in self.database.fetchall(
            "SELECT id FROM jobs ORDER BY created_at,id"
        )]
        snapshot["qa_runs"] = [dict(row) for row in self.database.fetchall(
            "SELECT * FROM qa_runs ORDER BY created_at,id"
        )]
        return snapshot

    def apply(self, envelope: OperationEnvelope | Mapping[str, Any]) -> OperationResult:
        operation = envelope if isinstance(envelope, OperationEnvelope) else OperationEnvelope.model_validate(envelope)
        if operation.target.project_id != self.project_id:
            return self._unpersisted_error(
                operation, "conflict", "project_mismatch",
                f"operation targets {operation.target.project_id}, project is {self.project_id}",
            )
        existing = self._existing_result(operation.operation_id)
        if existing:
            if (
                operation.op == "run_visual_qa_workflow"
                and (
                    existing.status in {"planned", "queued", "running"}
                    or any(error.code in {"agent_review_required", "worker_required", "worker_unavailable"} for error in existing.errors)
                )
            ):
                original = self.database.fetchone("SELECT envelope_json FROM operations WHERE id=?", (str(operation.operation_id),))
                return self.run_workflow(OperationEnvelope.model_validate_json(original["envelope_json"]))
            return existing
        try:
            self._check_constraints(operation)
        except ConflictError as exc:
            result = self._unpersisted_error(operation, "conflict", "stale_state", str(exc))
            if not operation.dry_run:
                self._persist_new_operation(operation, "conflict")
                self._store_result(result)
            return result
        if operation.dry_run:
            try:
                return self._dry_run(operation)
            except Exception as exc:
                return self._unpersisted_error(
                    operation, "failed", "validation_failed", f"{type(exc).__name__}: {exc}"
                )

        self._persist_new_operation(operation, "planned")
        try:
            if operation.op == "import_legacy_project":
                output = self.importer.import_project(
                    project_id=self.project_id,
                    script_path=self._required(operation.params, "script_path"),
                    image_dirs=operation.params.get("image_dirs", []),
                    prompt_manifest_path=operation.params.get("prompt_manifest_path"),
                    reshoot_path=operation.params.get("reshoot_path"),
                    direction_paths=operation.params.get("direction_paths", []),
                    created_by_operation_id=str(operation.operation_id),
                )
                return self._succeed(operation, [output], warnings=output.get("warnings", []))
            if operation.op == "register_context":
                resource_id, artifact, revision = self.contexts.register(
                    project_id=self.project_id,
                    kind=str(self._required(operation.params, "kind")),
                    scope_type=str(operation.params.get("scope_type", "project")),
                    scope_id=operation.params.get("scope_id"),
                    content=operation.params.get("content"),
                    path=operation.params.get("path"),
                    media_type=operation.params.get("media_type"),
                    metadata=operation.params.get("metadata", {}),
                )
                return self._succeed(
                    operation,
                    [{"context_resource_id": resource_id, "artifact": artifact.as_dict()}],
                    revision=revision,
                )
            if operation.op in {"rewrite_shot", "rewrite_prompt"}:
                output, revision = self._rewrite(operation)
                return self._succeed(operation, [output], revision=revision)
            if operation.op == "select_working_version":
                version_id = str(self._required(operation.params, "version_id"))
                revision = self.artifacts.select_working(
                    project_id=self.project_id,
                    shot_id=operation.target.shot_id or "",
                    version_id=version_id,
                    expected_current=operation.constraints.expected_working_version,
                )
                return self._succeed(
                    operation, [{"working_version_id": version_id}], revision=revision
                )
            if operation.op == "approve_batch":
                approved, revision = self.artifacts.approve_scene(
                    project_id=self.project_id, scene_id=operation.target.scene_id or ""
                )
                return self._succeed(
                    operation, [{"approved_version_ids": approved}], revision=revision
                )
            if operation.op in {"generate_panel", "generate_variant", "regenerate_panel"}:
                job, provenance = self._generation_job(operation)
                return self._enqueue(operation, job, provenance)
            if operation.op == "inspect_batch":
                result = self.inspect_batch(operation)
                self._store_result(result)
                return result
            if operation.op == "submit_visual_review":
                output = self.submit_visual_review(operation)
                return self._succeed(operation, [output])
            if operation.op == "run_visual_qa_workflow":
                return self.run_workflow(operation)
            if operation.op == "run_production_engine":
                from ..production import run_engine
                result = run_engine(self, operation)
                self._store_result(result)
                return result
            raise ValueError(f"operation {operation.op} is not implemented")
        except ConflictError as exc:
            result = self._unpersisted_error(operation, "conflict", "stale_state", str(exc))
        except Exception as exc:
            result = self._unpersisted_error(
                operation, "failed", "operation_failed", f"{type(exc).__name__}: {exc}"
            )
        self._store_result(result)
        return result

    def _dry_run(self, operation: OperationEnvelope) -> OperationResult:
        provenance: dict[str, Any] = {"dry_run": True, "side_effects": False}
        outputs: list[dict[str, Any]] = []
        job_id: str | None = None
        if operation.op in {"generate_panel", "generate_variant", "regenerate_panel"}:
            job, planned = self._generation_job(operation)
            job_id = job.id
            provenance.update(planned)
            outputs.append({"payload": job.payload, "input_hashes": job.input_hashes})
        elif operation.op == "import_legacy_project":
            path = Path(str(self._required(operation.params, "script_path"))).expanduser().resolve()
            from ..production import load_script
            bundle = load_script(path)
            value = bundle.script
            digest = bundle.fingerprint
            basis = {
                "op": operation.op,
                "target": operation.target.model_dump(mode="json"),
                "params": operation.params,
                "source_sha256": digest,
            }
            job_id = "plan_" + hashlib.sha256(canonical_json(basis).encode()).hexdigest()
            outputs.append({"source_sha256": digest, "page_count": len(value["pages"])})
        elif operation.op == "run_production_engine":
            from ..production import ENGINES, plan, project_script
            name = self._required(operation.params, "engine")
            if name not in ENGINES:
                raise ValueError(f"unknown production engine: {name}")
            outputs.append(next(stage for stage in plan(project_script(self))["engines"] if stage["engine"] == name))
        elif operation.op == "register_context":
            if (operation.params.get("content") is None) == (operation.params.get("path") is None):
                raise ValueError("provide exactly one of content or path")
            if operation.params.get("path") and not Path(str(operation.params["path"])).is_file():
                raise FileNotFoundError(operation.params["path"])
        elif operation.op in {"rewrite_shot", "rewrite_prompt"}:
            self._planned_rewrite(operation)
        elif operation.op == "select_working_version":
            self._validate_version(
                operation.target.shot_id or "", str(self._required(operation.params, "version_id"))
            )
        elif operation.op == "approve_batch":
            missing = self.database.fetchall(
                "SELECT id FROM shots WHERE scene_id=? AND working_image_version_id IS NULL",
                (operation.target.scene_id,),
            )
            if missing:
                raise ValueError("not every shot has a working version")
        return OperationResult(
            operation_id=operation.operation_id,
            status="planned",
            job_id=job_id,
            project_revision=int(self.database.project()["revision"]),
            outputs=outputs,
            provenance=provenance,
        )

    def _check_constraints(self, operation: OperationEnvelope) -> None:
        project = self.database.project()
        expected = operation.constraints.expected_project_revision
        if expected is not None and int(project["revision"]) != expected:
            raise ConflictError(f"expected project revision {expected}, found {project['revision']}")
        if operation.target.scene_id:
            scene = self.database.fetchone(
                "SELECT project_id FROM scenes WHERE id=?", (operation.target.scene_id,)
            )
            if not scene and operation.op != "import_legacy_project":
                raise ConflictError(f"unknown scene {operation.target.scene_id}")
            if scene and scene["project_id"] != self.project_id:
                raise ConflictError("scene belongs to another project")
        if operation.target.shot_id:
            shot = self.database.fetchone("SELECT * FROM shots WHERE id=?", (operation.target.shot_id,))
            if not shot:
                raise ConflictError(f"unknown shot {operation.target.shot_id}")
            if operation.target.scene_id and shot["scene_id"] != operation.target.scene_id:
                raise ConflictError("shot does not belong to target scene")
            expected_working = operation.constraints.expected_working_version
            if expected_working is not None and shot["working_image_version_id"] != expected_working:
                raise ConflictError(
                    f"expected working version {expected_working}, found {shot['working_image_version_id']}"
                )

    def _generation_job(self, operation: OperationEnvelope) -> tuple[JobEnvelope, dict[str, Any]]:
        shot_id = operation.target.shot_id or ""
        shot = self.database.fetchone(
            "SELECT s.*,v.id AS spec_id,v.version AS spec_version,v.spec_json FROM shots s "
            "JOIN shot_spec_versions v ON v.id=s.working_spec_version_id WHERE s.id=?",
            (shot_id,),
        )
        if not shot:
            raise KeyError(f"unknown shot {shot_id}")
        compiled = self.contexts.compile_for_shot(
            project_id=self.project_id,
            shot_id=shot_id,
            explicit_refs=operation.context_refs,
            prompt_override=operation.params.get("prompt"),
        )
        spec = json_value(shot["spec_json"], {})
        adapter_name = operation.constraints.adapter or str(
            operation.params.get("adapter", "comfy_krea")
        )
        adapter = self.generation_adapters.get(adapter_name)
        adapter_version = getattr(adapter, "version", str(operation.params.get("adapter_version", "1")))
        if adapter and operation.op not in adapter.capabilities():
            raise ValueError(f"adapter {adapter_name} does not support {operation.op}")
        input_hashes = list(compiled.input_hashes)
        for artifact_id in operation.inputs:
            row = self.database.fetchone("SELECT sha256 FROM artifacts WHERE id=?", (artifact_id,))
            if not row:
                raise ValueError(f"unknown input artifact {artifact_id}")
            input_hashes.append(row["sha256"])
        init_image: dict[str, str] | None = None
        requires_source = bool(getattr(adapter, "requires_source_image", False))
        if (
            (operation.op in {"generate_variant", "regenerate_panel"} or requires_source)
            and shot["working_image_version_id"]
            and bool(operation.params.get("use_working_as_init", True))
        ):
            parent = self.database.fetchone(
                "SELECT v.artifact_id,a.sha256,a.relative_path FROM artifact_versions v "
                "JOIN artifacts a ON a.id=v.artifact_id WHERE v.id=?",
                (shot["working_image_version_id"],),
            )
            if not parent:
                raise RuntimeError("working image version has no immutable artifact")
            self.artifacts.verify(parent["artifact_id"])
            input_hashes.append(parent["sha256"])
            source_path = self.database.project_dir / parent["relative_path"]
            subfolder = f"comic_agent/inputs/{parent['sha256']}"
            init_image = {
                "path": str(source_path), "sha256": parent["sha256"],
                "key": f"{subfolder}/{source_path.name}", "subfolder": subfolder,
            }
        input_hashes = sorted(set(input_hashes))
        seed = self._stable_seed(spec, shot_id)
        if "seed" in operation.params:
            seed = int(operation.params["seed"]) % 2_147_483_648
        variant_index = int(operation.params.get("variant_index", 0))
        if operation.op == "generate_variant" and "seed" not in operation.params:
            seed = (seed + 104729 * (variant_index + 1)) % 2_147_483_648
        basis = {
            "schema_version": 1,
            "op": operation.op,
            "target": operation.target.model_dump(mode="json"),
            "params": operation.params,
            "context_refs": sorted(operation.context_refs),
            "constraints": {
                "allow_billable": operation.constraints.allow_billable,
                "adapter": adapter_name,
            },
            "inputs": input_hashes,
            "expected_outputs": operation.expected_outputs,
            "shot_spec_version_id": shot["spec_id"],
            "adapter": adapter_name,
            "adapter_version": adapter_version,
            "context_hash": compiled.context_hash,
        }
        job_id = "job_" + hashlib.sha256(canonical_json(basis).encode()).hexdigest()
        generation = spec.get("generation") if isinstance(spec.get("generation"), Mapping) else {}
        payload = {
            "job_id": job_id,
            "project_id": self.project_id,
            "scene_id": shot["scene_id"],
            "shot_id": shot_id,
            "spec_version_id": shot["spec_id"],
            "operation": operation.op,
            "compiled_prompt": compiled.prompt,
            "context_packet": compiled.packet,
            "context_hash": compiled.context_hash,
            "seed": seed,
            "aspect_ratio": str(operation.params.get("aspect_ratio", spec.get("aspect_ratio", "1:1"))),
            "mode": str(operation.params.get("mode", "local")),
            "model": operation.params.get("model"),
            "creativity": operation.params.get("creativity", "medium"),
            "denoise": float(operation.params.get("denoise", 1.0)),
            "latent_hires": operation.params.get("latent_hires", generation.get("latent_hires", {})),
            "allow_billable": operation.constraints.allow_billable,
            "filename_prefix": f"comic_agent/{job_id}/{shot['legacy_id']}",
            "parent_version_id": shot["working_image_version_id"],
            "make_working": operation.op != "generate_variant" or bool(
                operation.params.get("make_working", False)
            ),
            "metadata": {
                "variant_index": variant_index,
                "source_operation": str(operation.operation_id),
            },
        }
        if requires_source and not init_image:
            raise ValueError(f"adapter {adapter_name} requires a working source image")
        if init_image and str(operation.params.get("mode", "local")) == "local":
            payload.update(
                init_image_path=init_image["path"],
                init_image_sha256=init_image["sha256"],
                init_image_key=init_image["key"],
                init_image_subfolder=init_image["subfolder"],
            )
        for key in (
            "steps", "cfg", "sampler_name", "scheduler", "weight_dtype", "clip_device",
            "text_encoder", "vae", "lora_name", "lora_strength",
            "ref_boost", "ref_boost_a", "grounding_px", "fit_mode",
        ):
            if key in operation.params:
                payload[key] = operation.params[key]
        payload = {key: value for key, value in payload.items() if value is not None}
        if adapter and hasattr(adapter, "compile_workflow"):
            workflow = adapter.compile_workflow(payload)  # type: ignore[attr-defined]
            payload["workflow_fingerprint"] = workflow_fingerprint(workflow)
        return JobEnvelope(
            id=job_id,
            project_id=self.project_id,
            operation_id=operation.operation_id,
            primitive=operation.op,
            adapter=adapter_name,
            payload=payload,
            input_hashes=input_hashes,
            max_attempts=operation.constraints.max_attempts,
        ), {
            "adapter": adapter_name,
            "adapter_version": adapter_version,
            "shot_spec_version_id": shot["spec_id"],
            "context_hash": compiled.context_hash,
            "job_basis_sha256": job_id.removeprefix("job_"),
        }

    @staticmethod
    def _stable_seed(spec: Mapping[str, Any], shot_id: str) -> int:
        scene_tag = str(spec.get("scene_tag") or "").strip()
        if not scene_tag:
            seed = spec.get("seed")
            if isinstance(seed, int) and seed >= 0:
                return seed % 2_147_483_648
        digest = hashlib.sha256((scene_tag or shot_id).encode()).digest()
        return int.from_bytes(digest[:4], "big") % 2_147_483_648

    def _enqueue(self, operation: OperationEnvelope, job: JobEnvelope, provenance: Mapping[str, Any]) -> OperationResult:
        existing = self.database.fetchone("SELECT status,result_json FROM jobs WHERE id=?", (job.id,))
        if existing:
            status = {"queued": "queued", "running": "running", "reconciling": "running", "succeeded": "succeeded", "failed": "failed", "uncertain": "running"}.get(existing["status"], "failed")
            outputs = [json_value(existing["result_json"], {})] if existing["result_json"] else []
            result = OperationResult(
                operation_id=operation.operation_id, status=status, job_id=job.id,
                project_revision=int(self.database.project()["revision"]), outputs=outputs,
                provenance={**dict(provenance), "deduplicated": True},
            )
            self._store_result(result)
            return result
        self.jobs.enqueue(job)
        return OperationResult(
            operation_id=operation.operation_id, status="queued", job_id=job.id,
            project_revision=int(self.database.project()["revision"]), provenance=dict(provenance),
        )

    def run_worker_once(
        self, *, owner: str = "comic-agent-worker", adapters: Iterable[str] | None = None,
        lease_seconds: float = 120.0,
    ) -> dict[str, Any] | None:
        claim = self.jobs.claim(
            owner=owner,
            adapters=list(adapters or self.generation_adapters),
            lease_seconds=lease_seconds,
            exclusive_adapters=COMFY_EXCLUSIVE_ADAPTERS,
        )
        if not claim:
            return None
        adapter = self.generation_adapters.get(claim.adapter)
        if not adapter:
            self.jobs.finish(
                claim.id, claim.lease_token, status="failed",
                error={"code": "adapter_unavailable", "message": f"adapter {claim.adapter} is unavailable"},
            )
            return self.jobs.get(claim.id)
        staging_dir = self.database.project_dir / "staging" / "jobs" / claim.id
        staging_dir.mkdir(parents=True, exist_ok=True)
        try:
            result = adapter.execute(
                claim.payload, staging_dir=staging_dir, remote_id=claim.remote_id,
                on_remote_id=lambda remote_id: self.jobs.record_remote_id(
                    claim.id, claim.lease_token, remote_id
                ),
            )
            return self._finish_adapter_result(claim, result)
        except PreSubmitFailure as exc:
            self.jobs.retry_verified_pre_submit(
                claim.id, claim.lease_token,
                error={"code": "pre_submit_failure", "message": str(exc)},
            )
        except SubmissionUncertain as exc:
            self.jobs.finish(
                claim.id, claim.lease_token, status="uncertain", remote_id=exc.remote_id,
                error={"code": "submission_uncertain", "message": str(exc)},
            )
        except Exception as exc:
            self.jobs.finish(
                claim.id, claim.lease_token, status="failed",
                error={"code": "worker_exception", "message": f"{type(exc).__name__}: {exc}"},
            )
        return self.jobs.get(claim.id)

    def reconcile_job(self, job_id: str) -> dict[str, Any]:
        job = self.jobs.get(job_id)
        if job["status"] != "reconciling":
            return job
        adapter = self.generation_adapters.get(job["adapter"])
        if not adapter:
            self.jobs.resolve_reconciliation(
                job_id, status="needs_human",
                error={"code": "adapter_unavailable", "message": f"adapter {job['adapter']} is unavailable"},
            )
            return self.jobs.get(job_id)
        staging_dir = self.database.project_dir / "staging" / "jobs" / job_id
        staging_dir.mkdir(parents=True, exist_ok=True)
        result = adapter.reconcile(job["payload"], staging_dir=staging_dir, remote_id=job.get("remote_id"))
        if result.status == "uncertain":
            return job
        if result.status in {"needs_human", "failed"}:
            self.jobs.resolve_reconciliation(
                job_id, status=result.status,
                error=result.error.model_dump(mode="json") if result.error else None,
            )
            return self.jobs.get(job_id)
        output = self._materialize_generation(job_id, job["payload"], result)
        self.jobs.resolve_reconciliation(job_id, status="succeeded", result=output)
        self._store_job_operation_result(job["operation_id"], job_id, output, result.provenance)
        return self.jobs.get(job_id)

    def _finish_adapter_result(self, claim: ClaimedJob, result: Any) -> dict[str, Any]:
        error = result.error.model_dump(mode="json") if result.error else None
        if result.status == "succeeded":
            output = self._materialize_generation(claim.id, claim.payload, result)
            self.jobs.finish(
                claim.id, claim.lease_token, status="succeeded", result=output,
                remote_id=result.remote_id,
            )
            self._store_job_operation_result(claim.operation_id, claim.id, output, result.provenance)
        elif result.status == "uncertain":
            self.jobs.finish(
                claim.id, claim.lease_token, status="uncertain", remote_id=result.remote_id, error=error
            )
        else:
            self.jobs.finish(
                claim.id, claim.lease_token, status="failed", remote_id=result.remote_id, error=error
            )
            if result.status == "needs_human":
                with self.database.transaction() as conn:
                    conn.execute(
                        "UPDATE operations SET status='needs_human',updated_at=? WHERE id=?",
                        (utc_now(), claim.operation_id),
                    )
        return self.jobs.get(claim.id)

    def _materialize_generation(
        self, job_id: str, payload: Mapping[str, Any], adapter_result: Any
    ) -> dict[str, Any]:
        existing = self.database.fetchone(
            "SELECT v.*,a.sha256 FROM artifact_versions v JOIN artifacts a ON a.id=v.artifact_id "
            "WHERE v.shot_id=? AND v.kind='panel_image' AND v.created_by_job_id=?",
            (payload["shot_id"], job_id),
        )
        if existing:
            return {
                "artifact_id": existing["artifact_id"], "artifact_sha256": existing["sha256"],
                "version_id": existing["id"], "logical_version": int(existing["version"]),
                "project_revision": int(self.database.project()["revision"]), "resumed": True,
            }
        if len(adapter_result.artifacts) != 1:
            raise RuntimeError("generation adapter must return exactly one panel image")
        record = adapter_result.artifacts[0]
        artifact = self.artifacts.add_file(
            record["path"], kind="panel_image", media_type=record.get("media_type", "image/png"),
            metadata={
                **dict(payload.get("metadata") or {}), "job_id": job_id,
                "adapter_provenance": adapter_result.provenance,
            },
        )
        version_id, logical, revision = self.artifacts.add_version(
            project_id=self.project_id, shot_id=str(payload["shot_id"]), kind="panel_image",
            artifact_id=artifact.id, spec_version_id=payload.get("spec_version_id"),
            parent_id=payload.get("parent_version_id"), job_id=job_id,
            metadata=dict(payload.get("metadata") or {}),
            make_working=bool(payload.get("make_working", False)),
        )
        return {
            "artifact_id": artifact.id, "artifact_sha256": artifact.sha256,
            "version_id": version_id, "logical_version": logical,
            "project_revision": revision, "remote_id": adapter_result.remote_id,
        }

    def _rewrite(self, operation: OperationEnvelope) -> tuple[dict[str, Any], int]:
        shot, current, spec, changes = self._planned_rewrite(operation)
        spec.update(changes)
        with self.database.transaction() as conn:
            number = int(conn.execute(
                "SELECT COALESCE(MAX(version),0)+1 FROM shot_spec_versions WHERE shot_id=?",
                (shot["id"],),
            ).fetchone()[0])
            version_id = f"spec_{shot['id']}_{number:04d}"
            conn.execute(
                "INSERT INTO shot_spec_versions(id,shot_id,version,spec_json,parent_id,"
                "created_by_operation_id,created_at) VALUES(?,?,?,?,?,?,?)",
                (
                    version_id, shot["id"], number, json_text(spec), current["id"],
                    str(operation.operation_id), utc_now(),
                ),
            )
            conn.execute("UPDATE shots SET working_spec_version_id=? WHERE id=?", (version_id, shot["id"]))
            revision = self.database.bump_revision(conn, self.project_id)
            self.database.event(
                conn, self.project_id, "shot_spec_rewritten", version_id,
                {"shot_id": shot["id"], "parent_id": current["id"], "changes": changes},
            )
        return {"shot_id": shot["id"], "shot_spec_version_id": version_id, "version": number}, revision

    def _planned_rewrite(
        self, operation: OperationEnvelope
    ) -> tuple[Any, Any, dict[str, Any], dict[str, Any]]:
        shot = self.database.fetchone("SELECT * FROM shots WHERE id=?", (operation.target.shot_id,))
        if not shot:
            raise KeyError(f"unknown shot {operation.target.shot_id}")
        current = self.database.fetchone(
            "SELECT * FROM shot_spec_versions WHERE id=?", (shot["working_spec_version_id"],)
        )
        if not current:
            raise RuntimeError("shot has no working spec")
        spec = json_value(current["spec_json"], {})
        if operation.op == "rewrite_prompt":
            prompt = operation.params.get("prompt")
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError("rewrite_prompt requires a non-empty params.prompt")
            changes = {"prompt_override": prompt}
        else:
            changes = operation.params.get("changes")
            if not isinstance(changes, Mapping) or not changes:
                raise ValueError("rewrite_shot requires a non-empty params.changes object")
            forbidden = {"id", "legacy_id", "working_version", "approved_version", "version"}
            if forbidden.intersection(changes):
                raise ValueError("rewrite_shot changes immutable identity/version fields")
            changes = copy_mapping(changes)
        return shot, current, spec, dict(changes)

    def _validate_version(self, shot_id: str, version_id: str) -> None:
        if not self.database.fetchone(
            "SELECT 1 FROM artifact_versions WHERE id=? AND shot_id=? AND kind='panel_image'",
            (version_id, shot_id),
        ):
            raise ValueError(f"version {version_id} is not a panel image candidate for {shot_id}")

    def inspect_batch(self, operation: OperationEnvelope) -> OperationResult:
        batches = self.reviews.scene_batches(operation.target.scene_id or "")
        batch_index = int(operation.params.get("batch_index", 0))
        if not 0 <= batch_index < len(batches):
            raise ValueError(f"batch_index must be between 0 and {len(batches) - 1}")
        packet, preflight = self.reviews.build_packet(
            project_id=self.project_id, scene_id=operation.target.scene_id or "",
            batch=batches[batch_index], pass_number=int(operation.params.get("pass_number", 1)),
            candidates=operation.params.get("candidates") or {},
        )
        try:
            response = self.record_review(packet, preflight=preflight, batch_index=batch_index)
        except ReviewRequired as exc:
            return OperationResult(
                operation_id=operation.operation_id,
                status="needs_human",
                project_revision=int(self.database.project()["revision"]),
                outputs=[exc.request],
                provenance={"review_provider": "codex_harness", "api_calls": False},
                errors=[OperationError(
                    code="agent_review_required",
                    message="a host-harness agent must inspect the persisted visual evidence",
                    details={"qa_run_id": exc.request["qa_run_id"]},
                )],
            )
        verdict = response["review"]["verdict"]
        return OperationResult(
            operation_id=operation.operation_id,
            status="needs_human" if verdict == "NEEDS_HUMAN" else "succeeded",
            project_revision=int(self.database.project()["revision"]), outputs=[response],
            provenance=response["provenance"],
        )

    def record_review(
        self, packet: Any, *, preflight: Mapping[str, Any], batch_index: int, stage: str = "qa",
    ) -> dict[str, Any]:
        provider = self.stage_providers.get(stage, self.decision_provider)
        provider_name = provider.name if provider else "codex_harness"
        sheet_artifact = None
        if packet.contact_sheet_path:
            sheet_artifact = self.artifacts.add_file(
                packet.contact_sheet_path, kind="qa_contact_sheet", media_type="image/png",
                metadata={"batch_id": packet.batch_id, "context_hash": packet.context_hash},
            )
        packet_artifact = self.artifacts.add_json(
            {
                "packet": packet.model_dump(mode="json"), "preflight": dict(preflight),
                "contact_sheet_artifact_id": sheet_artifact.id if sheet_artifact else None,
            },
            kind="qa_review_packet", metadata={"batch_id": packet.batch_id},
        )
        if sheet_artifact:
            self.artifacts.link(sheet_artifact.id, packet_artifact.id, "review_package")
            for shot in packet.shots:
                for version_id in shot.version_ids:
                    parent = self.database.fetchone(
                        "SELECT artifact_id FROM artifact_versions WHERE id=?", (version_id,)
                    )
                    if parent:
                        self.artifacts.link(
                            parent["artifact_id"], sheet_artifact.id, "review_derivative"
                        )
        qa_basis = {
            "batch_id": packet.batch_id,
            "context_hash": packet.context_hash,
            "schema_version": packet.schema_version,
            "provider": {
                "name": provider_name,
                "model": getattr(provider, "model", None),
                "system_prompt": getattr(provider, "system_prompt", None),
            },
        }
        if getattr(provider, "fingerprint", None) is not None:
            qa_basis["provider"]["fingerprint"] = provider.fingerprint
        qa_id = "qa_" + hashlib.sha256(canonical_json(qa_basis).encode()).hexdigest()[:24]
        existing = self.database.fetchone("SELECT * FROM qa_runs WHERE id=?", (qa_id,))
        if existing:
            if existing["status"] == "succeeded" and existing["response_artifact_id"]:
                return json.loads(self.artifacts.path_for(existing["response_artifact_id"]).read_text(encoding="utf-8"))
            if existing["status"] == "awaiting_agent":
                raise ReviewRequired(self._review_request(
                    qa_id, packet_artifact.id, packet, preflight
                ))
            raise RuntimeError(
                f"QA run {qa_id} has status {existing['status']}; uncertain requests are not resubmitted"
            )
        now = utc_now()
        with self.database.transaction() as conn:
            conn.execute(
                "INSERT INTO qa_runs(id,project_id,scene_id,pass_number,batch_index,status,"
                "packet_artifact_id,provider,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?,?,?)",
                (
                    qa_id, self.project_id, packet.scene_id, packet.pass_number, batch_index,
                    "running" if provider else "awaiting_agent",
                    packet_artifact.id, provider_name, now, now,
                ),
            )
        if not provider:
            raise ReviewRequired(self._review_request(
                qa_id, packet_artifact.id, packet, preflight
            ))
        try:
            decision = provider.inspect(packet)
        except Exception as exc:
            with self.database.transaction() as conn:
                conn.execute(
                    "UPDATE qa_runs SET status='needs_human',verdict='NEEDS_HUMAN',updated_at=? WHERE id=?",
                    (utc_now(), qa_id),
                )
                self.database.event(
                    conn, self.project_id, "qa_provider_unresolved", qa_id,
                    {"error": f"{type(exc).__name__}: {exc}"},
                )
            raise
        return self._persist_review_decision(
            qa_id=qa_id, packet_artifact_id=packet_artifact.id,
            batch_id=packet.batch_id, decision=decision,
        )

    def _review_request(
        self, qa_id: str, packet_artifact_id: str, packet: Any,
        preflight: Mapping[str, Any],
    ) -> dict[str, Any]:
        return {
            "qa_run_id": qa_id,
            "packet_artifact_id": packet_artifact_id,
            "review_packet": packet.model_dump(mode="json"),
            "preflight": dict(preflight),
            "review_schema": BatchReview.model_json_schema(),
            "submission_contract": {
                "op": "submit_visual_review",
                "target": {"project_id": self.project_id, "scene_id": packet.scene_id},
                "params": {"qa_run_id": qa_id, "review": "<BatchReview object>"},
                "requested_by": {"kind": "agent", "id": "<harness agent id>"},
            },
            "instructions": (
                "Inspect the contact sheet and original artifact paths with the host harness, "
                "then submit one strict BatchReview. Do not call an external model API."
            ),
        }

    def submit_visual_review(self, operation: OperationEnvelope) -> dict[str, Any]:
        qa_id = str(self._required(operation.params, "qa_run_id"))
        qa_run = self.database.fetchone("SELECT * FROM qa_runs WHERE id=?", (qa_id,))
        if not qa_run:
            raise KeyError(f"unknown QA run {qa_id}")
        if qa_run["project_id"] != self.project_id:
            raise ConflictError("QA run belongs to another project")
        if qa_run["scene_id"] != operation.target.scene_id:
            raise ConflictError("QA run belongs to another scene")
        if qa_run["status"] != "awaiting_agent":
            raise ConflictError(f"QA run {qa_id} is {qa_run['status']}, not awaiting_agent")
        self.artifacts.verify(qa_run["packet_artifact_id"])
        packet_record = json.loads(
            self.artifacts.path_for(qa_run["packet_artifact_id"]).read_text(encoding="utf-8")
        )
        packet = packet_record.get("packet")
        if not isinstance(packet, Mapping):
            raise RuntimeError(f"QA packet artifact for {qa_id} is malformed")
        review = BatchReview.model_validate(self._required(operation.params, "review"))
        if review.batch_id != packet.get("batch_id"):
            raise ValueError(
                f"review batch_id {review.batch_id!r} does not match {packet.get('batch_id')!r}"
            )
        packet_versions = {
            str(shot["shot_id"]): set(shot.get("version_ids") or [])
            for shot in packet.get("shots", []) if isinstance(shot, Mapping)
        }
        required = {
            str(shot["shot_id"])
            for shot in packet.get("shots", [])
            if isinstance(shot, Mapping) and not shot.get("boundary_only", False)
        }
        reviewed: set[str] = set()
        for shot_review in review.shot_reviews:
            if shot_review.shot_id in reviewed:
                raise ValueError(f"duplicate review for {shot_review.shot_id}")
            if shot_review.shot_id not in packet_versions:
                raise ValueError(f"review references unknown shot {shot_review.shot_id}")
            if set(shot_review.version_ids) != packet_versions[shot_review.shot_id]:
                raise ConflictError(
                    f"review versions for {shot_review.shot_id} do not match persisted evidence"
                )
            if any(item.shot_id != shot_review.shot_id for item in shot_review.suggested_operations):
                raise ValueError("suggested operation targets a different shot")
            reviewed.add(shot_review.shot_id)
        missing = required - reviewed
        if missing:
            raise ValueError(f"review omitted required shots: {', '.join(sorted(missing))}")
        decision = DecisionResponse(
            review=review,
            provenance={
                "provider": "codex_harness",
                "api_calls": False,
                "requested_by": operation.requested_by.model_dump(mode="json"),
                "context_hash": packet.get("context_hash"),
                "schema_version": packet.get("schema_version", 1),
            },
            raw_response={"source": "host_harness_agent"},
        )
        return self._persist_review_decision(
            qa_id=qa_id, packet_artifact_id=qa_run["packet_artifact_id"],
            batch_id=str(packet["batch_id"]), decision=decision,
        )

    def _persist_review_decision(
        self, *, qa_id: str, packet_artifact_id: str, batch_id: str,
        decision: DecisionResponse,
    ) -> dict[str, Any]:
        stored_response = {
            "qa_run_id": qa_id, "review": decision.review.model_dump(mode="json"),
            "provenance": decision.provenance, "raw_response": decision.raw_response,
        }
        response_artifact = self.artifacts.add_json(
            stored_response, kind="qa_review_response", metadata={"batch_id": batch_id}
        )
        with self.database.transaction() as conn:
            updated = conn.execute(
                "UPDATE qa_runs SET status='succeeded',response_artifact_id=?,model=?,response_id=?,"
                "usage_json=?,verdict=?,updated_at=? WHERE id=? "
                "AND status IN ('running','awaiting_agent')",
                (
                    response_artifact.id, decision.provenance.get("model"),
                    decision.provenance.get("response_id"), json_text(decision.provenance.get("usage", {})),
                    decision.review.verdict, utc_now(), qa_id,
                ),
            )
            if updated.rowcount != 1:
                raise ConflictError(f"QA run {qa_id} is no longer accepting a decision")
            for shot_review in decision.review.shot_reviews:
                for finding in shot_review.findings:
                    conn.execute(
                        "INSERT INTO qa_findings(qa_run_id,shot_id,severity,code,finding_json) VALUES(?,?,?,?,?)",
                        (qa_id, shot_review.shot_id, finding.severity, finding.code, finding.model_dump_json()),
                    )
            for finding in decision.review.batch_findings:
                conn.execute(
                    "INSERT INTO qa_findings(qa_run_id,shot_id,severity,code,finding_json) VALUES(?,?,?,?,?)",
                    (qa_id, None, finding.severity, finding.code, finding.model_dump_json()),
                )
            conn.execute(
                "UPDATE budgets SET qa_passes=qa_passes+1,updated_at=? WHERE project_id=?",
                (utc_now(), self.project_id),
            )
            conn.execute(
                "INSERT OR IGNORE INTO artifact_edges(parent_artifact_id,child_artifact_id,relation,created_at) "
                "VALUES(?,?,?,?)",
                (packet_artifact_id, response_artifact.id, "review_response", utc_now()),
            )
            self.database.event(
                conn, self.project_id, "qa_completed", qa_id,
                {"batch_id": batch_id, "verdict": decision.review.verdict},
            )
        return stored_response

    def run_workflow(self, operation: OperationEnvelope | Mapping[str, Any]) -> OperationResult:
        from ..workflows.visual_qa import VisualQAWorkflow

        envelope = operation if isinstance(operation, OperationEnvelope) else OperationEnvelope.model_validate(operation)
        if not self.database.fetchone(
            "SELECT 1 FROM operations WHERE id=?", (str(envelope.operation_id),)
        ):
            return self.apply(envelope)
        result = VisualQAWorkflow(self).run(envelope)
        self._store_result(result)
        return result

    def _persist_new_operation(self, operation: OperationEnvelope, status: str) -> None:
        now = utc_now()
        with self.database.transaction() as conn:
            conn.execute(
                "INSERT INTO operations(id,project_id,op,envelope_json,status,created_at,updated_at) VALUES(?,?,?,?,?,?,?)",
                (
                    str(operation.operation_id), self.project_id, operation.op,
                    operation.model_dump_json(), status, now, now,
                ),
            )
            from ..production import operation_engine
            self.database.event(conn, self.project_id, "operation_requested", str(operation.operation_id), {
                "op": operation.op, "engine": operation.params.get("engine") or operation_engine(operation.op),
                "requested_by": operation.requested_by.model_dump(), "target": operation.target.model_dump(),
            })

    def _existing_result(self, operation_id: UUID) -> OperationResult | None:
        row = self.database.fetchone("SELECT * FROM operations WHERE id=?", (str(operation_id),))
        if not row:
            return None
        if row["result_json"]:
            return OperationResult.model_validate_json(row["result_json"])
        if row["job_id"]:
            job = self.jobs.get(row["job_id"])
            mapped = {
                "queued": "queued", "running": "running", "reconciling": "running",
                "succeeded": "succeeded", "failed": "failed", "uncertain": "running",
            }.get(job["status"], "failed")
            return OperationResult(
                operation_id=operation_id, status=mapped, job_id=row["job_id"],
                project_revision=int(self.database.project()["revision"]),
                outputs=[job["result"]] if job.get("result") else [],
                errors=[OperationError(
                    code=(job.get("error") or {}).get("code", "job_failed"),
                    message=(job.get("error") or {}).get("message", "job failed"),
                    details=job.get("error") or {},
                )] if mapped == "failed" else [],
            )
        return OperationResult(
            operation_id=operation_id, status=row["status"], job_id=row["job_id"],
            project_revision=int(self.database.project()["revision"]),
        )

    def _store_result(self, result: OperationResult) -> None:
        from ..production import operation_engine
        with self.database.transaction() as conn:
            previous = conn.execute("SELECT result_json,envelope_json FROM operations WHERE id=?", (str(result.operation_id),)).fetchone()
            if previous and previous["result_json"] != result.model_dump_json():
                envelope = json_value(previous["envelope_json"], {})
                self.database.event(conn, self.project_id, "operation_result", str(result.operation_id), {
                    "op": envelope.get("op"), "engine": envelope.get("params", {}).get("engine") or operation_engine(envelope.get("op")),
                    "requested_by": envelope.get("requested_by"), "result": result.model_dump(mode="json"),
                })
            conn.execute(
                "UPDATE operations SET status=?,job_id=COALESCE(?,job_id),result_json=?,updated_at=? WHERE id=?",
                (
                    result.status, result.job_id, result.model_dump_json(), utc_now(),
                    str(result.operation_id),
                ),
            )

    def _succeed(
        self, operation: OperationEnvelope, outputs: list[dict[str, Any]], *,
        revision: int | None = None, warnings: Iterable[str] = (),
    ) -> OperationResult:
        result = OperationResult(
            operation_id=operation.operation_id, status="succeeded",
            project_revision=revision if revision is not None else int(self.database.project()["revision"]),
            outputs=outputs, warnings=list(warnings),
        )
        self._store_result(result)
        return result

    def _store_job_operation_result(
        self, operation_id: str, job_id: str, output: Mapping[str, Any],
        provenance: Mapping[str, Any],
    ) -> None:
        self._store_result(OperationResult(
            operation_id=UUID(operation_id), status="succeeded", job_id=job_id,
            project_revision=int(self.database.project()["revision"]), outputs=[dict(output)],
            provenance=dict(provenance),
        ))

    def _unpersisted_error(
        self, operation: OperationEnvelope, status: str, code: str, message: str,
    ) -> OperationResult:
        return OperationResult(
            operation_id=operation.operation_id, status=status,
            project_revision=int(self.database.project()["revision"]),
            errors=[OperationError(code=code, message=message)],
        )

    @staticmethod
    def _required(mapping: Mapping[str, Any], key: str) -> Any:
        value = mapping.get(key)
        if value is None or value == "":
            raise ValueError(f"params.{key} is required")
        return value

    def close(self) -> None:
        self.database.close()

    def __exit__(self, *_: Any) -> None:
        self.close()
