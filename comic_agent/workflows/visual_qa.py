from __future__ import annotations

import hashlib
import time
from contextlib import contextmanager
from typing import Any, Iterable, Mapping, TYPE_CHECKING
from uuid import NAMESPACE_URL, UUID, uuid5

from ..adapters.base import ReviewRequired
from ..core.db import json_text, json_value, utc_now
from ..qa import ShotBatch
from ..schemas import (
    BatchReview,
    Constraints,
    OperationEnvelope,
    OperationError,
    OperationResult,
    ProjectBudget,
    RequestedBy,
    Target,
)

if TYPE_CHECKING:
    from ..core.engine import Engine


ALLOWED_SUGGESTIONS = {"rewrite_shot", "rewrite_prompt", "regenerate_panel"}
RESUMABLE = {"agent_review_required", "worker_required", "worker_unavailable"}
GENERATION_PARAM_KEYS = {
    "adapter", "adapter_version", "mode", "model", "creativity", "denoise", "latent_hires",
    "aspect_ratio", "execute_jobs", "steps", "cfg", "sampler_name", "scheduler",
    "weight_dtype", "clip_device", "text_encoder", "vae", "lora_name", "lora_strength",
    "ref_boost", "ref_boost_a", "grounding_px", "fit_mode",
}


class WorkflowNeedsHuman(RuntimeError):
    def __init__(self, code: str, message: str, details: Mapping[str, Any] | None = None):
        super().__init__(message)
        self.code = code
        self.details = dict(details or {})


class VisualQAWorkflow:
    """Bounded generation, visual review, targeted variants, and approval."""

    def __init__(self, engine: "Engine"):
        self.engine = engine

    def run(self, operation: OperationEnvelope) -> OperationResult:
        if operation.op != "run_visual_qa_workflow":
            raise ValueError("VisualQAWorkflow requires run_visual_qa_workflow")
        from ..production import project_script, stage_enabled
        script = project_script(self.engine)
        if not stage_enabled(script, "qa") or not stage_enabled(script, "image"):
            return self._needs_human(operation, "engine_disabled", "the script disables image generation or QA")
        configs = script.get("production", {}).get("engines", {})
        image_defaults = {key: value for key, value in configs.get("image", {}).items() if key in GENERATION_PARAM_KEYS}
        qa_budget = configs.get("qa", {}).get("budget", {})
        supplied_budget = operation.params.get("budget", {})
        if not isinstance(qa_budget, Mapping) or not isinstance(supplied_budget, Mapping):
            raise ValueError("QA budgets must be objects")
        operation = operation.model_copy(deep=True)
        operation.params = {**image_defaults, **operation.params, "budget": {**qa_budget, **supplied_budget}}
        scene_rows = (
            [self.engine.database.fetchone("SELECT * FROM scenes WHERE id=?", (operation.target.scene_id,))]
            if operation.target.scene_id
            else self.engine.database.fetchall("SELECT * FROM scenes ORDER BY ordinal")
        )
        scenes = [row for row in scene_rows if row]
        if not scenes:
            return self._needs_human(operation, "no_scenes", "the project has no target scenes")
        limits = self._budget(operation)
        completed: list[dict[str, Any]] = []
        try:
            for scene in scenes:
                completed.append(self._run_scene(operation, scene, limits))
        except WorkflowNeedsHuman as exc:
            if exc.code not in RESUMABLE:
                self._pause_active(operation, exc)
            details = {**exc.details, "completed_scenes": completed}
            if exc.code in RESUMABLE:
                details["resume_operation"] = operation.model_dump(mode="json")
            return self._needs_human(operation, exc.code, str(exc), details)
        return OperationResult(
            operation_id=operation.operation_id,
            status="succeeded",
            project_revision=int(self.engine.database.project()["revision"]),
            outputs=completed,
            provenance={"workflow": "visual_qa_v1", "budget": limits.model_dump(mode="json")},
        )

    def _run_scene(
        self,
        operation: OperationEnvelope,
        scene: Any,
        limits: ProjectBudget,
    ) -> dict[str, Any]:
        run_id = "wf_" + hashlib.sha256(
            f"{operation.operation_id}:{scene['id']}".encode()
        ).hexdigest()[:24]
        state = self._load_or_create(run_id, operation, scene["id"], limits)
        if state.get("status") == "succeeded":
            return state["result"]
        if state.get("status") == "needs_human":
            raise WorkflowNeedsHuman(
                state.get("error", {}).get("code", "workflow_paused"),
                state.get("error", {}).get("message", "workflow is paused for human review"),
                state.get("error", {}).get("details", {}),
            )
        self.run_id, self.state, self.limits = run_id, state, limits
        execute_jobs = bool(operation.params.get("execute_jobs", True))
        adapter_name = operation.constraints.adapter or str(operation.params.get("adapter", "comfy_krea"))
        if adapter_name not in self.engine.generation_adapters:
            raise self._pause(
                run_id, state, "adapter_unavailable", f"generation adapter {adapter_name} is unavailable"
            )

        if state["phase"] == "generation":
            pending = []
            for shot in self.engine.database.fetchall(
                "SELECT * FROM shots WHERE scene_id=? ORDER BY ordinal", (scene["id"],)
            ):
                if not shot["working_image_version_id"]:
                    try:
                        self._generate(operation, run_id, scene["id"], shot["id"], "generate_panel", 0,
                                       execute_jobs=execute_jobs, adapter_name=adapter_name)
                    except WorkflowNeedsHuman as exc:
                        if exc.code not in {"worker_required", "worker_unavailable"}:
                            raise
                        pending.append(exc.details)
            if pending:
                raise WorkflowNeedsHuman("worker_required", "generation jobs await workers", {"jobs": pending})
            state["phase"] = "review"
            self._save(run_id, state)

        while True:
            if state["phase"] == "review":
                pass_number = int(state.get("pass", 0)) + 1
                if pass_number > limits.max_batch_passes:
                    raise self._pause(run_id, state, "batch_pass_budget_exhausted", "QA pass budget exhausted")
                failing, suggestions, review_ids, signature = self._review_scene(scene["id"], pass_number)
                state["pass"] = pass_number
                state.setdefault("qa_run_ids", []).extend(review_ids)
                if not failing:
                    approved, revision = self.engine.artifacts.approve_scene(
                        project_id=self.engine.project_id, scene_id=scene["id"]
                    )
                    result = {
                        "scene_id": scene["id"], "status": "approved",
                        "approved_version_ids": approved, "qa_run_ids": state["qa_run_ids"],
                        "generated_variants": int(state.get("generated_variants", 0)),
                        "passes": pass_number, "project_revision": revision,
                        "stage_usage": state.get("stage_usage", {}),
                        "handoff": {"stage": "animation", "mode": "human_orchestrator",
                                    "requires_human_review": True, "automatic_execution": False},
                    }
                    state.update(status="succeeded", phase="complete", result=result)
                    self._save(run_id, state)
                    return result
                if state.get("last_failure_signature") == signature:
                    raise self._pause(run_id, state, "repeated_unresolved_findings",
                                      "the same blocking findings remained after targeted revision")
                if pass_number >= limits.max_batch_passes:
                    raise self._pause(run_id, state, "batch_pass_budget_exhausted", "QA pass budget exhausted")
                if int(state.get("round", 0)) >= limits.max_regeneration_rounds:
                    raise self._pause(run_id, state, "regeneration_budget_exhausted", "regeneration rounds exhausted")
                state.update(phase="revision", round=int(state.get("round", 0)) + 1,
                             last_failure_signature=signature, failing=sorted(failing), suggestions=suggestions,
                             candidates={})
                self._save(run_id, state)

            if state["phase"] == "revision":
                self._apply_suggestions(operation, scene["id"], set(state["failing"]),
                                        state["suggestions"], adapter_name)
                state["phase"] = "variants"
                self._save(run_id, state)

            if state["phase"] == "variants":
                pending = []
                for shot_id in sorted(state["failing"], key=self._shot_ordinal):
                    candidates = state["candidates"].setdefault(shot_id, [self.engine.database.fetchone(
                        "SELECT working_image_version_id FROM shots WHERE id=?", (shot_id,)
                    )["working_image_version_id"]])
                    # Fixed slots preserve variant identity when workers finish out of order.
                    while len(candidates) < limits.variants_per_failed_shot + 1:
                        candidates.append(None)
                    self._save(run_id, state)
                    for index in range(limits.variants_per_failed_shot):
                        if candidates[index + 1] is not None:
                            continue
                        key = f"{state['round']}:{shot_id}:{index}"
                        reserved = state.setdefault("reserved_variants", [])
                        if key not in reserved:
                            if len(reserved) >= limits.max_generated_variants:
                                raise self._pause(run_id, state, "variant_budget_exhausted", "variant budget exhausted")
                            reserved.append(key)
                            self._save(run_id, state)
                        try:
                            version = self._generate(
                                operation, run_id, scene["id"], shot_id, "generate_variant",
                                (state["round"] - 1) * limits.variants_per_failed_shot + index,
                                execute_jobs=execute_jobs, adapter_name=adapter_name,
                            )
                        except WorkflowNeedsHuman as exc:
                            if exc.code not in {"worker_required", "worker_unavailable"}:
                                raise
                            pending.append(exc.details)
                            continue
                        candidates[index + 1] = version
                        state["generated_variants"] = int(state.get("generated_variants", 0)) + 1
                        with self.engine.database.transaction() as conn:
                            conn.execute("UPDATE budgets SET generated_variants=generated_variants+1,updated_at=? WHERE project_id=?",
                                         (utc_now(), self.engine.project_id))
                            conn.execute("UPDATE workflow_runs SET state_json=?,updated_at=? WHERE id=?",
                                         (json_text(state), utc_now(), run_id))
                if pending:
                    raise WorkflowNeedsHuman("worker_required", "variant jobs await workers", {"jobs": pending})
                state["phase"] = "comparison"
                self._save(run_id, state)

            if state["phase"] == "comparison":
                self._compare_and_select(scene["id"], state["pass"], state["candidates"], limits.comparison_chunk_size)
                state["phase"] = "review"
                self._save(run_id, state)

    @contextmanager
    def _stage(self, stage: str, key: str):
        usage = self.state.setdefault("stage_usage", {}).setdefault(stage, {"tasks": [], "seconds": 0.0})
        budget = self.limits.stages.get(stage)
        if key not in usage["tasks"]:
            if budget and (len(usage["tasks"]) >= budget.max_tasks or usage["seconds"] >= budget.max_seconds):
                raise WorkflowNeedsHuman("stage_budget_exhausted", f"{stage} exhausted its task/time budget",
                                         {"stage": stage, "usage": usage, "budget": budget.model_dump()})
            usage["tasks"].append(key)
            self._save(self.run_id, self.state)
        started = time.monotonic()
        try:
            yield
        finally:
            usage["seconds"] += time.monotonic() - started
            self._save(self.run_id, self.state)

    def _record_review(self, packet: Any, preflight: Any, batch_index: int, stage: str):
        try:
            with self._stage(stage, f"{packet.batch_id}:{packet.context_hash}"):
                return self.engine.record_review(packet, preflight=preflight, batch_index=batch_index, stage=stage)
        except ReviewRequired as exc:
            raise WorkflowNeedsHuman("agent_review_required", "a harness must inspect the visual evidence", exc.request) from exc
        except WorkflowNeedsHuman:
            raise
        except Exception as exc:
            raise WorkflowNeedsHuman("harness_unresolved", f"{stage} harness failed: {type(exc).__name__}: {exc}") from exc

    def _review_scene(
        self, scene_id: str, pass_number: int
    ) -> tuple[set[str], dict[str, list[dict[str, Any]]], list[str], str]:
        failing: set[str] = set()
        suggestions: dict[str, list[dict[str, Any]]] = {}
        qa_ids: list[str] = []
        signature_parts: list[str] = []
        for batch in self.engine.reviews.scene_batches(scene_id):
            packet, preflight = self.engine.reviews.build_packet(
                project_id=self.engine.project_id,
                scene_id=scene_id,
                batch=batch,
                pass_number=pass_number,
            )
            bad_evidence = [version_id for version_id, metrics in preflight.items() if not metrics.get("ok")]
            if bad_evidence:
                raise WorkflowNeedsHuman(
                    "required_evidence_unavailable",
                    "one or more working images failed deterministic preflight",
                    {"version_ids": bad_evidence},
                )
            response = self._record_review(packet, preflight, batch.index, "qa")
            qa_ids.append(response["qa_run_id"])
            review = BatchReview.model_validate(response["review"])
            by_shot = self._validate_review(review, packet, set(batch.shot_ids))
            if review.verdict == "NEEDS_HUMAN":
                raise WorkflowNeedsHuman(
                    "provider_needs_human", review.summary or "the decision provider requested human review",
                    {"qa_run_id": response["qa_run_id"]},
                )
            blocking_batch = [
                finding for finding in review.batch_findings
                if finding.severity in {"critical", "major"}
            ]
            for shot_id in batch.shot_ids:
                shot_review = by_shot[shot_id]
                blocking = [
                    finding for finding in shot_review.findings
                    if finding.severity in {"critical", "major"}
                ]
                if shot_review.verdict == "NEEDS_HUMAN":
                    raise WorkflowNeedsHuman(
                        "provider_needs_human", f"shot {shot_id} requires human review",
                        {"qa_run_id": response["qa_run_id"], "shot_id": shot_id},
                    )
                if shot_review.verdict == "REVISE" or blocking:
                    failing.add(shot_id)
                    suggestions.setdefault(shot_id, []).extend(
                        suggestion.model_dump(mode="json")
                        for suggestion in shot_review.suggested_operations
                    )
                    signature_parts.extend(
                        f"{shot_id}:{finding.code}:{finding.severity}" for finding in blocking
                    )
                    if not blocking:
                        signature_parts.append(f"{shot_id}:verdict:major")
            if "revision" in self.engine.stage_providers and any(shot_id in failing for shot_id in batch.shot_ids):
                revision_packet = packet.model_copy(deep=True)
                revision_packet.context.append({"kind": "qa_findings", "review": review.model_dump(mode="json")})
                revision_packet.context_hash = hashlib.sha256(
                    json_text({"evidence": packet.context_hash, "review": review.model_dump(mode="json")}).encode()
                ).hexdigest()
                revised = self._record_review(revision_packet, preflight, batch.index, "revision")
                qa_ids.append(revised["qa_run_id"])
                revision_review = BatchReview.model_validate(revised["review"])
                revisions = self._validate_review(revision_review, revision_packet, set(batch.shot_ids))
                if revision_review.verdict == "NEEDS_HUMAN" or any(item.verdict == "NEEDS_HUMAN" for item in revisions.values()):
                    raise WorkflowNeedsHuman("revision_needs_human", "revision harness requested human review")
                for shot_id in set(batch.shot_ids) & failing:
                    suggestions[shot_id] = [item.model_dump(mode="json") for item in revisions[shot_id].suggested_operations]
            targeted_in_batch = any(shot_id in failing for shot_id in batch.shot_ids)
            if (
                (blocking_batch or review.verdict == "REVISE")
                and not targeted_in_batch
            ):
                raise WorkflowNeedsHuman(
                    "untargeted_batch_finding",
                    "batch continuity failed without a targetable shot revision",
                    {"qa_run_id": response["qa_run_id"]},
                )
            signature_parts.extend(
                f"batch:{finding.code}:{finding.severity}" for finding in blocking_batch
            )
        signature = hashlib.sha256("|".join(sorted(signature_parts)).encode()).hexdigest()
        return failing, suggestions, qa_ids, signature

    def _validate_review(
        self, review: BatchReview, packet: Any, required_shots: set[str]
    ) -> dict[str, Any]:
        if review.batch_id != packet.batch_id:
            raise WorkflowNeedsHuman("stale_provider_output", "review batch does not match evidence")
        packet_versions = {shot.shot_id: set(shot.version_ids) for shot in packet.shots}
        by_shot: dict[str, Any] = {}
        for shot_review in review.shot_reviews:
            if shot_review.shot_id in by_shot:
                raise WorkflowNeedsHuman(
                    "invalid_provider_output", f"duplicate review for {shot_review.shot_id}"
                )
            if shot_review.shot_id not in packet_versions:
                raise WorkflowNeedsHuman(
                    "stale_provider_output", f"review references unknown shot {shot_review.shot_id}"
                )
            if set(shot_review.version_ids) != packet_versions[shot_review.shot_id]:
                raise WorkflowNeedsHuman(
                    "stale_provider_output",
                    f"review versions for {shot_review.shot_id} do not match current evidence",
                )
            for suggested in shot_review.suggested_operations:
                if suggested.op not in ALLOWED_SUGGESTIONS or suggested.shot_id != shot_review.shot_id:
                    raise WorkflowNeedsHuman(
                        "invalid_suggested_operation", "provider suggested an out-of-scope operation"
                    )
            by_shot[shot_review.shot_id] = shot_review
        missing = required_shots - set(by_shot)
        if missing:
            raise WorkflowNeedsHuman(
                "incomplete_provider_output", "provider omitted required shot decisions",
                {"shot_ids": sorted(missing)},
            )
        return by_shot

    def _apply_suggestions(
        self, parent: OperationEnvelope, scene_id: str, failing: set[str],
        suggestions: Mapping[str, list[dict[str, Any]]], adapter_name: str,
    ) -> None:
        adapter = self.engine.generation_adapters[adapter_name]
        if "regenerate_panel" not in adapter.capabilities():
            raise WorkflowNeedsHuman(
                "adapter_capability_missing", f"adapter {adapter_name} cannot regenerate failed panels"
            )
        for shot_id in sorted(failing, key=self._shot_ordinal):
            rewrites = [
                choice for choice in suggestions.get(shot_id, [])
                if choice["op"] in {"rewrite_shot", "rewrite_prompt"}
            ]
            if not rewrites:
                continue
            suggestion = rewrites[0]
            params = suggestion.get("params") or {}
            if suggestion["op"] == "rewrite_prompt":
                if not isinstance(params.get("prompt"), str) or not params["prompt"].strip():
                    raise WorkflowNeedsHuman(
                        "invalid_suggested_operation",
                        f"rewrite_prompt suggestion for {shot_id} lacks params.prompt",
                    )
            elif not isinstance(params.get("changes"), Mapping) or not params["changes"]:
                raise WorkflowNeedsHuman(
                    "invalid_suggested_operation",
                    f"rewrite_shot suggestion for {shot_id} lacks params.changes",
                )
            current = self.engine.database.fetchone(
                "SELECT working_image_version_id FROM shots WHERE id=?", (shot_id,)
            )["working_image_version_id"]
            child = self._child_operation(
                parent, name=f"suggestion:{scene_id}:{shot_id}:{suggestion['op']}:{canonical_params(params)}",
                op=suggestion["op"], scene_id=scene_id, shot_id=shot_id, params=dict(params),
                expected_working=current, adapter_name=adapter_name,
            )
            with self._stage("revision", str(child.operation_id)):
                result = self.engine.apply(child)
            if result.status != "succeeded":
                raise WorkflowNeedsHuman(
                    "suggested_operation_failed", f"validated {suggestion['op']} failed for {shot_id}",
                    {"result": result.model_dump(mode="json")},
                )

    def _generate(
        self, parent: OperationEnvelope, run_id: str, scene_id: str, shot_id: str,
        op: str, variant_index: int, *, execute_jobs: bool, adapter_name: str,
    ) -> str:
        params = {
            key: value for key, value in parent.params.items()
            if key in GENERATION_PARAM_KEYS and key != "execute_jobs"
        }
        if op == "generate_variant":
            params.update(variant_index=variant_index, make_working=False)
        child = self._child_operation(
            parent, name=f"generation:{run_id}:{shot_id}:{op}:{variant_index}",
            op=op, scene_id=scene_id, shot_id=shot_id, params=params,
            expected_working=None, adapter_name=adapter_name,
        )
        with self._stage("generation", str(child.operation_id)):
            return self._execute_generation(child, shot_id, execute_jobs, adapter_name)

    def _execute_generation(self, child, shot_id, execute_jobs, adapter_name):
        result = self.engine.apply(child)
        if result.status == "succeeded" and result.outputs:
            return str(result.outputs[0]["version_id"])
        if result.status != "queued" or not result.job_id:
            raise WorkflowNeedsHuman(
                "generation_not_queued", f"generation could not start for {shot_id}",
                {"result": result.model_dump(mode="json")},
            )
        if not execute_jobs:
            raise WorkflowNeedsHuman(
                "worker_required", f"job {result.job_id} is queued and requires a compatible worker",
                {"job_id": result.job_id},
            )
        job_id = result.job_id
        while True:
            job = self.engine.jobs.get(job_id)
            if job["status"] == "succeeded":
                return str((job["result"] or {})["version_id"])
            if job["status"] in {"failed", "uncertain", "cancelled"}:
                raise WorkflowNeedsHuman(
                    "generation_failed", f"generation failed for {shot_id}",
                    {"job_id": job_id, "error": job.get("error")},
                )
            if job["status"] == "reconciling":
                reconciled = self.engine.reconcile_job(job_id)
                if reconciled["status"] == "reconciling":
                    raise WorkflowNeedsHuman(
                        "generation_uncertain", f"job {job_id} remains uncertain and was not resubmitted",
                        {"job_id": job_id},
                    )
                continue
            if self.engine.run_worker_once(adapters=[adapter_name]) is None:
                raise WorkflowNeedsHuman(
                    "worker_unavailable", f"no worker could claim generation job {job_id}",
                    {"job_id": job_id},
                )

    def _compare_and_select(
        self, scene_id: str, pass_number: int, candidates: Mapping[str, list[str]], chunk_size: int,
    ) -> None:
        ordered = sorted(candidates, key=self._shot_ordinal)
        for offset in range(0, len(ordered), chunk_size):
            chunk = ordered[offset:offset + chunk_size]
            batch = ShotBatch(index=1000 + offset // chunk_size, shot_ids=tuple(chunk))
            packet, preflight = self.engine.reviews.build_packet(
                project_id=self.engine.project_id, scene_id=scene_id, batch=batch,
                pass_number=pass_number,
                candidates={shot_id: candidates[shot_id] for shot_id in chunk},
                rubric=[
                    "compare each candidate against the shot specification",
                    "prefer identity and scene continuity over novelty",
                    "recommend exactly one supplied version per shot",
                    "reject technical defects and unwanted text or watermarks",
                ],
            )
            bad = [version_id for version_id, value in preflight.items() if not value.get("ok")]
            if bad:
                raise WorkflowNeedsHuman(
                    "required_evidence_unavailable", "candidate comparison evidence failed preflight",
                    {"version_ids": bad},
                )
            response = self._record_review(packet, preflight, batch.index, "comparison")
            if response["qa_run_id"] not in self.state["qa_run_ids"]:
                self.state["qa_run_ids"].append(response["qa_run_id"])
                self._save(self.run_id, self.state)
            review = BatchReview.model_validate(response["review"])
            by_shot = self._validate_review(review, packet, set(chunk))
            if review.verdict == "NEEDS_HUMAN":
                raise WorkflowNeedsHuman(
                    "comparison_needs_human", "candidate comparison requested human review",
                    {"qa_run_id": response["qa_run_id"]},
                )
            for shot_id in chunk:
                if by_shot[shot_id].verdict == "NEEDS_HUMAN":
                    raise WorkflowNeedsHuman("comparison_needs_human", f"shot {shot_id} requires human review")
                selected = by_shot[shot_id].recommended_version_id
                if not selected:
                    raise WorkflowNeedsHuman(
                        "comparison_missing_selection",
                        f"candidate comparison did not recommend a version for {shot_id}",
                    )
                current = self.engine.database.fetchone(
                    "SELECT working_image_version_id FROM shots WHERE id=?", (shot_id,)
                )["working_image_version_id"]
                if selected != current:
                    self.engine.artifacts.select_working(
                        project_id=self.engine.project_id, shot_id=shot_id,
                        version_id=selected, expected_current=current,
                    )

    def _child_operation(
        self, parent: OperationEnvelope, *, name: str, op: str, scene_id: str,
        shot_id: str, params: dict[str, Any], expected_working: str | None,
        adapter_name: str,
    ) -> OperationEnvelope:
        return OperationEnvelope(
            operation_id=uuid5(NAMESPACE_URL, f"comic-agent:{parent.operation_id}:{name}"),
            op=op,
            target=Target(project_id=self.engine.project_id, scene_id=scene_id, shot_id=shot_id),
            params=params,
            context_refs=parent.context_refs,
            constraints=Constraints(
                expected_working_version=expected_working,
                allow_billable=parent.constraints.allow_billable,
                adapter=adapter_name,
                max_attempts=parent.constraints.max_attempts,
            ),
            inputs=parent.inputs,
            expected_outputs=["panel_image"] if op.startswith("generate") else [],
            requested_by=RequestedBy(kind="system", id=f"workflow:{parent.operation_id}"),
        )

    def _budget(self, operation: OperationEnvelope) -> ProjectBudget:
        row = self.engine.database.fetchone(
            "SELECT * FROM budgets WHERE project_id=?", (self.engine.project_id,)
        )
        base = {
            "max_regeneration_rounds": row["max_regeneration_rounds"],
            "variants_per_failed_shot": row["variants_per_failed_shot"],
            "max_generated_variants": row["max_generated_variants"],
            "max_batch_passes": row["max_batch_passes"],
            "comparison_chunk_size": row["comparison_chunk_size"],
        }
        override = operation.params.get("budget") or {}
        if not isinstance(override, Mapping):
            raise ValueError("params.budget must be an object")
        return ProjectBudget.model_validate({**base, **dict(override)})

    def _load_or_create(
        self, run_id: str, operation: OperationEnvelope, scene_id: str, limits: ProjectBudget,
    ) -> dict[str, Any]:
        existing = self.engine.database.fetchone("SELECT * FROM workflow_runs WHERE id=?", (run_id,))
        if existing:
            state = json_value(existing["state_json"], {})
            if state.get("state_version", 1) < 2 and state.get("status") != "succeeded" and int(state.get("round", 0)):
                raise WorkflowNeedsHuman(
                    "legacy_checkpoint_requires_review",
                    "this older checkpoint lacks candidate slots; inspect existing candidates and start a new operation",
                    {"run_id": run_id},
                )
            state["state_version"] = 2
            return state
        state = {
            "state_version": 2,
            "status": "running", "phase": "generation", "round": 0, "pass": 0,
            "generated_variants": 0, "qa_run_ids": [],
        }
        now = utc_now()
        with self.engine.database.transaction() as conn:
            conn.execute(
                "INSERT INTO workflow_runs(id,project_id,operation_id,scene_id,status,state_json,"
                "budget_json,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?,?)",
                (
                    run_id, self.engine.project_id, str(operation.operation_id), scene_id, "running",
                    json_text(state), limits.model_dump_json(), now, now,
                ),
            )
            conn.execute(
                "UPDATE operations SET status='running',updated_at=? WHERE id=?",
                (now, str(operation.operation_id)),
            )
        return state

    def _save(
        self, run_id: str, state: Mapping[str, Any], *, status: str | None = None,
        round_number: int | None = None, pass_number: int | None = None,
    ) -> None:
        with self.engine.database.transaction() as conn:
            conn.execute(
                "UPDATE workflow_runs SET status=?,round_number=?,pass_number=?,state_json=?,updated_at=? "
                "WHERE id=?",
                (
                    status or state.get("status", "running"),
                    int(state.get("round", 0) if round_number is None else round_number),
                    int(state.get("pass", 0) if pass_number is None else pass_number),
                    json_text(dict(state)), utc_now(), run_id,
                ),
            )

    def _pause(
        self, run_id: str, state: dict[str, Any], code: str, message: str,
        details: Mapping[str, Any] | None = None,
    ) -> WorkflowNeedsHuman:
        state.update(
            status="needs_human", phase="paused",
            error={"code": code, "message": message, "details": dict(details or {})},
        )
        self._save(run_id, state, status="needs_human")
        return WorkflowNeedsHuman(code, message, details)

    def _needs_human(
        self, operation: OperationEnvelope, code: str, message: str,
        details: Mapping[str, Any] | None = None,
    ) -> OperationResult:
        return OperationResult(
            operation_id=operation.operation_id, status="needs_human",
            project_revision=int(self.engine.database.project()["revision"]),
            outputs=[dict(details or {})] if details else [],
            errors=[OperationError(code=code, message=message, details=dict(details or {}))],
        )

    def _shot_ordinal(self, shot_id: str) -> tuple[int, str]:
        row = self.engine.database.fetchone("SELECT ordinal FROM shots WHERE id=?", (shot_id,))
        return (int(row["ordinal"]) if row else 2**31, shot_id)

    def _pause_active(self, operation: OperationEnvelope, error: WorkflowNeedsHuman) -> None:
        rows = self.engine.database.fetchall(
            "SELECT * FROM workflow_runs WHERE operation_id=? AND status='running'",
            (str(operation.operation_id),),
        )
        for row in rows:
            state = json_value(row["state_json"], {})
            state.update(
                status="needs_human", phase="paused",
                error={"code": error.code, "message": str(error), "details": error.details},
            )
            self._save(row["id"], state, status="needs_human")


def canonical_params(value: Mapping[str, Any]) -> str:
    import json
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()[:16]
