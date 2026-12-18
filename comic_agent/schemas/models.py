from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


OperationName = Literal[
    "import_legacy_project",
    "register_context",
    "generate_panel",
    "generate_variant",
    "inspect_batch",
    "submit_visual_review",
    "rewrite_shot",
    "rewrite_prompt",
    "regenerate_panel",
    "select_working_version",
    "approve_batch",
    "run_visual_qa_workflow",
    "run_production_engine",
]
OperationStatus = Literal[
    "planned", "queued", "running", "succeeded", "failed", "conflict", "needs_human"
]
JobStatus = Literal[
    "queued", "running", "reconciling", "succeeded", "failed", "uncertain", "cancelled"
]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=False)


class Target(StrictModel):
    project_id: str
    scene_id: str | None = None
    shot_id: str | None = None


class RequestedBy(StrictModel):
    kind: Literal["agent", "human", "system", "compat"] = "agent"
    id: str = "anonymous"


class Constraints(StrictModel):
    expected_project_revision: int | None = Field(default=None, ge=0)
    expected_working_version: str | None = None
    allow_billable: bool = False
    adapter: str | None = None
    max_attempts: int = Field(default=3, ge=1, le=20)


class OperationEnvelope(StrictModel):
    schema_version: Literal[1] = 1
    operation_id: UUID = Field(default_factory=uuid4)
    op: OperationName
    target: Target
    params: dict[str, Any] = Field(default_factory=dict)
    context_refs: list[str] = Field(default_factory=list)
    constraints: Constraints = Field(default_factory=Constraints)
    inputs: list[str] = Field(default_factory=list)
    expected_outputs: list[str] = Field(default_factory=list)
    dry_run: bool = False
    requested_by: RequestedBy = Field(default_factory=RequestedBy)

    @model_validator(mode="after")
    def require_scope(self) -> "OperationEnvelope":
        shot_ops = {
            "generate_panel", "generate_variant", "rewrite_shot", "rewrite_prompt",
            "regenerate_panel", "select_working_version",
        }
        scene_ops = {"inspect_batch", "submit_visual_review", "approve_batch"}
        if self.op in shot_ops and not self.target.shot_id:
            raise ValueError(f"{self.op} requires target.shot_id")
        if self.op in scene_ops and not self.target.scene_id:
            raise ValueError(f"{self.op} requires target.scene_id")
        return self


class OperationError(StrictModel):
    code: str
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


class OperationResult(StrictModel):
    operation_id: UUID
    status: OperationStatus
    job_id: str | None = None
    project_revision: int | None = None
    outputs: list[dict[str, Any]] = Field(default_factory=list)
    provenance: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    errors: list[OperationError] = Field(default_factory=list)


class ArtifactRecord(StrictModel):
    id: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    kind: str
    media_type: str
    size: int = Field(ge=0)
    relative_path: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: str = Field(default_factory=utc_now)


class ContextResource(StrictModel):
    id: str
    project_id: str
    kind: Literal["prose", "identity", "direction", "legacy", "reference"]
    scope_type: Literal["project", "scene", "shot"] = "project"
    scope_id: str | None = None
    artifact_id: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class JobEnvelope(StrictModel):
    id: str
    project_id: str
    operation_id: UUID
    primitive: str
    adapter: str
    payload: dict[str, Any]
    input_hashes: list[str] = Field(default_factory=list)
    max_attempts: int = Field(default=3, ge=1, le=20)
    status: JobStatus = "queued"
    attempt: int = Field(default=0, ge=0)


class AdapterResult(StrictModel):
    status: Literal["succeeded", "failed", "uncertain", "needs_human"]
    artifacts: list[dict[str, Any]] = Field(default_factory=list)
    remote_id: str | None = None
    provenance: dict[str, Any] = Field(default_factory=dict)
    error: OperationError | None = None


class StageBudget(StrictModel):
    max_tasks: int = Field(default=1000, ge=0, le=10000)
    max_seconds: float = Field(default=3600, gt=0, allow_inf_nan=False)


class ProjectBudget(StrictModel):
    stages: dict[Literal["generation", "revision", "qa", "comparison"], StageBudget] = Field(default_factory=dict)
    max_regeneration_rounds: int = Field(default=2, ge=0, le=20)
    variants_per_failed_shot: int = Field(default=2, ge=1, le=8)
    max_generated_variants: int = Field(default=24, ge=0, le=1000)
    max_batch_passes: int = Field(default=3, ge=1, le=20)
    comparison_chunk_size: int = Field(default=4, ge=1, le=12)


class Finding(StrictModel):
    code: str
    severity: Literal["critical", "major", "minor"]
    message: str
    evidence: str = ""
    criterion: Literal[
        "technical_integrity", "prompt_adherence", "identity", "continuity",
        "composition", "camera_intent", "unwanted_text", "other",
    ] = "other"


class SuggestedOperation(StrictModel):
    op: Literal["rewrite_shot", "rewrite_prompt", "regenerate_panel"]
    shot_id: str
    params: dict[str, Any] = Field(default_factory=dict)


class ShotReview(StrictModel):
    shot_id: str
    version_ids: list[str] = Field(min_length=1)
    verdict: Literal["PASS", "REVISE", "NEEDS_HUMAN"]
    findings: list[Finding] = Field(default_factory=list)
    recommended_version_id: str | None = None
    suggested_operations: list[SuggestedOperation] = Field(default_factory=list)

    @model_validator(mode="after")
    def recommendation_is_a_candidate(self) -> "ShotReview":
        if self.recommended_version_id and self.recommended_version_id not in self.version_ids:
            raise ValueError("recommended_version_id must be one of version_ids")
        return self


class BatchReview(StrictModel):
    batch_id: str
    verdict: Literal["PASS", "REVISE", "NEEDS_HUMAN"]
    shot_reviews: list[ShotReview]
    batch_findings: list[Finding] = Field(default_factory=list)
    summary: str = ""


class ReviewShot(StrictModel):
    shot_id: str
    legacy_id: str
    ordinal: int = Field(ge=0)
    spec: dict[str, Any]
    version_ids: list[str]
    artifact_paths: list[str]
    boundary_only: bool = False


class ReviewPacket(StrictModel):
    schema_version: Literal[1] = 1
    batch_id: str
    project_id: str
    scene_id: str
    pass_number: int = Field(ge=1)
    shots: list[ReviewShot] = Field(min_length=1, max_length=14)
    context: list[dict[str, Any]] = Field(default_factory=list)
    rubric: list[str] = Field(default_factory=list)
    contact_sheet_path: str | None = None
    context_hash: str

    @field_validator("contact_sheet_path")
    @classmethod
    def path_is_not_empty(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("contact_sheet_path cannot be empty")
        return value
