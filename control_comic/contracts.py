"""Stable JSON contracts for the harness-independent control-comic kernel.

The control layer deliberately keeps technical verification and semantic review
as separate dimensions.  A tool can therefore say that a file is a valid MP4
while still reporting that no vision review has been performed yet.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from typing import Any, Literal, Mapping, Sequence

from pydantic import ConfigDict, Field
from pydantic import BaseModel


SCHEMA_VERSION = "control-comic/v1"
"""Wire-format version shared by every control-comic JSON response."""

Status = Literal[
    "pass", "fail", "warn", "needs_human", "needs_evaluation", "not_run", "error"
]
CheckMode = Literal["deterministic", "semantic"]


class StrictModel(BaseModel):
    """Pydantic model with no silent coercion or unknown fields."""

    model_config = ConfigDict(extra="forbid", strict=True)


class Check(StrictModel):
    """One reproducible deterministic or semantic assertion."""

    check_id: str = Field(min_length=1)
    mode: CheckMode
    status: Status
    message: str = ""
    expected: Any = None
    observed: Any = None
    evidence_refs: list[str] = Field(default_factory=list)
    details: dict[str, Any] = Field(default_factory=dict)


class ArtifactRef(StrictModel):
    """A local or content-addressed artifact used by a check."""

    artifact_id: str | None = None
    role: str = "artifact"
    path: str | None = None
    relative_path: str | None = None
    sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    media_type: str | None = None
    size: int | None = Field(default=None, ge=0)
    metadata: dict[str, Any] = Field(default_factory=dict)


class EvidenceRef(StrictModel):
    """A generated evidence file or packet reference."""

    evidence_id: str = Field(min_length=1)
    role: str = "evidence"
    path: str | None = None
    sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    media_type: str | None = None
    size: int | None = Field(default=None, ge=0)
    artifact_id: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class ControlError(StrictModel):
    """Actionable failure information suitable for an agent adapter."""

    code: str = Field(min_length=1)
    message: str = Field(min_length=1)
    details: dict[str, Any] = Field(default_factory=dict)


class RecoveryAction(StrictModel):
    """Suggested next action; suggestions never execute implicitly."""

    action_id: str = Field(min_length=1)
    operation: str = Field(min_length=1)
    message: str = ""
    safe: bool = True
    params: dict[str, Any] = Field(default_factory=dict)


class SemanticReviewContract(StrictModel):
    """Fixed schema advertised to a vision/semantic reviewer."""

    schema_version: Literal["control-comic/semantic/v1"] = "control-comic/semantic/v1"
    required_fields: list[str] = Field(
        default_factory=lambda: [
            "composition",
            "identity",
            "continuity",
            "prompt_fidelity",
            "artifact",
            "pass",
            "reason",
        ]
    )
    instructions: str = (
        "Judge only the supplied evidence packet. Return one value for each "
        "criterion, a boolean pass, and a concise reason."
    )


class ControlResult(StrictModel):
    """Common result envelope returned by every control-comic operation."""

    schema_version: Literal["control-comic/v1"] = SCHEMA_VERSION
    operation: str = Field(min_length=1)
    status: Status
    deterministic_status: Status = "not_run"
    semantic_status: Status = "not_run"
    target: dict[str, Any] = Field(default_factory=dict)
    checks: list[Check] = Field(default_factory=list)
    artifacts: list[ArtifactRef] = Field(default_factory=list)
    evidence: list[EvidenceRef] = Field(default_factory=list)
    errors: list[ControlError] = Field(default_factory=list)
    recovery: list[RecoveryAction] = Field(default_factory=list)
    provenance: dict[str, Any] = Field(default_factory=dict)
    data: dict[str, Any] = Field(default_factory=dict)


class EvidenceBundle(StrictModel):
    """Manifest written below evidence/runs/<content-derived-id>."""

    schema_version: Literal["control-comic/v1"] = SCHEMA_VERSION
    run_id: str = Field(min_length=1)
    content_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    feature: str = Field(min_length=1)
    feature_map_version: str | None = None
    feature_map_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    target: dict[str, Any] = Field(default_factory=dict)
    inputs: list[ArtifactRef] = Field(default_factory=list)
    outputs: list[ArtifactRef] = Field(default_factory=list)
    checks: list[Check] = Field(default_factory=list)
    semantic_review: SemanticReviewContract = Field(default_factory=SemanticReviewContract)
    packet: dict[str, Any] = Field(default_factory=dict)
    provenance: dict[str, Any] = Field(default_factory=dict)
    manifest_path: str | None = None
    contact_sheet_path: str | None = None


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def canonical_json(value: Any) -> str:
    """Serialize JSON-compatible values with stable ordering."""

    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_json(value: Any) -> str:
    return sha256_bytes(canonical_json(value).encode("utf-8"))


def status_for_checks(checks: Sequence[Check], mode: CheckMode) -> Status:
    """Reduce one check dimension without mixing semantic and technical facts."""

    selected = [item.status for item in checks if item.mode == mode]
    if not selected:
        return "not_run"
    if "error" in selected:
        return "error"
    if "fail" in selected:
        return "fail"
    if "needs_evaluation" in selected:
        return "needs_evaluation"
    if "needs_human" in selected:
        return "needs_human"
    if "warn" in selected:
        return "warn"
    if all(item == "not_run" for item in selected):
        return "not_run"
    return "pass"


def overall_status(deterministic: Status, semantic: Status, errors: Sequence[ControlError] = ()) -> Status:
    """Combine dimensions while retaining the separate fields on ControlResult."""

    if errors:
        return "error" if deterministic == "not_run" and semantic == "not_run" else "fail"
    if deterministic in {"error", "fail"} or semantic in {"error", "fail"}:
        return "fail"
    if deterministic in {"needs_human", "needs_evaluation"} or semantic in {"needs_human", "needs_evaluation"}:
        return "needs_evaluation" if "needs_evaluation" in {deterministic, semantic} else "needs_human"
    if deterministic == "warn" or semantic == "warn":
        return "warn"
    if deterministic == "not_run" and semantic == "not_run":
        return "not_run"
    return "pass"


def make_check(
    check_id: str,
    mode: CheckMode,
    status: Status,
    message: str = "",
    *,
    expected: Any = None,
    observed: Any = None,
    evidence_refs: Sequence[str] = (),
    details: Mapping[str, Any] | None = None,
) -> Check:
    return Check(
        check_id=check_id,
        mode=mode,
        status=status,
        message=message,
        expected=expected,
        observed=observed,
        evidence_refs=list(evidence_refs),
        details=dict(details or {}),
    )


def build_result(
    operation: str,
    *,
    target: Mapping[str, Any] | None = None,
    checks: Sequence[Check] = (),
    artifacts: Sequence[ArtifactRef] = (),
    evidence: Sequence[EvidenceRef] = (),
    errors: Sequence[ControlError] = (),
    recovery: Sequence[RecoveryAction] = (),
    provenance: Mapping[str, Any] | None = None,
    data: Mapping[str, Any] | None = None,
) -> ControlResult:
    check_items = list(checks)
    error_items = list(errors)
    deterministic = status_for_checks(check_items, "deterministic")
    semantic = status_for_checks(check_items, "semantic")
    return ControlResult(
        operation=operation,
        status=overall_status(deterministic, semantic, error_items),
        deterministic_status=deterministic,
        semantic_status=semantic,
        target=dict(target or {}),
        checks=check_items,
        artifacts=list(artifacts),
        evidence=list(evidence),
        errors=error_items,
        recovery=list(recovery),
        provenance=dict(provenance or {}),
        data=dict(data or {}),
    )


def exit_code(result: ControlResult) -> int:
    """Map a result to the stable migration exit policy."""

    return result_exit_code(result)


def result_exit_code(value: Any) -> int:
    """Map either a :class:`ControlResult` or JSON envelope to CLI status.

    The CLI reserves ``3`` for a semantic/human handoff, ``2`` for a failed
    verification, and ``1`` for an ordinary control-plane error.  Keeping the
    adapter tolerant of JSON mappings lets shell wrappers use this helper
    without reconstructing Pydantic models.
    """

    if isinstance(value, ControlResult):
        status = value.status
        semantic = value.semantic_status
    elif isinstance(value, Mapping):
        status = str(value.get("status", "error"))
        semantic = str(value.get("semantic_status", "not_run"))
    else:
        status = str(value)
        semantic = "not_run"
    if status in {"needs_human", "needs_evaluation", "semantic_review_required", "review_required"} or semantic in {"needs_human", "needs_evaluation"}:
        return 3
    deterministic = None
    if isinstance(value, ControlResult):
        deterministic = value.deterministic_status
    elif isinstance(value, Mapping):
        deterministic = str(value.get("deterministic_status", "not_run"))
    if deterministic == "fail":
        return 2
    if deterministic == "error":
        # An operational/tool error is distinct from a deterministic failed
        # assertion (for example, ffprobe could not be started).
        return 1
    if semantic in {"fail", "error"}:
        return 2
    has_errors = bool(value.errors) if isinstance(value, ControlResult) else bool(value.get("errors")) if isinstance(value, Mapping) else False
    if has_errors:
        # An operational error accompanying only warnings/not-run checks is
        # not a failed assertion and must stay on the ordinary error path.
        return 1
    if status in {"pass", "warn", "succeeded", "passed", "planned", "queued", "skipped", "available"}:
        return 0
    if status in {"fail", "failed", "rejected", "conflict"}:
        return 2
    if status == "error":
        return 1
    return 1


# Friendly aliases used by adapters that prefer explicit names.
VerificationCheck = Check
VerificationResult = ControlResult


__all__ = [
    "SCHEMA_VERSION",
    "Status",
    "CheckMode",
    "Check",
    "VerificationCheck",
    "ArtifactRef",
    "EvidenceRef",
    "ControlError",
    "RecoveryAction",
    "SemanticReviewContract",
    "ControlResult",
    "VerificationResult",
    "EvidenceBundle",
    "canonical_json",
    "sha256_bytes",
    "sha256_json",
    "utc_now",
    "make_check",
    "build_result",
    "status_for_checks",
    "overall_status",
    "exit_code",
    "result_exit_code",
]
