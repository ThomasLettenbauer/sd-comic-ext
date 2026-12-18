"""Deterministic panel, continuity, and movie verification primitives."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
import hashlib
import json
from pathlib import Path
from typing import Any

from PIL import Image

from comic_agent.qa.review import ReviewPackager

from .contracts import (
    ArtifactRef,
    Check,
    ControlError,
    ControlResult,
    RecoveryAction,
    SemanticReviewContract,
    build_result,
    make_check,
    utc_now,
)
from .project import resolve_shot


_VERIFIER = "control-comic/verification-v1"


def _unique_artifacts(values: Iterable[ArtifactRef]) -> list[ArtifactRef]:
    result: list[ArtifactRef] = []
    seen: set[tuple[str | None, str | None, str | None]] = set()
    for item in values:
        key = (item.artifact_id, item.sha256, item.path)
        if key not in seen:
            result.append(item)
            seen.add(key)
    return result


def _unique_recovery(values: Iterable[RecoveryAction]) -> list[RecoveryAction]:
    result: list[RecoveryAction] = []
    seen: set[str] = set()
    for item in values:
        if item.action_id not in seen:
            result.append(item)
            seen.add(item.action_id)
    return result


def _semantic_check(message: str = "semantic review has not run") -> Check:
    return make_check(
        "semantic_review", "semantic", "not_run", message,
        details={"contract": SemanticReviewContract().model_dump(mode="json")},
    )


def _expected_dimensions(spec: Mapping[str, Any]) -> tuple[int, int] | None:
    for width_key, height_key in (("width", "height"), ("target_width", "target_height")):
        width, height = spec.get(width_key), spec.get(height_key)
        if isinstance(width, int) and not isinstance(width, bool) and isinstance(height, int) and not isinstance(height, bool):
            if width > 0 and height > 0:
                return width, height
    dimensions = spec.get("dimensions")
    if isinstance(dimensions, (list, tuple)) and len(dimensions) == 2:
        width, height = dimensions
        if isinstance(width, int) and isinstance(height, int) and width > 0 and height > 0:
            return width, height
    return None


def _expected_aspect(spec: Mapping[str, Any]) -> float | None:
    value = spec.get("aspect_ratio") or spec.get("aspect")
    if isinstance(value, (int, float)) and not isinstance(value, bool) and float(value) > 0:
        return float(value)
    if isinstance(value, str) and ":" in value:
        left, right = value.split(":", 1)
        try:
            left_value, right_value = float(left), float(right)
            if left_value > 0 and right_value > 0:
                return left_value / right_value
        except ValueError:
            return None
    return None


def _neighbor_rows(engine: Any, shot: Mapping[str, Any]) -> list[dict[str, Any]]:
    ordinal = int(shot.get("ordinal", 0))
    rows = engine.database.fetchall(
        "SELECT * FROM shots WHERE scene_id=? AND ordinal IN (?,?) ORDER BY ordinal",
        (shot.get("scene_id"), ordinal - 1, ordinal + 1),
    )
    return [dict(row) for row in rows]


def _artifact_path(engine: Any, artifact_id: str | None) -> Path | None:
    if not artifact_id:
        return None
    try:
        return engine.artifacts.path_for(artifact_id)
    except (KeyError, RuntimeError):
        return None


def verify_panel(engine: Any, identifier: Any) -> ControlResult:
    """Verify one selected panel without invoking a generator or model."""

    checks: list[Check] = []
    errors: list[ControlError] = []
    recovery: list[RecoveryAction] = []
    artifacts: list[ArtifactRef] = []
    target: dict[str, Any] = {"identifier": str(identifier)}
    data: dict[str, Any] = {}
    try:
        shot = resolve_shot(engine, identifier)
    except KeyError as exc:
        errors.append(ControlError(code="unknown_shot", message=str(exc)))
        return build_result(
            "verify_panel", target=target, checks=[_semantic_check()], errors=errors,
            provenance={"verifier": _VERIFIER, "checked_at": utc_now()},
        )

    target.update({
        "project_id": str(engine.project_id),
        "scene_id": shot.get("scene_id"),
        "shot_id": shot.get("id"),
        "legacy_id": shot.get("legacy_id"),
    })
    checks.append(make_check(
        "shot_resolved", "deterministic", "pass", "shot resolved by exact id or legacy id",
        observed={"shot_id": shot.get("id"), "legacy_id": shot.get("legacy_id")},
    ))
    working_id = shot.get("working_image_version_id")
    working = shot.get("working_version") or {}
    working_artifact = shot.get("working_artifact")
    if isinstance(working_artifact, ArtifactRef):
        artifacts.append(working_artifact)
    if not working_id:
        checks.append(make_check(
            "working_version_pointer", "deterministic", "fail",
            "shot has no working panel image version",
        ))
        recovery.append(RecoveryAction(
            action_id="generate_panel", operation="generate_panel",
            message="Generate a panel candidate before verification.",
            params={"shot_id": shot.get("id")},
        ))
    else:
        checks.append(make_check(
            "working_version_pointer", "deterministic", "pass",
            "working panel image version is selected", observed=working_id,
            evidence_refs=[working_artifact.artifact_id] if isinstance(working_artifact, ArtifactRef) and working_artifact.artifact_id else [],
        ))
        expected_spec = shot.get("working_spec_version_id")
        actual_spec = working.get("spec_version_id")
        checks.append(make_check(
            "version_spec_binding", "deterministic",
            "pass" if expected_spec == actual_spec else "fail",
            "working image is bound to the current working spec" if expected_spec == actual_spec else "working image is bound to a stale or missing spec",
            expected=expected_spec, observed=actual_spec,
            evidence_refs=[working_id],
        ))

        artifact_id = working.get("artifact_id")
        path = _artifact_path(engine, artifact_id)
        if path is None:
            checks.append(make_check(
                "artifact_registered", "deterministic", "fail",
                "working version points to a missing or unsafe immutable artifact",
                observed=artifact_id, evidence_refs=[working_id],
            ))
            errors.append(ControlError(
                code="artifact_unavailable",
                message=f"working artifact is unavailable for {working_id}",
                details={"artifact_id": artifact_id, "version_id": working_id},
            ))
        else:
            try:
                stored = engine.artifacts.verify(artifact_id)
            except Exception as exc:
                checks.append(make_check(
                    "artifact_integrity", "deterministic", "fail",
                    "immutable panel artifact failed hash/path verification",
                    observed=str(exc), evidence_refs=[artifact_id] if artifact_id else [],
                ))
                errors.append(ControlError(
                    code="artifact_integrity_failed", message=str(exc),
                    details={"artifact_id": artifact_id, "path": str(path)},
                ))
            else:
                checks.append(make_check(
                    "artifact_integrity", "deterministic", "pass",
                    "immutable panel artifact matches its recorded digest",
                    observed={"sha256": stored.sha256, "size": stored.size},
                    evidence_refs=[stored.id],
                ))
                spec = (shot.get("working_spec") or {}).get("spec") or {}
                preflight = ReviewPackager.preflight(path, expected_sha256=stored.sha256)
                data["preflight"] = preflight
                checks.append(make_check(
                    "image_decode", "deterministic", "pass" if preflight.get("ok") else "fail",
                    "panel image decodes successfully" if preflight.get("ok") else "panel image failed image preflight",
                    observed=preflight, evidence_refs=[stored.id],
                ))
                if preflight.get("ok"):
                    expected_dimensions = _expected_dimensions(spec)
                    observed_dimensions = (preflight.get("width"), preflight.get("height"))
                    if expected_dimensions is not None:
                        checks.append(make_check(
                            "image_dimensions", "deterministic",
                            "pass" if tuple(expected_dimensions) == tuple(observed_dimensions) else "fail",
                            "panel dimensions match authored expectation" if tuple(expected_dimensions) == tuple(observed_dimensions) else "panel dimensions differ from authored expectation",
                            expected=list(expected_dimensions), observed=list(observed_dimensions), evidence_refs=[stored.id],
                        ))
                    else:
                        checks.append(make_check(
                            "image_dimensions", "deterministic", "pass",
                            "panel has positive decoded dimensions", observed=list(observed_dimensions), evidence_refs=[stored.id],
                        ))
                    expected_aspect = _expected_aspect(spec)
                    if expected_aspect is not None and preflight.get("height"):
                        actual_aspect = float(preflight["width"]) / float(preflight["height"])
                        checks.append(make_check(
                            "image_aspect_ratio", "deterministic",
                            "pass" if abs(actual_aspect - expected_aspect) <= 0.01 else "fail",
                            "panel aspect ratio matches authored expectation" if abs(actual_aspect - expected_aspect) <= 0.01 else "panel aspect ratio differs from authored expectation",
                            expected=expected_aspect, observed=round(actual_aspect, 6), evidence_refs=[stored.id],
                        ))

                metadata = dict(working.get("metadata") or {})
                provenance_present = any(
                    key in metadata or key in (stored.metadata if stored else {})
                    for key in ("seed", "prompt", "adapter", "workflow_fingerprint", "created_by_job_id")
                )
                checks.append(make_check(
                    "generation_provenance", "deterministic", "pass" if provenance_present else "warn",
                    "generation metadata is present" if provenance_present else "generation metadata is incomplete",
                    observed={"metadata_keys": sorted(metadata), "created_by_job_id": working.get("created_by_job_id")},
                    evidence_refs=[working_id, stored.id],
                ))

    neighbors = _neighbor_rows(engine, shot)
    current_sha = working_artifact.sha256 if isinstance(working_artifact, ArtifactRef) else None
    duplicate_neighbors: list[str] = []
    for neighbor in neighbors:
        neighbor_id = neighbor.get("working_image_version_id")
        if not neighbor_id:
            continue
        neighbor_row = engine.database.fetchone(
            "SELECT a.sha256 FROM artifact_versions v JOIN artifacts a ON a.id=v.artifact_id WHERE v.id=?",
            (neighbor_id,),
        )
        if current_sha and neighbor_row and str(neighbor_row["sha256"]) == current_sha:
            duplicate_neighbors.append(str(neighbor.get("id")))
    spec_value = (shot.get("working_spec") or {}).get("spec") or {}
    reuse = spec_value.get("reuse")
    duplicate_authorized = (
        any(reuse == value for value in duplicate_neighbors)
        or any(reuse == item.get("legacy_id") for item in neighbors)
    )
    checks.append(make_check(
        "adjacent_duplicate_policy", "deterministic",
        "pass" if not duplicate_neighbors or duplicate_authorized else "warn",
        "adjacent identical bytes are explicitly reused" if duplicate_neighbors and duplicate_authorized else (
            "no adjacent identical panel bytes" if not duplicate_neighbors else "adjacent panel bytes are identical; semantic review or explicit reuse is required"
        ),
        observed=duplicate_neighbors, expected="explicit reuse or different bytes", evidence_refs=[str(item) for item in duplicate_neighbors],
    ))
    data["neighbors"] = [{"shot_id": item.get("id"), "legacy_id": item.get("legacy_id"), "ordinal": item.get("ordinal")} for item in neighbors]

    if any(item.status in {"fail", "error"} for item in checks if item.mode == "deterministic"):
        recovery.append(RecoveryAction(
            action_id="regenerate_panel", operation="regenerate_panel",
            message="Regenerate this panel after inspecting the failed deterministic checks.",
            params={"shot_id": shot.get("id")},
        ))
    approved = shot.get("approved_artifact")
    approved_version = shot.get("approved_version") or {}
    if not shot.get("approved_image_version_id"):
        checks.append(make_check(
            "approval_freshness", "deterministic", "warn",
            "no approved panel is selected; semantic review may inspect a working candidate",
            observed={"approved_version_id": None, "current_spec_version_id": shot.get("working_spec_version_id")},
        ))
    else:
        approved_state = str(approved_version.get("state") or "")
        approved_spec = approved_version.get("spec_version_id")
        approved_integrity = True
        approved_integrity_error = None
        if not isinstance(approved, ArtifactRef) or not approved.artifact_id:
            approved_integrity = False
            approved_integrity_error = "approved artifact is not registered"
        else:
            try:
                engine.artifacts.verify(approved.artifact_id)
            except Exception as exc:
                approved_integrity = False
                approved_integrity_error = str(exc)
        approved_fresh = approved_state == "approved" and approved_spec == shot.get("working_spec_version_id") and approved_integrity
        checks.append(make_check(
            "approval_freshness", "deterministic", "pass" if approved_fresh else "fail",
            "approved panel is current and explicitly approved" if approved_fresh else "approved panel is stale, missing, or not in approved state",
            expected={"state": "approved", "spec_version_id": shot.get("working_spec_version_id")},
            observed={"state": approved_state, "spec_version_id": approved_spec, "version_id": shot.get("approved_image_version_id"), "artifact_integrity": approved_integrity, "artifact_error": approved_integrity_error},
            evidence_refs=[str(shot.get("approved_image_version_id"))],
        ))
    if isinstance(approved, ArtifactRef):
        artifacts.append(approved)
        if approved.artifact_id and approved.artifact_id != (working_artifact.artifact_id if isinstance(working_artifact, ArtifactRef) else None):
            recovery.append(RecoveryAction(
                action_id="select_approved_version", operation="select_working_version",
                message="Select the approved version if the current working candidate is stale.",
                params={"shot_id": shot.get("id"), "version_id": shot.get("approved_version", {}).get("id")},
            ))

    checks.append(_semantic_check())
    return build_result(
        "verify_panel", target=target, checks=checks, artifacts=_unique_artifacts(artifacts),
        errors=errors, recovery=_unique_recovery(recovery),
        provenance={"verifier": _VERIFIER, "checked_at": utc_now(), "project_revision": int(engine.database.project()["revision"])},
        data=data,
    )


def verify_continuity(engine: Any, first: Any, second: Any = None) -> ControlResult:
    """Verify deterministic adjacency and prepare the semantic continuity handoff."""

    checks: list[Check] = []
    errors: list[ControlError] = []
    artifacts: list[ArtifactRef] = []
    recovery: list[RecoveryAction] = []
    try:
        first_shot = resolve_shot(engine, first)
        if second is None:
            row = engine.database.fetchone(
                "SELECT * FROM shots WHERE scene_id=? AND ordinal=?",
                (first_shot.get("scene_id"), int(first_shot.get("ordinal", 0)) + 1),
            )
            if not row:
                raise KeyError(f"no adjacent shot follows {first_shot.get('id')}")
            second_shot = resolve_shot(engine, row["id"])
        else:
            second_shot = resolve_shot(engine, second)
    except KeyError as exc:
        errors.append(ControlError(code="unknown_shot", message=str(exc)))
        return build_result(
            "verify_continuity", target={"first": str(first), "second": str(second) if second is not None else None},
            checks=[_semantic_check()], errors=errors,
            provenance={"verifier": _VERIFIER, "checked_at": utc_now()},
        )

    first_result = verify_panel(engine, first_shot["id"])
    second_result = verify_panel(engine, second_shot["id"])
    for prefix, result in (("first", first_result), ("second", second_result)):
        for check in result.checks:
            checks.append(check.model_copy(update={"check_id": f"{prefix}.{check.check_id}"}))
        errors.extend(result.errors)
        artifacts.extend(result.artifacts)
        recovery.extend(result.recovery)

    same_scene = first_shot.get("scene_id") == second_shot.get("scene_id")
    adjacent = int(second_shot.get("ordinal", -1)) == int(first_shot.get("ordinal", -2)) + 1
    checks.extend([
        make_check(
            "same_scene", "deterministic", "pass" if same_scene else "fail",
            "shots belong to the same scene" if same_scene else "continuity targets cross scene boundaries",
            expected=first_shot.get("scene_id"), observed=second_shot.get("scene_id"),
        ),
        make_check(
            "ordered_adjacency", "deterministic", "pass" if adjacent else "fail",
            "shots are adjacent in authored order" if adjacent else "shots are not adjacent in authored order",
            expected=int(first_shot.get("ordinal", -1)) + 1, observed=second_shot.get("ordinal"),
        ),
    ])
    first_preflight = first_result.data.get("preflight", {})
    second_preflight = second_result.data.get("preflight", {})
    if first_preflight.get("ok") and second_preflight.get("ok"):
        first_dims = (first_preflight.get("width"), first_preflight.get("height"))
        second_dims = (second_preflight.get("width"), second_preflight.get("height"))
        checks.append(make_check(
            "matching_dimensions", "deterministic", "pass" if first_dims == second_dims else "warn",
            "adjacent panels share decoded dimensions" if first_dims == second_dims else "adjacent panels have different decoded dimensions",
            expected=list(first_dims), observed=list(second_dims),
        ))
    panel_context_ok = (
        first_result.deterministic_status not in {"fail", "error"}
        and second_result.deterministic_status not in {"fail", "error"}
        and not first_result.errors
        and not second_result.errors
    )
    checks.append(make_check(
        "adjacent_context_available", "deterministic", "pass" if panel_context_ok else "fail",
        "both panel records are available for semantic review" if panel_context_ok else "semantic continuity evidence is blocked by a failed panel verification",
        evidence_refs=[item.artifact_id for item in artifacts if item.artifact_id],
        observed={"first_status": first_result.deterministic_status, "second_status": second_result.deterministic_status},
    ))
    checks.append(make_check(
        "semantic_review", "semantic", "needs_human",
        "identity, composition, and motion continuity require visual review",
        details={"contract": SemanticReviewContract().model_dump(mode="json")},
    ))
    target = {
        "project_id": str(engine.project_id), "scene_id": first_shot.get("scene_id"),
        "first_shot_id": first_shot.get("id"), "second_shot_id": second_shot.get("id"),
        "first_legacy_id": first_shot.get("legacy_id"), "second_legacy_id": second_shot.get("legacy_id"),
    }
    return build_result(
        "verify_continuity", target=target, checks=checks,
        artifacts=_unique_artifacts(artifacts), errors=errors,
        recovery=_unique_recovery(recovery), provenance={"verifier": _VERIFIER, "checked_at": utc_now()},
        data={"first": first_result.data, "second": second_result.data},
    )


def _movie_artifact_rows(engine: Any) -> list[dict[str, Any]]:
    rows = engine.database.fetchall(
        "SELECT * FROM artifacts WHERE media_type LIKE 'video/%' OR kind LIKE '%movie%' "
        "OR kind LIKE '%animation%' OR kind LIKE '%vertical_master%' ORDER BY created_at,id"
    )
    values = [dict(row) for row in rows]
    seen = {str(item.get("id")) for item in values}
    for row in engine.database.fetchall(
        "SELECT result_json FROM operations WHERE op='run_production_engine' ORDER BY created_at"
    ):
        try:
            result = json.loads(row["result_json"] or "{}")
        except (TypeError, json.JSONDecodeError):
            continue
        for output in result.get("outputs", []) if isinstance(result, dict) else []:
            for artifact in output.get("artifacts", []) if isinstance(output, dict) else []:
                if not isinstance(artifact, Mapping):
                    continue
                artifact_id = artifact.get("id")
                if artifact_id and str(artifact_id) not in seen:
                    found = engine.database.fetchone("SELECT * FROM artifacts WHERE id=?", (str(artifact_id),))
                    if found:
                        values.append(dict(found))
                        seen.add(str(artifact_id))
    return values


def _is_video_artifact(row: Mapping[str, Any]) -> bool:
    """Recognize media outputs without treating JSON/manifests as movies."""

    media_type = str(row.get("media_type") or "").lower()
    if media_type.startswith("video/"):
        return True
    suffix = Path(str(row.get("relative_path") or "")).suffix.lower()
    return suffix in {".mp4", ".mov", ".m4v", ".webm", ".mkv", ".avi", ".gif"}


def _movie_still_readiness(engine: Any) -> tuple[Check, list[ArtifactRef], dict[str, Any]]:
    """Require a complete, approved, current still set before movie claims."""

    rows = engine.database.fetchall(
        "SELECT id,legacy_id,scene_id,ordinal,working_spec_version_id,"
        "working_image_version_id,approved_image_version_id FROM shots ORDER BY scene_id,ordinal"
    )
    failures: list[dict[str, Any]] = []
    approved_count = 0
    artifacts: list[ArtifactRef] = []
    for row in rows:
        shot_id = str(row["id"])
        approved_id = row["approved_image_version_id"]
        working_id = row["working_image_version_id"]
        current_spec = row["working_spec_version_id"]
        if not approved_id:
            failures.append({"shot_id": shot_id, "legacy_id": row["legacy_id"], "reason": "missing_approved_panel"})
            continue
        approved = engine.database.fetchone(
            "SELECT v.id,v.spec_version_id,v.state,a.id AS artifact_id,a.sha256,a.media_type,a.size,a.relative_path "
            "FROM artifact_versions v JOIN artifacts a ON a.id=v.artifact_id WHERE v.id=? AND v.shot_id=?",
            (approved_id, shot_id),
        )
        if not approved:
            failures.append({"shot_id": shot_id, "legacy_id": row["legacy_id"], "reason": "approved_version_missing", "version_id": approved_id})
            continue
        approved_count += 1
        if str(approved["state"]) != "approved":
            failures.append({"shot_id": shot_id, "legacy_id": row["legacy_id"], "reason": "approved_pointer_state", "state": approved["state"]})
        if not working_id:
            failures.append({"shot_id": shot_id, "legacy_id": row["legacy_id"], "reason": "missing_working_panel"})
        elif str(working_id) != str(approved_id):
            failures.append({"shot_id": shot_id, "legacy_id": row["legacy_id"], "reason": "working_panel_not_approved", "working_version_id": working_id, "approved_version_id": approved_id})
        if approved["spec_version_id"] != current_spec:
            failures.append({"shot_id": shot_id, "legacy_id": row["legacy_id"], "reason": "approved_spec_stale", "approved_spec_version_id": approved["spec_version_id"], "current_spec_version_id": current_spec})
        artifact_id = str(approved["artifact_id"])
        try:
            stored = engine.artifacts.verify(artifact_id)
        except Exception as exc:
            failures.append({"shot_id": shot_id, "legacy_id": row["legacy_id"], "reason": "approved_artifact_integrity", "artifact_id": artifact_id, "error": str(exc)})
        else:
            artifacts.append(ArtifactRef(
                artifact_id=stored.id, role="approved_panel", path=str(engine.artifacts.path_for(stored.id)),
                relative_path=stored.relative_path, sha256=stored.sha256, media_type=stored.media_type,
                size=stored.size, metadata=stored.metadata,
            ))
    check = make_check(
        "still_approval_readiness", "deterministic", "pass" if rows and not failures else "fail",
        "all stills are approved, current, and integrity-checked" if rows and not failures else (
            "movie readiness is blocked by still approval/spec freshness issues" if failures else "project contains no shots"
        ),
        expected={"shot_count": len(rows), "approved_count": len(rows)},
        observed={"shot_count": len(rows), "approved_count": approved_count, "failures": failures},
        evidence_refs=[item.artifact_id for item in artifacts if item.artifact_id],
    )
    return check, artifacts, {"shot_count": len(rows), "approved_count": approved_count, "failures": failures}


def verify_movie(engine: Any) -> ControlResult:
    """Verify persisted movie/animation outputs; semantic motion review is separate."""

    from .media import probe_media

    checks: list[Check] = []
    errors: list[ControlError] = []
    artifacts: list[ArtifactRef] = []
    movies: list[dict[str, Any]] = []
    evidence_artifacts: list[dict[str, Any]] = []
    readiness_check, readiness_artifacts, still_readiness = _movie_still_readiness(engine)
    checks.append(readiness_check)
    artifacts.extend(readiness_artifacts)
    rows = _movie_artifact_rows(engine)
    if not rows:
        checks.append(make_check(
            "movie_artifacts_present", "deterministic", "not_run",
            "no persisted movie or animation artifacts were found",
        ))
        checks.append(_semantic_check("no movie artifact is available for semantic review"))
        return build_result(
            "verify_movie", target={"project_id": str(engine.project_id)}, checks=checks,
            artifacts=_unique_artifacts(artifacts),
            recovery=[RecoveryAction(
                action_id="run_animation", operation="run_production_engine",
                message="Run the animation engine after approved stills are available.",
                params={"engine": "animation", "action": "run"},
            )], provenance={"verifier": _VERIFIER, "checked_at": utc_now()},
            data={"movies": [], "evidence_artifacts": [], "still_readiness": still_readiness},
        )

    video_rows = [row for row in rows if _is_video_artifact(row)]
    if video_rows:
        checks.append(make_check(
            "movie_video_outputs", "deterministic", "pass",
            "one or more video outputs are available for media probing",
            observed=len(video_rows),
        ))
    else:
        checks.append(make_check(
            "movie_video_outputs", "deterministic", "not_run",
            "registered movie-related artifacts contain no video media to probe",
            observed={"artifact_count": len(rows)},
        ))

    for row in rows:
        artifact_id = str(row.get("id"))
        path = _artifact_path(engine, artifact_id)
        if path is None:
            checks.append(make_check(
                f"movie.{artifact_id}.path", "deterministic", "fail",
                "movie-related artifact path is missing or unsafe", evidence_refs=[artifact_id],
            ))
            errors.append(ControlError(
                code="movie_artifact_unavailable", message=f"movie-related artifact is unavailable: {artifact_id}",
                details={"artifact_id": artifact_id},
            ))
            continue
        try:
            integrity = engine.artifacts.verify(artifact_id)
        except Exception as exc:
            checks.append(make_check(
                f"movie.{artifact_id}.integrity", "deterministic", "fail",
                "movie-related artifact failed immutable storage verification", observed=str(exc), evidence_refs=[artifact_id],
            ))
            errors.append(ControlError(code="movie_artifact_integrity_failed", message=str(exc), details={"artifact_id": artifact_id}))
            continue
        artifact_ref = ArtifactRef(
            artifact_id=integrity.id, role="movie_output", path=str(path),
            relative_path=integrity.relative_path, sha256=integrity.sha256,
            media_type=integrity.media_type, size=integrity.size, metadata=integrity.metadata,
        )
        artifacts.append(artifact_ref)
        checks.append(make_check(
            f"movie.{artifact_id}.integrity", "deterministic", "pass",
            "movie-related artifact matches its recorded digest", observed={"sha256": integrity.sha256, "size": integrity.size}, evidence_refs=[artifact_id],
        ))
        if not _is_video_artifact(row):
            evidence_artifacts.append({
                "artifact_id": artifact_id,
                "kind": row.get("kind"),
                "media_type": row.get("media_type"),
                "path": str(engine.database.project_dir / str(row.get("relative_path"))),
                "probe": "skipped_non_video_evidence",
            })
            checks.append(make_check(
                f"movie.{artifact_id}.evidence_only", "deterministic", "pass",
                "non-video movie-related artifact retained as evidence; ffprobe skipped",
                observed={"kind": row.get("kind"), "media_type": row.get("media_type")}, evidence_refs=[artifact_id],
            ))
            continue
        probe = probe_media(path)
        for check in probe.checks:
            checks.append(check.model_copy(update={"check_id": f"movie.{artifact_id}.{check.check_id}"}))
        errors.extend(probe.errors)
        movies.append({"artifact_id": artifact_id, "path": str(path), "probe": probe.data.get("probe", {}), "status": probe.status})
    checks.append(_semantic_check("motion, identity, and animation quality require visual review"))
    return build_result(
        "verify_movie", target={"project_id": str(engine.project_id)}, checks=checks,
        artifacts=_unique_artifacts(artifacts), errors=errors,
        provenance={"verifier": _VERIFIER, "checked_at": utc_now()},
        data={"movies": movies, "evidence_artifacts": evidence_artifacts, "still_readiness": still_readiness},
    )


__all__ = ["verify_panel", "verify_continuity", "verify_movie"]
