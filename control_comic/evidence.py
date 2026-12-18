"""Stable, content-addressed evidence packets for control-comic reviews.

Evidence is deliberately a product of the real project artifacts.  The
packet is assembled with :class:`ReviewPackager`, copied into an immutable
run directory, and then registered in the project's content-addressed store.
Repeated requests for the same inputs are idempotent; a run directory whose
content differs is never silently replaced.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import stat
import tempfile
from typing import Any, Mapping, Sequence

from comic_agent.qa.review import ShotBatch

from .contracts import (
    ArtifactRef,
    ControlError,
    ControlResult,
    EvidenceBundle,
    EvidenceRef,
    RecoveryAction,
    SemanticReviewContract,
    build_result,
    canonical_json,
    make_check,
    sha256_bytes,
    sha256_json,
    utc_now,
)
from .project import resolve_shot
from .verification import verify_panel


_VERIFIER = "control-comic/evidence-v1"


def _is_reparse_point(path: Path) -> bool:
    try:
        info = path.lstat()
    except OSError:
        return False
    if stat.S_ISLNK(info.st_mode):
        return True
    attributes = getattr(info, "st_file_attributes", 0)
    return bool(attributes & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400))


def _fsync_file(path: Path) -> None:
    # The files are already flushed and fsynced while being written.  Reopen
    # read/write here only for platforms that require a writable descriptor
    # for fsync (notably Windows).
    with path.open("r+b") as handle:
        os.fsync(handle.fileno())


def _artifact_json(value: ArtifactRef | Mapping[str, Any]) -> dict[str, Any]:
    raw = value.model_dump(mode="json") if isinstance(value, ArtifactRef) else dict(value)
    stable = _stable_value(raw)
    if isinstance(stable, dict):
        stable["path"] = None
        return stable
    return {"value": stable}


_PATH_KEYS = {
    "path", "artifact_path", "artifact_paths", "contact_sheet_path", "source_contact_sheet",
    "project_dir", "output_root", "run_dir", "manifest", "contact_sheet", "original_path",
}


def _stable_value(value: Any, *, key: str | None = None) -> Any:
    """Normalize machine-specific paths before hashing or persisting a manifest."""

    if key in _PATH_KEYS:
        if key in {"artifact_paths"} and isinstance(value, list):
            return ["<project-artifact>"] * len(value)
        return "<path>" if value is not None else None
    if isinstance(value, str) and Path(value).is_absolute():
        return "<path>"
    if isinstance(value, Mapping):
        return {str(name): _stable_value(item, key=str(name)) for name, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_stable_value(item) for item in value]
    return value


def _stable_packet(packet: Any) -> dict[str, Any]:
    """Keep packet semantics while removing machine-specific output paths."""

    value = packet.model_dump(mode="json") if hasattr(packet, "model_dump") else dict(packet)
    normalized = _stable_value(value)
    if isinstance(normalized, dict) and normalized.get("contact_sheet_path"):
        normalized["contact_sheet_path"] = "<review-contact-sheet>"
    return normalized


def _feature_map_info() -> tuple[str | None, str | None]:
    path = Path(__file__).with_name("features.json")
    try:
        raw = path.read_bytes()
        parsed = json.loads(raw.decode("utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None, None
    version = parsed.get("schema_version") if isinstance(parsed, Mapping) else None
    return str(version) if version else None, sha256_bytes(raw)


def _existing_reparse_ancestor(path: Path) -> Path | None:
    """Find a symlink/reparse ancestor without resolving it first."""

    absolute = Path(os.path.abspath(os.fspath(path)))
    for candidate in [*absolute.parents[::-1], absolute]:
        if _is_reparse_point(candidate):
            return candidate
    return None


def _validate_evidence_root(project_dir: Path, output_root: str | os.PathLike[str] | None) -> Path:
    """Validate a run root; explicit external roots are allowed only without reparse ancestors."""

    project = project_dir.expanduser().resolve()
    raw = Path(output_root).expanduser() if output_root is not None else project / "evidence" / "runs"
    if not raw.is_absolute():
        raw = Path.cwd() / raw
    raw = Path(os.path.abspath(os.fspath(raw)))
    ancestor = _existing_reparse_ancestor(raw)
    if ancestor is not None:
        raise RuntimeError(f"refusing redirected evidence root or ancestor: {ancestor}")
    resolved = raw.resolve()
    if output_root is None and not resolved.is_relative_to(project):
        raise RuntimeError(f"default evidence root escapes project: {resolved}")
    if resolved.exists() and _is_reparse_point(resolved):
        raise RuntimeError(f"refusing redirected evidence root: {resolved}")
    return resolved


def _persisted_artifact(value: ArtifactRef) -> ArtifactRef:
    """Remove machine-specific absolute paths from manifest artifact references."""

    return value.model_copy(update={"path": None, "metadata": _stable_value(value.metadata)})


def _neighbor_with_image(engine: Any, shot: Mapping[str, Any], direction: str) -> str | None:
    operator = "<" if direction == "previous" else ">"
    ordering = "DESC" if direction == "previous" else "ASC"
    row = engine.database.fetchone(
        f"SELECT id FROM shots WHERE scene_id=? AND ordinal {operator} ? "
        f"AND working_image_version_id IS NOT NULL ORDER BY ordinal {ordering} LIMIT 1",
        (shot["scene_id"], shot["ordinal"]),
    )
    return str(row["id"]) if row else None


def _file_ref(path: Path, *, run_dir: Path, role: str, media_type: str) -> ArtifactRef:
    payload = path.read_bytes()
    return ArtifactRef(
        role=role,
        path=None,
        relative_path=path.relative_to(run_dir).as_posix(),
        sha256=sha256_bytes(payload),
        media_type=media_type,
        size=len(payload),
    )


def _evidence_ref(path: Path, *, evidence_id: str, role: str, media_type: str, artifact_id: str | None = None) -> EvidenceRef:
    payload = path.read_bytes()
    return EvidenceRef(
        evidence_id=evidence_id,
        role=role,
        path=str(path),
        sha256=sha256_bytes(payload),
        media_type=media_type,
        size=len(payload),
        artifact_id=artifact_id,
    )


def _read_existing_manifest(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def _manifest_content_payload(bundle: EvidenceBundle) -> dict[str, Any]:
    packet = bundle.packet if isinstance(bundle.packet, Mapping) else {}
    return {
        "schema_version": bundle.schema_version,
        "feature": bundle.feature,
        "target": _stable_value(bundle.target),
        "inputs": [_artifact_json(item) for item in bundle.inputs],
        # The packet stored in a manifest has already passed _stable_packet;
        # applying the path normalizer a second time would turn the stable
        # ``<review-contact-sheet>`` marker into a different hash input.
        "packet": packet.get("review", packet),
        "preflight": _stable_value(packet.get("preflight", {})),
        "checks": [_stable_value(item.model_dump(mode="json")) for item in bundle.checks],
        "semantic_review": _stable_value(bundle.semantic_review.model_dump(mode="json")),
        "feature_map_version": bundle.feature_map_version,
        "feature_map_sha256": bundle.feature_map_sha256,
    }


def _absolute_path_in_manifest(value: Any, *, key: str | None = None) -> bool:
    if isinstance(value, Mapping):
        return any(_absolute_path_in_manifest(item, key=str(name)) for name, item in value.items())
    if isinstance(value, (list, tuple)):
        return any(_absolute_path_in_manifest(item, key=key) for item in value)
    if isinstance(value, str):
        return Path(value).is_absolute()
    return False


def _registered_evidence_refs(engine: Any, bundle: EvidenceBundle, contact: Path, manifest_path: Path) -> tuple[list[ArtifactRef], str | None]:
    expected = {"contact_sheet": sha256_bytes(contact.read_bytes()), "manifest": sha256_bytes(manifest_path.read_bytes())}
    found: dict[str, ArtifactRef] = {}
    try:
        rows = engine.database.fetchall(
            "SELECT * FROM artifacts WHERE kind IN ('control_comic_evidence_contact_sheet','control_comic_evidence_manifest') ORDER BY created_at,id"
        )
        for row in rows:
            raw = row["metadata_json"] if "metadata_json" in row.keys() else "{}"
            try:
                metadata = json.loads(raw or "{}")
            except (TypeError, UnicodeError, json.JSONDecodeError):
                continue
            if not isinstance(metadata, Mapping) or str(metadata.get("run_id")) != bundle.run_id:
                continue
            role = str(metadata.get("role") or "")
            if role not in expected or role in found:
                continue
            stored = engine.artifacts.verify(str(row["id"]))
            if stored.sha256 != expected[role] or int(stored.size) != int(Path(contact if role == "contact_sheet" else manifest_path).stat().st_size):
                return [], f"registered {role} artifact does not match its published file"
            path = engine.artifacts.path_for(str(row["id"]))
            found[role] = ArtifactRef(
                artifact_id=stored.id, role=role, path=str(path), relative_path=stored.relative_path,
                sha256=stored.sha256, media_type=stored.media_type, size=stored.size, metadata=stored.metadata,
            )
    except Exception as exc:
        return [], str(exc)
    missing = sorted(set(expected) - set(found))
    if missing:
        return [], f"registered evidence artifacts are incomplete: missing {', '.join(missing)}"
    return [found["contact_sheet"], found["manifest"]], None


def _existing_result(engine: Any, run_dir: Path, manifest: Mapping[str, Any], expected_digest: str, *, target: Mapping[str, Any]) -> ControlResult:
    observed = str(manifest.get("content_sha256") or "")
    if observed != expected_digest:
        return build_result(
            "create_evidence",
            target=target,
            checks=[make_check(
                "evidence_run_identity", "deterministic", "fail",
                "an existing evidence run has different content; refusing overwrite",
                expected=expected_digest, observed=observed,
            )],
            errors=[ControlError(
                code="evidence_conflict",
                message=f"evidence run already exists with different content: {run_dir}",
                details={"run_dir": str(run_dir), "expected": expected_digest, "observed": observed},
            )],
            recovery=[RecoveryAction(
                action_id="inspect_conflicting_evidence",
                operation="inspect_target",
                message="Inspect the existing run and choose a new project revision or preserve both runs.",
                params={"path": str(run_dir)},
            )],
            provenance={"verifier": _VERIFIER, "checked_at": utc_now()},
        )

    try:
        bundle = EvidenceBundle.model_validate(dict(manifest))
    except Exception as exc:
        return build_result(
            "create_evidence", target=target,
            checks=[make_check("evidence_manifest_schema", "deterministic", "fail", "existing evidence manifest does not satisfy the strict contract", observed=str(exc))],
            errors=[ControlError(code="evidence_manifest_invalid", message=f"existing evidence manifest is invalid: {exc}")],
            provenance={"verifier": _VERIFIER, "checked_at": utc_now()},
        )
    if _absolute_path_in_manifest(manifest) or str(run_dir) in json.dumps(manifest, ensure_ascii=False):
        return build_result(
            "create_evidence", target=target,
            checks=[make_check("evidence_manifest_paths", "deterministic", "fail", "existing manifest contains a machine-specific absolute path")],
            errors=[ControlError(code="evidence_manifest_paths", message="persisted evidence manifests must contain only relative or redacted paths")],
            provenance={"verifier": _VERIFIER, "checked_at": utc_now()},
        )
    recomputed = sha256_json(_manifest_content_payload(bundle))
    expected_run_id = f"ev_{expected_digest[:32]}"
    if bundle.content_sha256 != recomputed or recomputed != expected_digest or bundle.run_id != expected_run_id or run_dir.name != bundle.run_id:
        return build_result(
            "create_evidence", target=target,
            checks=[make_check("evidence_manifest_integrity", "deterministic", "fail", "existing manifest content does not match the requested evidence inputs", expected={"content_sha256": expected_digest, "run_id": expected_run_id}, observed={"content_sha256": bundle.content_sha256, "recomputed": recomputed, "run_id": bundle.run_id})],
            errors=[ControlError(code="evidence_manifest_tampered", message="existing evidence manifest failed canonical content validation")],
            provenance={"verifier": _VERIFIER, "checked_at": utc_now()},
        )

    contact_name = str(bundle.contact_sheet_path or "contact-sheet.png")
    contact_candidate = Path(contact_name)
    if contact_candidate.is_absolute() or ".." in contact_candidate.parts:
        contact = run_dir / "__invalid-contact-sheet__"
    else:
        contact = (run_dir / contact_candidate).resolve()
    manifest_path = run_dir / "manifest.json"
    if (
        not contact.is_relative_to(run_dir.resolve())
        or not contact.is_file()
        or not manifest_path.is_file()
        or _is_reparse_point(contact)
        or _is_reparse_point(manifest_path)
    ):
        return build_result(
            "create_evidence",
            target=target,
            checks=[make_check("evidence_files", "deterministic", "fail", "existing manifest is incomplete or redirected")],
            errors=[ControlError(code="evidence_incomplete", message=f"existing evidence run is incomplete: {run_dir}")],
            provenance={"verifier": _VERIFIER, "checked_at": utc_now()},
        )
    contact_sha = sha256_bytes(contact.read_bytes())
    manifest_sha = sha256_bytes(manifest_path.read_bytes())
    outputs = bundle.outputs
    expected_contact_sha = next(
        (str(item.sha256) for item in outputs if item.role == "contact_sheet" and item.sha256),
        None,
    )
    if not expected_contact_sha or contact_sha != expected_contact_sha:
        return build_result(
            "create_evidence",
            target=target,
            checks=[make_check(
                "evidence_files", "deterministic", "fail",
                "existing contact sheet differs from the immutable manifest",
                expected=expected_contact_sha, observed=contact_sha,
            )],
            errors=[ControlError(
                code="evidence_conflict",
                message=f"existing evidence contact sheet has drifted: {contact}",
                details={"path": str(contact), "expected": expected_contact_sha, "observed": contact_sha},
            )],
            provenance={"verifier": _VERIFIER, "checked_at": utc_now()},
        )
    registered, registration_error = _registered_evidence_refs(engine, bundle, contact, manifest_path)
    if registration_error:
        return build_result(
            "create_evidence", target=target,
            checks=[make_check("evidence_registration", "deterministic", "fail", registration_error)],
            errors=[ControlError(code="evidence_registration_incomplete", message=registration_error)],
            recovery=[RecoveryAction(action_id="register_evidence_artifacts", operation="doctor", message="Inspect and reconcile evidence artifact registration before retrying.", params={"run_dir": str(run_dir)})],
            provenance={"verifier": _VERIFIER, "checked_at": utc_now()},
        )
    evidence = [
        _evidence_ref(contact, evidence_id=f"{bundle.run_id}:contact-sheet", role="contact_sheet", media_type="image/png", artifact_id=registered[0].artifact_id),
        _evidence_ref(manifest_path, evidence_id=f"{bundle.run_id}:manifest", role="manifest", media_type="application/json", artifact_id=registered[1].artifact_id),
    ]
    return build_result(
        "create_evidence",
        target=target,
        checks=[
            make_check("evidence_run_identity", "deterministic", "pass", "existing content-derived evidence run is identical", observed=observed),
            make_check("evidence_files", "deterministic", "pass", "manifest and contact sheet are present", observed={"contact_sha256": contact_sha, "manifest_sha256": manifest_sha}),
            make_check("evidence_registration", "deterministic", "pass", "published evidence files are registered and hash-verified", evidence_refs=[item.artifact_id for item in registered if item.artifact_id]),
            make_check("semantic_review", "semantic", "not_run", "semantic review has not run"),
        ],
        artifacts=registered,
        evidence=evidence,
        provenance={"verifier": _VERIFIER, "checked_at": utc_now(), "idempotent": True},
        data={"run_id": bundle.run_id, "run_dir": str(run_dir), "manifest": dict(manifest)},
    )


def create_evidence(engine: Any, identifier: Any, output_root: str | os.PathLike[str] | None = None) -> ControlResult:
    """Create an immutable panel evidence packet and contact sheet.

    By default runs live below ``<project>/evidence/runs``.  ``output_root``
    is an explicit root override useful for isolated tests or an adapter that
    mounts the evidence directory elsewhere; the content-derived run id and
    manifest format are unchanged.
    """

    target = {"project_id": str(engine.project_id), "identifier": str(identifier)}
    try:
        shot = resolve_shot(engine, identifier)
    except KeyError as exc:
        return build_result(
            "create_evidence",
            target=target,
            errors=[ControlError(code="unknown_shot", message=str(exc))],
            provenance={"verifier": _VERIFIER, "checked_at": utc_now()},
        )

    target.update({"shot_id": shot.get("id"), "legacy_id": shot.get("legacy_id"), "scene_id": shot.get("scene_id")})
    panel_result = verify_panel(engine, str(shot["id"]))
    if panel_result.errors or panel_result.deterministic_status in {"fail", "error"}:
        return build_result(
            "create_evidence",
            target=target,
            checks=list(panel_result.checks),
            artifacts=list(panel_result.artifacts),
            errors=list(panel_result.errors),
            recovery=list(panel_result.recovery),
            provenance={"verifier": _VERIFIER, "checked_at": utc_now(), "panel_verifier": panel_result.provenance},
            data={"panel_verification": panel_result.model_dump(mode="json")},
        )

    previous = _neighbor_with_image(engine, shot, "previous")
    following = _neighbor_with_image(engine, shot, "next")
    batch = ShotBatch(
        index=0,
        shot_ids=(str(shot["id"]),),
        previous_boundary_id=previous,
        next_boundary_id=following,
    )
    try:
        packet, preflight = engine.reviews.build_packet(
            project_id=str(engine.project_id),
            scene_id=str(shot["scene_id"]),
            batch=batch,
            pass_number=1,
        )
    except Exception as exc:
        return build_result(
            "create_evidence",
            target=target,
            checks=list(panel_result.checks) + [make_check("review_packet", "deterministic", "fail", f"could not assemble review packet: {exc}")],
            artifacts=list(panel_result.artifacts),
            errors=[ControlError(code="evidence_packet_failed", message=f"could not assemble review packet: {exc}")],
            recovery=[RecoveryAction(
                action_id="supply_review_inputs", operation="generate",
                message="Provide a working panel for the target and any available continuity boundary shots.",
                params={"shot_id": str(shot["id"])},
            )],
            provenance={"verifier": _VERIFIER, "checked_at": utc_now()},
            data={"panel_verification": panel_result.model_dump(mode="json"), "preflight": preflight},
        )

    review_packet = _stable_packet(packet)
    input_artifacts = list(panel_result.artifacts)
    for boundary_id in (previous, following):
        if not boundary_id:
            continue
        try:
            boundary = resolve_shot(engine, boundary_id)
        except KeyError:
            continue
        value = boundary.get("working_artifact")
        if isinstance(value, ArtifactRef):
            input_artifacts.append(value)
    # Context resources are part of the semantic evidence surface even when
    # their bytes are not visible in the contact sheet.  Register their
    # immutable artifact references as first-class inputs.
    for context in getattr(packet, "context", ()):
        context_id = context.get("artifact_id") if isinstance(context, Mapping) else None
        if not context_id:
            continue
        try:
            stored_context = engine.artifacts.verify(str(context_id))
        except Exception as exc:
            return build_result(
                "create_evidence", target=target, checks=list(panel_result.checks) + [make_check("context_integrity", "deterministic", "fail", "context artifact failed immutable verification", observed=str(exc), evidence_refs=[str(context_id)])],
                artifacts=input_artifacts, errors=[ControlError(code="context_artifact_integrity_failed", message=str(exc), details={"artifact_id": str(context_id)})],
                provenance={"verifier": _VERIFIER, "checked_at": utc_now()},
            )
        input_artifacts.append(ArtifactRef(
            artifact_id=stored_context.id, role="context_reference", path=None,
            relative_path=stored_context.relative_path, sha256=stored_context.sha256,
            media_type=stored_context.media_type, size=stored_context.size, metadata=stored_context.metadata,
        ))
    unique_inputs: list[ArtifactRef] = []
    seen_inputs: set[tuple[str | None, str | None]] = set()
    for item in input_artifacts:
        key = (item.artifact_id, item.sha256)
        if key not in seen_inputs:
            seen_inputs.add(key)
            unique_inputs.append(item)

    persisted_inputs = [_persisted_artifact(item) for item in unique_inputs]
    feature_map_version, feature_map_sha256 = _feature_map_info()

    stable_checks = [_stable_value(check.model_dump(mode="json")) for check in panel_result.checks]
    stable_target = {key: target[key] for key in sorted(target)}
    content_payload = {
        "schema_version": "control-comic/v1",
        "feature": "panel",
        "target": stable_target,
        "inputs": [_artifact_json(item) for item in persisted_inputs],
        "packet": review_packet,
        "preflight": preflight,
        "checks": stable_checks,
        "semantic_review": SemanticReviewContract().model_dump(mode="json"),
        "feature_map_version": feature_map_version,
        "feature_map_sha256": feature_map_sha256,
    }
    content_digest = sha256_json(content_payload)
    run_id = f"ev_{content_digest[:32]}"
    try:
        root = _validate_evidence_root(Path(engine.database.project_dir), output_root)
        root.mkdir(parents=True, exist_ok=True)
        ancestor = _existing_reparse_ancestor(root)
        if ancestor is not None:
            raise RuntimeError(f"refusing redirected evidence root or ancestor: {ancestor}")
    except (OSError, RuntimeError, ValueError) as exc:
        return build_result(
            "create_evidence", target=target, checks=list(panel_result.checks), artifacts=persisted_inputs,
            errors=[ControlError(code="evidence_root_failed", message=f"could not prepare evidence root: {exc}")],
            provenance={"verifier": _VERIFIER, "checked_at": utc_now()},
        )

    run_dir = root / run_id
    manifest_path = run_dir / "manifest.json"
    if run_dir.exists():
        if _is_reparse_point(run_dir):
            return build_result(
                "create_evidence", target=target,
                checks=[make_check("evidence_run_identity", "deterministic", "fail", "existing evidence run is a redirected directory")],
                errors=[ControlError(code="evidence_conflict", message=f"refusing redirected evidence run directory: {run_dir}")],
                provenance={"verifier": _VERIFIER, "checked_at": utc_now()},
            )
        existing = _read_existing_manifest(manifest_path)
        if existing is None:
            return build_result(
                "create_evidence", target=target,
                checks=[make_check("evidence_run_identity", "deterministic", "fail", "existing run directory has no readable manifest")],
                errors=[ControlError(code="evidence_conflict", message=f"refusing to replace existing run directory: {run_dir}")],
                provenance={"verifier": _VERIFIER, "checked_at": utc_now()},
            )
        return _existing_result(engine, run_dir, existing, content_digest, target=target)

    temporary: Path | None = None
    try:
        temporary = Path(tempfile.mkdtemp(prefix=f".{run_id}.", dir=str(root)))
        temporary_contact = temporary / "contact-sheet.png"
        source_contact = Path(packet.contact_sheet_path)
        if not source_contact.is_file() or _is_reparse_point(source_contact):
            raise RuntimeError(f"review contact sheet is unavailable or redirected: {source_contact}")
        with source_contact.open("rb") as source, temporary_contact.open("xb") as destination:
            shutil.copyfileobj(source, destination)
            destination.flush()
            os.fsync(destination.fileno())
        contact_ref = _file_ref(temporary_contact, run_dir=temporary, role="contact_sheet", media_type="image/png")
        manifest_ref = ArtifactRef(
            role="manifest", relative_path="manifest.json", media_type="application/json"
        )
        bundle = EvidenceBundle(
            run_id=run_id,
            content_sha256=content_digest,
            feature="panel",
            feature_map_version=feature_map_version,
            feature_map_sha256=feature_map_sha256,
            target=stable_target,
            inputs=persisted_inputs,
            outputs=[contact_ref, manifest_ref],
            checks=panel_result.checks,
            semantic_review=SemanticReviewContract(),
            packet={"review": review_packet, "preflight": preflight},
            provenance={
                "verifier": _VERIFIER,
                "created_at": utc_now(),
                "project_revision": int(engine.database.project()["revision"]),
                "source_contact_sheet": "<review-contact-sheet>",
            },
            manifest_path="manifest.json",
            contact_sheet_path="contact-sheet.png",
        )
        manifest_bytes = (canonical_json(bundle.model_dump(mode="json")) + "\n").encode("utf-8")
        temporary_manifest = temporary / "manifest.json"
        with temporary_manifest.open("xb") as handle:
            handle.write(manifest_bytes)
            handle.flush()
            os.fsync(handle.fileno())
        _fsync_file(temporary_contact)
        _fsync_file(temporary_manifest)
        os.replace(temporary, run_dir)
        temporary = None
    except Exception as exc:
        if temporary is not None:
            shutil.rmtree(temporary, ignore_errors=True)
        if run_dir.exists():
            existing = _read_existing_manifest(run_dir / "manifest.json")
            if existing is not None:
                return _existing_result(engine, run_dir, existing, content_digest, target=target)
        return build_result(
            "create_evidence", target=target, checks=list(panel_result.checks), artifacts=unique_inputs,
            errors=[ControlError(code="evidence_write_failed", message=f"could not publish evidence run: {exc}")],
            recovery=[RecoveryAction(
                action_id="inspect_evidence_root", operation="inspect_target",
                message="Inspect the evidence root for a partial run before retrying.",
                params={"path": str(root)},
            )],
            provenance={"verifier": _VERIFIER, "checked_at": utc_now()},
        )

    final_contact = run_dir / "contact-sheet.png"
    final_manifest = run_dir / "manifest.json"
    evidence_refs: list[EvidenceRef] = []
    stored_refs: list[ArtifactRef] = []
    try:
        stored_contact = engine.artifacts.add_file(
            final_contact,
            kind="control_comic_evidence_contact_sheet",
            media_type="image/png",
            metadata={"run_id": run_id, "feature": "panel", "role": "contact_sheet"},
        )
        stored_manifest = engine.artifacts.add_file(
            final_manifest,
            kind="control_comic_evidence_manifest",
            media_type="application/json",
            metadata={"run_id": run_id, "feature": "panel", "role": "manifest"},
        )
        for item in unique_inputs:
            if item.artifact_id:
                relation = "evidence_context_input" if item.role == "context_reference" else "evidence_input"
                engine.artifacts.link(item.artifact_id, stored_contact.id, relation)
                engine.artifacts.link(item.artifact_id, stored_manifest.id, "evidence_manifest_input")
        engine.artifacts.link(stored_contact.id, stored_manifest.id, "evidence_manifest")
        stored_refs = [
            ArtifactRef(
                artifact_id=stored_contact.id, role="contact_sheet", path=str(engine.artifacts.path_for(stored_contact.id)),
                relative_path=stored_contact.relative_path, sha256=stored_contact.sha256, media_type=stored_contact.media_type,
                size=stored_contact.size, metadata=stored_contact.metadata,
            ),
            ArtifactRef(
                artifact_id=stored_manifest.id, role="manifest", path=str(engine.artifacts.path_for(stored_manifest.id)),
                relative_path=stored_manifest.relative_path, sha256=stored_manifest.sha256, media_type=stored_manifest.media_type,
                size=stored_manifest.size, metadata=stored_manifest.metadata,
            ),
        ]
        evidence_refs = [
            _evidence_ref(final_contact, evidence_id=f"{run_id}:contact-sheet", role="contact_sheet", media_type="image/png", artifact_id=stored_contact.id),
            _evidence_ref(final_manifest, evidence_id=f"{run_id}:manifest", role="manifest", media_type="application/json", artifact_id=stored_manifest.id),
        ]
    except Exception as exc:
        return build_result(
            "create_evidence", target=target, checks=list(panel_result.checks) + [make_check("evidence_registration", "deterministic", "fail", f"evidence files published but registration failed: {exc}")],
            artifacts=unique_inputs, evidence=evidence_refs,
            errors=[ControlError(code="evidence_registration_failed", message=f"evidence files were published but could not be registered: {exc}")],
            recovery=[RecoveryAction(
                action_id="register_evidence_artifacts", operation="doctor",
                message="Run doctor and inspect the published evidence files before retrying registration.",
                params={"run_dir": str(run_dir)},
            )],
            provenance={"verifier": _VERIFIER, "checked_at": utc_now(), "run_id": run_id},
            data={"run_id": run_id, "run_dir": str(run_dir)},
        )

    checks = list(panel_result.checks)
    checks.extend([
        make_check("evidence_run_identity", "deterministic", "pass", "content-derived evidence run created", observed={"run_id": run_id, "content_sha256": content_digest}),
        make_check("evidence_atomic_publish", "deterministic", "pass", "manifest and contact sheet published together", evidence_refs=[item.evidence_id for item in evidence_refs]),
        make_check("semantic_review", "semantic", "not_run", "semantic review has not run", details={"contract": SemanticReviewContract().model_dump(mode="json")}),
    ])
    return build_result(
        "create_evidence",
        target=target,
        checks=checks,
        artifacts=unique_inputs + stored_refs,
        evidence=evidence_refs,
        recovery=[RecoveryAction(
            action_id="run_semantic_review", operation="review",
            message="Submit the evidence packet to a vision reviewer using the advertised fixed schema.",
            params={"run_id": run_id, "manifest": str(final_manifest)},
        )],
        provenance={"verifier": _VERIFIER, "checked_at": utc_now(), "run_id": run_id, "content_sha256": content_digest},
        data={"run_id": run_id, "run_dir": str(run_dir), "manifest": str(final_manifest), "contact_sheet": str(final_contact), "packet": review_packet, "preflight": preflight},
    )


def _atomic_copy_bytes(payload: bytes, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{destination.name}.", suffix=".part", dir=str(destination.parent))
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def create_contact_sheet(
    engine: Any,
    selector: str,
    output_path: str | os.PathLike[str],
) -> ControlResult:
    """Build an exact single-shot or inclusive ``FIRST:LAST`` contact sheet.

    The output is written with an atomic replace.  Existing identical bytes are
    idempotent; differing bytes are a conflict and are never overwritten.
    Output paths may be outside the project, but every existing ancestor must
    be a normal directory (no symlink or Windows reparse point).
    """

    selector_text = str(selector).strip()
    target = {"project_id": str(engine.project_id), "selector": selector_text}
    checks = []
    errors: list[ControlError] = []
    if not selector_text:
        return build_result("create_contact_sheet", target=target, errors=[ControlError(code="selector_required", message="a shot id or FIRST:LAST selector is required")], provenance={"verifier": _VERIFIER, "checked_at": utc_now()})
    try:
        if ":" in selector_text:
            parts = selector_text.split(":")
            if len(parts) != 2 or not all(part.strip() for part in parts):
                raise KeyError("range selector must use exactly FIRST:LAST")
            first_shot = resolve_shot(engine, parts[0].strip())
            last_shot = resolve_shot(engine, parts[1].strip())
            if first_shot.get("scene_id") != last_shot.get("scene_id"):
                raise KeyError("range selector endpoints must belong to the same scene")
            first_ordinal = int(first_shot.get("ordinal", -1))
            last_ordinal = int(last_shot.get("ordinal", -1))
            if last_ordinal < first_ordinal:
                raise KeyError("range selector must be in authored order")
            rows = engine.database.fetchall(
                "SELECT * FROM shots WHERE scene_id=? AND ordinal BETWEEN ? AND ? ORDER BY ordinal",
                (first_shot.get("scene_id"), first_ordinal, last_ordinal),
            )
            if len(rows) != (last_ordinal - first_ordinal + 1):
                raise KeyError("range selector contains a missing authored shot")
            shot_rows = [dict(row) for row in rows]
        else:
            shot_rows = [resolve_shot(engine, selector_text)]
    except KeyError as exc:
        return build_result("create_contact_sheet", target=target, errors=[ControlError(code="unknown_shot", message=str(exc))], provenance={"verifier": _VERIFIER, "checked_at": utc_now()})
    if len(shot_rows) > 48:
        return build_result("create_contact_sheet", target=target, checks=[make_check("selector_range", "deterministic", "fail", "contact-sheet ranges are limited to 48 authored shots", observed=len(shot_rows), expected="<=48")], errors=[ControlError(code="selector_too_large", message="contact-sheet ranges cannot contain more than 48 shots")], provenance={"verifier": _VERIFIER, "checked_at": utc_now()})
    shot_ids = [str(row["id"]) for row in shot_rows]
    scene_id = str(shot_rows[0].get("scene_id"))
    batch = ShotBatch(index=0, shot_ids=tuple(shot_ids), previous_boundary_id=None, next_boundary_id=None)
    try:
        packet, preflight = engine.reviews.build_packet(
            project_id=str(engine.project_id), scene_id=scene_id, batch=batch, pass_number=1,
        )
    except Exception as exc:
        return build_result(
            "create_contact_sheet", target={**target, "scene_id": scene_id, "shot_ids": shot_ids},
            checks=[make_check("review_packet", "deterministic", "fail", f"could not assemble contact-sheet inputs: {exc}")],
            errors=[ControlError(code="contact_sheet_packet_failed", message=f"could not assemble contact-sheet inputs: {exc}")],
            recovery=[RecoveryAction(action_id="supply_review_inputs", operation="generate", message="Provide working panel artifacts for every selected shot.", params={"shot_ids": shot_ids})],
            provenance={"verifier": _VERIFIER, "checked_at": utc_now()},
        )
    source = Path(packet.contact_sheet_path)
    project_dir = Path(engine.database.project_dir).resolve()
    try:
        source = source.resolve()
        if not source.is_file() or _is_reparse_point(source):
            raise RuntimeError(f"review contact sheet is unavailable or redirected: {source}")
        output = Path(output_path).expanduser()
        if not output.is_absolute():
            output = Path.cwd() / output
        output = Path(os.path.abspath(os.fspath(output)))
        ancestor = _existing_reparse_ancestor(output)
        if ancestor is not None:
            raise RuntimeError(f"refusing redirected contact-sheet output or ancestor: {ancestor}")
        output.parent.mkdir(parents=True, exist_ok=True)
        ancestor = _existing_reparse_ancestor(output)
        if ancestor is not None:
            raise RuntimeError(f"refusing redirected contact-sheet output or ancestor: {ancestor}")
        payload = source.read_bytes()
        digest = sha256_bytes(payload)
        if output.exists():
            if _is_reparse_point(output) or not output.is_file():
                raise RuntimeError(f"contact-sheet output is not a regular file: {output}")
            observed = sha256_bytes(output.read_bytes())
            if observed != digest:
                return build_result(
                    "create_contact_sheet", target={**target, "scene_id": scene_id, "shot_ids": shot_ids},
                    checks=[make_check("contact_sheet_identity", "deterministic", "fail", "existing contact-sheet output differs; refusing overwrite", expected=digest, observed=observed)],
                    errors=[ControlError(code="contact_sheet_conflict", message=f"contact-sheet output already exists with different bytes: {output}")],
                    provenance={"verifier": _VERIFIER, "checked_at": utc_now()}, data={"output_path": str(output), "source_contact_sheet": str(source)},
                )
            idempotent = True
        else:
            _atomic_copy_bytes(payload, output)
            idempotent = False
    except (OSError, RuntimeError, ValueError) as exc:
        return build_result(
            "create_contact_sheet", target={**target, "scene_id": scene_id, "shot_ids": shot_ids},
            checks=[make_check("contact_sheet_output", "deterministic", "fail", f"could not publish contact sheet: {exc}")],
            errors=[ControlError(code="contact_sheet_write_failed", message=f"could not publish contact sheet: {exc}")],
            provenance={"verifier": _VERIFIER, "checked_at": utc_now()},
        )
    refs: list[ArtifactRef] = []
    for row in shot_rows:
        try:
            shot = resolve_shot(engine, row["id"])
        except KeyError:
            continue
        artifact = shot.get("working_artifact")
        if isinstance(artifact, ArtifactRef):
            refs.append(artifact)
    relative_output = None
    try:
        relative_output = output.relative_to(project_dir).as_posix()
    except ValueError:
        pass
    output_ref = ArtifactRef(role="contact_sheet", path=str(output), relative_path=relative_output, sha256=digest, media_type="image/png", size=len(payload))
    checks.extend([
        make_check("selector_range", "deterministic", "pass", "selector resolved to an ordered authored shot set", observed={"count": len(shot_ids), "shot_ids": shot_ids}),
        make_check("contact_sheet_atomic", "deterministic", "pass", "contact sheet was published atomically" if not idempotent else "existing identical contact sheet is already published", observed={"sha256": digest, "idempotent": idempotent}, evidence_refs=[digest]),
        make_check("semantic_review", "semantic", "not_run", "semantic review has not run", details={"contract": SemanticReviewContract().model_dump(mode="json")}),
    ])
    evidence = [_evidence_ref(output, evidence_id=f"contact:{digest[:24]}", role="contact_sheet", media_type="image/png")]
    return build_result(
        "create_contact_sheet", target={**target, "scene_id": scene_id, "shot_ids": shot_ids},
        checks=checks, artifacts=refs + [output_ref], evidence=evidence,
        provenance={"verifier": _VERIFIER, "checked_at": utc_now(), "idempotent": idempotent},
        data={"selector": selector_text, "shot_ids": shot_ids, "output_path": str(output), "source_contact_sheet": str(source), "preflight": preflight},
    )


__all__ = ["create_evidence", "create_contact_sheet"]
