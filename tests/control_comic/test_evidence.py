from __future__ import annotations

import json
from pathlib import Path

from control_comic.evidence import create_evidence


def _check(result, check_id: str):
    return next(check for check in result.checks if check.check_id == check_id)


def test_evidence_is_reproducible_immutable_and_contains_adjacent_context(witch_project) -> None:
    project_dir, engine = witch_project
    evidence_root = project_dir / "evidence" / "runs"

    first = create_evidence(engine, "wn001", output_root=evidence_root)

    assert first.status in {"pass", "warn"}
    assert first.data["run_id"].startswith("ev_")
    run_dir = Path(first.data["run_dir"])
    manifest_path = run_dir / "manifest.json"
    contact_path = run_dir / "contact-sheet.png"
    assert manifest_path.is_file()
    assert contact_path.is_file()
    manifest_before = manifest_path.read_bytes()
    contact_before = contact_path.read_bytes()
    manifest = json.loads(manifest_before)
    assert manifest["content_sha256"] == first.provenance["content_sha256"]
    assert manifest["feature"] == "panel"
    assert manifest["semantic_review"]["required_fields"] == [
        "composition",
        "identity",
        "continuity",
        "prompt_fidelity",
        "artifact",
        "pass",
        "reason",
    ]
    packet_shots = manifest["packet"]["review"]["shots"]
    assert [shot["legacy_id"] for shot in packet_shots] == ["wn001", "wn002"]
    assert packet_shots[1]["boundary_only"] is True

    second = create_evidence(engine, "wn001", output_root=evidence_root)

    assert second.status in {"pass", "warn"}
    assert second.data["run_id"] == first.data["run_id"]
    assert manifest_path.read_bytes() == manifest_before
    assert contact_path.read_bytes() == contact_before
    assert _check(second, "evidence_run_identity").status == "pass"


def test_evidence_refuses_conflicting_manifest_instead_of_overwriting(witch_project) -> None:
    project_dir, engine = witch_project
    evidence_root = project_dir / "evidence" / "runs"
    first = create_evidence(engine, "wn001", output_root=evidence_root)
    assert first.data.get("run_dir")
    manifest_path = Path(first.data["run_dir"]) / "manifest.json"
    original = manifest_path.read_bytes()
    value = json.loads(original)
    value["content_sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(value), encoding="utf-8")

    conflict = create_evidence(engine, "wn001", output_root=evidence_root)

    assert conflict.status in {"fail", "error"}
    assert any(error.code == "evidence_conflict" for error in conflict.errors)
    assert json.loads(manifest_path.read_text(encoding="utf-8"))["content_sha256"] == "0" * 64


def test_evidence_rejects_hash_drift_after_run(witch_project) -> None:
    project_dir, engine = witch_project
    evidence_root = project_dir / "evidence" / "runs"
    first = create_evidence(engine, "wn001", output_root=evidence_root)
    assert first.data.get("run_dir")
    artifact_path = Path(first.artifacts[0].path)
    artifact_path.write_bytes(b"source panel changed after evidence")

    drifted = create_evidence(engine, "wn001", output_root=evidence_root)

    assert drifted.status in {"fail", "error"}
    assert any(error.code == "artifact_integrity_failed" for error in drifted.errors)
