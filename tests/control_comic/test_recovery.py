from __future__ import annotations

import os
from pathlib import Path
import time

from control_comic.recovery import cleanup_staging, run_doctor
from conftest import invoke_cli


def _check(result, check_id: str):
    return next(check for check in result.checks if check.check_id == check_id)


def test_doctor_reports_integrity_pointer_and_staging_issues_without_mutation(witch_project) -> None:
    project_dir, engine = witch_project
    staging_file = project_dir / "staging" / "orphan.tmp"
    staging_file.write_bytes(b"staged work")
    old_mtime = time.time() - 48 * 3600
    os.utime(staging_file, (old_mtime, old_mtime))

    artifact_id = str(engine.database.fetchone(
        "SELECT artifact_id FROM artifact_versions WHERE shot_id=(SELECT id FROM shots WHERE legacy_id=?) LIMIT 1",
        ("wn001",),
    )["artifact_id"])
    artifact_path = engine.artifacts.path_for(artifact_id)
    artifact_before = artifact_path.read_bytes()
    artifact_path.write_bytes(b"doctor should report this drift")
    engine.database.execute(
        "UPDATE shots SET approved_image_version_id=? WHERE legacy_id=?",
        ("missing-approved-version", "wn001"),
    )
    engine.database.connection.commit()
    db_revision = int(engine.database.project()["revision"])

    result = run_doctor(project_dir)

    assert _check(result, "artifact_integrity").status == "fail"
    assert _check(result, "version_pointers").status == "fail"
    assert _check(result, "staging_scan").status in {"pass", "warn"}
    assert str(staging_file) in {item["path"] for item in result.data["staging"]["files"]}
    assert staging_file.read_bytes() == b"staged work"
    assert artifact_path.read_bytes() != artifact_before
    assert int(engine.database.project()["revision"]) == db_revision


def test_cleanup_defaults_to_dry_run_and_apply_is_age_and_root_confined(witch_project) -> None:
    project_dir, _ = witch_project
    staging = project_dir / "staging"
    old_file = staging / "eligible.tmp"
    fresh_file = staging / "fresh.tmp"
    retained_dir = staging / "retained-dir"
    old_file.write_bytes(b"old")
    fresh_file.write_bytes(b"fresh")
    retained_dir.mkdir()
    (retained_dir / "nested.tmp").write_bytes(b"nested")
    old_mtime = time.time() - 72 * 3600
    os.utime(old_file, (old_mtime, old_mtime))

    dry_run = cleanup_staging(project_dir, apply=False, min_age_hours=24)

    assert old_file.exists()
    assert fresh_file.exists()
    assert dry_run.target["apply"] is False
    assert str(old_file) in {item["path"] for item in dry_run.data["candidates"]}
    assert dry_run.data["removed"] == []
    assert any(item.action_id == "apply_staging_cleanup" for item in dry_run.recovery)

    applied = cleanup_staging(project_dir, apply=True, min_age_hours=24)

    assert not old_file.exists()
    assert fresh_file.exists()
    assert retained_dir.is_dir()
    assert (retained_dir / "nested.tmp").exists()
    assert str(old_file) in applied.data["removed"]
    assert str(fresh_file) in {item["path"] for item in applied.data["skipped"]}


def test_doctor_and_cleanup_cli_emit_one_json_object(witch_project) -> None:
    project_dir, _ = witch_project

    doctor_code, doctor, doctor_raw, _ = invoke_cli(
        ["doctor", "--project-dir", str(project_dir), "--json"]
    )
    cleanup_code, cleanup, cleanup_raw, _ = invoke_cli(
        ["cleanup", "--project-dir", str(project_dir), "--json"]
    )

    assert doctor_code == 0
    assert cleanup_code == 0
    assert len(doctor_raw.splitlines()) == len(cleanup_raw.splitlines()) == 1
    assert any(check["check_id"] == "project_database" for check in doctor["checks"])
    assert cleanup["target"]["apply"] is False
    assert cleanup["data"]["removed"] == []
