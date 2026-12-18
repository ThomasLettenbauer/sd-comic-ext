from __future__ import annotations

from pathlib import Path

from control_comic.project import inspect_target
from control_comic.verification import verify_continuity, verify_panel


def _check(result, check_id: str):
    return next(check for check in result.checks if check.check_id == check_id)


def test_inspect_and_verify_imported_witch_panel(witch_project) -> None:
    project_dir, engine = witch_project

    inspected = inspect_target(engine, "wn001")
    verified = verify_panel(engine, "wn001")

    assert inspected.schema_version == "control-comic/v1"
    assert inspected.status in {"pass", "warn"}
    assert inspected.target["legacy_id"] == "wn001"
    assert inspected.data["shot"]["working_artifact"].relative_path.startswith("artifacts/")
    assert verified.target["legacy_id"] == "wn001"
    assert _check(verified, "artifact_integrity").status == "pass"
    assert _check(verified, "image_decode").status == "pass"
    assert _check(verified, "image_aspect_ratio").status == "pass"
    assert Path(verified.artifacts[0].path).is_file()
    assert Path(verified.artifacts[0].path).is_relative_to(project_dir)


def test_hash_drift_is_deterministic_failure(witch_project) -> None:
    _, engine = witch_project
    baseline = verify_panel(engine, "wn001")
    artifact_path = Path(baseline.artifacts[0].path)
    artifact_path.write_bytes(b"tampered panel bytes")

    drifted = verify_panel(engine, "wn001")

    assert drifted.deterministic_status in {"fail", "error"}
    assert _check(drifted, "artifact_integrity").status == "fail"
    assert any(error.code == "artifact_integrity_failed" for error in drifted.errors)


def test_stale_spec_pointer_is_rejected(witch_project) -> None:
    _, engine = witch_project
    engine.database.execute(
        "UPDATE shots SET working_spec_version_id=? WHERE legacy_id=?",
        ("spec_missing_from_fixture", "wn001"),
    )
    engine.database.connection.commit()

    stale = verify_panel(engine, "wn001")

    assert _check(stale, "version_spec_binding").status == "fail"
    assert stale.deterministic_status == "fail"
    assert any(item.action_id == "regenerate_panel" for item in stale.recovery)


def test_continuity_keeps_semantic_review_separate(witch_project) -> None:
    _, engine = witch_project

    result = verify_continuity(engine, "wn001", "wn002")

    assert _check(result, "same_scene").status == "pass"
    assert _check(result, "ordered_adjacency").status == "pass"
    semantic = [check for check in result.checks if check.mode == "semantic"]
    assert semantic
    assert all(check.status in {"not_run", "needs_human", "needs_evaluation"} for check in semantic)
    assert not any(check.mode == "semantic" and check.status == "pass" for check in semantic)
    # The public contract may spell this as needs_evaluation or needs_human;
    # either form must remain non-passing and drive the CLI review exit path.
    assert result.status in {"warn", "needs_human", "needs_evaluation"}
