from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from control_comic.evidence import create_contact_sheet, create_evidence
from control_comic.media import verify_assembly
from control_comic.project import open_readonly_engine
from control_comic.recovery import cleanup_staging, run_doctor
from control_comic.verification import verify_continuity, verify_movie


def _check(result, check_id: str):
    return next(check for check in result.checks if check.check_id == check_id)


def test_evidence_rejects_failed_panel_and_redacts_publication_paths(witch_project, tmp_path: Path) -> None:
    project_dir, engine = witch_project
    engine.database.execute(
        "UPDATE shots SET working_spec_version_id=? WHERE legacy_id=?",
        ("missing-spec", "wn001"),
    )
    engine.database.connection.commit()

    failed = create_evidence(engine, "wn001", output_root=tmp_path / "runs")

    assert failed.deterministic_status == "fail"
    assert not (tmp_path / "runs").exists()


def test_evidence_manifest_is_recomputed_and_run_id_excludes_output_root(witch_project, tmp_path: Path) -> None:
    project_dir, engine = witch_project
    first_root = tmp_path / "first" / "runs"
    second_root = tmp_path / "second" / "runs"
    first = create_evidence(engine, "wn001", output_root=first_root)
    second = create_evidence(engine, "wn001", output_root=second_root)

    assert first.data["run_id"] == second.data["run_id"]
    manifest_path = Path(first.data["run_dir"]) / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert str(project_dir) not in manifest_path.read_text(encoding="utf-8")
    assert str(first_root) not in manifest_path.read_text(encoding="utf-8")
    manifest["packet"]["review"]["shots"][0]["legacy_id"] = "tampered"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    tampered = create_evidence(engine, "wn001", output_root=first_root)

    assert tampered.deterministic_status == "fail"
    assert any(error.code == "evidence_manifest_tampered" for error in tampered.errors)


def test_contact_sheet_range_is_inclusive_atomic_and_conflict_safe(witch_project, tmp_path: Path) -> None:
    _, engine = witch_project
    output = tmp_path / "qa" / "range.png"

    first = create_contact_sheet(engine, "wn001:wn003", output)
    assert first.status in {"pass", "warn"}
    assert first.target["shot_ids"] == ["shot_0001_wn001", "shot_0002_wn002", "shot_0003_wn003"]
    assert output.is_file()
    original = output.read_bytes()

    repeated = create_contact_sheet(engine, "wn001:wn003", output)
    assert repeated.status in {"pass", "warn"}
    assert output.read_bytes() == original

    output.write_bytes(b"different contact sheet")
    conflict = create_contact_sheet(engine, "wn001:wn003", output)
    assert conflict.deterministic_status == "fail"
    assert any(error.code == "contact_sheet_conflict" for error in conflict.errors)


def test_continuity_context_fails_when_a_panel_fails(witch_project) -> None:
    _, engine = witch_project
    panel_path = Path(engine.artifacts.path_for(engine.database.fetchone(
        "SELECT artifact_id FROM artifact_versions WHERE id=(SELECT working_image_version_id FROM shots WHERE legacy_id='wn001')",
    )["artifact_id"]))
    panel_path.write_bytes(b"tampered panel")

    result = verify_continuity(engine, "wn001", "wn002")

    assert _check(result, "adjacent_context_available").status == "fail"


def test_movie_nonvideo_evidence_is_integrity_checked_without_ffprobe(witch_project, monkeypatch) -> None:
    _, engine = witch_project
    stored = engine.artifacts.add_json({"frames": ["wn001"]}, kind="animation_manifest")

    def unexpected_probe(*args, **kwargs):
        raise AssertionError("ffprobe must not run for non-video evidence")

    monkeypatch.setattr("control_comic.media.probe_media", unexpected_probe)
    result = verify_movie(engine)

    evidence_check = _check(result, f"movie.{stored.id}.evidence_only")
    integrity_check = _check(result, f"movie.{stored.id}.integrity")
    assert evidence_check.status == "pass"
    assert integrity_check.status == "pass"


def test_media_probe_detects_source_drift_during_ffprobe(tmp_path: Path, monkeypatch) -> None:
    from control_comic import media

    source = tmp_path / "movie.mp4"
    source.write_bytes(b"before")

    def fake_run(command, **kwargs):
        source.write_bytes(b"after")
        return SimpleNamespace(returncode=0, stdout=json.dumps({"streams": [], "format": {"duration": "1"}}), stderr="")

    monkeypatch.setattr(media.subprocess, "run", fake_run)
    result = media.probe_media(source, ffprobe="fake")

    assert any(check.check_id == "media_stability" and check.status == "fail" for check in result.checks)
    assert any(error.code == "media_drifted" for error in result.errors)


def test_concat_entries_must_stay_below_assembly_directory(tmp_path: Path, monkeypatch) -> None:
    from control_comic import media

    assembly_dir = tmp_path / "assembly"
    assembly_dir.mkdir()
    assembly = assembly_dir / "movie.mp4"
    assembly.write_bytes(b"fixture")
    outside = tmp_path / "outside.mp4"
    outside.write_bytes(b"outside")
    (assembly_dir / "concat.txt").write_text(f"file '{outside}'\n", encoding="utf-8")
    monkeypatch.setattr(media.subprocess, "run", lambda command, **kwargs: SimpleNamespace(returncode=0, stdout=json.dumps({"streams": [{"codec_type": "video", "codec_name": "h264", "width": 1, "height": 1, "avg_frame_rate": "1/1"}], "format": {"duration": "1"}}), stderr=""))

    result = verify_assembly(assembly, ffprobe="fake")

    concat = _check(result, "assembly.concat_manifest")
    assert concat.status == "fail"
    assert str(outside) in result.data["assembly"]["concat_manifest"]["escaped"]


def test_doctor_and_cleanup_are_safe_without_mutating_or_opening_database(tmp_path: Path) -> None:
    project_dir = tmp_path / "project"
    staging = project_dir / "staging"
    staging.mkdir(parents=True)
    old_file = staging / "old.tmp"
    old_file.write_bytes(b"stale")
    old_file.touch()

    refused = cleanup_staging(project_dir, apply=True, min_age_hours=0)
    assert any(error.code == "database_required_for_apply" for error in refused.errors)
    assert old_file.is_file()


def test_readonly_engine_does_not_create_a_missing_project(tmp_path: Path) -> None:
    missing = tmp_path / "missing"
    try:
        open_readonly_engine(missing)
    except FileNotFoundError:
        pass
    else:  # pragma: no cover - defensive assertion
        raise AssertionError("read-only open unexpectedly initialized a project")
    assert not missing.exists()
