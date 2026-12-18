from __future__ import annotations

from pathlib import Path

import pytest

from control_comic.cli import ControlCliError, _publish_preview
from conftest import invoke_cli


def _counts(engine):
    return {
        "operations": int(engine.database.fetchone("SELECT COUNT(*) FROM operations")[0]),
        "jobs": int(engine.database.fetchone("SELECT COUNT(*) FROM jobs")[0]),
    }


def test_generate_dry_run_has_no_persisted_operation_or_job(witch_project) -> None:
    project_dir, engine = witch_project
    before = _counts(engine)

    code, payload, _, _ = invoke_cli([
        "generate", "wn001", "--project-dir", str(project_dir), "--dry-run", "--json",
    ])

    assert code == 0
    assert payload["status"] == "planned"
    assert payload["provenance"]["dry_run"] is True
    assert payload["action"]["provider_executed"] is False
    assert payload["action"]["dispatch"] == "dry_run"
    assert _counts(engine) == before


def test_generate_normal_and_queue_only_report_queue_boundary(witch_project) -> None:
    project_dir, engine = witch_project
    before = _counts(engine)

    normal_code, normal, _, _ = invoke_cli([
        "generate", "wn001", "--project-dir", str(project_dir), "--json",
    ])
    queued_code, queued, _, _ = invoke_cli([
        "generate", "wn002", "--project-dir", str(project_dir), "--queue-only", "--json",
    ])

    assert normal_code == queued_code == 0
    assert normal["status"] == queued["status"] == "queued"
    assert normal["action"]["provider_executed"] is False
    assert queued["action"]["provider_executed"] is False
    assert normal["action"]["dispatch"] == "queue"
    assert queued["action"]["dispatch"] == "queue_only"
    assert _counts(engine)["operations"] == before["operations"] + 2
    assert _counts(engine)["jobs"] == before["jobs"] + 2


def test_contact_sheet_passes_inclusive_selector_to_kernel(witch_project, tmp_path: Path, monkeypatch) -> None:
    project_dir, _ = witch_project
    output = tmp_path / "range.png"
    seen: dict[str, str] = {}

    import control_comic.evidence as evidence

    def fake_create_contact_sheet(engine, selector, output_path):
        seen["selector"] = str(selector)
        seen["output"] = str(output_path)
        Path(output_path).write_bytes(b"contact-sheet")
        return {"status": "succeeded", "data": {"selected_shots": ["wn001", "wn002"]}}

    monkeypatch.setattr(evidence, "create_contact_sheet", fake_create_contact_sheet, raising=False)
    code, payload, _, _ = invoke_cli([
        "contact-sheet", "wn001:wn002", "--out", str(output),
        "--project-dir", str(project_dir), "--json",
    ])

    assert code == 0
    assert seen == {"selector": "wn001:wn002", "output": str(output.resolve())}
    assert payload["data"]["selector"] == "wn001:wn002"
    assert output.read_bytes() == b"contact-sheet"


def test_contact_sheet_real_range_contains_every_inclusive_shot(witch_project, tmp_path: Path) -> None:
    project_dir, _ = witch_project
    output = tmp_path / "real-range.png"
    code, payload, _, _ = invoke_cli([
        "contact-sheet", "wn001:wn003", "--out", str(output),
        "--project-dir", str(project_dir), "--json",
    ])

    assert code == 0
    assert payload["data"]["shot_ids"] == [
        "shot_0001_wn001", "shot_0002_wn002", "shot_0003_wn003",
    ]
    assert output.is_file()


def test_doctor_forwards_runtime_and_tool_options(tmp_path: Path, monkeypatch) -> None:
    seen: dict[str, object] = {}

    import control_comic.recovery as recovery

    def fake_doctor(project_dir, runtime_config=None, ffmpeg="ffmpeg", ffprobe="ffprobe"):
        seen.update({
            "project_dir": str(project_dir), "runtime_config": runtime_config,
            "ffmpeg": ffmpeg, "ffprobe": ffprobe,
        })
        return {"status": "succeeded", "checks": [], "errors": []}

    runtime = tmp_path / "runtime.json"
    runtime.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(recovery, "run_doctor", fake_doctor)
    code, payload, _, _ = invoke_cli([
        "doctor", "--project-dir", str(tmp_path), "--runtime-config", str(runtime),
        "--ffmpeg", "ffmpeg-custom", "--ffprobe", "ffprobe-custom", "--json",
    ])

    assert code == 0
    assert payload["status"] == "succeeded"
    assert seen == {
        "project_dir": str(tmp_path.resolve()), "runtime_config": str(runtime),
        "ffmpeg": "ffmpeg-custom", "ffprobe": "ffprobe-custom",
    }


def test_assemble_preview_is_idempotent_and_refuses_different_bytes(tmp_path: Path) -> None:
    source = tmp_path / "master.mp4"
    source.write_bytes(b"master-bytes")
    destination = tmp_path / "preview.mp4"

    class Stored:
        sha256 = "".join([])
        size = 0

    import hashlib

    Stored.sha256 = hashlib.sha256(source.read_bytes()).hexdigest()
    Stored.size = source.stat().st_size

    class Store:
        def verify(self, artifact_id):
            assert artifact_id == "artifact-master"
            return Stored()

        def path_for(self, artifact_id):
            assert artifact_id == "artifact-master"
            return source

    class FakeEngine:
        artifacts = Store()

    result = {
        "status": "needs_human",
        "outputs": [{"artifacts": [{"id": "artifact-master", "kind": "vertical_master", "media_type": "video/mp4"}]}],
    }
    first = _publish_preview(FakeEngine(), result, destination, dry_run=False)
    second = _publish_preview(FakeEngine(), result, destination, dry_run=False)
    assert first["copied"] is True
    assert second["copied"] is False
    assert destination.read_bytes() == source.read_bytes()

    destination.write_bytes(b"different")
    with pytest.raises(ControlCliError) as error:
        _publish_preview(FakeEngine(), result, destination, dry_run=False)
    assert error.value.code == "preview_conflict"
    assert destination.read_bytes() == b"different"


def test_preview_dry_run_does_not_publish(tmp_path: Path) -> None:
    destination = tmp_path / "preview.mp4"
    info = _publish_preview(object(), {"status": "planned"}, destination, dry_run=True)
    assert info["status"] == "skipped"
    assert info["reason"] == "dry_run"
    assert not destination.exists()

    unavailable = _publish_preview(
        object(), {"status": "needs_human", "outputs": [{"config": {}}]}, destination, dry_run=False,
    )
    assert unavailable["reason"] == "master_artifact_unavailable"
    assert not destination.exists()


def test_script_checks_expose_shared_contract_fields(tmp_path: Path) -> None:
    from tests.agent.helpers import WITCH_FIXTURE

    script = tmp_path / "script.json"
    script.write_bytes(WITCH_FIXTURE.read_bytes())
    code, payload, _, _ = invoke_cli(["script", "validate", str(script), "--json"])

    assert code == 0
    for check in payload["checks"]:
        assert {"check_id", "mode", "status", "message", "observed"} <= set(check)


def test_verify_assembly_forwards_ffprobe_override(tmp_path: Path, monkeypatch) -> None:
    seen: dict[str, str] = {}
    import control_comic.media as media

    def fake_verify(path, ffprobe="ffprobe"):
        seen.update({"path": str(path), "ffprobe": str(ffprobe)})
        return {"status": "succeeded", "checks": [], "errors": []}

    source = tmp_path / "movie.mp4"
    source.write_bytes(b"not-a-real-movie")
    monkeypatch.setattr(media, "verify_assembly", fake_verify)
    code, payload, _, _ = invoke_cli([
        "verify", "assembly", str(source), "--project-dir", str(tmp_path),
        "--ffprobe", "probe-custom", "--json",
    ])

    assert code == 0
    assert payload["status"] == "succeeded"
    assert seen == {"path": str(source.resolve()), "ffprobe": "probe-custom"}


@pytest.mark.parametrize("command", ["doctor", "probe", "cleanup"])
def test_deterministic_failure_exit_code_is_two_for_observation_commands(command, tmp_path: Path, monkeypatch) -> None:
    result = {
        "status": "failed",
        "deterministic_status": "fail",
        "semantic_status": "not_run",
        "checks": [{
            "check_id": "fixture.failure", "mode": "deterministic", "status": "fail",
            "message": "fixture deterministic failure", "observed": False,
        }],
        "errors": [],
    }
    if command == "doctor":
        import control_comic.recovery as recovery
        monkeypatch.setattr(recovery, "run_doctor", lambda *args, **kwargs: result)
        arguments = ["doctor", "--project-dir", str(tmp_path), "--json"]
    elif command == "probe":
        import control_comic.media as media
        monkeypatch.setattr(media, "probe_media", lambda *args, **kwargs: result)
        arguments = ["probe", str(tmp_path / "movie.mp4"), "--json"]
    else:
        import control_comic.recovery as recovery
        monkeypatch.setattr(recovery, "cleanup_staging", lambda *args, **kwargs: result)
        arguments = ["cleanup", "--project-dir", str(tmp_path), "--json"]

    code, payload, _, _ = invoke_cli(arguments)
    assert code == 2
    assert payload["status"] == "failed"
