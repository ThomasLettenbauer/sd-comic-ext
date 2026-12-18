from __future__ import annotations

import json
from pathlib import Path

from tests.agent.helpers import WITCH_FIXTURE

from conftest import invoke_cli


def test_features_is_one_json_object_with_complete_loop() -> None:
    code, payload, raw, _ = invoke_cli(["features", "--json"])

    assert code == 0
    assert raw.endswith("\n")
    assert payload["schema_version"] == "control-comic/v1"
    assert payload["status"] == "succeeded"
    assert payload["loop"] == ["DO", "OBSERVE", "PROVE", "RECOVER"]
    features = payload["features"]
    assert {item["id"] for item in features} >= {
        "script-validation",
        "panel-verification",
        "continuity-review",
        "recovery",
    }
    for feature in features:
        assert feature["do"]
        assert feature["observe"]
        assert feature["prove"]
        assert feature["recover"]


def test_script_validate_is_read_only_and_success_is_machine_readable(tmp_path: Path) -> None:
    script = tmp_path / "witchs_night.json"
    script.write_bytes(WITCH_FIXTURE.read_bytes())
    before = script.read_bytes()
    before_paths = sorted(path.relative_to(tmp_path).as_posix() for path in tmp_path.rglob("*"))

    code, payload, raw, _ = invoke_cli(["script", "validate", str(script), "--json"])

    assert code == 0
    assert len(raw.splitlines()) == 1
    assert payload["command"] == "script validate"
    assert payload["status"] == "succeeded"
    assert {check["id"] for check in payload["checks"]} >= {
        "script.parse",
        "script.refs",
        "script.panels",
    }
    assert script.read_bytes() == before
    after_paths = sorted(path.relative_to(tmp_path).as_posix() for path in tmp_path.rglob("*"))
    assert after_paths == before_paths


def test_cli_errors_are_one_json_object_without_tracebacks(tmp_path: Path) -> None:
    code, payload, raw, _ = invoke_cli(
        ["script", "validate", str(tmp_path / "missing.json"), "--json"]
    )

    assert code == 1
    assert len(raw.splitlines()) == 1
    assert payload["schema_version"] == "control-comic/v1"
    assert payload["status"] == "failed"
    assert payload["errors"][0]["code"] == "script_not_found"
    assert "Traceback" not in raw


def test_features_payload_is_valid_json_not_python_repr() -> None:
    _, payload, raw, _ = invoke_cli(["features"])
    assert json.loads(raw) == payload


def test_project_observe_verify_and_evidence_commands_are_json_only(witch_project) -> None:
    project_dir, _ = witch_project

    inspect_code, inspected, inspect_raw, _ = invoke_cli(
        ["inspect", "wn001", "--project-dir", str(project_dir), "--json"]
    )
    panel_code, panel, panel_raw, _ = invoke_cli(
        ["verify", "panel", "wn001", "--project-dir", str(project_dir), "--json"]
    )
    evidence_code, evidence, evidence_raw, _ = invoke_cli(
        ["evidence", "wn001", "--project-dir", str(project_dir), "--json"]
    )

    assert inspect_code == 0
    assert panel_code == 0
    assert evidence_code == 0
    assert len(inspect_raw.splitlines()) == len(panel_raw.splitlines()) == len(evidence_raw.splitlines()) == 1
    assert inspected["target"]["legacy_id"] == "wn001"
    assert any(check["check_id"] == "artifact_integrity" for check in panel["checks"])
    assert Path(evidence["data"]["run_dir"]).joinpath("manifest.json").is_file()


def test_continuity_without_matching_semantic_proof_requires_evaluation(witch_project) -> None:
    project_dir, _ = witch_project

    code, payload, raw, _ = invoke_cli(
        [
            "verify",
            "continuity",
            "wn001",
            "wn002",
            "--project-dir",
            str(project_dir),
            "--json",
        ]
    )

    assert len(raw.splitlines()) == 1
    assert payload["status"] in {"needs_evaluation", "needs_human"}
    assert code == 3
    assert any(
        check["mode"] == "semantic" and check["status"] in {"not_run", "needs_evaluation", "needs_human"}
        for check in payload["checks"]
    )


def test_contact_sheet_command_publishes_requested_adjacent_derivative(witch_project, tmp_path: Path) -> None:
    project_dir, _ = witch_project
    output = tmp_path / "adjacent.png"

    code, payload, raw, _ = invoke_cli(
        [
            "contact-sheet",
            "wn001:wn002",
            "--out",
            str(output),
            "--project-dir",
            str(project_dir),
            "--json",
        ]
    )

    assert len(raw.splitlines()) == 1
    assert code == 0
    assert payload["status"] in {"succeeded", "pass", "warn"}
    assert output.is_file()
