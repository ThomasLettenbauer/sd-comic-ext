from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from comic_agent import Engine
from comic_agent.harnesses import configure_engine
from comic_agent.production import feed, load_script, overview, plan
from comic_agent.schemas import AdapterResult, OperationEnvelope, RequestedBy, Target
from .helpers import FakeGenerationAdapter, ScriptedDecisionProvider, WITCH_FIXTURE, import_witch


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def modular_script(tmp_path, *, music=False):
    original = json.loads(WITCH_FIXTURE.read_text())
    write(tmp_path / "parts/pages.json", original["pages"])
    original["pages"] = {"$ref": "parts/pages.json"}
    original["production"] = {
        "orchestrator": {"$ref": "config/orchestrator.json"},
        "engines": {"image": {"$ref": "config/image.json"}, "music": {"$ref": "config/music.json"}},
    }
    write(tmp_path / "config/orchestrator.json", {"harness": "main", "view": "feed"})
    write(tmp_path / "config/image.json", {"adapter": "fake"})
    if music:
        original["music"] = {"$ref": "parts/music.json"}
        write(tmp_path / "parts/music.json", {"cues": [{"prompt": "quiet piano"}]})
        write(tmp_path / "config/music.json", {"model": "example"})
    return write(tmp_path / "script.json", original)


def operation(engine, name, **params):
    return OperationEnvelope(op="run_production_engine", target=Target(project_id=engine.project_id),
                             params={"engine": name, **params})


def test_modular_optional_music_never_reads_missing_config(tmp_path):
    path = modular_script(tmp_path)
    bundle = load_script(path)
    stages = {s["engine"]: s for s in plan(bundle.script)["engines"]}
    assert stages["music"]["status"] == "skipped"
    assert stages["animation"]["status"] == "skipped"
    assert "music" not in stages["postproduction"]["depends_on"]
    assert "config/music.json" not in bundle.files
    assert stages["image"]["config"]["adapter"] == "fake"
    assert all(s["access"] == ["human", "agent"] for s in stages.values())
    assert load_script(path).fingerprint == bundle.fingerprint
    write(tmp_path / "config/image.json", {"adapter": "changed"})
    assert load_script(path).fingerprint != bundle.fingerprint


def test_enabled_music_loads_config_and_is_in_mix_dependencies(tmp_path):
    bundle = load_script(modular_script(tmp_path, music=True))
    stages = {s["engine"]: s for s in plan(bundle.script)["engines"]}
    assert stages["music"]["enabled"]
    assert "music" in stages["postproduction"]["depends_on"]
    assert "config/music.json" in bundle.files


@pytest.mark.parametrize("case", ["cycle", "escape", "pin", "missing", "unknown"])
def test_invalid_refs_fail_before_import_mutation(tmp_path, case):
    path = modular_script(tmp_path)
    value = json.loads(path.read_text())
    if case == "cycle":
        write(tmp_path / "parts/pages.json", {"$ref": "../script.json"})
    elif case == "escape":
        value["pages"] = {"$ref": "../outside.json"}
    elif case == "pin":
        value["pages"]["sha256"] = "0" * 64
    elif case == "missing":
        value["music"] = {"$ref": "missing.json"}
    else:
        value["production"]["engines"]["typo"] = {}
    write(path, value)
    with Engine.open(tmp_path / "project") as engine:
        result = engine.apply(OperationEnvelope(op="import_legacy_project", target=Target(project_id=engine.project_id),
                                               params={"script_path": str(path)}))
        assert result.status == "failed"
        assert engine.database.fetchone("SELECT COUNT(*) FROM shots")[0] == 0
        assert engine.database.fetchone("SELECT COUNT(*) FROM artifacts")[0] == 0


def test_import_snapshot_export_survives_source_edits(tmp_path):
    source = modular_script(tmp_path)
    from .helpers import create_legacy_images
    images = tmp_path / "images"
    create_legacy_images(images, [f"wn{i:03d}" for i in range(1, 6)])
    with Engine.open(tmp_path / "project") as engine:
        op = OperationEnvelope(op="import_legacy_project", target=Target(project_id=engine.project_id),
                               params={"script_path": str(source), "image_dirs": [str(images)]})
        dry = engine.apply(op.model_copy(update={"dry_run": True}))
        assert dry.status == "planned"
        assert engine.apply(op).status == "succeeded"
        write(tmp_path / "config/image.json", {"adapter": "drifted"})
        write(tmp_path / "parts/pages.json", [])
        view = overview(engine)
        assert view["orchestrator"]["harness"] == "main"
        assert next(s for s in view["engines"] if s["engine"] == "image")["config"]["adapter"] == "fake"
        exported = engine.exporter.export(project_id=engine.project_id, use_working=True)
        resolved = load_script(exported["modular_script"])
        assert len(resolved.script["pages"]) == 2
        assert resolved.script == json.loads(Path(exported["script"]).read_text())
        assert (Path(exported["output_dir"]) / "production.lock.json").exists()
        assert engine.exporter.export(project_id=engine.project_id, use_working=True) == exported
        module = Path(exported["output_dir"]) / "production/pages.json"
        write(module, [])
        with pytest.raises(ValueError, match="hash mismatch"):
            load_script(exported["modular_script"])
        with pytest.raises(FileExistsError):
            engine.exporter.export(project_id=engine.project_id, use_working=True)


def test_skipped_music_never_imports_plugin_or_creates_work(tmp_path):
    config = write(tmp_path / "runtime.json", {"production_plugins": {"music": {"factory": "does_not_exist:factory"}}})
    with Engine.open(tmp_path / "project") as engine:
        import_witch(engine, tmp_path)
        configure_engine(engine, config)
        op = operation(engine, "music")
        result = engine.apply(op)
        assert result.status == "succeeded", result
        assert result.outputs[0]["status"] == "skipped"
        assert not (engine.database.project_dir / "staging/production").exists()
        assert not engine.database.fetchone("SELECT 1 FROM jobs")
        cursor = feed(engine)["cursor"]
        assert engine.apply(op) == result
        assert feed(engine, cursor)["events"] == []


class MusicPlugin:
    def __init__(self):
        self.calls = 0
    def execute(self, request, *, staging_dir):
        self.calls += 1
        assert request["script"]["music"]["cues"]
        output = staging_dir / "score.txt"
        output.write_text("fixture score")
        return AdapterResult(status="succeeded", artifacts=[{"path": str(output), "kind": "music_score"}])


def test_agent_output_and_human_review_share_feed(tmp_path):
    path = modular_script(tmp_path, music=True)
    with Engine.open(tmp_path / "project") as engine:
        imported = engine.apply(OperationEnvelope(op="import_legacy_project", target=Target(project_id=engine.project_id), params={"script_path": str(path)}))
        assert imported.status == "succeeded"
        snapshot = overview(engine)
        plugin = MusicPlugin()
        engine.production_engines["music"] = plugin
        op = operation(engine, "music")
        generated = engine.apply(op)
        assert generated.status == "needs_human", generated
        assert generated.outputs[0]["review_required"]
        assert engine.apply(op) == generated and plugin.calls == 1
        review = operation(engine, "music", action="review", result_operation_id=str(op.operation_id), verdict="approve")
        assert engine.apply(review).status == "failed"  # agent cannot self-approve
        review = operation(engine, "music", action="review", result_operation_id=str(op.operation_id), verdict="approve")
        review.requested_by = RequestedBy(kind="human", id="editor")
        approved = engine.apply(review)
        assert approved.status == "succeeded", approved
        assert approved.outputs[0]["status"] == "approved"
        assert plugin.calls == 1
        page = feed(engine, snapshot["cursor"], limit=1)
        assert len(page["events"]) == 1
        remaining = feed(engine, page["cursor"])
        events = page["events"] + remaining["events"]
        assert len({e["id"] for e in events}) == len(events)
        assert events[-1]["payload"]["requested_by"]["id"] == "editor"
        assert events[-1]["payload"]["engine"] == "music"
        assert feed(engine, remaining["cursor"])["events"] == []


def test_overview_reflects_script_edits(tmp_path):
    with Engine.open(tmp_path / "project") as engine:
        import_witch(engine, tmp_path)
        snapshot = overview(engine)
        shot = snapshot["scenes"][0]["shots"][0]
        result = engine.apply(OperationEnvelope(op="rewrite_prompt", target=Target(project_id=engine.project_id, shot_id=shot["id"]), params={"prompt": "Changed shot"}))
        assert result.status == "succeeded"
        assert feed(engine, snapshot["cursor"])["events"]
        assert overview(engine)["scenes"][0]["shots"][0]["working_spec"] != shot["working_spec"]


def test_cli_plan_overview_and_feed(tmp_path, capsys):
    from comic_agent.cli import main
    path = modular_script(tmp_path)
    assert main(["production", "plan", "--script", str(path)]) == 0
    assert json.loads(capsys.readouterr().out)["orchestrator"]["harness"] == "main"
    with Engine.open(tmp_path / "project") as engine:
        import_witch(engine, tmp_path)
    assert main(["production", "overview", "--project-dir", str(tmp_path / "project")]) == 0
    assert len(json.loads(capsys.readouterr().out)["engines"]) == 7
    assert main(["production", "feed", "--project-dir", str(tmp_path / "project")]) == 0
    assert json.loads(capsys.readouterr().out)["events"]

def test_workflow_uses_external_image_and_qa_defaults(tmp_path):
    path = modular_script(tmp_path)
    value = json.loads(path.read_text())
    value["production"]["engines"]["qa"] = {"$ref": "config/qa.json"}
    write(path, value)
    write(tmp_path / "config/qa.json", {"budget": {"max_regeneration_rounds": 0}})
    from .helpers import create_legacy_images
    images = tmp_path / "images"
    create_legacy_images(images, [f"wn{i:03d}" for i in range(1, 6)])
    generator = FakeGenerationAdapter()
    with Engine.open(tmp_path / "project", generation_adapters=[generator], decision_provider=ScriptedDecisionProvider({"wn002"})) as engine:
        result = engine.apply(OperationEnvelope(op="import_legacy_project", target=Target(project_id=engine.project_id), params={"script_path": str(path), "image_dirs": [str(images)]}))
        assert result.status == "succeeded"
        scene = engine.database.fetchone("SELECT id FROM scenes")["id"]
        result = engine.apply(OperationEnvelope(op="run_visual_qa_workflow", target=Target(project_id=engine.project_id, scene_id=scene)))
        assert result.errors[0].code == "regeneration_budget_exhausted", result
        assert not generator.calls


def test_animation_plugin_not_called_before_still_approval(tmp_path):
    class MustNotRun:
        def execute(self, *args, **kwargs):
            pytest.fail("animation ran before still approval")
    path = modular_script(tmp_path)
    value = json.loads(path.read_text())
    value["movie"] = {}
    write(path, value)
    with Engine.open(tmp_path / "project") as engine:
        assert engine.apply(OperationEnvelope(op="import_legacy_project", target=Target(project_id=engine.project_id), params={"script_path": str(path)})).status == "succeeded"
        engine.production_engines["animation"] = MustNotRun()
        result = engine.apply(operation(engine, "animation"))
        assert result.errors[0].code == "still_approval_required"
        assert not (engine.database.project_dir / "staging/production").exists()

def test_new_context_invalidates_production_review_and_overview(tmp_path):
    path = modular_script(tmp_path, music=True)
    with Engine.open(tmp_path / "project") as engine:
        assert engine.apply(OperationEnvelope(op="import_legacy_project", target=Target(project_id=engine.project_id), params={"script_path": str(path)})).status == "succeeded"
        engine.production_engines["music"] = MusicPlugin()
        op = operation(engine, "music")
        assert engine.apply(op).status == "needs_human"
        assert next(s for s in overview(engine)["engines"] if s["engine"] == "music")["status"] == "awaiting_review"
        assert engine.apply(OperationEnvelope(op="register_context", target=Target(project_id=engine.project_id), params={"kind": "direction", "content": "The score should be tense"})).status == "succeeded"
        assert next(s for s in overview(engine)["engines"] if s["engine"] == "music")["status"] == "stale"
        review = operation(engine, "music", action="review", result_operation_id=str(op.operation_id), verdict="approve")
        review.requested_by = RequestedBy(kind="human", id="editor")
        result = engine.apply(review)
        assert result.status == "failed"
        assert "stale" in result.errors[0].message
