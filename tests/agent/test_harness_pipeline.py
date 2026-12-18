from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

from comic_agent import Engine
from comic_agent.harnesses import CommandHarness, CommandReviewProvider, ReviewPool, configure_engine
from comic_agent.schemas import OperationEnvelope, Target
from .helpers import FakeGenerationAdapter, ScriptedDecisionProvider, import_witch
from .test_workflow import workflow_operation


def submit(engine, request, provider):
    from comic_agent.schemas import ReviewPacket
    packet = ReviewPacket.model_validate(request["review_packet"])
    decision = provider.inspect(packet)
    result = engine.apply(OperationEnvelope(
        op="submit_visual_review", target=Target(project_id=engine.project_id, scene_id=packet.scene_id),
        params={"qa_run_id": request["qa_run_id"], "review": decision.review.model_dump(mode="json")},
    ))
    assert result.status == "succeeded", result


def test_harness_round_trip_survives_comparison_pause_and_restart(tmp_path):
    generator = FakeGenerationAdapter()
    provider = ScriptedDecisionProvider({"wn002", "wn004"})
    project = tmp_path / "project"
    with Engine.open(project, generation_adapters=[generator]) as engine:
        import_witch(engine, tmp_path)
        scene = engine.database.fetchone("SELECT id FROM scenes")["id"]
        op = workflow_operation(engine, scene)
        first = engine.apply(op)
        submit(engine, first.outputs[0], provider)
        second = engine.apply(op)
        assert second.errors[0].code == "agent_review_required"
        assert len(generator.calls) == 4
        submit(engine, second.outputs[0], provider)
    with Engine.open(project, generation_adapters=[generator]) as engine:
        third = engine.apply(op)
        assert third.errors[0].code == "agent_review_required", third
        assert len(generator.calls) == 4
        submit(engine, third.outputs[0], provider)
        result = engine.apply(op)
        assert result.status == "succeeded", result
        assert result.outputs[0]["passes"] == 2
        assert result.outputs[0]["generated_variants"] == 4
        assert len(result.outputs[0]["stage_usage"]["comparison"]["tasks"]) == 1
        assert result.outputs[0]["handoff"]["requires_human_review"]
        assert engine.apply(op) == result


def test_queue_only_dispatches_all_shots_then_all_variants(tmp_path):
    generator = FakeGenerationAdapter()
    provider = ScriptedDecisionProvider({"wn002", "wn004"})
    with Engine.open(tmp_path / "project", generation_adapters=[generator], decision_provider=provider) as engine:
        import_witch(engine, tmp_path, with_images=False)
        scene = engine.database.fetchone("SELECT id FROM scenes")["id"]
        op = workflow_operation(engine, scene)
        op.params["execute_jobs"] = False
        result = engine.apply(op)
        assert result.errors[0].code == "worker_required"
        assert len(result.outputs[0]["jobs"]) == 5
        assert not generator.calls
        # Polling is safe and consumes no new task reservations.
        assert engine.apply(op).errors[0].code == "worker_required"
        while engine.run_worker_once():
            pass
        result = engine.apply(op)
        assert result.errors[0].code == "worker_required", result
        assert len(result.outputs[0]["jobs"]) == 4
        while engine.run_worker_once():
            pass
        result = engine.apply(op)
        assert result.status == "succeeded", result
        assert result.outputs[0]["generated_variants"] == 4
        assert len(generator.calls) == 9


@pytest.mark.parametrize("stage", ["generation", "qa", "revision", "comparison"])
def test_stage_task_budget_stops_before_work(tmp_path, stage):
    generator = FakeGenerationAdapter()
    provider = ScriptedDecisionProvider({"wn002"})
    with Engine.open(tmp_path / "project", generation_adapters=[generator], decision_provider=provider) as engine:
        import_witch(engine, tmp_path)
        scene = engine.database.fetchone("SELECT id FROM scenes")["id"]
        result = engine.apply(workflow_operation(engine, scene, budget={"stages": {stage: {"max_tasks": 0}}}))
        assert result.status == "needs_human", result
        assert result.errors[0].code == "stage_budget_exhausted"
        assert result.errors[0].details["stage"] == stage
        assert not engine.database.fetchone("SELECT 1 FROM shots WHERE approved_image_version_id IS NOT NULL")


def test_stage_time_budget_stops_next_task(tmp_path, monkeypatch):
    from comic_agent.workflows import visual_qa
    ticks = iter(range(1000))
    monkeypatch.setattr(visual_qa.time, "monotonic", lambda: next(ticks))
    generator = FakeGenerationAdapter()
    with Engine.open(tmp_path / "project", generation_adapters=[generator],
                     decision_provider=ScriptedDecisionProvider({"wn002"})) as engine:
        import_witch(engine, tmp_path)
        scene = engine.database.fetchone("SELECT id FROM scenes")["id"]
        result = engine.apply(workflow_operation(engine, scene, budget={"stages": {"generation": {"max_seconds": 0.5}}}))
        assert result.errors[0].code == "stage_budget_exhausted", result
        assert len(generator.calls) == 1


def harness_script(tmp_path):
    script = tmp_path / "harness.py"
    script.write_text('''import json, sys, time
request = json.load(sys.stdin)
p = request["review_packet"]
mode = sys.argv[1]
if mode == "timeout": time.sleep(5)
if mode == "invalid": print("not json"); sys.exit(0)
print(json.dumps({"batch_id": "wrong" if mode == "stale" else p["batch_id"], "verdict": "PASS",
 "shot_reviews": [{"shot_id": s["shot_id"], "version_ids": s["version_ids"], "verdict": "PASS",
 "recommended_version_id": s["version_ids"][0 if mode == "first" else -1]} for s in p["shots"]]}))
''', encoding="utf-8")
    return script


def packet_for(engine, *, candidates=None):
    scene = engine.database.fetchone("SELECT id FROM scenes")["id"]
    return engine.reviews.build_packet(project_id=engine.project_id, scene_id=scene,
                                      batch=engine.reviews.scene_batches(scene)[0], pass_number=1,
                                      candidates=candidates)[0]


def test_real_command_pool_and_config_routing(tmp_path):
    script = harness_script(tmp_path)
    config = tmp_path / "runtime.json"
    config.write_text(json.dumps({"generation_plugins": [{"factory": "tests.agent.helpers:FakeGenerationAdapter"}],
        "stages": {stage: {"max_workers": 2, "harnesses": [
            {"name": "one", "argv": [sys.executable, str(script), "pass"]},
            {"name": "two", "argv": [sys.executable, str(script), "pass"]},
        ]} for stage in ["qa", "comparison", "revision"]}}))
    with Engine.open(tmp_path / "project") as engine:
        configure_engine(engine, config)
        import_witch(engine, tmp_path)
        scene = engine.database.fetchone("SELECT id FROM scenes")["id"]
        result = engine.apply(workflow_operation(engine, scene))
        assert result.status == "succeeded", result
        assert set(engine.stage_providers) == {"qa", "comparison", "revision"}
        qa = engine.database.fetchone("SELECT * FROM qa_runs")
        assert qa["provider"] == "command_pool:qa"
        record = json.loads(engine.artifacts.path_for(qa["response_artifact_id"]).read_text())
        assert len(record["raw_response"]["reviews"]) == 2


@pytest.mark.parametrize("mode", ["invalid", "stale", "timeout"])
def test_command_failure_pauses_without_approval_or_retry(tmp_path, mode):
    script = harness_script(tmp_path)
    with Engine.open(tmp_path / "project", generation_adapters=[FakeGenerationAdapter()]) as engine:
        import_witch(engine, tmp_path)
        engine.stage_providers["qa"] = CommandReviewProvider("qa", ReviewPool(harnesses=[CommandHarness(
            name=mode, argv=[sys.executable, str(script), mode], timeout_seconds=0.1 if mode == "timeout" else 5,
        )]), tmp_path)
        scene = engine.database.fetchone("SELECT id FROM scenes")["id"]
        op = workflow_operation(engine, scene)
        result = engine.apply(op)
        assert result.status == "needs_human", result
        assert result.errors[0].code == "harness_unresolved"
        assert engine.apply(op) == result
        assert not engine.database.fetchone("SELECT 1 FROM shots WHERE approved_image_version_id IS NOT NULL")


def test_revision_provider_receives_qa_findings(tmp_path):
    class RevisionProvider(ScriptedDecisionProvider):
        name = "revision_test"
        def inspect(self, packet):
            assert packet.context[-1]["kind"] == "qa_findings"
            response = super().inspect(packet)
            response.review.shot_reviews[1].suggested_operations[0].params["prompt"] = "Dedicated revision harness prompt"
            return response
    revision = RevisionProvider({"wn002"})
    with Engine.open(tmp_path / "project", generation_adapters=[FakeGenerationAdapter()],
                     decision_provider=ScriptedDecisionProvider({"wn002"})) as engine:
        import_witch(engine, tmp_path)
        engine.stage_providers["revision"] = revision
        scene = engine.database.fetchone("SELECT id FROM scenes")["id"]
        result = engine.apply(workflow_operation(engine, scene))
        assert result.status == "succeeded", result
        assert len(revision.calls) == 1
        assert "Dedicated revision harness prompt" in engine.database.fetchone(
            "SELECT spec_json FROM shot_spec_versions ORDER BY rowid DESC LIMIT 1")["spec_json"]


def test_project_initialization_two_processes(tmp_path):
    from comic_agent.core.db import ProjectDatabase
    project = tmp_path / "project"
    ProjectDatabase(project).close()  # migrate before synchronizing empty-project initialization
    code = "from comic_agent.core.db import ProjectDatabase; import sys; d=ProjectDatabase(sys.argv[1]); sys.stdin.readline(); print(d.ensure_project()['id']); d.close()"
    processes = [subprocess.Popen([sys.executable, "-c", code, str(project)], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for _ in range(2)]
    for process in processes:
        process.stdin.write("go\n")
        process.stdin.flush()
    results = [process.communicate(timeout=20) for process in processes]
    assert all(p.returncode == 0 for p in processes), results
    assert results[0][0] == results[1][0]
    with ProjectDatabase(project) as database:
        assert database.fetchone("SELECT COUNT(*) FROM projects")[0] == 1

def test_pool_disagreement_requires_human_and_preserves_individual_reviews(tmp_path):
    from comic_agent.schemas import ReviewPacket, ReviewShot
    script = harness_script(tmp_path)
    packet = ReviewPacket(batch_id="batch", project_id="project", scene_id="scene", pass_number=1,
                          context_hash="evidence", shots=[ReviewShot(shot_id="shot", legacy_id="one", ordinal=0,
                          spec={}, version_ids=["old", "new"], artifact_paths=[])])
    provider = CommandReviewProvider("comparison", ReviewPool(max_workers=2, harnesses=[
        CommandHarness(name="first", argv=[sys.executable, str(script), "first"]),
        CommandHarness(name="last", argv=[sys.executable, str(script), "last"]),
    ]), tmp_path)
    response = provider.inspect(packet)
    assert response.review.verdict == "NEEDS_HUMAN"
    assert response.review.shot_reviews[0].recommended_version_id is None
    assert len(response.raw_response["reviews"]) == 2


def test_resume_cannot_replace_saved_budgets(tmp_path):
    generator = FakeGenerationAdapter()
    with Engine.open(tmp_path / "project", generation_adapters=[generator]) as engine:
        import_witch(engine, tmp_path)
        scene = engine.database.fetchone("SELECT id FROM scenes")["id"]
        op = workflow_operation(engine, scene, budget={"stages": {"generation": {"max_tasks": 0}}})
        pending = engine.apply(op)
        submit(engine, pending.outputs[0], ScriptedDecisionProvider({"wn002"}))
        op.params["budget"] = {}  # Caller edits do not enlarge an existing run's resource allocation.
        result = engine.apply(op)
        assert result.errors[0].code == "stage_budget_exhausted"
        assert not generator.calls


def test_cli_accepts_generation_plugin_and_runtime_config(tmp_path, capsys):
    from comic_agent.cli import main
    config = tmp_path / "runtime.json"
    config.write_text(json.dumps({"generation_plugins": [{"factory": "tests.agent.helpers:FakeGenerationAdapter"}]}))
    assert main(["worker", "--project-dir", str(tmp_path / "project"), "--adapter", "fake",
                 "--runtime-config", str(config), "--once"]) == 0
    assert json.loads(capsys.readouterr().out)["processed"] == 0
