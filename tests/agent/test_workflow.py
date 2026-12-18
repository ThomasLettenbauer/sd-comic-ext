from __future__ import annotations

import json
from pathlib import Path

from comic_agent import Engine
from comic_agent.schemas import Constraints, OperationEnvelope, RequestedBy, Target

from .helpers import FakeGenerationAdapter, ScriptedDecisionProvider, import_witch


def workflow_operation(engine: Engine, scene_id: str, *, budget: dict | None = None) -> OperationEnvelope:
    params = {"adapter": "fake", "execute_jobs": True}
    if budget:
        params["budget"] = budget
    return OperationEnvelope(
        op="run_visual_qa_workflow",
        target=Target(project_id=engine.project_id, scene_id=scene_id),
        params=params,
        constraints=Constraints(adapter="fake"),
        expected_outputs=["approved_panel_versions"],
    )


def test_offline_witchs_night_fails_targeted_shots_then_approves_without_losing_history(
    tmp_path: Path,
) -> None:
    generator = FakeGenerationAdapter()
    provider = ScriptedDecisionProvider({"wn002", "wn004"})
    with Engine.open(
        tmp_path / "project",
        project_id="prj_witch",
        generation_adapters=[generator],
        decision_provider=provider,
    ) as engine:
        import_witch(engine, tmp_path, with_images=True)
        original = {
            row["id"]: row["working_image_version_id"]
            for row in engine.database.fetchall("SELECT * FROM shots ORDER BY ordinal")
        }
        scene_id = engine.database.fetchone("SELECT id FROM scenes")["id"]
        result = engine.apply(workflow_operation(engine, scene_id))
        assert result.status == "succeeded", result.model_dump(mode="json")
        assert result.outputs[0]["status"] == "approved"
        assert result.outputs[0]["passes"] == 2
        assert result.outputs[0]["generated_variants"] == 4
        assert len(provider.calls) == 3  # initial continuity, comparison, second continuity
        assert len(generator.calls) == 4

        rows = engine.database.fetchall("SELECT * FROM shots ORDER BY ordinal")
        by_legacy = {row["legacy_id"]: row for row in rows}
        for row in rows:
            assert row["approved_image_version_id"] == row["working_image_version_id"]
        assert by_legacy["wn002"]["working_image_version_id"] != original[by_legacy["wn002"]["id"]]
        assert by_legacy["wn004"]["working_image_version_id"] != original[by_legacy["wn004"]["id"]]
        assert by_legacy["wn001"]["working_image_version_id"] == original[by_legacy["wn001"]["id"]]
        assert engine.database.execute("SELECT COUNT(*) FROM artifact_versions").fetchone()[0] == 9
        assert engine.database.execute("SELECT COUNT(*) FROM shot_spec_versions").fetchone()[0] == 7
        assert engine.database.execute(
            "SELECT COUNT(*) FROM artifacts WHERE kind='qa_contact_sheet'"
        ).fetchone()[0] == 3
        assert engine.database.execute(
            "SELECT COUNT(*) FROM artifact_edges WHERE relation='review_derivative'"
        ).fetchone()[0] >= 9
        for version_id in original.values():
            assert engine.database.fetchone("SELECT 1 FROM artifact_versions WHERE id=?", (version_id,))

        exported = engine.exporter.export(project_id=engine.project_id)
        script = json.loads(Path(exported["script"]).read_text(encoding="utf-8"))
        panel_dir = Path(exported["output_dir"]) / "panels"
        assert all((panel_dir / panel["reuse"]).is_file() for page in script["pages"] for panel in page["panels"])
        from comic import assembler

        pages = assembler.assemble_from_script_data(
            script,
            [str(panel_dir)],
            str(tmp_path / "assembled"),
            page_width=600,
            output_tag="witch-agent-test",
        )
        assert len(pages) == 2
        assert all(Path(path).is_file() for path in pages)


def test_variant_budget_exhaustion_pauses_safely_and_preserves_working_versions(
    tmp_path: Path,
) -> None:
    generator = FakeGenerationAdapter()
    provider = ScriptedDecisionProvider({"wn002"}, always_fail=True)
    with Engine.open(
        tmp_path / "project",
        project_id="prj_budget",
        generation_adapters=[generator],
        decision_provider=provider,
    ) as engine:
        import_witch(engine, tmp_path, with_images=True)
        scene_id = engine.database.fetchone("SELECT id FROM scenes")["id"]
        result = engine.apply(workflow_operation(
            engine,
            scene_id,
            budget={
                "max_regeneration_rounds": 2,
                "variants_per_failed_shot": 2,
                "max_generated_variants": 1,
                "max_batch_passes": 3,
                "comparison_chunk_size": 4,
            },
        ))
        assert result.status == "needs_human"
        assert result.errors[0].code == "variant_budget_exhausted"
        workflow = engine.database.fetchone("SELECT * FROM workflow_runs")
        assert workflow["status"] == "needs_human"
        state = json.loads(workflow["state_json"])
        assert state["generated_variants"] == 1
        assert engine.database.execute(
            "SELECT COUNT(*) FROM artifact_versions WHERE state='approved'"
        ).fetchone()[0] == 0


def test_minor_findings_do_not_block_scene_approval(tmp_path: Path) -> None:
    generator = FakeGenerationAdapter()
    provider = ScriptedDecisionProvider(set())
    with Engine.open(
        tmp_path / "project",
        project_id="prj_minor",
        generation_adapters=[generator],
        decision_provider=provider,
    ) as engine:
        import_witch(engine, tmp_path, with_images=True)
        scene_id = engine.database.fetchone("SELECT id FROM scenes")["id"]
        result = engine.apply(workflow_operation(engine, scene_id))
        assert result.status == "succeeded"
        assert result.outputs[0]["passes"] == 1
        assert result.outputs[0]["generated_variants"] == 0
        assert generator.calls == []


def test_workflow_pauses_for_harness_review_then_resumes_without_api_calls(
    tmp_path: Path,
) -> None:
    generator = FakeGenerationAdapter()
    with Engine.open(
        tmp_path / "project",
        project_id="prj_harness_review",
        generation_adapters=[generator],
    ) as engine:
        import_witch(engine, tmp_path, with_images=True)
        scene_id = engine.database.fetchone("SELECT id FROM scenes")["id"]
        workflow = workflow_operation(engine, scene_id)
        pending = engine.apply(workflow)
        assert pending.status == "needs_human"
        assert pending.errors[0].code == "agent_review_required"
        request = pending.outputs[0]
        assert request["instructions"].endswith("Do not call an external model API.")
        assert Path(request["review_packet"]["contact_sheet_path"]).is_file()
        resume_operation = OperationEnvelope.model_validate(request["resume_operation"])
        assert resume_operation.operation_id == workflow.operation_id
        assert engine.database.fetchone(
            "SELECT status FROM qa_runs WHERE id=?", (request["qa_run_id"],)
        )["status"] == "awaiting_agent"

        required = [
            shot for shot in request["review_packet"]["shots"]
            if not shot["boundary_only"]
        ]
        submitted = engine.apply(OperationEnvelope(
            op="submit_visual_review",
            target=Target(project_id=engine.project_id, scene_id=scene_id),
            params={
                "qa_run_id": request["qa_run_id"],
                "review": {
                    "batch_id": request["review_packet"]["batch_id"],
                    "verdict": "PASS",
                    "shot_reviews": [
                        {
                            "shot_id": shot["shot_id"],
                            "version_ids": shot["version_ids"],
                            "verdict": "PASS",
                        }
                        for shot in required
                    ],
                    "batch_findings": [],
                    "summary": "Reviewed visually by the Codex host harness.",
                },
            },
            requested_by=RequestedBy(kind="agent", id="codex-test-agent"),
        ))
        assert submitted.status == "succeeded", submitted.model_dump(mode="json")
        assert submitted.outputs[0]["provenance"] == {
            "provider": "codex_harness",
            "api_calls": False,
            "requested_by": {"kind": "agent", "id": "codex-test-agent"},
            "context_hash": request["review_packet"]["context_hash"],
            "schema_version": 1,
        }

        resumed = engine.apply(resume_operation)
        assert resumed.status == "succeeded", resumed.model_dump(mode="json")
        assert resumed.outputs[0]["status"] == "approved"
        assert generator.calls == []
