from __future__ import annotations

from pathlib import Path
import hashlib
import json

import pytest
from pydantic import ValidationError
from PIL import Image

from comic_agent import Engine
from comic_agent.adapters.base import PreSubmitFailure
from comic_agent.io.legacy import LegacyImporter
from comic_agent.qa import partition_scene
from comic_agent.schemas import Constraints, OperationEnvelope, Target

from .helpers import FakeGenerationAdapter, WITCH_FIXTURE, create_legacy_images, import_witch


def test_strict_operation_schema_rejects_unknown_fields() -> None:
    with pytest.raises(ValidationError):
        OperationEnvelope.model_validate({
            "schema_version": 1,
            "op": "generate_panel",
            "target": {"project_id": "p", "shot_id": "s"},
            "surprise": True,
        })


def test_import_preserves_unknown_legacy_fields_and_scoped_context(tmp_path: Path) -> None:
    script_value = json.loads(WITCH_FIXTURE.read_text(encoding="utf-8"))
    identity = tmp_path / "mara-identity.png"
    Image.new("RGB", (48, 64), (40, 70, 110)).save(identity)
    script_value["characters"]["mara"]["identity_reference"] = identity.name
    script_value["prose"] = "Mara follows a road that remembers her footsteps."
    script_value["pages"][0]["panels"][0]["direction"] = "Keep the gate dominant in frame."
    script = tmp_path / "comic.json"
    script.write_text(json.dumps(script_value), encoding="utf-8")
    with Engine.open(tmp_path / "project", project_id="prj_fixture") as engine:
        result = engine.apply(OperationEnvelope(
            op="import_legacy_project",
            target=Target(project_id=engine.project_id),
            params={"script_path": str(script)},
        ))
        assert result.status == "succeeded", result.model_dump(mode="json")
        assert result.outputs[0]["shot_count"] == 5
        assert result.outputs[0]["scene_count"] == 1
        assert result.warnings
        shot = engine.database.fetchone(
            "SELECT working_spec_version_id FROM shots WHERE legacy_id='wn002'"
        )
        spec = engine.database.fetchone(
            "SELECT spec_json FROM shot_spec_versions WHERE id=?",
            (shot["working_spec_version_id"],),
        )["spec_json"]
        assert '"migration_unknown":"retain me"' in spec
        assert engine.database.fetchone(
            "SELECT 1 FROM context_resources WHERE kind='identity' AND scope_type='project'"
        )
        assert engine.database.fetchone(
            "SELECT 1 FROM context_resources WHERE kind='prose' AND scope_type='project'"
        )
        assert engine.database.fetchone(
            "SELECT 1 FROM context_resources WHERE kind='direction' AND scope_type='shot'"
        )
        assert engine.database.fetchone(
            "SELECT 1 FROM artifacts WHERE kind='context_identity'"
        )


def test_dry_run_has_no_state_or_filesystem_side_effects_and_job_ids_are_canonical(
    tmp_path: Path,
) -> None:
    adapter = FakeGenerationAdapter()
    with Engine.open(
        tmp_path / "project", project_id="prj_dry", generation_adapters=[adapter]
    ) as engine:
        import_witch(engine, tmp_path, with_images=True)
        shot = engine.database.fetchone("SELECT * FROM shots ORDER BY ordinal LIMIT 1")
        before_counts = {
            table: engine.database.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            for table in ("operations", "jobs", "artifacts", "artifact_versions")
        }
        before_files = sorted(str(path.relative_to(engine.database.project_dir)) for path in engine.database.project_dir.rglob("*"))
        first = engine.apply(OperationEnvelope(
            op="generate_variant",
            target=Target(
                project_id=engine.project_id, scene_id=shot["scene_id"], shot_id=shot["id"]
            ),
            params={"adapter": "fake", "variant_index": 7},
            constraints=Constraints(adapter="fake"),
            expected_outputs=["panel_image"],
            dry_run=True,
        ))
        second = engine.apply(OperationEnvelope(
            op="generate_variant",
            target=Target(
                project_id=engine.project_id, scene_id=shot["scene_id"], shot_id=shot["id"]
            ),
            params={"adapter": "fake", "variant_index": 7},
            constraints=Constraints(adapter="fake"),
            expected_outputs=["panel_image"],
            dry_run=True,
        ))
        assert first.status == second.status == "planned"
        assert first.job_id == second.job_id
        parent = engine.database.fetchone(
            "SELECT a.sha256 FROM artifact_versions v JOIN artifacts a ON a.id=v.artifact_id "
            "WHERE v.id=?", (shot["working_image_version_id"],),
        )
        assert parent["sha256"] in first.outputs[0]["input_hashes"]
        assert first.outputs[0]["payload"]["init_image_sha256"] == parent["sha256"]
        assert first.outputs[0]["payload"]["parent_version_id"] == shot["working_image_version_id"]
        after_counts = {
            table: engine.database.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            for table in before_counts
        }
        after_files = sorted(str(path.relative_to(engine.database.project_dir)) for path in engine.database.project_dir.rglob("*"))
        assert after_counts == before_counts
        assert after_files == before_files
        assert adapter.calls == []


def test_approved_pointer_survives_new_working_version_and_can_roll_back(tmp_path: Path) -> None:
    adapter = FakeGenerationAdapter()
    with Engine.open(
        tmp_path / "project", project_id="prj_versions", generation_adapters=[adapter]
    ) as engine:
        import_witch(engine, tmp_path, with_images=True)
        scene = engine.database.fetchone("SELECT id FROM scenes")
        shot = engine.database.fetchone("SELECT * FROM shots ORDER BY ordinal LIMIT 1")
        approved, _ = engine.artifacts.approve_scene(
            project_id=engine.project_id, scene_id=scene["id"]
        )
        original = approved[0]
        queued = engine.apply(OperationEnvelope(
            op="regenerate_panel",
            target=Target(
                project_id=engine.project_id, scene_id=scene["id"], shot_id=shot["id"]
            ),
            params={"adapter": "fake", "seed": 999},
            constraints=Constraints(adapter="fake"),
        ))
        assert queued.status == "queued"
        engine.run_worker_once(adapters=["fake"])
        changed = engine.database.fetchone("SELECT * FROM shots WHERE id=?", (shot["id"],))
        assert changed["working_image_version_id"] != original
        assert changed["approved_image_version_id"] == original
        engine.artifacts.select_working(
            project_id=engine.project_id,
            shot_id=shot["id"],
            version_id=original,
            expected_current=changed["working_image_version_id"],
        )
        assert engine.database.fetchone(
            "SELECT working_image_version_id FROM shots WHERE id=?", (shot["id"],)
        )[0] == original


def test_semantic_job_deduplication_and_expired_lease_reconciliation(tmp_path: Path) -> None:
    adapter = FakeGenerationAdapter()
    with Engine.open(
        tmp_path / "project", project_id="prj_queue", generation_adapters=[adapter]
    ) as engine:
        import_witch(engine, tmp_path, with_images=True)
        shot = engine.database.fetchone("SELECT * FROM shots ORDER BY ordinal LIMIT 1")
        def operation() -> OperationEnvelope:
            return OperationEnvelope(
                op="generate_variant",
                target=Target(
                    project_id=engine.project_id, scene_id=shot["scene_id"], shot_id=shot["id"]
                ),
                params={"adapter": "fake", "variant_index": 3},
                constraints=Constraints(adapter="fake"),
            )
        first = engine.apply(operation())
        second = engine.apply(operation())
        assert first.job_id == second.job_id
        assert engine.database.execute("SELECT COUNT(*) FROM jobs").fetchone()[0] == 1
        claim = engine.jobs.claim(owner="crash-test", adapters=["fake"], lease_seconds=1)
        assert claim and claim.id == first.job_id
        assert engine.jobs.reap_expired(now_epoch=claim.lease_expires_at + 1) == [claim.id]
        assert engine.jobs.get(claim.id)["status"] == "reconciling"
        assert engine.jobs.claim(owner="other", adapters=["fake"]) is None


def test_verified_pre_submit_failure_retries_without_duplicate_job(tmp_path: Path) -> None:
    class FailsBeforeSubmitOnce(FakeGenerationAdapter):
        def __init__(self) -> None:
            super().__init__()
            self.attempts = 0

        def execute(self, payload, *, staging_dir, remote_id=None, on_remote_id=None):
            self.attempts += 1
            if self.attempts == 1:
                raise PreSubmitFailure("fixture failed before submission")
            return super().execute(
                payload, staging_dir=staging_dir, remote_id=remote_id,
                on_remote_id=on_remote_id,
            )

    adapter = FailsBeforeSubmitOnce()
    with Engine.open(
        tmp_path / "project", project_id="prj_retry", generation_adapters=[adapter]
    ) as engine:
        import_witch(engine, tmp_path, with_images=True)
        shot = engine.database.fetchone("SELECT * FROM shots ORDER BY ordinal LIMIT 1")
        queued = engine.apply(OperationEnvelope(
            op="regenerate_panel",
            target=Target(
                project_id=engine.project_id, scene_id=shot["scene_id"], shot_id=shot["id"]
            ),
            params={"adapter": "fake"},
            constraints=Constraints(adapter="fake", max_attempts=2),
        ))
        first = engine.run_worker_once(adapters=["fake"])
        assert first["status"] == "queued"
        second = engine.run_worker_once(adapters=["fake"])
        assert second["status"] == "succeeded"
        assert adapter.attempts == 2
        assert engine.database.execute("SELECT COUNT(*) FROM jobs").fetchone()[0] == 1
        assert engine.database.execute(
            "SELECT COUNT(*) FROM job_attempts WHERE job_id=?", (queued.job_id,)
        ).fetchone()[0] == 2


def test_stale_revision_conflicts_without_mutation(tmp_path: Path) -> None:
    with Engine.open(tmp_path / "project", project_id="prj_conflict") as engine:
        import_witch(engine, tmp_path, with_images=True)
        shot = engine.database.fetchone("SELECT * FROM shots ORDER BY ordinal LIMIT 1")
        revision = int(engine.database.project()["revision"])
        result = engine.apply(OperationEnvelope(
            op="rewrite_prompt",
            target=Target(
                project_id=engine.project_id, scene_id=shot["scene_id"], shot_id=shot["id"]
            ),
            params={"prompt": "stale rewrite"},
            constraints=Constraints(expected_project_revision=revision - 1),
        ))
        assert result.status == "conflict"
        assert engine.database.execute(
            "SELECT COUNT(*) FROM shot_spec_versions WHERE shot_id=?", (shot["id"],)
        ).fetchone()[0] == 1


def test_content_store_detects_drift_and_path_escape(tmp_path: Path) -> None:
    with Engine.open(tmp_path / "project", project_id="prj_integrity") as engine:
        drifted = engine.artifacts.add_bytes(b"original", kind="fixture")
        engine.artifacts.path_for(drifted.id).write_bytes(b"tampered")
        with pytest.raises(RuntimeError, match="drift"):
            engine.artifacts.verify(drifted.id)

        escaped = engine.artifacts.add_bytes(b"safe", kind="other-fixture")
        with engine.database.transaction() as conn:
            conn.execute(
                "UPDATE artifacts SET relative_path=? WHERE id=?",
                ("../outside.bin", escaped.id),
            )
        with pytest.raises(RuntimeError, match="escapes"):
            engine.artifacts.path_for(escaped.id)


def test_image_discovery_without_explicit_panel_id_does_not_fuzzy_match(tmp_path: Path) -> None:
    images = tmp_path / "images"
    images.mkdir()
    Image.new("RGB", (32, 32), (1, 2, 3)).save(images / "0001_Witch_s_Night_unrelated.png")
    assert LegacyImporter._find_image(
        {"scene": "No explicit ID"}, [images], title="Witch's Night", script_dir=tmp_path
    ) is None


def test_approved_export_uses_spec_bound_to_approved_image(tmp_path: Path) -> None:
    with Engine.open(tmp_path / "project", project_id="prj_export") as engine:
        import_witch(engine, tmp_path, with_images=True)
        shot = engine.database.fetchone("SELECT * FROM shots ORDER BY ordinal LIMIT 1")
        engine.artifacts.approve_scene(
            project_id=engine.project_id, scene_id=shot["scene_id"]
        )
        rewritten = engine.apply(OperationEnvelope(
            op="rewrite_shot",
            target=Target(
                project_id=engine.project_id, scene_id=shot["scene_id"], shot_id=shot["id"]
            ),
            params={"changes": {"scene": "A later, unapproved rewrite."}},
        ))
        assert rewritten.status == "succeeded"
        exported = engine.exporter.export(
            project_id=engine.project_id, output_dir=tmp_path / "approved-export"
        )
        script = json.loads(Path(exported["script"]).read_text(encoding="utf-8"))
        assert script["pages"][0]["panels"][0]["scene"].startswith("A moonlit iron gate")


def test_legacy_reshoot_override_and_selected_candidate_become_versions(tmp_path: Path) -> None:
    image_dir = tmp_path / "legacy-panels"
    create_legacy_images(image_dir, [f"wn{index:03d}" for index in range(1, 6)])
    candidate = tmp_path / "selected-candidate.png"
    Image.new("RGB", (160, 120), (220, 30, 80)).save(candidate)
    candidate_hash = hashlib.sha256(candidate.read_bytes()).hexdigest()
    reshoot = tmp_path / "reshoot.json"
    reshoot.write_text(json.dumps({
        "schema_version": 1,
        "panels": {"wn002": {
            "prompt_override": {
                "text": "Exact reviewed reshoot prompt.", "revision": 2,
                "reviewed_revision": 2,
            },
            "candidates": [{
                "id": "candidate-001", "candidate_id": "candidate-001",
                "status": "ready", "eligible": True,
                "image_path": str(candidate), "image_sha256": candidate_hash,
            }],
            "selected_candidate": "candidate-001",
        }},
    }), encoding="utf-8")
    with Engine.open(tmp_path / "project", project_id="prj_reshoot") as engine:
        result = engine.apply(OperationEnvelope(
            op="import_legacy_project",
            target=Target(project_id=engine.project_id),
            params={
                "script_path": str(WITCH_FIXTURE), "image_dirs": [str(image_dir)],
                "reshoot_path": str(reshoot),
            },
        ))
        assert result.status == "succeeded", result.model_dump(mode="json")
        shot = engine.database.fetchone("SELECT * FROM shots WHERE legacy_id='wn002'")
        assert engine.database.execute(
            "SELECT COUNT(*) FROM shot_spec_versions WHERE shot_id=?", (shot["id"],)
        ).fetchone()[0] == 2
        spec = engine.database.fetchone(
            "SELECT spec_json FROM shot_spec_versions WHERE id=?", (shot["working_spec_version_id"],)
        )["spec_json"]
        assert "Exact reviewed reshoot prompt." in spec
        selected = engine.database.fetchone(
            "SELECT metadata_json FROM artifact_versions WHERE id=?",
            (shot["working_image_version_id"],),
        )["metadata_json"]
        assert "candidate-001" in selected
        assert engine.database.execute(
            "SELECT COUNT(*) FROM artifact_versions WHERE shot_id=?", (shot["id"],)
        ).fetchone()[0] == 2


def test_scene_partitioning_is_deterministic_with_read_only_boundaries() -> None:
    ids = [f"shot-{index:02d}" for index in range(25)]
    batches = partition_scene(ids)
    assert [len(batch.shot_ids) for batch in batches] == [12, 12, 1]
    assert batches[0].next_boundary_id == "shot-12"
    assert batches[1].previous_boundary_id == "shot-11"
    assert batches[1].next_boundary_id == "shot-24"
    assert batches[2].previous_boundary_id == "shot-23"
