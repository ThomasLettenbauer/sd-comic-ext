from __future__ import annotations

import os
from pathlib import Path

import pytest
from PIL import Image

from comic_agent import Engine
from comic_agent.adapters.base import PreSubmitFailure, SubmissionUncertain
from comic_agent.adapters.comfy_krea import ComfyKreaAdapter, workflow_fingerprint
from comic_agent.adapters.comfy_krea2edit import (
    KREA2EDIT_LORA_DEFAULT,
    ComfyKrea2EditAdapter,
)
from comic_agent.schemas import Constraints, OperationEnvelope, RequestedBy, Target

from .helpers import FakeGenerationAdapter, import_witch


class FakeComfyClient:
    def __init__(self, *, fail_queue: bool = False, fail_upload: bool = False):
        self.fail_queue = fail_queue
        self.fail_upload = fail_upload
        self.queue_calls = 0
        self.upload_calls = []

    def upload(self, source, subfolder):
        self.upload_calls.append((source, subfolder))
        if self.fail_upload:
            raise OSError("upload unavailable")
        return f"{subfolder}/{source.name}"

    def queue(self, workflow):
        self.queue_calls += 1
        if self.fail_queue:
            raise OSError("connection reset after send")
        return "remote-1"

    def history(self, remote_id):
        return {
            "status": {"completed": True, "status_str": "success"},
            "outputs": {"9": {"images": [{
                "filename": "fixture.png", "subfolder": "", "type": "output",
            }]}},
        }

    def download(self, image, destination):
        destination.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (32, 24), (20, 40, 60)).save(destination)

    def queue_state(self):
        return {"queue_running": [], "queue_pending": []}

    def all_history(self):
        return {}


def local_payload() -> dict:
    return {
        "job_id": "job_fixture", "shot_id": "shot", "compiled_prompt": "A cold bridge.",
        "aspect_ratio": "16:9", "seed": 7, "mode": "local",
        "filename_prefix": "comic_agent/job_fixture/shot",
        "latent_hires": {"enabled": True, "scale": 1.25, "denoise": 0.34},
    }


def test_comfy_krea_extracts_native_hires_graph_and_fingerprint_is_stable() -> None:
    adapter = ComfyKreaAdapter(client=FakeComfyClient())
    first = adapter.compile_workflow(local_payload())
    second = adapter.compile_workflow(local_payload())
    assert first["12"]["inputs"]["scale_by"] == 1.25
    assert first["13"]["inputs"]["denoise"] == 0.34
    assert workflow_fingerprint(first) == workflow_fingerprint(second)
    cloud = {**local_payload(), "mode": "cloud", "model": "Krea 2 Medium Turbo"}
    with pytest.raises(PermissionError, match="allow_billable"):
        adapter.compile_workflow(cloud)


def test_comfy_krea_local_sampling_is_payload_configurable() -> None:
    payload = {
        **local_payload(),
        "steps": 10,
        "cfg": 1.2,
        "sampler_name": "res_multistep",
        "scheduler": "beta",
        "weight_dtype": "fp8_e4m3fn_fast",
        "clip_device": "cpu",
    }
    workflow = ComfyKreaAdapter(client=FakeComfyClient()).compile_workflow(payload)
    assert workflow["1"]["inputs"]["weight_dtype"] == "fp8_e4m3fn_fast"
    assert workflow["2"]["inputs"]["device"] == "cpu"
    assert workflow["7"]["inputs"]["steps"] == 10
    assert workflow["7"]["inputs"]["cfg"] == 1.2
    assert workflow["13"]["inputs"]["sampler_name"] == "res_multistep"
    assert workflow["13"]["inputs"]["scheduler"] == "beta"


def test_comfy_known_remote_resumes_without_requeue_and_uncertain_submit_is_not_retried(
    tmp_path: Path,
) -> None:
    client = FakeComfyClient()
    adapter = ComfyKreaAdapter(client=client, poll_seconds=0.01)
    result = adapter.execute(local_payload(), staging_dir=tmp_path, remote_id="known")
    assert result.status == "succeeded"
    assert client.queue_calls == 0
    failing = FakeComfyClient(fail_queue=True)
    adapter = ComfyKreaAdapter(client=failing, poll_seconds=0.01)
    with pytest.raises(SubmissionUncertain):
        adapter.execute(local_payload(), staging_dir=tmp_path / "other")
    assert failing.queue_calls == 1
    reconciled = adapter.reconcile(local_payload(), staging_dir=tmp_path / "third")
    assert reconciled.status == "needs_human"
    assert failing.queue_calls == 1


def test_comfy_http_400_is_verified_pre_submit_failure(tmp_path: Path) -> None:
    class RejectedPrompt(FakeComfyClient):
        def queue(self, workflow):
            self.queue_calls += 1
            raise RuntimeError('ComfyUI HTTP 400 for /prompt: {"error": "value_not_in_list"}')

    client = RejectedPrompt()
    with pytest.raises(PreSubmitFailure, match="rejected the prompt"):
        ComfyKreaAdapter(client=client, poll_seconds=0.01).execute(
            local_payload(), staging_dir=tmp_path / "rejected"
        )
    assert client.queue_calls == 1


def test_comfy_verified_init_upload_happens_before_submit(tmp_path: Path) -> None:
    init = tmp_path / "parent.png"
    Image.new("RGB", (32, 24), (80, 20, 10)).save(init)
    import hashlib

    digest = hashlib.sha256(init.read_bytes()).hexdigest()
    subfolder = f"comic_agent/inputs/{digest}"
    payload = {
        **local_payload(),
        "init_image_path": str(init),
        "init_image_sha256": digest,
        "init_image_subfolder": subfolder,
        "init_image_key": f"{subfolder}/{init.name}",
        "denoise": 0.6,
    }
    client = FakeComfyClient()
    result = ComfyKreaAdapter(client=client, poll_seconds=0.01).execute(
        payload, staging_dir=tmp_path / "generated"
    )
    assert result.status == "succeeded"
    assert client.upload_calls == [(init, subfolder)]
    assert client.queue_calls == 1

    failed = FakeComfyClient(fail_upload=True)
    with pytest.raises(PreSubmitFailure, match="init-image preparation"):
        ComfyKreaAdapter(client=failed, poll_seconds=0.01).execute(
            payload, staging_dir=tmp_path / "not-generated"
        )
    assert failed.queue_calls == 0


def test_comfy_verified_remote_failure_and_missing_download_are_terminal(tmp_path: Path) -> None:
    class RemoteFailure(FakeComfyClient):
        def history(self, remote_id):
            return {"status": {"completed": True, "status_str": "error", "messages": ["boom"]}}

    class MissingImage(FakeComfyClient):
        def history(self, remote_id):
            return {"status": {"completed": True, "status_str": "success"}, "outputs": {}}

    failed = ComfyKreaAdapter(client=RemoteFailure(), poll_seconds=0.01).execute(
        local_payload(), staging_dir=tmp_path / "failed", remote_id="known-failed"
    )
    assert failed.status == "failed"
    assert failed.error and failed.error.code == "remote_failed"
    missing = ComfyKreaAdapter(client=MissingImage(), poll_seconds=0.01).execute(
        local_payload(), staging_dir=tmp_path / "missing", remote_id="known-missing"
    )
    assert missing.status == "failed"
    assert missing.error and missing.error.code == "missing_remote_image"


def edit_payload() -> dict:
    return {
        **local_payload(),
        "init_image_key": "comic_agent/inputs/abc/source.png",
        "denoise": 1.0,
    }


def test_comfy_krea2edit_compiles_identity_graph_and_requires_source() -> None:
    adapter = ComfyKrea2EditAdapter(client=FakeComfyClient())
    first = adapter.compile_workflow(edit_payload())
    second = adapter.compile_workflow(edit_payload())
    assert first["4"]["class_type"] == "LoraLoaderModelOnly"
    assert first["4"]["inputs"]["lora_name"] == KREA2EDIT_LORA_DEFAULT.replace("/", os.sep)
    assert first["7"]["class_type"] == "EmptySD3LatentImage"
    assert first["8"]["class_type"] == "Krea2EditModelPatch"
    assert first["8"]["inputs"]["target_latent"] == ["7", 0]
    assert first["8"]["inputs"]["source_image"] == ["5", 0]
    assert first["8"]["inputs"]["ref_boost"] == 4.0
    assert first["8"]["inputs"]["fit_mode"] == "fit"
    assert first["9"]["class_type"] == "Krea2EditGroundedEncode"
    assert first["9"]["inputs"]["prompt"] == "A cold bridge."
    assert first["10"]["inputs"]["prompt"] == ""
    assert first["11"]["inputs"]["latent_image"] == ["7", 0]
    assert first["11"]["inputs"]["denoise"] == 1.0
    assert "source_latent_b" not in first["8"]["inputs"]
    assert workflow_fingerprint(first) == workflow_fingerprint(second)
    with pytest.raises(ValueError, match="source image"):
        adapter.compile_workflow(local_payload())
    with pytest.raises(ValueError, match="local-only"):
        adapter.compile_workflow({**edit_payload(), "mode": "cloud", "allow_billable": True})


def test_comfy_krea2edit_sampling_and_second_reference_are_payload_configurable() -> None:
    payload = {
        **edit_payload(),
        "steps": 10,
        "cfg": 1.0,
        "ref_boost": 6.5,
        "grounding_px": 512,
        "lora_name": "Krea2/custom.safetensors",
        "lora_strength": 0.8,
        "init_image_b_key": "comic_agent/inputs/abc/subject.png",
    }
    workflow = ComfyKrea2EditAdapter(client=FakeComfyClient()).compile_workflow(payload)
    assert workflow["4"]["inputs"]["lora_name"] == "Krea2/custom.safetensors".replace("/", os.sep)
    assert workflow["4"]["inputs"]["strength_model"] == 0.8
    assert workflow["8"]["inputs"]["ref_boost"] == 6.5
    assert workflow["8"]["inputs"]["source_image_b"] == ["14", 0]
    assert workflow["9"]["inputs"]["grounding_px"] == 512
    assert workflow["9"]["inputs"]["image_b"] == ["14", 0]
    assert workflow["11"]["inputs"]["steps"] == 10


def test_comfy_krea2edit_uploads_source_before_submit(tmp_path: Path) -> None:
    init = tmp_path / "parent.png"
    Image.new("RGB", (32, 24), (80, 20, 10)).save(init)
    import hashlib

    digest = hashlib.sha256(init.read_bytes()).hexdigest()
    subfolder = f"comic_agent/inputs/{digest}"
    payload = {
        **edit_payload(),
        "init_image_path": str(init),
        "init_image_sha256": digest,
        "init_image_subfolder": subfolder,
        "init_image_key": f"{subfolder}/{init.name}",
    }
    client = FakeComfyClient()
    result = ComfyKrea2EditAdapter(client=client, poll_seconds=0.01).execute(
        payload, staging_dir=tmp_path / "generated"
    )
    assert result.status == "succeeded"
    assert result.provenance["adapter"] == "comfy_krea2edit"
    assert client.upload_calls == [(init, subfolder)]
    assert client.queue_calls == 1


def test_krea2edit_variant_dry_run_attaches_working_source(tmp_path: Path) -> None:
    adapter = ComfyKrea2EditAdapter(client=FakeComfyClient())
    with Engine.open(
        tmp_path / "project", project_id="prj_edit", generation_adapters=[adapter]
    ) as engine:
        import_witch(engine, tmp_path, with_images=True)
        shot = engine.database.fetchone("SELECT * FROM shots ORDER BY ordinal LIMIT 1")
        result = engine.apply(OperationEnvelope(
            op="generate_variant",
            target=Target(
                project_id=engine.project_id, scene_id=shot["scene_id"], shot_id=shot["id"]
            ),
            params={"adapter": "comfy_krea2edit", "mode": "local", "ref_boost": 4.0},
            constraints=Constraints(adapter="comfy_krea2edit"),
            dry_run=True,
            requested_by=RequestedBy(kind="system", id="test"),
        ))
        assert result.status == "planned", result.model_dump(mode="json")
        payload = result.outputs[0]["payload"]
        assert payload["init_image_key"]
        assert payload["ref_boost"] == 4.0
        graph = adapter.compile_workflow(payload)
        assert graph["8"]["class_type"] == "Krea2EditModelPatch"
        assert graph["8"]["inputs"]["target_latent"] == ["7", 0]


def test_krea2edit_generate_panel_without_working_image_fails(tmp_path: Path) -> None:
    adapter = ComfyKrea2EditAdapter(client=FakeComfyClient())
    with Engine.open(
        tmp_path / "project", project_id="prj_no_source", generation_adapters=[adapter]
    ) as engine:
        import_witch(engine, tmp_path, with_images=False)
        shot = engine.database.fetchone("SELECT * FROM shots ORDER BY ordinal LIMIT 1")
        result = engine.apply(OperationEnvelope(
            op="generate_panel",
            target=Target(
                project_id=engine.project_id, scene_id=shot["scene_id"], shot_id=shot["id"]
            ),
            params={"adapter": "comfy_krea2edit", "mode": "local"},
            constraints=Constraints(adapter="comfy_krea2edit"),
            requested_by=RequestedBy(kind="system", id="test"),
        ))
        assert result.status == "failed"
        assert "working source image" in result.errors[0].message


def test_comfy_adapters_share_exclusive_gpu_lock(tmp_path: Path) -> None:
    class NamedFake(FakeGenerationAdapter):
        def __init__(self, name: str) -> None:
            super().__init__()
            self.name = name

    krea = NamedFake("comfy_krea")
    edit = NamedFake("comfy_krea2edit")
    other = NamedFake("fake")
    with Engine.open(
        tmp_path / "project",
        project_id="prj_exclusive",
        generation_adapters=[krea, edit, other],
    ) as engine:
        import_witch(engine, tmp_path, with_images=True)
        shot = engine.database.fetchone("SELECT * FROM shots ORDER BY ordinal LIMIT 1")
        for adapter_name, variant_index in (
            ("comfy_krea", 0), ("comfy_krea2edit", 1), ("fake", 2)
        ):
            queued = engine.apply(OperationEnvelope(
                op="generate_variant",
                target=Target(
                    project_id=engine.project_id, scene_id=shot["scene_id"], shot_id=shot["id"]
                ),
                params={"adapter": adapter_name, "variant_index": variant_index},
                constraints=Constraints(adapter=adapter_name),
                requested_by=RequestedBy(kind="system", id="test"),
            ))
            assert queued.status == "queued"
        first = engine.jobs.claim(
            owner="worker-a", adapters=["comfy_krea", "comfy_krea2edit"], lease_seconds=30
        )
        second = engine.jobs.claim(
            owner="worker-b", adapters=["comfy_krea", "comfy_krea2edit"], lease_seconds=30
        )
        leftover = engine.jobs.claim(owner="worker-c", adapters=["fake"], lease_seconds=30)
        assert first is not None
        assert first.adapter in {"comfy_krea", "comfy_krea2edit"}
        assert second is None
        assert leftover is not None
        assert leftover.adapter == "fake"
