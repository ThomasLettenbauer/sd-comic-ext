from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Mapping

from PIL import Image

from comic_agent.adapters.base import DecisionResponse
from comic_agent.schemas import (
    AdapterResult,
    BatchReview,
    Finding,
    OperationEnvelope,
    RequestedBy,
    ShotReview,
    SuggestedOperation,
    Target,
)


FIXTURE_ROOT = Path(__file__).resolve().parents[1] / "fixtures" / "agent"
WITCH_FIXTURE = FIXTURE_ROOT / "witchs_night.json"
PILOT_FIXTURE = FIXTURE_ROOT / "pilot_study_01_cold_geometry.json"


class FakeGenerationAdapter:
    name = "fake"
    version = "test-1"

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def capabilities(self) -> set[str]:
        return {
            "generate_panel", "generate_variant", "regenerate_panel",
            "img2img", "latent_hires",
        }

    def execute(
        self,
        payload: Mapping[str, Any],
        *,
        staging_dir: Path,
        remote_id: str | None = None,
        on_remote_id: Any = None,
    ) -> AdapterResult:
        self.calls.append(dict(payload))
        remote = remote_id or f"fake-{str(payload['job_id'])[-12:]}"
        if remote_id is None and on_remote_id:
            on_remote_id(remote)
        digest = hashlib.sha256(
            f"{payload['shot_id']}:{payload['seed']}:{payload['compiled_prompt']}".encode()
        ).digest()
        color = tuple(30 + value % 190 for value in digest[:3])
        destination = staging_dir / "panel.png"
        destination.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (160, 120), color).save(destination)
        return AdapterResult(
            status="succeeded",
            artifacts=[{
                "path": str(destination), "kind": "panel_image", "media_type": "image/png",
            }],
            remote_id=remote,
            provenance={"adapter": self.name, "version": self.version},
        )

    def reconcile(
        self,
        payload: Mapping[str, Any],
        *,
        staging_dir: Path,
        remote_id: str | None = None,
    ) -> AdapterResult:
        return self.execute(
            payload, staging_dir=staging_dir, remote_id=remote_id or "fake-reconciled"
        )


class ScriptedDecisionProvider:
    name = "fake_decision"

    def __init__(self, failing_legacy_ids: set[str] | None = None, *, always_fail: bool = False):
        self.failing_legacy_ids = (
            {"wn002", "wn004"} if failing_legacy_ids is None else failing_legacy_ids
        )
        self.always_fail = always_fail
        self.calls: list[Any] = []

    def inspect(self, packet: Any) -> DecisionResponse:
        self.calls.append(packet)
        comparison = any("compare each candidate" in item for item in packet.rubric)
        shot_reviews: list[ShotReview] = []
        any_failure = False
        for shot in packet.shots:
            should_fail = (
                not comparison
                and not shot.boundary_only
                and shot.legacy_id in self.failing_legacy_ids
                and (self.always_fail or packet.pass_number == 1)
            )
            if comparison:
                shot_reviews.append(ShotReview(
                    shot_id=shot.shot_id,
                    version_ids=shot.version_ids,
                    verdict="PASS",
                    recommended_version_id=shot.version_ids[-1],
                ))
            elif should_fail:
                any_failure = True
                shot_reviews.append(ShotReview(
                    shot_id=shot.shot_id,
                    version_ids=shot.version_ids,
                    verdict="REVISE",
                    findings=[Finding(
                        code="identity_or_continuity",
                        severity="major",
                        message="The working image does not preserve the fixture's intended continuity.",
                        evidence="Fixture-controlled initial QA failure.",
                        criterion="continuity",
                    )],
                    suggested_operations=[SuggestedOperation(
                        op="rewrite_prompt",
                        shot_id=shot.shot_id,
                        params={"prompt": f"Corrected continuity brief for {shot.legacy_id}."},
                    )],
                ))
            else:
                shot_reviews.append(ShotReview(
                    shot_id=shot.shot_id,
                    version_ids=shot.version_ids,
                    verdict="PASS",
                    findings=[Finding(
                        code="fixture_minor",
                        severity="minor",
                        message="A non-blocking fixture observation.",
                        criterion="other",
                    )] if not comparison else [],
                ))
        review = BatchReview(
            batch_id=packet.batch_id,
            verdict="REVISE" if any_failure else "PASS",
            shot_reviews=shot_reviews,
            summary="Deterministic offline fixture review.",
        )
        return DecisionResponse(
            review=review,
            provenance={
                "provider": self.name,
                "model": "fixture-model",
                "response_id": f"fixture-{len(self.calls)}",
                "usage": {"input_tokens": 0, "output_tokens": 0},
                "context_hash": packet.context_hash,
                "schema_version": packet.schema_version,
            },
            raw_response={"fixture": True, "call": len(self.calls)},
        )


def create_legacy_images(directory: Path, ids: list[str]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for index, legacy_id in enumerate(ids):
        color = ((index * 43 + 20) % 255, (index * 67 + 40) % 255, (index * 89 + 60) % 255)
        Image.new("RGB", (160, 120), color).save(
            directory / f"{index + 1:04d}_Witch_s_Night_{legacy_id}.png"
        )


def import_witch(engine: Any, root: Path, *, with_images: bool = True) -> Any:
    image_dir = root / "legacy-panels"
    if with_images:
        create_legacy_images(image_dir, [f"wn{index:03d}" for index in range(1, 6)])
    operation = OperationEnvelope(
        op="import_legacy_project",
        target=Target(project_id=engine.project_id),
        params={
            "script_path": str(WITCH_FIXTURE),
            "image_dirs": [str(image_dir)] if with_images else [],
        },
        requested_by=RequestedBy(kind="system", id="test-fixture"),
    )
    result = engine.apply(operation)
    assert result.status == "succeeded", result
    return result
