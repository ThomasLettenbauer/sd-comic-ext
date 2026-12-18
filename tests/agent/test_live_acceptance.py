from __future__ import annotations

import os
from pathlib import Path

import pytest

from comic_agent import Engine
from comic_agent.adapters import ComfyKreaAdapter, ComfyKrea2EditAdapter
from comic_agent.schemas import Constraints, OperationEnvelope, Target

from .helpers import PILOT_FIXTURE


pytestmark = pytest.mark.skipif(
    os.environ.get("COMIC_AGENT_RUN_LIVE") != "1",
    reason="opt-in live ComfyUI generation and harness-review handoff",
)


def test_pilot_study_01_cold_geometry_live(tmp_path: Path) -> None:
    comfy_url = os.environ.get("COMIC_AGENT_COMFY_URL", "http://127.0.0.1:8188")
    project_dir = Path(
        os.environ.get("COMIC_AGENT_LIVE_PROJECT_DIR", str(tmp_path / "pilot-project"))
    )
    with Engine.open(
        project_dir,
        project_id="pilot-study-01-cold-geometry",
        generation_adapters=[
            ComfyKreaAdapter(base_url=comfy_url),
            ComfyKrea2EditAdapter(base_url=comfy_url),
        ],
    ) as engine:
        if not engine.database.fetchone("SELECT 1 FROM shots LIMIT 1"):
            imported = engine.apply(OperationEnvelope(
                op="import_legacy_project",
                target=Target(project_id=engine.project_id),
                params={"script_path": str(PILOT_FIXTURE)},
            ))
            assert imported.status == "succeeded"
        scene_id = engine.database.fetchone("SELECT id FROM scenes ORDER BY ordinal")["id"]
        result = engine.apply(OperationEnvelope(
            op="run_visual_qa_workflow",
            target=Target(project_id=engine.project_id, scene_id=scene_id),
            params={"adapter": "comfy_krea", "mode": "local", "execute_jobs": True},
            constraints=Constraints(adapter="comfy_krea"),
        ))
        assert result.status == "needs_human"
        assert result.errors[0].code == "agent_review_required"
        assert result.outputs[0]["instructions"].endswith(
            "Do not call an external model API."
        )
