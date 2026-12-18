"""Explicit local harness configuration; scripts remain portable.

Commands receive one JSON request on stdin and return one strict BatchReview.
Only command execution is concurrent; project state is written by the engine.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib
import json
from pathlib import Path
import subprocess
import tempfile
from typing import Any, Literal

from pydantic import Field

from .adapters.base import DecisionResponse
from .schemas import BatchReview, ReviewPacket, ShotReview
from .schemas.models import StrictModel


class CommandHarness(StrictModel):
    name: str = Field(min_length=1)
    argv: list[str] = Field(min_length=1)
    timeout_seconds: float = Field(default=300, gt=0, le=86400, allow_inf_nan=False)


class ReviewPool(StrictModel):
    harnesses: list[CommandHarness] = Field(min_length=1, max_length=16)
    max_workers: int = Field(default=1, ge=1, le=16)


class AdapterPlugin(StrictModel):
    factory: str
    settings: dict[str, Any] = Field(default_factory=dict)


class RuntimeConfig(StrictModel):
    stages: dict[Literal["qa", "comparison", "revision"], ReviewPool] = Field(default_factory=dict)
    generation_plugins: list[AdapterPlugin] = Field(default_factory=list)
    production_plugins: dict[Literal["reference", "script", "image", "qa", "animation", "music", "postproduction"], AdapterPlugin] = Field(default_factory=dict)


def validate_review(review: BatchReview, packet: ReviewPacket) -> None:
    if review.batch_id != packet.batch_id:
        raise ValueError("harness returned a different batch_id")
    shots = {shot.shot_id: shot for shot in packet.shots}
    seen: set[str] = set()
    for item in review.shot_reviews:
        if item.shot_id in seen or item.shot_id not in shots:
            raise ValueError("harness returned duplicate or unknown shots")
        if set(item.version_ids) != set(shots[item.shot_id].version_ids):
            raise ValueError("harness returned stale candidate versions")
        if any(op.shot_id != item.shot_id for op in item.suggested_operations):
            raise ValueError("harness suggested a revision outside the reviewed shot")
        seen.add(item.shot_id)
    if any(not shot.boundary_only and shot.shot_id not in seen for shot in packet.shots):
        raise ValueError("harness omitted required shot decisions")


def _unique(items):
    return list({item.model_dump_json(): item for item in items}.values())


class CommandReviewProvider:
    def __init__(self, stage: str, config: ReviewPool, cwd: Path):
        self.name = f"command_pool:{stage}"
        self.config = config
        self.cwd = cwd
        self.fingerprint = hashlib.sha256(json.dumps(
            {"config": config.model_dump(), "cwd": str(cwd)}, sort_keys=True
        ).encode()).hexdigest()

    def _inspect_one(self, harness: CommandHarness, packet: ReviewPacket) -> BatchReview:
        request = json.dumps({
            "schema_version": 1, "stage": self.name.split(":", 1)[1],
            "harness": harness.name, "review_packet": packet.model_dump(mode="json"),
            "review_schema": BatchReview.model_json_schema(),
            "instructions": "Inspect the supplied visual evidence. Return one BatchReview JSON object. Logs go to stderr.",
        }).encode("utf-8")
        # Spool output to disk so a noisy harness cannot exhaust engine memory.
        with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
            completed = subprocess.run(
                harness.argv, input=request, stdout=out, stderr=err, cwd=self.cwd,
                timeout=harness.timeout_seconds, shell=False,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            if completed.returncode:
                raise RuntimeError(f"harness {harness.name} exited with code {completed.returncode}")
            if out.tell() > 4 * 1024 * 1024:
                raise ValueError(f"harness {harness.name} exceeded the 4 MiB response limit")
            out.seek(0)
            review = BatchReview.model_validate_json(out.read())
        validate_review(review, packet)
        return review

    def inspect(self, packet: ReviewPacket) -> DecisionResponse:
        with ThreadPoolExecutor(max_workers=self.config.max_workers) as workers:
            futures = [workers.submit(self._inspect_one, harness, packet)
                       for harness in self.config.harnesses]
            reviews = [future.result() for future in futures]
        merged = []
        rank = {"PASS": 0, "REVISE": 1, "NEEDS_HUMAN": 2}
        for shot in packet.shots:
            items = [item for review in reviews for item in review.shot_reviews if item.shot_id == shot.shot_id]
            if not items:
                continue
            selected = {item.recommended_version_id for item in items}
            suggestions = _unique(op for item in items for op in item.suggested_operations)
            rewrites = [op for op in suggestions if op.op != "regenerate_panel"]
            verdict = max((item.verdict for item in items), key=rank.get)
            if len(selected) > 1 or len(rewrites) > 1:
                verdict = "NEEDS_HUMAN"
            findings = _unique(f for item in items for f in item.findings)
            if verdict == "PASS" and any(f.severity in {"critical", "major"} for f in findings):
                verdict = "REVISE"
            merged.append(ShotReview(
                shot_id=shot.shot_id, version_ids=shot.version_ids, verdict=verdict,
                findings=findings, recommended_version_id=next(iter(selected)) if len(selected) == 1 else None,
                suggested_operations=suggestions if len(rewrites) <= 1 else [],
            ))
        verdict = max([r.verdict for r in reviews] + [s.verdict for s in merged], key=rank.get)
        review = BatchReview(
            batch_id=packet.batch_id, verdict=verdict, shot_reviews=merged,
            batch_findings=_unique(f for r in reviews for f in r.batch_findings),
            summary="Conservative combined review; selection or rewrite disagreement requires human review.",
        )
        return DecisionResponse(
            review=review,
            provenance={"provider": self.name, "fingerprint": self.fingerprint,
                        "harnesses": [h.name for h in self.config.harnesses],
                        "context_hash": packet.context_hash},
            raw_response={"reviews": [r.model_dump(mode="json") for r in reviews]},
        )


def configure_engine(engine, config_path: str | Path) -> None:
    path = Path(config_path).expanduser().resolve()
    config = RuntimeConfig.model_validate_json(path.read_text(encoding="utf-8"))
    for plugin in config.generation_plugins:
        module_name, separator, factory_name = plugin.factory.partition(":")
        if not separator or not module_name or not factory_name:
            raise ValueError("generation factory must be module:callable")
        factory = getattr(importlib.import_module(module_name), factory_name)
        adapter = factory(**plugin.settings)
        if not all(callable(getattr(adapter, method, None)) for method in ("capabilities", "execute", "reconcile")):
            raise ValueError("generation plugin must implement GenerationAdapter")
        if adapter.name in engine.generation_adapters:
            raise ValueError(f"duplicate generation adapter: {adapter.name}")
        engine.register_generation_adapter(adapter)
    # Defer imports and initialization until a requested engine is actually run.
    engine.production_engines.update(config.production_plugins)
    for stage, pool in config.stages.items():
        engine.stage_providers[stage] = CommandReviewProvider(stage, pool, path.parent)
