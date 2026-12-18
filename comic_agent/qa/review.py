from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from PIL import Image, ImageDraw, ImageFont, ImageStat

from ..context.compiler import ContextCompiler, canonical_bytes
from ..core.artifacts import ArtifactStore
from ..core.db import ProjectDatabase, json_value
from ..schemas import ReviewPacket, ReviewShot


DEFAULT_RUBRIC = [
    "technical_integrity", "prompt_and_scene_adherence", "character_identity",
    "intra_scene_continuity", "composition_and_camera_intent", "unwanted_text_or_watermarks",
]


@dataclass(frozen=True)
class ShotBatch:
    index: int
    shot_ids: tuple[str, ...]
    previous_boundary_id: str | None = None
    next_boundary_id: str | None = None


def partition_scene(shot_ids: Sequence[str], *, limit: int = 12) -> list[ShotBatch]:
    if limit < 1 or limit > 12:
        raise ValueError("scene batch limit must be between 1 and 12")
    result: list[ShotBatch] = []
    for start in range(0, len(shot_ids), limit):
        main = tuple(shot_ids[start:start + limit])
        result.append(ShotBatch(
            index=len(result), shot_ids=main,
            previous_boundary_id=shot_ids[start - 1] if start else None,
            next_boundary_id=shot_ids[start + limit] if start + limit < len(shot_ids) else None,
        ))
    return result


class ReviewPackager:
    def __init__(
        self,
        database: ProjectDatabase,
        artifacts: ArtifactStore,
        contexts: ContextCompiler,
    ):
        self.database = database
        self.artifacts = artifacts
        self.contexts = contexts

    def scene_batches(self, scene_id: str) -> list[ShotBatch]:
        ids = [row["id"] for row in self.database.fetchall(
            "SELECT id FROM shots WHERE scene_id=? ORDER BY ordinal", (scene_id,)
        )]
        if not ids:
            raise KeyError(f"unknown or empty scene {scene_id}")
        return partition_scene(ids)

    def build_packet(
        self,
        *,
        project_id: str,
        scene_id: str,
        batch: ShotBatch,
        pass_number: int,
        candidates: Mapping[str, Sequence[str]] | None = None,
        rubric: Sequence[str] = DEFAULT_RUBRIC,
    ) -> tuple[ReviewPacket, dict[str, Any]]:
        candidate_map = dict(candidates or {})
        review_shots: list[ReviewShot] = []
        all_ids = [identifier for identifier in (batch.previous_boundary_id, *batch.shot_ids, batch.next_boundary_id) if identifier]
        context_records: dict[str, dict[str, Any]] = {}
        preflight: dict[str, Any] = {}
        for shot_id in all_ids:
            shot = self.database.fetchone("SELECT * FROM shots WHERE id=?", (shot_id,))
            if not shot:
                raise KeyError(f"unknown shot {shot_id}")
            version_ids = list(candidate_map.get(shot_id) or ([shot["working_image_version_id"]] if shot["working_image_version_id"] else []))
            if not version_ids:
                raise ValueError(f"required visual evidence is unavailable for shot {shot_id}")
            paths: list[str] = []
            for version_id in version_ids:
                version = self.database.fetchone(
                    "SELECT v.*,a.relative_path,a.sha256 FROM artifact_versions v JOIN artifacts a ON a.id=v.artifact_id "
                    "WHERE v.id=? AND v.shot_id=?", (version_id, shot_id),
                )
                if not version:
                    raise KeyError(f"version {version_id} is not a candidate for {shot_id}")
                path = self.database.project_dir / version["relative_path"]
                paths.append(str(path))
                preflight[version_id] = self.preflight(path, expected_sha256=version["sha256"])
            spec_row = self.database.fetchone(
                "SELECT spec_json FROM shot_spec_versions WHERE id=?", (shot["working_spec_version_id"],)
            )
            spec = json_value(spec_row["spec_json"], {}) if spec_row else {}
            review_shots.append(ReviewShot(
                shot_id=shot_id, legacy_id=shot["legacy_id"], ordinal=int(shot["ordinal"]),
                spec=spec, version_ids=version_ids, artifact_paths=paths,
                boundary_only=shot_id not in batch.shot_ids,
            ))
            for context in self.contexts.select(
                project_id=project_id, scene_id=scene_id, shot_id=shot_id
            ):
                context_records[context["id"]] = context

        batch_id = f"{scene_id}-b{batch.index + 1:03d}-p{pass_number:02d}"
        review_dir = self.database.project_dir / "reviews" / batch_id
        review_dir.mkdir(parents=True, exist_ok=True)
        sheet_path = review_dir / "contact-sheet.png"
        self.contact_sheet(review_shots, sheet_path)
        context = [context_records[key] for key in sorted(context_records)]
        hash_payload = {
            "batch_id": batch_id, "shots": [shot.model_dump(mode="json") for shot in review_shots],
            "context": context, "rubric": list(rubric), "preflight": preflight,
        }
        context_hash = hashlib.sha256(canonical_bytes(hash_payload)).hexdigest()
        packet = ReviewPacket(
            batch_id=batch_id, project_id=project_id, scene_id=scene_id, pass_number=pass_number,
            shots=review_shots, context=context, rubric=list(rubric),
            contact_sheet_path=str(sheet_path), context_hash=context_hash,
        )
        return packet, preflight

    @staticmethod
    def preflight(path: Path, *, expected_sha256: str | None = None) -> dict[str, Any]:
        try:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if expected_sha256 is not None and digest != expected_sha256:
                return {
                    "ok": False, "error": "immutable artifact SHA-256 mismatch",
                    "expected_sha256": expected_sha256, "actual_sha256": digest,
                }
            with Image.open(path) as verify_image:
                verify_image.verify()
            with Image.open(path) as image:
                image.load()
                rgb = image.convert("RGB")
                grayscale = rgb.convert("L")
                entropy = float(grayscale.entropy())
                extrema = grayscale.getextrema()
                stat = ImageStat.Stat(rgb)
                return {
                    "ok": True, "sha256": digest, "width": image.width, "height": image.height, "mode": image.mode,
                    "entropy": round(entropy, 5), "grayscale_extrema": list(extrema),
                    "mean_rgb": [round(value, 3) for value in stat.mean],
                }
        except Exception as exc:
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    @staticmethod
    def contact_sheet(shots: Sequence[ReviewShot], destination: Path) -> None:
        cells: list[tuple[ReviewShot, str, Path]] = []
        for shot in shots:
            for version_id, path in zip(shot.version_ids, shot.artifact_paths, strict=False):
                cells.append((shot, version_id, Path(path)))
        columns = min(4, max(1, len(cells)))
        rows = math.ceil(len(cells) / columns)
        cell_w, cell_h, label_h = 360, 300, 46
        canvas = Image.new("RGB", (columns * cell_w, rows * (cell_h + label_h)), (24, 24, 28))
        draw = ImageDraw.Draw(canvas)
        font = ImageFont.load_default()
        for index, (shot, version_id, path) in enumerate(cells):
            x = (index % columns) * cell_w
            y = (index // columns) * (cell_h + label_h)
            with Image.open(path) as source:
                image = source.convert("RGB")
                image.thumbnail((cell_w - 16, cell_h - 16), Image.Resampling.LANCZOS)
                px = x + (cell_w - image.width) // 2
                py = y + (cell_h - image.height) // 2
                canvas.paste(image, (px, py))
            boundary = " BOUNDARY" if shot.boundary_only else ""
            draw.rectangle((x, y + cell_h, x + cell_w, y + cell_h + label_h), fill=(8, 8, 12))
            draw.text((x + 8, y + cell_h + 7), f"{shot.legacy_id} | {version_id}{boundary}", fill=(245, 245, 245), font=font)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(".part.png")
        canvas.save(temporary, format="PNG")
        os.replace(temporary, destination)
