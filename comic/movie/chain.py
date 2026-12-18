"""Still/animation/still movie chains and segmented long-shot planning.

The ordinary movie planner renders one animated panel into one clip.  This
module adds an opt-in, backend-neutral chain layer around that behavior:

``still_image -> img2video -> img2video -> still_image``

Each animation segment starts from the previous segment's extracted final
frame. A long continuous request is split at a configurable boundary (8
seconds by default), so provider limits do not force a visible hard cut. The
module is deliberately pure until :func:`render_chain` is called; scripts can
therefore be validated and previewed without ComfyUI, ffmpeg, or filesystem
side effects.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
import math
import os
from pathlib import Path
import subprocess
from typing import Any

from .render_plan import RenderJob
from .renderer import render_panel
from .schema import (
    DEFAULT_CHAIN_OVERLAP_S,
    DEFAULT_MAX_SEGMENT_DURATION_S,
    SUPPORTED_CHAIN_MODES,
    SUPPORTED_CHAIN_STAGE_TYPES,
    normalize_animation_config,
    normalize_movie_config,
)
from .seeds import derive_video_seed


STILL_STAGE = "still_image"
ANIMATION_STAGE = "animation"
STILL_STAGE_TYPES = frozenset({"still", "still_image", "image", "hold"})
ANIMATION_STAGE_TYPES = frozenset({"animation", "img2video", "video"})
CHAIN_FIELDS = frozenset(
    {
        "enabled", "mode", "segment_duration_s", "max_segment_duration_s",
        "overlap_s", "stages", "segments", "start_still_s", "end_still_s",
        "initial_still_s", "final_still_s", "still_duration_s", "seed_stride",
        "continuous",
        "_comment",
    }
)
STAGE_FIELDS = frozenset(
    {
        "type", "kind", "mode", "label", "prompt", "negative_prompt",
        "camera_motion", "duration_s", "duration_scale", "interpolation_factor",
        "seed", "audio_prompt", "source", "image", "_comment",
    }
)


class MovieChainError(ValueError):
    """Raised when a still/animation chain cannot be normalized or rendered."""


class MovieChainToolError(MovieChainError):
    """Raised when ffmpeg cannot create a hold or extract a last frame."""


def _number(value: Any, name: str, *, positive: bool = True) -> int | float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        kind = "positive" if positive else "nonnegative"
        raise TypeError(f"{name} must be a {kind} number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    if positive and result <= 0:
        raise ValueError(f"{name} must be greater than 0")
    if not positive and result < 0:
        raise ValueError(f"{name} must be nonnegative")
    return value


def _integer(value: Any, name: str, *, positive: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if positive and value <= 0:
        raise ValueError(f"{name} must be greater than 0")
    if not positive and value < 0:
        raise ValueError(f"{name} must be nonnegative")
    return value


def _text(value: Any, name: str, *, required: bool = False) -> str | None:
    if value is None:
        if required:
            raise ValueError(f"{name} must be a nonempty string")
        return None
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    result = value.strip()
    if required and not result:
        raise ValueError(f"{name} must be a nonempty string")
    return result


def _plain(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    return value


def _chain_source(animation: Mapping[str, Any]) -> Mapping[str, Any]:
    """Return the authored chain mapping, including shorthand controls."""

    raw_chain = animation.get("chain")
    if raw_chain is not None:
        if not isinstance(raw_chain, Mapping):
            raise TypeError("animation.chain must be an object/mapping")
        chain = dict(raw_chain)
    else:
        chain = {}
    for field in (
        "stages", "segments", "continuous", "segment_duration_s",
        "overlap_s", "start_still_s", "end_still_s", "seed_stride",
    ):
        if field in animation:
            if field in chain:
                raise ValueError(f"animation.{field} cannot be supplied both inside and outside chain")
            chain[field] = animation[field]
    if animation.get("continuous") is True:
        chain.setdefault("enabled", True)
    return chain


def _normalized_animation(
    animation: Mapping[str, Any], movie: Mapping[str, Any] | None
) -> dict[str, Any]:
    """Accept both raw script blocks and RenderJob's normalized settings."""

    required = {
        "prompt", "negative_prompt", "camera_motion", "duration_s",
        "duration_scale", "interpolation_factor", "seed", "audio_prompt",
    }
    if required.issubset(animation):
        return dict(animation)
    normalized = normalize_animation_config(animation, movie)
    if normalized is None:
        raise ValueError("animation is required for a movie chain")
    return normalized


def normalize_chain_config(
    chain: Mapping[str, Any] | bool | None = None,
    *,
    animation: Mapping[str, Any] | None = None,
    movie: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Normalize an opt-in chain block without mutating the source."""

    if animation is not None:
        if not isinstance(animation, Mapping):
            raise TypeError("animation must be an object/mapping")
        if chain is not None:
            raise ValueError("pass either chain or animation, not both")
        chain_source = _chain_source(animation)
        normalized_animation = _normalized_animation(animation, movie)
        duration = normalized_animation["duration_s"]
        movie_config = normalize_movie_config(movie)
        has_chain = bool(chain_source) or animation.get("continuous") is True
        has_chain = has_chain or float(duration) > float(
            movie_config.get("max_segment_duration_s", DEFAULT_MAX_SEGMENT_DURATION_S)
        )
    else:
        chain_source = {} if chain is None else chain
        has_chain = chain is not None and chain is not False
    if isinstance(chain_source, bool):
        chain_source = {"enabled": True} if chain_source else {}
    if not isinstance(chain_source, Mapping):
        raise TypeError("chain must be an object/mapping or boolean")
    unknown = sorted(set(chain_source) - CHAIN_FIELDS)
    if unknown:
        raise ValueError(
            "animation.chain contains unsupported field(s): "
            + ", ".join(repr(item) for item in unknown)
        )
    movie_config = normalize_movie_config(movie)
    max_segment = _number(
        chain_source.get(
            "max_segment_duration_s",
            movie_config.get("max_segment_duration_s", DEFAULT_MAX_SEGMENT_DURATION_S),
        ),
        "chain.max_segment_duration_s",
    )
    segment = _number(chain_source.get("segment_duration_s", max_segment), "chain.segment_duration_s")
    if float(segment) > float(max_segment):
        raise ValueError("chain.segment_duration_s must not exceed max_segment_duration_s")
    overlap = _number(
        chain_source.get("overlap_s", movie_config.get("chain_overlap_s", DEFAULT_CHAIN_OVERLAP_S)),
        "chain.overlap_s",
        positive=False,
    )
    if float(overlap) >= float(segment):
        raise ValueError("chain.overlap_s must be less than chain.segment_duration_s")
    mode = chain_source.get("mode", "continuous")
    if not isinstance(mode, str) or mode not in SUPPORTED_CHAIN_MODES:
        choices = ", ".join(sorted(SUPPORTED_CHAIN_MODES))
        raise ValueError(f"chain.mode must be one of: {choices}; got {mode!r}")
    enabled = chain_source.get("enabled", has_chain)
    if not isinstance(enabled, bool):
        raise TypeError("chain.enabled must be a boolean")
    stages = chain_source.get("stages", chain_source.get("segments"))
    if stages is not None:
        if isinstance(stages, (str, bytes, bytearray)) or not isinstance(stages, Sequence):
            raise TypeError("chain.stages must be an array of stage objects")
        stages = list(stages)
        if not stages:
            raise ValueError("chain.stages must contain at least one stage")
    start_still = _number(
        chain_source.get("start_still_s", chain_source.get("initial_still_s", 0)),
        "chain.start_still_s", positive=False,
    )
    end_still = _number(
        chain_source.get("end_still_s", chain_source.get("final_still_s", 0)),
        "chain.end_still_s", positive=False,
    )
    still_duration = _number(chain_source.get("still_duration_s", 1), "chain.still_duration_s")
    seed_stride = _integer(chain_source.get("seed_stride", 1), "chain.seed_stride", positive=True)
    return {
        "enabled": enabled,
        "mode": mode,
        "max_segment_duration_s": max_segment,
        "segment_duration_s": segment,
        "overlap_s": overlap,
        "stages": stages,
        "start_still_s": start_still,
        "end_still_s": end_still,
        "still_duration_s": still_duration,
        "seed_stride": seed_stride,
    }


def _stage_kind(value: Any, name: str) -> str:
    kind = _text(value, name, required=True)
    assert kind is not None
    kind = kind.lower().replace("-", "_").replace(" ", "_")
    if kind not in SUPPORTED_CHAIN_STAGE_TYPES:
        choices = ", ".join(sorted(SUPPORTED_CHAIN_STAGE_TYPES))
        raise ValueError(f"{name} must be one of: {choices}; got {value!r}")
    return STILL_STAGE if kind in STILL_STAGE_TYPES else ANIMATION_STAGE


@dataclass(frozen=True, slots=True)
class ChainStage:
    """One normalized still hold or image-to-video segment."""

    index: int
    kind: str
    duration_s: int | float
    prompt: str | None
    negative_prompt: str
    camera_motion: str | None
    audio_prompt: str | None
    duration_scale: int | float = 1
    interpolation_factor: int = 1
    seed: int | None = None
    source: str | None = None
    label: str | None = None

    @property
    def is_still(self) -> bool:
        return self.kind == STILL_STAGE

    @property
    def is_animation(self) -> bool:
        return self.kind == ANIMATION_STAGE

    @property
    def timeline_duration_s(self) -> float:
        return float(self.duration_s) * float(self.duration_scale)

    def as_dict(self) -> dict[str, Any]:
        return _plain(
            {
                "index": self.index,
                "type": self.kind,
                "kind": self.kind,
                "duration_s": self.duration_s,
                "duration_scale": self.duration_scale,
                "timeline_duration_s": self.timeline_duration_s,
                "interpolation_factor": self.interpolation_factor,
                "prompt": self.prompt,
                "negative_prompt": self.negative_prompt,
                "camera_motion": self.camera_motion,
                "audio_prompt": self.audio_prompt,
                "seed": self.seed,
                "source": self.source,
                "label": self.label,
            }
        )


def _stage_defaults(
    stage: Mapping[str, Any],
    index: int,
    animation: Mapping[str, Any],
    chain: Mapping[str, Any],
    *,
    default_duration: int | float | None = None,
) -> ChainStage:
    unknown = sorted(set(stage) - STAGE_FIELDS)
    if unknown:
        raise ValueError(
            f"chain.stages[{index}] contains unsupported field(s): "
            + ", ".join(repr(item) for item in unknown)
        )
    kind = _stage_kind(
        stage.get("type", stage.get("kind", stage.get("mode", "animation"))),
        f"chain.stages[{index}].type",
    )
    prompt: str | None
    if kind == ANIMATION_STAGE:
        prompt = _text(
            stage.get("prompt", animation.get("prompt")),
            f"chain.stages[{index}].prompt",
            required=True,
        )
    else:
        prompt = None
    duration_value = stage.get("duration_s", default_duration)
    if duration_value is None:
        duration_value = chain["still_duration_s"] if kind == STILL_STAGE else chain["segment_duration_s"]
    duration = _number(duration_value, f"chain.stages[{index}].duration_s")
    duration_scale = _number(
        stage.get("duration_scale", animation.get("duration_scale", 1)),
        f"chain.stages[{index}].duration_scale",
    )
    interpolation = _integer(
        stage.get("interpolation_factor", animation.get("interpolation_factor", 1)),
        f"chain.stages[{index}].interpolation_factor",
        positive=True,
    )
    if interpolation > 4:
        raise ValueError(
            f"chain.stages[{index}].interpolation_factor must be between 1 and 4"
        )
    # A panel-level explicit seed remains the base for every automatically
    # segmented stage.  Individual stages may override it with their own
    # deterministic seed.
    seed = stage.get("seed", animation.get("seed"))
    if seed is not None:
        seed = _integer(seed, f"chain.stages[{index}].seed")
    negative = _text(
        stage.get("negative_prompt", animation.get("negative_prompt", "")),
        f"chain.stages[{index}].negative_prompt",
    ) or ""
    camera = stage.get("camera_motion", animation.get("camera_motion"))
    if camera is not None:
        camera = _text(camera, f"chain.stages[{index}].camera_motion")
        # Reuse the strict camera vocabulary without private schema helpers.
        normalized_animation = normalize_animation_config(
            {"prompt": prompt or animation["prompt"], "camera_motion": camera}
        )
        camera = normalized_animation["camera_motion"]
    audio_prompt = _text(
        stage.get("audio_prompt", animation.get("audio_prompt")),
        f"chain.stages[{index}].audio_prompt",
    )
    source = _text(
        stage.get("source", stage.get("image")), f"chain.stages[{index}].source"
    )
    label = _text(stage.get("label"), f"chain.stages[{index}].label")
    return ChainStage(
        index=index,
        kind=kind,
        duration_s=duration,
        prompt=prompt,
        negative_prompt=negative,
        camera_motion=camera,
        audio_prompt=audio_prompt,
        duration_scale=duration_scale,
        interpolation_factor=interpolation,
        seed=seed,
        source=source,
        label=label,
    )


def _split_stage(
    stage: ChainStage,
    max_duration: int | float,
    next_index: int,
    *,
    allow_split: bool = True,
) -> list[ChainStage]:
    if (
        not allow_split
        or stage.kind != ANIMATION_STAGE
        or float(stage.duration_s) <= float(max_duration)
    ):
        return [replace(stage, index=next_index)]
    pieces: list[ChainStage] = []
    remaining = float(stage.duration_s)
    index = next_index
    while remaining > 1e-9:
        duration = min(remaining, float(max_duration))
        pieces.append(replace(stage, index=index, duration_s=duration))
        remaining -= duration
        index += 1
    return pieces


def expand_chain_stages(
    animation: Mapping[str, Any],
    *,
    movie: Mapping[str, Any] | None = None,
) -> tuple[ChainStage, ...]:
    """Expand authored stages or a long duration into normalized stage records."""

    normalized_animation = _normalized_animation(animation, movie)
    chain = normalize_chain_config(animation=normalized_animation, movie=movie)
    raw_stages = chain["stages"] if chain["enabled"] else None
    authored: list[ChainStage] = []
    if raw_stages is not None:
        for index, raw_stage in enumerate(raw_stages):
            if isinstance(raw_stage, str):
                raw_stage = {"type": raw_stage}
            if not isinstance(raw_stage, Mapping):
                raise TypeError(f"chain.stages[{index}] must be an object/mapping")
            authored.append(
                _stage_defaults(
                    raw_stage,
                    index,
                    normalized_animation,
                    chain,
                    default_duration=(
                        normalized_animation["duration_s"]
                        if len(raw_stages) == 1
                        else None
                    ),
                )
            )
    else:
        authored = [
            ChainStage(
                index=0,
                kind=ANIMATION_STAGE,
                duration_s=normalized_animation["duration_s"],
                prompt=normalized_animation["prompt"],
                negative_prompt=normalized_animation["negative_prompt"],
                camera_motion=normalized_animation["camera_motion"],
                audio_prompt=normalized_animation["audio_prompt"],
                duration_scale=normalized_animation["duration_scale"],
                interpolation_factor=normalized_animation["interpolation_factor"],
                seed=normalized_animation.get("seed"),
            )
        ]
    if not authored:
        raise ValueError("chain must contain at least one stage")
    expanded: list[ChainStage] = []
    if float(chain["start_still_s"]) > 0:
        expanded.append(
            ChainStage(
                0, STILL_STAGE, chain["start_still_s"], None, "", None, None,
                label="start_still",
            )
        )
    for stage in authored:
        expanded.extend(
            _split_stage(
                stage,
                chain["segment_duration_s"],
                len(expanded),
                allow_split=chain["mode"] != "single",
            )
        )
    if float(chain["end_still_s"]) > 0:
        expanded.append(
            ChainStage(
                len(expanded), STILL_STAGE, chain["end_still_s"], None, "", None, None,
                label="end_still",
            )
        )
    return tuple(replace(stage, index=index) for index, stage in enumerate(expanded))


@dataclass(frozen=True, slots=True)
class ChainSegmentJob:
    """Runtime-neutral stage job; animation stages carry a RenderJob."""

    panel_id: str
    segment_id: str
    stage_index: int
    kind: str
    source_image: Path
    output_path: Path
    duration_s: int | float
    duration_scale: int | float
    interpolation_factor: int
    prompt: str | None
    video_seed: int | None
    render_job: RenderJob | None = None
    source_mode: str = "panel"

    @property
    def id(self) -> str:
        return self.segment_id

    @property
    def source_path(self) -> Path:
        return self.source_image

    @property
    def is_still(self) -> bool:
        return self.kind == STILL_STAGE

    @property
    def is_animation(self) -> bool:
        return self.kind == ANIMATION_STAGE

    @property
    def timeline_duration_s(self) -> float:
        return float(self.duration_s) * float(self.duration_scale)

    def as_dict(self) -> dict[str, Any]:
        return _plain(
            {
                "panel_id": self.panel_id,
                "segment_id": self.segment_id,
                "stage_index": self.stage_index,
                "type": self.kind,
                "kind": self.kind,
                "source_image": self.source_image,
                "output_path": self.output_path,
                "duration_s": self.duration_s,
                "duration_scale": self.duration_scale,
                "timeline_duration_s": self.timeline_duration_s,
                "interpolation_factor": self.interpolation_factor,
                "prompt": self.prompt,
                "video_seed": self.video_seed,
                "source_mode": self.source_mode,
            }
        )

    to_dict = as_dict


@dataclass(frozen=True, slots=True)
class ChainPlan:
    """Immutable plan for a per-panel still/animation/still chain."""

    panel_id: str
    source_image: Path
    output_path: Path
    output_dir: Path
    stages: tuple[ChainStage, ...]
    segments: tuple[ChainSegmentJob, ...]
    fps: int
    backend: str
    native_audio: bool
    max_segment_duration_s: int | float
    overlap_s: int | float

    @property
    def duration_s(self) -> float:
        return sum(stage.timeline_duration_s for stage in self.stages)

    @property
    def timeline_duration_s(self) -> float:
        return self.duration_s

    @property
    def segment_count(self) -> int:
        return len(self.segments)

    @property
    def animation_jobs(self) -> tuple[RenderJob, ...]:
        return tuple(
            segment.render_job
            for segment in self.segments
            if segment.render_job is not None
        )

    def as_dict(self) -> dict[str, Any]:
        return _plain(
            {
                "panel_id": self.panel_id,
                "source_image": self.source_image,
                "output_path": self.output_path,
                "output_dir": self.output_dir,
                "stages": [stage.as_dict() for stage in self.stages],
                "segments": [segment.as_dict() for segment in self.segments],
                "segment_count": self.segment_count,
                "duration_s": self.duration_s,
                "timeline_duration_s": self.timeline_duration_s,
                "fps": self.fps,
                "backend": self.backend,
                "native_audio": self.native_audio,
                "max_segment_duration_s": self.max_segment_duration_s,
                "overlap_s": self.overlap_s,
            }
        )

    to_dict = as_dict

    def __getitem__(self, key: str) -> Any:
        """Allow metadata consumers to treat a plan like a plain mapping."""

        return self.as_dict()[key]


def _stage_animation_mapping(
    base_animation: Mapping[str, Any], stage: ChainStage
) -> dict[str, Any]:
    chain_keys = {
        "chain", "stages", "segments", "continuous", "segment_duration_s",
        "overlap_s", "start_still_s", "end_still_s", "seed_stride",
    }
    result = {key: value for key, value in base_animation.items() if key not in chain_keys}
    result.update(
        {
            "prompt": stage.prompt,
            "negative_prompt": stage.negative_prompt,
            "camera_motion": stage.camera_motion,
            "duration_s": stage.duration_s,
            "duration_scale": stage.duration_scale,
            "interpolation_factor": stage.interpolation_factor,
            "seed": stage.seed,
            "audio_prompt": stage.audio_prompt,
        }
    )
    return result


def build_chain_plan(
    base_job: RenderJob,
    *,
    output_dir: str | os.PathLike[str] | None = None,
    movie: Mapping[str, Any] | None = None,
) -> ChainPlan:
    """Compile chain stages from one existing :class:`RenderJob`.

    Planning never checks whether generated last-frame placeholders exist;
    :func:`render_chain` creates them after each accepted stage. This keeps the
    plan resumable and inspectable before backend work starts.
    """

    if not isinstance(base_job, RenderJob):
        raise TypeError("base_job must be a RenderJob")
    if base_job.prompt_inputs is not None:
        script, panel, base_animation, resolved_shot = base_job.prompt_inputs
    else:
        script = {"movie": dict(base_job.backend_settings)}
        panel = {"id": base_job.panel_id, "scene": ""}
        base_animation = {
            "prompt": base_job.compiled_prompt,
            "negative_prompt": base_job.negative_prompt,
            "camera_motion": base_job.camera_motion,
            "duration_s": base_job.duration_s,
            "duration_scale": base_job.duration_scale,
            "interpolation_factor": base_job.interpolation_factor,
            "seed": base_job.explicit_video_seed,
            "audio_prompt": base_job.audio_prompt,
        }
        resolved_shot = base_job.resolved_shot
    if not isinstance(base_animation, Mapping):
        raise TypeError("base_job prompt_inputs must contain animation settings")
    movie_value = movie if movie is not None else script.get("movie")
    stages = expand_chain_stages(base_animation, movie=movie_value)
    chain = normalize_chain_config(animation=base_animation, movie=movie_value)
    root = Path(output_dir) if output_dir is not None else Path(base_job.output_path).parent
    root_id = base_job.panel_id
    segment_jobs: list[ChainSegmentJob] = []
    previous_last_frame: Path | None = None
    for stage in stages:
        segment_id = f"{root_id}__s{stage.index + 1:02d}"
        clip_path = root / f"{segment_id}.mp4"
        source_mode = "panel"
        if stage.source:
            source_token = stage.source.lower().replace("-", "_").replace(" ", "_")
            if source_token in {"panel", "reference", "first_frame", "still_image", "image"}:
                source_image = Path(base_job.source_image)
                source_mode = "panel"
            elif source_token in {"previous", "last_frame", "prior"}:
                if previous_last_frame is None:
                    raise MovieChainError(
                        f"chain stage {stage.index} requests last_frame before a prior stage"
                    )
                source_image = previous_last_frame
                source_mode = "last_frame"
            else:
                source_image = Path(stage.source)
                source_mode = "explicit"
        elif previous_last_frame is not None:
            source_image = previous_last_frame
            source_mode = "last_frame"
        else:
            source_image = Path(base_job.source_image)
        render_job: RenderJob | None = None
        video_seed: int | None = None
        if stage.is_animation:
            animation_mapping = _stage_animation_mapping(base_animation, stage)
            compiled_prompt = base_job.compiled_prompt
            if base_job.prompt_inputs is not None:
                from .prompt_builder import compile_movie_prompt

                compiled_prompt = compile_movie_prompt(
                    script,
                    panel,
                    animation_mapping,
                    resolved_shot_type=resolved_shot,
                    attempt=base_job.attempt,
                )
            video_seed = derive_video_seed(
                base_job.image_seed,
                f"{root_id}:stage:{stage.index * chain['seed_stride']}",
                base_job.backend,
                base_job.attempt,
                explicit_video_seed=stage.seed,
            )
            render_job = replace(
                base_job,
                panel_id=segment_id,
                source_image=source_image,
                compiled_prompt=compiled_prompt,
                duration_s=stage.duration_s,
                output_path=clip_path,
                video_seed=video_seed,
                negative_prompt=stage.negative_prompt,
                camera_motion=stage.camera_motion,
                audio_prompt=stage.audio_prompt,
                duration_scale=stage.duration_scale,
                interpolation_factor=stage.interpolation_factor,
                explicit_video_seed=stage.seed,
            )
        segment_jobs.append(
            ChainSegmentJob(
                panel_id=root_id,
                segment_id=segment_id,
                stage_index=stage.index,
                kind=stage.kind,
                source_image=source_image,
                output_path=clip_path,
                duration_s=stage.duration_s,
                duration_scale=stage.duration_scale,
                interpolation_factor=stage.interpolation_factor,
                prompt=stage.prompt,
                video_seed=video_seed,
                render_job=render_job,
                source_mode=source_mode,
            )
        )
        previous_last_frame = root / f"{segment_id}__last.png"
    return ChainPlan(
        panel_id=root_id,
        source_image=Path(base_job.source_image),
        output_path=Path(base_job.output_path),
        output_dir=root,
        stages=tuple(stages),
        segments=tuple(segment_jobs),
        fps=base_job.fps,
        backend=base_job.backend,
        native_audio=base_job.native_audio,
        max_segment_duration_s=chain["max_segment_duration_s"],
        overlap_s=chain["overlap_s"],
    )


compile_chain_plan = build_chain_plan
plan_chain = build_chain_plan
build_continuous_chain = build_chain_plan


def build_still_clip_command(
    source: str | os.PathLike[str],
    destination: str | os.PathLike[str],
    *,
    duration_s: int | float,
    fps: int = 24,
    ffmpeg_path: str | os.PathLike[str] = "ffmpeg",
) -> list[str]:
    """Build an ffmpeg command that turns one still image into a hold clip."""

    duration = _number(duration_s, "duration_s")
    fps = _integer(fps, "fps", positive=True)
    return [
        os.fspath(ffmpeg_path), "-y", "-hide_banner", "-loglevel", "error",
        "-loop", "1", "-i", str(Path(source)),
        "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo",
        "-t", f"{float(duration):.12g}",
        "-map", "0:v:0", "-map", "1:a:0",
        "-vf", f"fps={fps},format=yuv420p",
        "-c:v", "libx264", "-preset", "medium", "-crf", "18",
        "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
        "-ar", "48000", "-ac", "2", "-shortest", "-movflags", "+faststart",
        str(Path(destination)),
    ]


def build_extract_last_frame_command(
    video: str | os.PathLike[str],
    destination: str | os.PathLike[str],
    *,
    ffmpeg_path: str | os.PathLike[str] = "ffmpeg",
) -> list[str]:
    """Build a deterministic last-frame extraction command for chaining."""

    return [
        os.fspath(ffmpeg_path), "-y", "-hide_banner", "-loglevel", "error",
        "-sseof", "-0.05", "-i", str(Path(video)),
        "-frames:v", "1", "-update", "1", str(Path(destination)),
    ]


def _run_tool(command: Sequence[str], runner: Callable[..., Any] | None = None) -> Any:
    execute = runner or subprocess.run
    try:
        result = execute(command, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as exc:
        stderr = exc.stderr.decode(errors="replace") if isinstance(exc.stderr, bytes) else exc.stderr
        raise MovieChainToolError(
            f"movie chain tool failed ({exc.returncode}): {' '.join(command)}\n{(stderr or '').strip()}"
        ) from exc
    except OSError as exc:
        raise MovieChainToolError(
            f"could not run movie chain tool {command[0]!r}: {exc}"
        ) from exc
    if getattr(result, "returncode", 0):
        stderr = getattr(result, "stderr", "")
        if isinstance(stderr, bytes):
            stderr = stderr.decode(errors="replace")
        raise MovieChainToolError(
            f"movie chain tool failed ({result.returncode}): {' '.join(command)}\n{(stderr or '').strip()}"
        )
    return result


def render_still_clip(
    source: str | os.PathLike[str],
    destination: str | os.PathLike[str],
    *,
    duration_s: int | float,
    fps: int = 24,
    ffmpeg_path: str | os.PathLike[str] = "ffmpeg",
    runner: Callable[..., Any] | None = None,
) -> Path:
    destination_path = Path(destination)
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    _run_tool(
        build_still_clip_command(
            source, destination_path, duration_s=duration_s, fps=fps,
            ffmpeg_path=ffmpeg_path,
        ),
        runner,
    )
    if not destination_path.is_file() or destination_path.stat().st_size <= 0:
        raise MovieChainToolError(
            f"still clip was not created or is empty: {destination_path}"
        )
    return destination_path


def extract_last_frame(
    video: str | os.PathLike[str],
    destination: str | os.PathLike[str],
    *,
    ffmpeg_path: str | os.PathLike[str] = "ffmpeg",
    runner: Callable[..., Any] | None = None,
) -> Path:
    destination_path = Path(destination)
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    _run_tool(
        build_extract_last_frame_command(video, destination_path, ffmpeg_path=ffmpeg_path),
        runner,
    )
    if not destination_path.is_file() or destination_path.stat().st_size <= 0:
        raise MovieChainToolError(
            f"last frame was not created or is empty: {destination_path}"
        )
    return destination_path


@dataclass(frozen=True, slots=True)
class ChainRenderResult:
    """Accepted stage clips, final assembled output, and timeline metadata."""

    panel_id: str
    output_path: Path
    stage_paths: tuple[Path, ...]
    stage_reports: tuple[Mapping[str, Any], ...]
    last_frame: Path | None
    timeline_path: Path | None
    assembly: Any = None

    @property
    def output(self) -> Path:
        return self.output_path

    def as_dict(self) -> dict[str, Any]:
        return _plain(
            {
                "panel_id": self.panel_id,
                "output_path": self.output_path,
                "stage_paths": self.stage_paths,
                "stage_reports": self.stage_reports,
                "last_frame": self.last_frame,
                "timeline_path": self.timeline_path,
                "assembly": (
                    self.assembly.as_dict()
                    if hasattr(self.assembly, "as_dict")
                    else self.assembly
                ),
            }
        )


def render_chain(
    plan: ChainPlan | RenderJob,
    client: Any,
    *,
    model_config: Mapping[str, Any] | None = None,
    sampling_config: Mapping[str, Any] | None = None,
    upscale_config: Mapping[str, Any] | None = None,
    renderer: Callable[..., Mapping[str, Any]] = render_panel,
    ffmpeg_path: str | os.PathLike[str] = "ffmpeg",
    ffprobe_path: str | os.PathLike[str] | None = None,
    runner: Callable[..., Any] | None = None,
    assemble: bool = True,
    timeline_path: str | os.PathLike[str] | None = None,
    report_dir: str | os.PathLike[str] | None = None,
    timeout: float | None = None,
    poll_interval: float | None = None,
) -> ChainRenderResult:
    """Render a chain, extracting each accepted last frame for the next shot."""

    if isinstance(plan, RenderJob):
        plan = build_chain_plan(plan)
    if not isinstance(plan, ChainPlan):
        raise TypeError("plan must be a ChainPlan or RenderJob")
    if client is None and plan.animation_jobs:
        raise TypeError("client must be an injected ComfyUI client")
    plan.output_dir.mkdir(parents=True, exist_ok=True)
    reports: list[Mapping[str, Any]] = []
    stage_paths: list[Path] = []
    previous_output: Path | None = None
    last_frame: Path | None = None
    for segment_index, segment in enumerate(plan.segments):
        source = segment.source_image
        if segment.source_mode == "last_frame" and previous_output is not None:
            source = extract_last_frame(
                previous_output, source, ffmpeg_path=ffmpeg_path, runner=runner
            )
        if not source.is_file():
            raise MovieChainError(f"chain source image does not exist: {source}")
        if segment.is_still:
            render_still_clip(
                source, segment.output_path, duration_s=segment.duration_s,
                fps=plan.fps, ffmpeg_path=ffmpeg_path, runner=runner,
            )
            report: Mapping[str, Any] = {
                "segment_id": segment.segment_id,
                "panel_id": plan.panel_id,
                "stage_index": segment.stage_index,
                "state": "generated",
                "type": STILL_STAGE,
                "source_image": str(source),
                "output_path": str(segment.output_path),
                "duration_s": segment.duration_s,
            }
        else:
            if segment.render_job is None:
                raise MovieChainError(
                    f"animation segment {segment.segment_id} has no RenderJob"
                )
            current_job = replace(segment.render_job, source_image=source)
            kwargs: dict[str, Any] = {
                "model_config": model_config,
                "timeout": timeout,
                "poll_interval": poll_interval,
            }
            if sampling_config is not None:
                kwargs["sampling_config"] = sampling_config
            if upscale_config is not None:
                kwargs["upscale_config"] = upscale_config
            if report_dir is not None:
                kwargs["report_path"] = Path(report_dir) / f"{segment.segment_id}.json"
            report = renderer(current_job, client, **kwargs)
            if not segment.output_path.is_file() or segment.output_path.stat().st_size <= 0:
                raise MovieChainError(
                    f"animation segment was not created or is empty: {segment.output_path}"
                )
        stage_paths.append(segment.output_path)
        reports.append(dict(report))
        previous_output = segment.output_path
        last_frame = plan.output_dir / f"{segment.segment_id}__last.png"
        if segment_index + 1 < len(plan.segments):
            extract_last_frame(
                previous_output, last_frame, ffmpeg_path=ffmpeg_path, runner=runner
            )

    final_output = plan.output_path
    assembly: Any = None
    if assemble and not (len(stage_paths) == 1 and stage_paths[0] == final_output):
        from .assembler import ClipJob, assemble_movie

        clip_jobs = [
            ClipJob(
                segment.segment_id,
                segment.output_path,
                float(segment.duration_s),
                float(segment.duration_scale),
                segment.interpolation_factor,
            )
            for segment in plan.segments
        ]
        assembly = assemble_movie(
            clip_jobs,
            final_output,
            fps=plan.fps,
            ffmpeg_path=ffmpeg_path,
            ffprobe_path=ffprobe_path,
            work_dir=plan.output_dir / ".assembly",
            runner=runner,
        )
    selected_timeline_path = (
        Path(timeline_path)
        if timeline_path is not None
        else final_output.with_suffix(".timeline.json")
    )
    from .timeline import build_orchestration_timeline, write_orchestration_timeline

    timeline = build_orchestration_timeline(
        plan.segments,
        fps=plan.fps,
        output_path=final_output,
        overlap_s=plan.overlap_s,
    )
    write_orchestration_timeline(timeline, selected_timeline_path)
    return ChainRenderResult(
        panel_id=plan.panel_id,
        output_path=final_output,
        stage_paths=tuple(stage_paths),
        stage_reports=tuple(reports),
        last_frame=last_frame,
        timeline_path=selected_timeline_path,
        assembly=assembly,
    )


render_movie_chain = render_chain
render_continuous_chain = render_chain
build_chain = build_chain_plan


__all__ = [
    "ANIMATION_STAGE", "ANIMATION_STAGE_TYPES", "CHAIN_FIELDS", "ChainPlan",
    "ChainRenderResult", "ChainSegmentJob", "ChainStage", "MovieChainError",
    "MovieChainToolError", "STAGE_FIELDS", "STILL_STAGE", "STILL_STAGE_TYPES",
    "build_chain", "build_chain_plan", "build_continuous_chain",
    "build_extract_last_frame_command", "build_still_clip_command",
    "compile_chain_plan", "expand_chain_stages", "extract_last_frame",
    "normalize_chain_config", "plan_chain", "render_chain",
    "render_continuous_chain", "render_movie_chain", "render_still_clip",
]
