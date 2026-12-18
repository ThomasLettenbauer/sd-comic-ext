"""Generalized, subprocess-driven movie assembly for ordered panel clips.

This module deliberately contains no story title, machine-specific path, or
UI integration.  Callers provide ordered panel/clip jobs and an output path;
``ffmpeg`` and ``ffprobe`` are either supplied explicitly or discovered with
``PATH``.  Each clip is normalized to a common 1920x1080/24-fps canvas using
the documented default ``blurred_background`` portrait fit: a blurred/cropped
copy fills the canvas and a contain-scaled foreground preserves the full clip.

The final concat pass optionally burns an ASS subtitle file, then emits an
H.264/AAC-compatible MP4 with ``yuv420p`` and ``+faststart``.  No ffmpeg
process is started at import time; the pure command builders are also exposed
for callers that need to inspect or test a plan without running tools.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
from typing import Any


DEFAULT_WIDTH = 1920
DEFAULT_HEIGHT = 1080
DEFAULT_FPS = 24
FIT_MODE = "blurred_background"
VIDEO_SUFFIX = ".mp4"


class MovieAssemblyError(RuntimeError):
    """Base exception for validation and external-tool assembly failures."""


class MissingClipsError(MovieAssemblyError):
    """All requested clip files were checked and one or more were absent."""

    def __init__(self, missing: Sequence[Path], panel_ids: Sequence[str] | None = None) -> None:
        self.missing = tuple(Path(path) for path in missing)
        self.panel_ids = tuple(panel_ids or ())
        if self.panel_ids and len(self.panel_ids) == len(self.missing):
            rendered = ", ".join(
                f"{panel_id} ({path})" for panel_id, path in zip(self.panel_ids, self.missing)
            )
        else:
            rendered = ", ".join(str(path) for path in self.missing)
        super().__init__(f"Missing movie clip(s): {rendered}")


class ToolNotFoundError(MovieAssemblyError):
    """An explicitly requested or PATH-discovered executable was unavailable."""


class FFmpegError(MovieAssemblyError):
    """An ffmpeg/ffprobe subprocess failed or returned unusable output."""


# Singular spelling is convenient for callers while preserving the descriptive
# plural class name used by the public error message.
MissingClipError = MissingClipsError


@dataclass(frozen=True)
class ToolPaths:
    """Resolved executable paths used for one assembly."""

    ffmpeg: str
    ffprobe: str


@dataclass(frozen=True)
class ClipJob:
    """Normalized representation of one ordered panel clip job."""

    panel_id: str
    clip_path: Path
    duration_seconds: float | None = None
    duration_scale: float = 1.0
    interpolation_factor: int = 1

    @property
    def timeline_duration_seconds(self) -> float | None:
        if self.duration_seconds is None:
            return None
        return self.duration_seconds * self.duration_scale


@dataclass(frozen=True)
class AssemblyResult:
    """Structured result returned by :func:`assemble_movie`."""

    output_path: Path
    shot_windows: dict[str, tuple[float, float]]
    panel_ids: tuple[str, ...]
    normalized_clips: tuple[Path, ...]
    concat_manifest: Path
    duration_seconds: float
    tools: ToolPaths
    width: int
    height: int
    fps: int
    fit_mode: str = FIT_MODE

    @property
    def output(self) -> Path:
        """Short alias for integrations that call the result's output ``output``."""

        return self.output_path

    @property
    def windows(self) -> dict[str, tuple[float, float]]:
        return self.shot_windows

    @property
    def total_duration(self) -> float:
        return self.duration_seconds

    def as_dict(self) -> dict[str, Any]:
        return {
            "output_path": self.output_path,
            "output": self.output_path,
            "shot_windows": dict(self.shot_windows),
            "windows": dict(self.shot_windows),
            "panel_ids": self.panel_ids,
            "normalized_clips": self.normalized_clips,
            "concat_manifest": self.concat_manifest,
            "duration_seconds": self.duration_seconds,
            "total_duration": self.duration_seconds,
            "tools": self.tools,
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
            "fit_mode": self.fit_mode,
        }

    def __getitem__(self, key: str) -> Any:
        return self.as_dict()[key]


Runner = Callable[..., Any]


def _require_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be a positive integer")
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _require_duration(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite number greater than zero")
    duration = float(value)
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError(f"{name} must be finite and greater than zero")
    return duration


def _require_interpolation_factor(value: Any, name: str) -> int:
    factor = _require_positive_int(value, name)
    if factor > 4:
        raise ValueError(f"{name} must be between 1 and 4")
    return factor


def _path_value(value: Any, name: str) -> Path:
    if isinstance(value, (str, os.PathLike)):
        path = Path(value)
        if not str(path):
            raise ValueError(f"{name} must not be empty")
        return path
    raise TypeError(f"{name} must be a path-like value")


def _job_from_value(value: Any, index: int) -> ClipJob:
    if isinstance(value, ClipJob):
        return value

    panel_id: Any = None
    clip: Any = None
    duration: Any = None
    duration_scale: Any = 1
    interpolation_factor: Any = 1
    if isinstance(value, Mapping):
        panel_id = value.get("panel_id", value.get("id", value.get("panel")))
        for key in ("clip_path", "clip", "video", "path", "source", "output"):
            if key in value:
                clip = value[key]
                break
        duration = value.get("duration_seconds", value.get("duration", value.get("duration_s")))
        duration_scale = value.get("duration_scale", 1)
        interpolation_factor = value.get("interpolation_factor", 1)
    elif isinstance(value, (tuple, list)):
        if len(value) < 2 or len(value) > 5:
            raise ValueError(
                f"clip job {index} must be (panel_id, clip_path[, duration_seconds"
                "[, duration_scale[, interpolation_factor]]])"
            )
        panel_id, clip = value[0], value[1]
        duration = value[2] if len(value) == 3 else None
        if len(value) >= 4:
            duration = value[2]
            duration_scale = value[3]
        if len(value) == 5:
            interpolation_factor = value[4]
    else:
        panel_id = getattr(value, "panel_id", getattr(value, "id", None))
        clip = getattr(value, "clip_path", getattr(value, "clip", None))
        duration = getattr(value, "duration_seconds", None)
        duration_scale = getattr(value, "duration_scale", 1)
        interpolation_factor = getattr(value, "interpolation_factor", 1)

    if panel_id is None or not str(panel_id).strip():
        raise ValueError(f"clip job {index} is missing panel_id")
    if clip is None:
        raise ValueError(f"clip job {index} is missing clip_path")
    duration_seconds = None if duration is None else _require_duration(
        duration, f"clip job {index} duration_seconds"
    )
    return ClipJob(
        str(panel_id),
        _path_value(clip, f"clip job {index} clip_path"),
        duration_seconds,
        _require_duration(duration_scale, f"clip job {index} duration_scale"),
        _require_interpolation_factor(
            interpolation_factor, f"clip job {index} interpolation_factor"
        ),
    )


def normalize_jobs(jobs: Any) -> list[ClipJob]:
    """Normalize supported ordered job shapes without reordering them.

    The primary form is a list of mappings such as
    ``{"panel_id": "p0101", "clip_path": Path("p0101.mp4")}``.
    Two-tuples ``(panel_id, clip_path)`` and an insertion-ordered mapping of
    ``panel_id -> clip_path`` are also accepted for lightweight callers.
    """

    if isinstance(jobs, Mapping):
        values: Iterable[Any] = [(panel_id, clip) for panel_id, clip in jobs.items()]
    elif isinstance(jobs, (str, bytes, os.PathLike)):
        raise TypeError("jobs must be an ordered iterable of clip jobs")
    else:
        try:
            values = iter(jobs)
        except TypeError:
            raise TypeError("jobs must be an ordered iterable of clip jobs") from None

    normalized = [_job_from_value(value, index) for index, value in enumerate(values)]
    if not normalized:
        raise ValueError("at least one clip job is required")
    seen: set[str] = set()
    duplicates: list[str] = []
    for job in normalized:
        if job.panel_id in seen:
            duplicates.append(job.panel_id)
        seen.add(job.panel_id)
    if duplicates:
        duplicate_names = ", ".join(dict.fromkeys(duplicates))
        raise ValueError(f"duplicate panel_id(s): {duplicate_names}")
    return normalized


def discover_tools(
    ffmpeg_path: str | os.PathLike[str] | None = None,
    ffprobe_path: str | os.PathLike[str] | None = None,
    *,
    ffmpeg: str | os.PathLike[str] | None = None,
    ffprobe: str | os.PathLike[str] | None = None,
) -> ToolPaths:
    """Resolve ffmpeg/ffprobe from explicit paths or the process ``PATH``."""

    if ffmpeg_path is not None and ffmpeg is not None:
        raise ValueError("pass only one of ffmpeg_path and ffmpeg")
    if ffprobe_path is not None and ffprobe is not None:
        raise ValueError("pass only one of ffprobe_path and ffprobe")
    selected_ffmpeg = ffmpeg_path if ffmpeg_path is not None else ffmpeg
    selected_ffprobe = ffprobe_path if ffprobe_path is not None else ffprobe

    def resolve(explicit: str | os.PathLike[str] | None, name: str) -> str:
        if explicit is not None:
            rendered = os.fspath(explicit)
            if not rendered:
                raise ValueError(f"{name} path must not be empty")
            return rendered
        found = shutil.which(name)
        if not found:
            raise ToolNotFoundError(
                f"Could not find {name}; pass an explicit {name}_path or add it to PATH"
            )
        return found

    return ToolPaths(resolve(selected_ffmpeg, "ffmpeg"), resolve(selected_ffprobe, "ffprobe"))


find_tools = discover_tools
resolve_tools = discover_tools


def _run_command(command: list[str], runner: Runner | None = None) -> Any:
    execute = runner or subprocess.run
    try:
        result = execute(command, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as exc:
        stderr = exc.stderr.decode(errors="replace") if isinstance(exc.stderr, bytes) else exc.stderr
        raise FFmpegError(
            f"Movie tool failed ({exc.returncode}): {' '.join(command)}\n{(stderr or '').strip()}"
        ) from exc
    except OSError as exc:
        raise FFmpegError(f"Could not run movie tool {command[0]!r}: {exc}") from exc
    returncode = getattr(result, "returncode", 0)
    if returncode:
        stderr = getattr(result, "stderr", "")
        if isinstance(stderr, bytes):
            stderr = stderr.decode(errors="replace")
        raise FFmpegError(
            f"Movie tool failed ({returncode}): {' '.join(command)}\n{(stderr or '').strip()}"
        )
    return result


def probe_duration(
    clip_path: str | os.PathLike[str],
    ffprobe_path: str | os.PathLike[str],
    *,
    runner: Runner | None = None,
) -> float:
    """Read one clip's duration using ffprobe's JSON output."""

    path = _path_value(clip_path, "clip_path")
    command = [
        os.fspath(ffprobe_path),
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "json",
        str(path),
    ]
    result = _run_command(command, runner)
    raw = result.get("stdout", "") if isinstance(result, Mapping) else getattr(result, "stdout", "")
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8", errors="replace")
    try:
        payload = json.loads(raw)
    except (TypeError, json.JSONDecodeError) as exc:
        raise FFmpegError(f"ffprobe returned invalid JSON for {path}: {raw!r}") from exc

    candidates: list[Any] = []
    if isinstance(payload, Mapping):
        format_data = payload.get("format")
        if isinstance(format_data, Mapping):
            candidates.append(format_data.get("duration"))
        streams = payload.get("streams")
        if isinstance(streams, list):
            candidates.extend(
                stream.get("duration")
                for stream in streams
                if isinstance(stream, Mapping)
            )
    for candidate in candidates:
        if candidate is None:
            continue
        try:
            return _require_duration(float(candidate), f"duration for {path}")
        except (TypeError, ValueError):
            continue
    raise FFmpegError(f"ffprobe returned no positive duration for {path}: {payload!r}")


def _number_text(value: int | float) -> str:
    return f"{float(value):.12g}"


def _fit_filter(
    width: int,
    height: int,
    fps: int,
    duration_scale: float = 1.0,
    interpolation_factor: int = 1,
    target_duration_s: float | None = None,
) -> str:
    """Return the documented blurred-background portrait-safe filter graph."""

    fit = (
        f"[0:v]split=2[bg][fg];"
        f"[bg]scale={width}:{height}:force_original_aspect_ratio=increase,"
        f"crop={width}:{height},gblur=sigma=34,eq=brightness=-0.38:saturation=0.62[back];"
        f"[fg]scale={width}:{height}:force_original_aspect_ratio=decrease[front];"
        f"[back][front]overlay=(W-w)/2:(H-h)/2,format=yuv420p[fit]"
    )
    filters: list[str] = []
    if interpolation_factor > 1:
        filters.append(f"minterpolate=fps={fps * interpolation_factor}")
    if duration_scale != 1:
        filters.append(f"setpts={_number_text(duration_scale)}*PTS")
    filters.append(f"fps={fps}")
    if target_duration_s is not None:
        filters.extend(
            [
                f"trim=duration={_number_text(target_duration_s)}",
                "setpts=PTS-STARTPTS",
            ]
        )
    return fit + ";[fit]" + ",".join(filters) + "[v]"


def _native_speed_audio_filters(
    duration_scale: float, target_duration_s: float | None
) -> list[str]:
    """Keep generated audio at native speed while matching the video timeline.

    Extended ambient shots repeat their short native soundtrack instead of
    slowing it down. Shortened shots are trimmed. A brief final fade keeps
    either operation from ending on a hard sample boundary.
    """

    filters = ["aresample=async=1:first_pts=0"]
    if target_duration_s is None:
        return filters
    if duration_scale > 1:
        filters.append("aloop=loop=-1:size=2147483647")
    filters.extend(
        [
            f"atrim=duration={_number_text(target_duration_s)}",
            "asetpts=PTS-STARTPTS",
        ]
    )
    fade_duration = min(0.25, target_duration_s / 4)
    fade_start = max(0.0, target_duration_s - fade_duration)
    if fade_duration > 0:
        filters.append(
            "afade=t=out:"
            f"st={_number_text(fade_start)}:d={_number_text(fade_duration)}"
        )
    return filters


def build_normalize_command(
    source: str | os.PathLike[str],
    destination: str | os.PathLike[str],
    *,
    ffmpeg_path: str | os.PathLike[str] = "ffmpeg",
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    fps: int = DEFAULT_FPS,
    duration_scale: int | float = 1,
    interpolation_factor: int = 1,
    target_duration_s: int | float | None = None,
) -> list[str]:
    """Build the ffmpeg command that normalizes one input clip."""

    width = _require_positive_int(width, "width")
    height = _require_positive_int(height, "height")
    fps = _require_positive_int(fps, "fps")
    scale = _require_duration(duration_scale, "duration_scale")
    interpolation = _require_interpolation_factor(
        interpolation_factor, "interpolation_factor"
    )
    target_duration = (
        None
        if target_duration_s is None
        else _require_duration(target_duration_s, "target_duration_s")
    )
    audio_filters = _native_speed_audio_filters(scale, target_duration)
    return [
        os.fspath(ffmpeg_path),
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(_path_value(source, "source")),
        "-filter_complex",
        _fit_filter(
            width,
            height,
            fps,
            scale,
            interpolation,
            target_duration,
        ),
        "-map",
        "[v]",
        "-map",
        "0:a?",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-r",
        str(fps),
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-ar",
        "48000",
        "-ac",
        "2",
        "-af",
        ",".join(audio_filters),
        "-shortest",
        "-movflags",
        "+faststart",
        str(_path_value(destination, "destination")),
    ]


def _concat_quote(path: Path) -> str:
    # The concat demuxer uses a single-quoted path and shell-style apostrophe
    # escaping.  Forward slashes keep manifests portable across OSes.
    rendered = str(path).replace("\\", "/")
    return rendered.replace("'", "'\\''")


def write_concat_manifest(paths: Sequence[str | os.PathLike[str]], destination: str | os.PathLike[str]) -> Path:
    """Write an ordered concat-demuxer manifest and return its path."""

    manifest = _path_value(destination, "manifest")
    manifest.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"file '{_concat_quote(_path_value(path, 'clip path'))}'" for path in paths]
    if not lines:
        raise ValueError("at least one normalized clip is required")
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return manifest


def _subtitle_filter(path: str | os.PathLike[str]) -> str:
    rendered = str(_path_value(path, "subtitle_path")).replace("\\", "/")
    rendered = rendered.replace("\\", r"\\").replace(":", r"\:").replace("'", r"\'")
    return f"subtitles=filename='{rendered}',format=yuv420p"


def build_concat_command(
    manifest: str | os.PathLike[str],
    destination: str | os.PathLike[str],
    *,
    ffmpeg_path: str | os.PathLike[str] = "ffmpeg",
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    fps: int = DEFAULT_FPS,
    subtitle_path: str | os.PathLike[str] | None = None,
) -> list[str]:
    """Build the ordered final concat/re-encode command."""

    width = _require_positive_int(width, "width")
    height = _require_positive_int(height, "height")
    fps = _require_positive_int(fps, "fps")
    command = [
        os.fspath(ffmpeg_path),
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(_path_value(manifest, "manifest")),
        "-map",
        "0:v:0",
        "-map",
        "0:a:0?",
    ]
    if subtitle_path is not None:
        command.extend(["-vf", _subtitle_filter(subtitle_path)])
    else:
        command.extend(["-vf", "format=yuv420p"])
    command.extend(
        [
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-r",
            str(fps),
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-movflags",
            "+faststart",
            str(_path_value(destination, "destination")),
        ]
    )
    return command


# Descriptive aliases for callers that name the intermediate operations rather
# than the ffmpeg command they produce.
build_normalization_command = build_normalize_command
build_concat = build_concat_command


@dataclass
class MovieAssembler:
    """Reusable assembler with injectable subprocess execution for tests."""

    width: int = DEFAULT_WIDTH
    height: int = DEFAULT_HEIGHT
    fps: int = DEFAULT_FPS
    ffmpeg_path: str | os.PathLike[str] | None = None
    ffprobe_path: str | os.PathLike[str] | None = None
    runner: Runner | None = field(default=None, repr=False)
    work_dir: str | os.PathLike[str] | None = None

    def assemble(
        self,
        jobs: Any,
        output_path: str | os.PathLike[str],
        *,
        subtitle_path: str | os.PathLike[str] | None = None,
        subtitles: str | os.PathLike[str] | None = None,
        ass_path: str | os.PathLike[str] | None = None,
        ffmpeg_path: str | os.PathLike[str] | None = None,
        ffprobe_path: str | os.PathLike[str] | None = None,
        work_dir: str | os.PathLike[str] | None = None,
    ) -> AssemblyResult:
        supplied_subtitles = [
            value for value in (subtitle_path, subtitles, ass_path) if value is not None
        ]
        if len(supplied_subtitles) > 1:
            raise ValueError("pass only one of subtitle_path, subtitles, and ass_path")
        if ffmpeg_path is not None and self.ffmpeg_path is not None:
            raise ValueError("pass ffmpeg_path on the assembler or assemble(), not both")
        if ffprobe_path is not None and self.ffprobe_path is not None:
            raise ValueError("pass ffprobe_path on the assembler or assemble(), not both")
        if work_dir is not None and self.work_dir is not None:
            raise ValueError("pass work_dir on the assembler or assemble(), not both")

        output = _path_value(output_path, "output_path")
        normalized_jobs = normalize_jobs(jobs)
        missing_jobs = [job for job in normalized_jobs if not job.clip_path.is_file()]
        missing = [job.clip_path for job in missing_jobs]
        if missing:
            raise MissingClipsError(missing, [job.panel_id for job in missing_jobs])

        tools = discover_tools(
            ffmpeg_path if ffmpeg_path is not None else self.ffmpeg_path,
            ffprobe_path if ffprobe_path is not None else self.ffprobe_path,
        )
        width = _require_positive_int(self.width, "width")
        height = _require_positive_int(self.height, "height")
        fps = _require_positive_int(self.fps, "fps")
        subtitle = supplied_subtitles[0] if supplied_subtitles else None
        selected_work_dir = work_dir if work_dir is not None else self.work_dir
        if selected_work_dir is None:
            selected_work_dir = output.parent / f".{output.stem}.movie-parts"
        parts_dir = _path_value(selected_work_dir, "work_dir")
        parts_dir.mkdir(parents=True, exist_ok=True)
        output.parent.mkdir(parents=True, exist_ok=True)

        windows: dict[str, tuple[float, float]] = {}
        normalized_paths: list[Path] = []
        cursor = 0.0
        for index, job in enumerate(normalized_jobs):
            duration = job.duration_seconds
            if duration is None:
                duration = probe_duration(job.clip_path, tools.ffprobe, runner=self.runner)
            timeline_duration = duration * job.duration_scale
            start = cursor
            cursor += timeline_duration
            windows[job.panel_id] = (start, cursor)
            normalized = parts_dir / f"clip_{index:04d}{VIDEO_SUFFIX}"
            _run_command(
                build_normalize_command(
                    job.clip_path,
                    normalized,
                    ffmpeg_path=tools.ffmpeg,
                    width=width,
                    height=height,
                    fps=fps,
                    duration_scale=job.duration_scale,
                    interpolation_factor=job.interpolation_factor,
                    target_duration_s=timeline_duration,
                ),
                self.runner,
            )
            normalized_paths.append(normalized)

        manifest = write_concat_manifest(normalized_paths, parts_dir / "concat.txt")
        _run_command(
            build_concat_command(
                manifest,
                output,
                ffmpeg_path=tools.ffmpeg,
                width=width,
                height=height,
                fps=fps,
                subtitle_path=subtitle,
            ),
            self.runner,
        )
        return AssemblyResult(
            output_path=output,
            shot_windows=windows,
            panel_ids=tuple(job.panel_id for job in normalized_jobs),
            normalized_clips=tuple(normalized_paths),
            concat_manifest=manifest,
            duration_seconds=cursor,
            tools=tools,
            width=width,
            height=height,
            fps=fps,
        )

    __call__ = assemble


def assemble_movie(
    jobs: Any,
    output_path: str | os.PathLike[str],
    *,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    fps: int = DEFAULT_FPS,
    ffmpeg_path: str | os.PathLike[str] | None = None,
    ffprobe_path: str | os.PathLike[str] | None = None,
    ffmpeg: str | os.PathLike[str] | None = None,
    ffprobe: str | os.PathLike[str] | None = None,
    subtitle_path: str | os.PathLike[str] | None = None,
    subtitles: str | os.PathLike[str] | None = None,
    ass_path: str | os.PathLike[str] | None = None,
    work_dir: str | os.PathLike[str] | None = None,
    runner: Runner | None = None,
) -> AssemblyResult:
    """Normalize, concatenate, and optionally subtitle ordered movie clips."""

    if ffmpeg_path is not None and ffmpeg is not None:
        raise ValueError("pass only one of ffmpeg_path and ffmpeg")
    if ffprobe_path is not None and ffprobe is not None:
        raise ValueError("pass only one of ffprobe_path and ffprobe")
    supplied_subtitles = [
        value for value in (subtitle_path, subtitles, ass_path) if value is not None
    ]
    if len(supplied_subtitles) > 1:
        raise ValueError("pass only one of subtitle_path, subtitles, and ass_path")
    assembler = MovieAssembler(
        width=width,
        height=height,
        fps=fps,
        ffmpeg_path=ffmpeg_path if ffmpeg_path is not None else ffmpeg,
        ffprobe_path=ffprobe_path if ffprobe_path is not None else ffprobe,
        runner=runner,
        work_dir=work_dir,
    )
    return assembler.assemble(
        jobs,
        output_path,
        subtitle_path=supplied_subtitles[0] if supplied_subtitles else None,
    )


assemble = assemble_movie
assemble_clips = assemble_movie
build_movie = assemble_movie


__all__ = [
    "AssemblyResult",
    "ClipJob",
    "DEFAULT_FPS",
    "DEFAULT_HEIGHT",
    "DEFAULT_WIDTH",
    "FIT_MODE",
    "FFmpegError",
    "MissingClipError",
    "MissingClipsError",
    "MovieAssembler",
    "MovieAssemblyError",
    "ToolNotFoundError",
    "ToolPaths",
    "assemble",
    "assemble_movie",
    "assemble_clips",
    "build_concat",
    "build_concat_command",
    "build_normalization_command",
    "build_movie",
    "build_normalize_command",
    "discover_tools",
    "find_tools",
    "normalize_jobs",
    "probe_duration",
    "resolve_tools",
    "write_concat_manifest",
]
