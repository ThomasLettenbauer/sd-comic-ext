"""Post-processing orchestration timelines for movie clips.

The timeline is a portable manifest between shot generation and final video
rendering. It records stage/shot windows, source clips, parent panel IDs,
audio intent, and optional overlap metadata. No media is opened while a
timeline is compiled, which makes it safe to show in a dry-run UI or persist
alongside a resumable render plan.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any


TIMELINE_VERSION = "movie-orchestration-v1"
DEFAULT_TIMELINE_FPS = 24


class TimelineError(ValueError):
    """Raised for invalid timeline entries or serialization targets."""


def _number(value: Any, name: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    if positive and result <= 0:
        raise ValueError(f"{name} must be greater than 0")
    if not positive and result < 0:
        raise ValueError(f"{name} must be nonnegative")
    return result


def _path(value: Any, name: str) -> Path:
    if not isinstance(value, (str, os.PathLike)):
        raise TypeError(f"{name} must be a path-like value")
    result = Path(value)
    if not str(result):
        raise ValueError(f"{name} must not be empty")
    return result


def _value(item: Any, name: str, default: Any = None) -> Any:
    if isinstance(item, Mapping):
        return item.get(name, default)
    return getattr(item, name, default)


def _duration(item: Any, index: int) -> float:
    value = _value(item, "timeline_duration_s")
    if value is None:
        value = _value(item, "timeline_duration_seconds")
    if value is None:
        value = _value(item, "duration_seconds")
    if value is None:
        value = _value(item, "duration_s")
        if value is not None:
            value = float(value) * float(_value(item, "duration_scale", 1))
    if value is None:
        raise TimelineError(f"timeline entry {index} is missing duration")
    return _number(value, f"timeline entry {index} duration", positive=True)


def _plain(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _plain(child) for key, child in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(child) for child in value]
    return value


@dataclass(frozen=True, slots=True)
class TimelineEvent:
    """One ordered source clip and its absolute final-movie window."""

    event_id: str
    source_path: Path
    start_s: float
    end_s: float
    kind: str = "clip"
    panel_id: str | None = None
    stage_index: int | None = None
    audio: bool = True
    overlap_before_s: float = 0

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s

    @property
    def id(self) -> str:
        return self.event_id

    @property
    def clip_path(self) -> Path:
        return self.source_path

    def as_dict(self) -> dict[str, Any]:
        return _plain(
            {
                "event_id": self.event_id,
                "id": self.event_id,
                "source_path": self.source_path,
                "clip_path": self.source_path,
                "start_s": self.start_s,
                "end_s": self.end_s,
                "duration_s": self.duration_s,
                "kind": self.kind,
                "panel_id": self.panel_id,
                "stage_index": self.stage_index,
                "audio": self.audio,
                "overlap_before_s": self.overlap_before_s,
            }
        )


@dataclass(frozen=True, slots=True)
class OrchestrationTimeline:
    """Immutable timeline consumed by final assembly and audio remuxing."""

    events: tuple[TimelineEvent, ...]
    total_duration_s: float
    fps: int = DEFAULT_TIMELINE_FPS
    output_path: Path | None = None
    width: int | None = None
    height: int | None = None
    transition_s: float = 0
    version: str = TIMELINE_VERSION

    @property
    def duration_s(self) -> float:
        return self.total_duration_s

    @property
    def clips(self) -> tuple[Path, ...]:
        return tuple(event.source_path for event in self.events)

    @property
    def shot_windows(self) -> dict[str, tuple[float, float]]:
        return {event.event_id: (event.start_s, event.end_s) for event in self.events}

    @property
    def panel_windows(self) -> dict[str, tuple[float, float]]:
        windows: dict[str, tuple[float, float]] = {}
        for event in self.events:
            panel_id = event.panel_id or event.event_id
            existing = windows.get(panel_id)
            candidate = (event.start_s, event.end_s)
            windows[panel_id] = (
                min(existing[0], candidate[0]), max(existing[1], candidate[1])
            ) if existing else candidate
        return windows

    @property
    def windows(self) -> dict[str, tuple[float, float]]:
        return self.shot_windows

    def as_dict(self) -> dict[str, Any]:
        return _plain(
            {
                "version": self.version,
                "fps": self.fps,
                "width": self.width,
                "height": self.height,
                "transition_s": self.transition_s,
                "total_duration_s": self.total_duration_s,
                "duration_s": self.total_duration_s,
                "output_path": self.output_path,
                "events": [event.as_dict() for event in self.events],
                "clips": list(self.clips),
                "shot_windows": self.shot_windows,
                "panel_windows": self.panel_windows,
            }
        )

    def __getitem__(self, key: str) -> Any:
        return self.as_dict()[key]


def _event_from_item(item: Any, index: int, cursor: float, overlap: float) -> TimelineEvent:
    event_id = _value(item, "event_id") or _value(item, "segment_id")
    event_id = event_id or _value(item, "panel_id") or _value(item, "id")
    if event_id is None or not str(event_id).strip():
        raise TimelineError(f"timeline entry {index} is missing event_id/panel_id")
    event_id = str(event_id).strip()
    # Prefer the generated clip over a stage's input ``source_path``.  A
    # ChainSegmentJob intentionally exposes both, and the timeline must point
    # final assembly at the output video rather than the previous still.
    source = (
        _value(item, "clip_path")
        or _value(item, "video")
        or _value(item, "output_path")
        or _value(item, "output")
        or _value(item, "source_path")
    )
    if source is None:
        raise TimelineError(f"timeline entry {index} is missing source_path")
    duration = _duration(item, index)
    item_overlap = _value(item, "overlap_before_s", overlap)
    item_overlap = _number(item_overlap, f"timeline entry {index} overlap_before_s")
    if item_overlap >= duration:
        raise TimelineError(f"timeline entry {index} overlap must be shorter than its duration")
    start = max(0.0, cursor - item_overlap)
    end = start + duration
    stage_index = _value(item, "stage_index")
    if stage_index is not None:
        if isinstance(stage_index, bool) or not isinstance(stage_index, int) or stage_index < 0:
            raise TypeError(f"timeline entry {index} stage_index must be a nonnegative integer")
    audio = _value(item, "audio", True)
    if not isinstance(audio, bool):
        raise TypeError(f"timeline entry {index} audio must be a boolean")
    kind = str(_value(item, "kind", _value(item, "type", "clip")))
    panel_id = _value(item, "panel_id")
    return TimelineEvent(
        event_id=event_id,
        source_path=_path(source, f"timeline entry {index} source_path"),
        start_s=start,
        end_s=end,
        kind=kind,
        panel_id=str(panel_id) if panel_id is not None else None,
        stage_index=stage_index,
        audio=audio,
        overlap_before_s=item_overlap,
    )


def build_orchestration_timeline(
    entries: Iterable[Any] | Any,
    *,
    fps: int = DEFAULT_TIMELINE_FPS,
    output_path: str | os.PathLike[str] | None = None,
    overlap_s: int | float = 0,
    transition_s: int | float | None = None,
    width: int | None = None,
    height: int | None = None,
) -> OrchestrationTimeline:
    """Compile ordered clips into absolute post-processing windows.

    An :class:`AssemblyResult` can be passed directly; its normalized clips
    and measured windows are preserved. For ordinary entries, durations come
    from ``timeline_duration_s``/``duration_s`` and no media is probed.
    """

    if isinstance(entries, OrchestrationTimeline):
        return entries
    if isinstance(fps, bool) or not isinstance(fps, int) or fps <= 0:
        raise TypeError("fps must be a positive integer")
    overlap = _number(
        overlap_s if transition_s is None else transition_s,
        "overlap_s",
    )
    assembly_windows = getattr(entries, "shot_windows", None)
    assembly_clips = getattr(entries, "normalized_clips", None)
    assembly_ids = getattr(entries, "panel_ids", None)
    if assembly_windows is not None and assembly_clips is not None:
        values = []
        for index, source in enumerate(assembly_clips):
            event_id = str(assembly_ids[index]) if assembly_ids is not None else f"clip_{index + 1:04d}"
            values.append(
                {
                    "event_id": event_id,
                    "panel_id": event_id,
                    "source_path": source,
                    "duration_s": float(assembly_windows[event_id][1]) - float(assembly_windows[event_id][0]),
                }
            )
        entries = values
    if isinstance(entries, Mapping) or isinstance(entries, (str, bytes, os.PathLike)):
        raise TypeError("entries must be an ordered iterable of clips")
    try:
        values = tuple(entries)
    except TypeError as exc:
        raise TypeError("entries must be an ordered iterable of clips") from exc
    if not values:
        raise TimelineError("at least one timeline entry is required")
    seen: set[str] = set()
    events: list[TimelineEvent] = []
    cursor = 0.0
    for index, item in enumerate(values):
        event = _event_from_item(item, index, cursor, overlap)
        if event.event_id in seen:
            raise TimelineError(f"duplicate timeline event_id: {event.event_id!r}")
        seen.add(event.event_id)
        events.append(event)
        cursor = event.end_s
    selected_output = None if output_path is None else _path(output_path, "output_path")
    if width is not None and (isinstance(width, bool) or not isinstance(width, int) or width <= 0):
        raise ValueError("width must be a positive integer")
    if height is not None and (isinstance(height, bool) or not isinstance(height, int) or height <= 0):
        raise ValueError("height must be a positive integer")
    return OrchestrationTimeline(
        events=tuple(events),
        total_duration_s=cursor,
        fps=fps,
        output_path=selected_output,
        width=width,
        height=height,
        transition_s=overlap,
    )


def write_orchestration_timeline(
    timeline: OrchestrationTimeline,
    destination: str | os.PathLike[str],
) -> Path:
    """Persist one timeline atomically and return its path."""

    if not isinstance(timeline, OrchestrationTimeline):
        raise TypeError("timeline must be an OrchestrationTimeline")
    path = _path(destination, "destination")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent,
            prefix=f".{path.name}.", suffix=".tmp", delete=False,
        ) as stream:
            temporary = Path(stream.name)
            json.dump(timeline.as_dict(), stream, indent=2, ensure_ascii=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except OSError as exc:
        raise TimelineError(f"cannot write timeline {path}: {exc}") from exc
    finally:
        if temporary is not None and temporary.exists():
            try:
                temporary.unlink()
            except OSError:
                pass
    return path


def write_timeline(timeline: OrchestrationTimeline, destination: str | os.PathLike[str]) -> Path:
    return write_orchestration_timeline(timeline, destination)


def build_timeline(*args: Any, **kwargs: Any) -> OrchestrationTimeline:
    return build_orchestration_timeline(*args, **kwargs)


compile_timeline = build_orchestration_timeline


def orchestrate_movie(
    jobs: Any,
    output_path: str | os.PathLike[str],
    *,
    timeline_path: str | os.PathLike[str] | None = None,
    **assembly_kwargs: Any,
) -> Any:
    """Assemble ordered clips and write the matching orchestration timeline."""

    from .assembler import assemble_movie

    result = assemble_movie(jobs, output_path, **assembly_kwargs)
    timeline = build_orchestration_timeline(
        result,
        fps=int(assembly_kwargs.get("fps", DEFAULT_TIMELINE_FPS)),
        output_path=output_path,
    )
    destination = (
        Path(timeline_path)
        if timeline_path is not None
        else Path(output_path).with_suffix(".timeline.json")
    )
    write_orchestration_timeline(timeline, destination)
    return result, timeline


assemble_with_timeline = orchestrate_movie


__all__ = [
    "DEFAULT_TIMELINE_FPS", "TIMELINE_VERSION", "TimelineError",
    "TimelineEvent", "OrchestrationTimeline", "assemble_with_timeline",
    "build_orchestration_timeline", "build_timeline", "compile_timeline",
    "orchestrate_movie", "write_orchestration_timeline", "write_timeline",
]
