"""Audio remuxing helpers for movie post-processing.

Movie backends may return native audio for only some shots, while a final
orchestration timeline may have a separately designed ambience/dialogue
track.  This module provides a small, injectable ffmpeg boundary for replacing
or adding that track without re-encoding video unnecessarily.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any


DEFAULT_AUDIO_CODEC = "aac"
DEFAULT_AUDIO_BITRATE = "192k"
DEFAULT_AUDIO_RATE = 48000
DEFAULT_AUDIO_CHANNELS = 2


class AudioRemuxError(RuntimeError):
    """Raised when an audio remux command cannot be built or completed."""


def _path(value: Any, name: str) -> Path:
    if not isinstance(value, (str, os.PathLike)):
        raise TypeError(f"{name} must be a path-like value")
    path = Path(value)
    if not str(path):
        raise ValueError(f"{name} must not be empty")
    return path


def _duration(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite number greater than zero")
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise ValueError(f"{name} must be finite and greater than zero")
    return result


def _offset(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _atempo_filters(rate: float) -> list[str]:
    """Return legal FFmpeg atempo factors whose product is *rate*."""

    if not math.isfinite(rate) or rate <= 0:
        raise ValueError("audio tempo rate must be finite and greater than zero")
    factors: list[str] = []
    remaining = rate
    while remaining > 2:
        factors.append("atempo=2")
        remaining /= 2
    while remaining < 0.5:
        factors.append("atempo=0.5")
        remaining /= 0.5
    factors.append(f"atempo={remaining:.12g}")
    return factors


def build_audio_remux_command(
    video: str | os.PathLike[str],
    audio: str | os.PathLike[str],
    destination: str | os.PathLike[str],
    *,
    ffmpeg_path: str | os.PathLike[str] = "ffmpeg",
    duration_s: int | float | None = None,
    audio_offset_s: int | float = 0,
    loop_audio: bool = False,
    replace_audio: bool = True,
    video_codec: str = "copy",
    audio_codec: str = DEFAULT_AUDIO_CODEC,
    audio_bitrate: str = DEFAULT_AUDIO_BITRATE,
    sample_rate: int = DEFAULT_AUDIO_RATE,
    channels: int = DEFAULT_AUDIO_CHANNELS,
) -> list[str]:
    """Build an ffmpeg command for deterministic video/audio remuxing.

    ``duration_s`` trims/pads the audio timeline to the orchestration length.
    ``loop_audio`` is useful for ambient beds shorter than the movie.  Video
    is stream-copied by default, so this utility is cheap and does not alter
    shot frames or subtitles burned in an earlier pass.
    """

    video_path = _path(video, "video")
    audio_path = _path(audio, "audio")
    destination_path = _path(destination, "destination")
    if duration_s is not None:
        duration = _duration(duration_s, "duration_s")
    else:
        duration = None
    offset = _offset(audio_offset_s, "audio_offset_s")
    if not isinstance(loop_audio, bool):
        raise TypeError("loop_audio must be a boolean")
    if not isinstance(replace_audio, bool):
        raise TypeError("replace_audio must be a boolean")
    if not isinstance(video_codec, str) or not video_codec.strip():
        raise ValueError("video_codec must be a nonempty string")
    if not isinstance(audio_codec, str) or not audio_codec.strip():
        raise ValueError("audio_codec must be a nonempty string")
    if not isinstance(audio_bitrate, str) or not audio_bitrate.strip():
        raise ValueError("audio_bitrate must be a nonempty string")
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or sample_rate <= 0:
        raise ValueError("sample_rate must be a positive integer")
    if isinstance(channels, bool) or not isinstance(channels, int) or channels <= 0:
        raise ValueError("channels must be a positive integer")

    command = [os.fspath(ffmpeg_path), "-y", "-hide_banner", "-loglevel", "error"]
    command.extend(["-i", str(video_path)])
    if loop_audio:
        command.extend(["-stream_loop", "-1"])
    # Input options apply to the immediately following input. Put the offset
    # after the video input so it shifts the external audio track, not video.
    if offset:
        command.extend(["-itsoffset", f"{offset:.12g}"])
    command.extend(["-i", str(audio_path), "-map", "0:v:0", "-map", "1:a:0"])
    command.extend(["-c:v", video_codec.strip(), "-c:a", audio_codec.strip(), "-b:a", audio_bitrate.strip()])
    command.extend(["-ar", str(sample_rate), "-ac", str(channels)])
    if duration is not None:
        # Normalize timestamps and pad/truncate the external track. Padding
        # keeps ambient audio present when a source file is shorter than the
        # final timeline; -t enforces the exact video duration.
        command.extend(["-af", f"aresample=async=1:first_pts=0,apad,atrim=duration={duration:.12g},asetpts=PTS-STARTPTS"])
        command.extend(["-t", f"{duration:.12g}"])
    if replace_audio:
        command.extend(["-shortest"])
    command.extend(["-movflags", "+faststart", str(destination_path)])
    return command


# Descriptive aliases for integrations that use mux/remux terminology.
build_remux_command = build_audio_remux_command
build_audio_mux_command = build_audio_remux_command


def _run(command: list[str], runner: Callable[..., Any] | None = None) -> Any:
    execute = runner or subprocess.run
    try:
        result = execute(command, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as exc:
        stderr = exc.stderr.decode(errors="replace") if isinstance(exc.stderr, bytes) else exc.stderr
        raise AudioRemuxError(
            f"audio remux tool failed ({exc.returncode}): {' '.join(command)}\n{(stderr or '').strip()}"
        ) from exc
    except OSError as exc:
        raise AudioRemuxError(f"could not run audio remux tool {command[0]!r}: {exc}") from exc
    if getattr(result, "returncode", 0):
        stderr = getattr(result, "stderr", "")
        if isinstance(stderr, bytes):
            stderr = stderr.decode(errors="replace")
        raise AudioRemuxError(
            f"audio remux tool failed ({result.returncode}): {' '.join(command)}\n{(stderr or '').strip()}"
        )
    return result


@dataclass(frozen=True, slots=True)
class AudioRemuxResult:
    """Accepted remux output and its final command metadata."""

    output_path: Path
    video_path: Path
    audio_path: Path
    command: tuple[str, ...]
    duration_s: float | None = None

    @property
    def output(self) -> Path:
        return self.output_path

    def as_dict(self) -> dict[str, Any]:
        return {
            "output_path": str(self.output_path),
            "video_path": str(self.video_path),
            "audio_path": str(self.audio_path),
            "command": list(self.command),
            "duration_s": self.duration_s,
        }


def remux_audio(
    video: str | os.PathLike[str],
    audio: str | os.PathLike[str],
    destination: str | os.PathLike[str],
    *,
    runner: Callable[..., Any] | None = None,
    **kwargs: Any,
) -> AudioRemuxResult:
    """Replace/add an external audio track using an atomic staged output."""

    video_path = _path(video, "video")
    audio_path = _path(audio, "audio")
    destination_path = _path(destination, "destination")
    if not video_path.is_file():
        raise AudioRemuxError(f"video does not exist or is not a file: {video_path}")
    if not audio_path.is_file():
        raise AudioRemuxError(f"audio does not exist or is not a file: {audio_path}")
    duration_value = kwargs.get("duration_s")
    duration = None if duration_value is None else _duration(duration_value, "duration_s")
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=destination_path.parent,
            prefix=f".{destination_path.name}.",
            suffix=".tmp.mp4",
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
        command = build_audio_remux_command(
            video_path, audio_path, temporary, **kwargs
        )
        _run(command, runner)
        if not temporary.is_file() or temporary.stat().st_size <= 0:
            raise AudioRemuxError(f"remux output was not created or is empty: {temporary}")
        os.replace(temporary, destination_path)
    except AudioRemuxError:
        raise
    except OSError as exc:
        raise AudioRemuxError(f"cannot commit remux output {destination_path}: {exc}") from exc
    finally:
        if temporary is not None and temporary.exists():
            try:
                temporary.unlink()
            except OSError:
                pass
    return AudioRemuxResult(
        output_path=destination_path,
        video_path=video_path,
        audio_path=audio_path,
        command=tuple(command),
        duration_s=duration,
    )


remux_audio_track = remux_audio
audio_remux = remux_audio
mux_audio = remux_audio


__all__ = [
    "AudioRemuxError", "AudioRemuxResult", "DEFAULT_AUDIO_BITRATE",
    "DEFAULT_AUDIO_CHANNELS", "DEFAULT_AUDIO_CODEC", "DEFAULT_AUDIO_RATE",
    "audio_remux", "build_audio_mux_command", "build_audio_remux_command",
    "build_remux_command", "mux_audio", "remux_audio", "remux_audio_track",
]
