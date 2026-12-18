"""Side-effect-free media probing and assembly verification."""

from __future__ import annotations

from fractions import Fraction
import hashlib
import json
import mimetypes
import os
from pathlib import Path
import stat
import subprocess
from typing import Any, Mapping

from .contracts import (
    ArtifactRef,
    Check,
    ControlError,
    build_result,
    make_check,
    utc_now,
)


_VERIFIER = "control-comic/media-v1"


def _is_reparse_point(path: Path) -> bool:
    try:
        info = path.lstat()
    except OSError:
        return False
    if stat.S_ISLNK(info.st_mode):
        return True
    attributes = getattr(info, "st_file_attributes", 0)
    return bool(attributes & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400))


def _sha256(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def _source_drift(path: Path, before: tuple[int, int], before_digest: str) -> dict[str, Any] | None:
    """Return deterministic TOCTOU details when ffprobe did not inspect one file."""

    try:
        if _is_reparse_point(path) or not path.is_file():
            return {"reason": "path_changed_or_redirected"}
        after_stat = path.stat()
        after_digest, after_size = _sha256(path)
    except OSError as exc:
        return {"reason": "stat_or_hash_failed", "error": str(exc)}
    if (after_stat.st_size, after_stat.st_mtime_ns) != before or after_digest != before_digest or after_size != before[0]:
        return {
            "reason": "content_changed_during_probe",
            "before": {"size": before[0], "mtime_ns": before[1], "sha256": before_digest},
            "after": {"size": after_size, "mtime_ns": after_stat.st_mtime_ns, "sha256": after_digest},
        }
    return None


def _number(value: Any) -> float | None:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if value == value and value not in (float("inf"), float("-inf")) else None


def _frame_rate(value: Any) -> float | None:
    if not isinstance(value, str) or not value or value in {"0/0", "N/A"}:
        return _number(value)
    try:
        fraction = Fraction(value)
    except (ValueError, ZeroDivisionError):
        return _number(value)
    return float(fraction) if fraction.denominator else None


def _artifact_for_path(path: Path, *, role: str, digest: str | None = None, size: int | None = None) -> ArtifactRef:
    if digest is None or size is None:
        try:
            digest, size = _sha256(path)
        except OSError:
            digest, size = None, None
    return ArtifactRef(
        role=role, path=str(path), sha256=digest, size=size,
        media_type=mimetypes.guess_type(path.name)[0] or "application/octet-stream",
    )


def _result_for_error(operation: str, code: str, message: str, *, target: Mapping[str, Any] | None = None):
    return build_result(
        operation, target=target, errors=[ControlError(code=code, message=message)],
        provenance={"verifier": _VERIFIER, "checked_at": utc_now()},
    )


def probe_media(path: str | os.PathLike[str], ffprobe: str | os.PathLike[str] = "ffprobe"):
    """Probe one media file and return normalized ffprobe JSON in ControlResult.data."""

    source = Path(path).expanduser()
    target = {"path": str(source)}
    checks: list[Check] = []
    errors: list[ControlError] = []
    if not source.exists():
        return _result_for_error("probe_media", "media_missing", f"media file does not exist: {source}", target=target)
    if _is_reparse_point(source):
        return _result_for_error("probe_media", "media_redirected", f"refusing symlink or reparse-point media: {source}", target=target)
    if not source.is_file():
        return _result_for_error("probe_media", "media_not_file", f"media path is not a regular file: {source}", target=target)
    try:
        before_stat = source.stat()
        digest, size = _sha256(source)
    except OSError as exc:
        return _result_for_error("probe_media", "media_unreadable", f"cannot hash media file {source}: {exc}", target=target)
    before_snapshot = (int(size), int(before_stat.st_mtime_ns))
    artifact = _artifact_for_path(source, role="media_input", digest=digest, size=size)
    checks.append(make_check("media_file", "deterministic", "pass", "media file is a regular readable file", observed={"size": size}, evidence_refs=[digest]))

    def finalize(result):
        drift = _source_drift(source, before_snapshot, digest)
        if drift is None:
            return result
        drift_check = make_check(
            "media_stability", "deterministic", "fail",
            "media changed while ffprobe was reading it",
            expected={"sha256": digest, "size": size}, observed=drift, evidence_refs=[digest],
        )
        drift_error = ControlError(
            code="media_drifted", message=f"media changed during probe: {source}", details=drift,
        )
        return build_result(
            result.operation, target=result.target, checks=[*result.checks, drift_check],
            artifacts=result.artifacts, evidence=result.evidence,
            errors=[*result.errors, drift_error], recovery=result.recovery,
            provenance=result.provenance, data=result.data,
        )

    command = [os.fspath(ffprobe), "-v", "error", "-show_streams", "-show_format", "-of", "json", str(source)]
    try:
        completed = subprocess.run(
            command, capture_output=True, text=True, check=False, timeout=120,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except FileNotFoundError as exc:
        errors.append(ControlError(code="ffprobe_missing", message=f"cannot run ffprobe {ffprobe!r}: {exc}", details={"command": command}))
        checks.append(make_check("ffprobe_command", "deterministic", "error", "ffprobe executable is unavailable"))
        return finalize(build_result("probe_media", target=target, checks=checks, artifacts=[artifact], errors=errors, provenance={"verifier": _VERIFIER, "checked_at": utc_now(), "command": command}))
    except subprocess.TimeoutExpired as exc:
        errors.append(ControlError(code="ffprobe_timeout", message=f"ffprobe timed out for {source}", details={"timeout_seconds": 120, "stderr": str(exc.stderr or "")}))
        checks.append(make_check("ffprobe_command", "deterministic", "error", "ffprobe timed out"))
        return finalize(build_result("probe_media", target=target, checks=checks, artifacts=[artifact], errors=errors, provenance={"verifier": _VERIFIER, "checked_at": utc_now(), "command": command}))
    except OSError as exc:
        errors.append(ControlError(code="ffprobe_failed", message=f"cannot run ffprobe: {exc}", details={"command": command}))
        checks.append(make_check("ffprobe_command", "deterministic", "error", "ffprobe could not be started"))
        return finalize(build_result("probe_media", target=target, checks=checks, artifacts=[artifact], errors=errors, provenance={"verifier": _VERIFIER, "checked_at": utc_now(), "command": command}))

    stdout = completed.stdout.decode("utf-8", "replace") if isinstance(completed.stdout, bytes) else completed.stdout
    stderr = completed.stderr.decode("utf-8", "replace") if isinstance(completed.stderr, bytes) else completed.stderr
    if completed.returncode:
        message = f"ffprobe exited with code {completed.returncode} for {source}"
        errors.append(ControlError(code="ffprobe_failed", message=message, details={"stderr": (stderr or "")[-4000:], "command": command}))
        checks.append(make_check("ffprobe_command", "deterministic", "error", message, observed=completed.returncode))
        return finalize(build_result("probe_media", target=target, checks=checks, artifacts=[artifact], errors=errors, provenance={"verifier": _VERIFIER, "checked_at": utc_now(), "command": command}))
    try:
        payload = json.loads(stdout or "")
    except (TypeError, json.JSONDecodeError) as exc:
        errors.append(ControlError(code="ffprobe_invalid_json", message=f"ffprobe returned invalid JSON: {exc}", details={"stdout": (stdout or "")[-4000:]}))
        checks.append(make_check("ffprobe_json", "deterministic", "error", "ffprobe output was not valid JSON"))
        return finalize(build_result("probe_media", target=target, checks=checks, artifacts=[artifact], errors=errors, provenance={"verifier": _VERIFIER, "checked_at": utc_now(), "command": command}))
    if not isinstance(payload, Mapping):
        errors.append(ControlError(code="ffprobe_invalid_payload", message="ffprobe JSON root must be an object"))
        checks.append(make_check("ffprobe_json", "deterministic", "error", "ffprobe JSON root was not an object"))
        return finalize(build_result("probe_media", target=target, checks=checks, artifacts=[artifact], errors=errors, provenance={"verifier": _VERIFIER, "checked_at": utc_now(), "command": command}))

    checks.append(make_check("ffprobe_command", "deterministic", "pass", "ffprobe completed successfully", observed={"returncode": completed.returncode}, evidence_refs=[digest]))
    streams = payload.get("streams") if isinstance(payload.get("streams"), list) else []
    format_data = payload.get("format") if isinstance(payload.get("format"), Mapping) else {}
    video = next((dict(item) for item in streams if isinstance(item, Mapping) and item.get("codec_type") == "video"), None)
    audio = next((dict(item) for item in streams if isinstance(item, Mapping) and item.get("codec_type") == "audio"), None)
    duration = _number(format_data.get("duration"))
    normalized = {
        "path": str(source), "sha256": digest, "size": size,
        "format": dict(format_data), "streams": [dict(item) for item in streams if isinstance(item, Mapping)],
        "video": video, "audio": audio, "duration_s": duration,
        "fps": _frame_rate((video or {}).get("avg_frame_rate")),
    }
    checks.append(make_check("stream_present", "deterministic", "pass" if streams else "fail", "at least one media stream is present" if streams else "media contains no streams", observed=len(streams), evidence_refs=[digest]))
    checks.append(make_check("duration_positive", "deterministic", "pass" if duration and duration > 0 else "fail", "media duration is positive" if duration and duration > 0 else "media duration is missing or non-positive", observed=duration, evidence_refs=[digest]))
    checks.append(make_check("video_stream", "deterministic", "pass" if video else "warn", "video stream is present" if video else "media has no video stream", observed={"codec": (video or {}).get("codec_name")}, evidence_refs=[digest]))
    checks.append(make_check("audio_stream", "deterministic", "pass" if audio else "warn", "audio stream is present" if audio else "media has no audio stream", observed={"codec": (audio or {}).get("codec_name")}, evidence_refs=[digest]))
    return finalize(build_result(
        "probe_media", target=target, checks=checks, artifacts=[artifact],
        provenance={"verifier": _VERIFIER, "checked_at": utc_now(), "command": command},
        data={"probe": normalized, "raw": dict(payload)},
    ))


def verify_assembly(path: str | os.PathLike[str], ffprobe: str | os.PathLike[str] = "ffprobe"):
    """Verify a rendered assembly and any adjacent concat manifest."""

    probe = probe_media(path, ffprobe=ffprobe)
    checks = [item.model_copy(update={"check_id": f"media.{item.check_id}"}) for item in probe.checks]
    errors = list(probe.errors)
    data = dict(probe.data)
    target = dict(probe.target)
    artifacts = list(probe.artifacts)
    raw = data.get("probe") or {}
    video = raw.get("video") if isinstance(raw, Mapping) else None
    audio = raw.get("audio") if isinstance(raw, Mapping) else None
    digest = artifacts[0].sha256 if artifacts else None
    if video:
        width, height = video.get("width"), video.get("height")
        checks.append(make_check("assembly.video_dimensions", "deterministic", "pass" if isinstance(width, int) and isinstance(height, int) and width > 0 and height > 0 else "fail", "assembly has positive video dimensions", observed={"width": width, "height": height}, evidence_refs=[digest] if digest else []))
        codec = str(video.get("codec_name") or "").lower()
        checks.append(make_check("assembly.video_codec", "deterministic", "pass" if codec == "h264" else "warn", "assembly uses H.264 video" if codec == "h264" else "assembly video codec is not H.264", expected="h264", observed=codec, evidence_refs=[digest] if digest else []))
        pix_fmt = str(video.get("pix_fmt") or "")
        checks.append(make_check("assembly.pixel_format", "deterministic", "pass" if pix_fmt == "yuv420p" else "warn", "assembly uses yuv420p" if pix_fmt == "yuv420p" else "assembly pixel format differs from yuv420p", expected="yuv420p", observed=pix_fmt, evidence_refs=[digest] if digest else []))
        fps = _frame_rate(video.get("avg_frame_rate") or video.get("r_frame_rate"))
        checks.append(make_check("assembly.frame_rate", "deterministic", "pass" if fps and fps > 0 else "fail", "assembly frame rate is valid" if fps and fps > 0 else "assembly frame rate is missing", observed=fps, evidence_refs=[digest] if digest else []))
    else:
        checks.append(make_check("assembly.video_stream", "deterministic", "fail", "assembly has no video stream", evidence_refs=[digest] if digest else []))
    if audio:
        audio_codec = str(audio.get("codec_name") or "").lower()
        checks.append(make_check("assembly.audio_codec", "deterministic", "pass" if audio_codec == "aac" else "warn", "assembly uses AAC audio" if audio_codec == "aac" else "assembly audio codec is not AAC", expected="aac", observed=audio_codec, evidence_refs=[digest] if digest else []))
        sample_rate = str(audio.get("sample_rate") or "")
        checks.append(make_check("assembly.audio_sample_rate", "deterministic", "pass" if sample_rate in {"48000", "48000.0"} else "warn", "assembly audio is 48 kHz" if sample_rate in {"48000", "48000.0"} else "assembly audio sample rate differs from 48 kHz", expected=48000, observed=sample_rate, evidence_refs=[digest] if digest else []))
    else:
        checks.append(make_check("assembly.audio_stream", "deterministic", "warn", "assembly has no audio stream; this is valid only for silent edits", evidence_refs=[digest] if digest else []))

    assembly_path = Path(path).expanduser()
    concat = assembly_path.parent / "concat.txt"
    manifest_data: dict[str, Any] = {}
    if concat.exists() and _is_reparse_point(concat):
        checks.append(make_check("assembly.concat_manifest", "deterministic", "fail", "refusing a redirected concat.txt manifest", observed=str(concat)))
        manifest_data["concat_manifest"] = {"path": str(concat), "entries": [], "missing": [], "escaped": [str(concat)], "refused": "reparse_point"}
    elif concat.is_file():
        try:
            assembly_root = assembly_path.resolve().parent
        except OSError:
            assembly_root = assembly_path.parent.absolute()
        entries: list[str] = []
        for line in concat.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("file "):
                value = line[5:].strip().strip("'").replace("'\\''", "'")
                entries.append(value)
        resolved_entries: list[str] = []
        missing: list[str] = []
        escaped: list[str] = []
        for value in entries:
            entry_path = Path(value)
            candidate = entry_path if entry_path.is_absolute() else concat.parent / entry_path
            try:
                resolved = candidate.resolve()
                inside = resolved.is_relative_to(assembly_root)
                exists = inside and resolved.is_file() and not _is_reparse_point(resolved)
            except OSError:
                exists = False
                resolved = candidate
                inside = False
            resolved_entries.append(str(resolved))
            if not inside:
                escaped.append(value)
            if not exists:
                missing.append(value)
        valid_concat = bool(entries) and not missing and not escaped
        checks.append(make_check("assembly.concat_manifest", "deterministic", "pass" if valid_concat else "fail", "concat manifest entries are present and confined to the assembly directory" if valid_concat else "concat manifest is empty, escapes the assembly directory, or has missing entries", observed={"entries": len(entries), "missing": missing, "escaped": escaped}, evidence_refs=[str(concat)]))
        manifest_data["concat_manifest"] = {"path": str(concat), "entries": entries, "resolved_entries": resolved_entries, "missing": missing, "escaped": escaped, "assembly_root": str(assembly_root)}
    else:
        checks.append(make_check("assembly.concat_manifest", "deterministic", "not_run", "no adjacent concat.txt manifest was available"))
    checks.append(make_check("assembly.semantic_review", "semantic", "not_run", "editorial and visual assembly review has not run"))
    data["assembly"] = manifest_data
    return build_result(
        "verify_assembly", target=target, checks=checks, artifacts=artifacts, errors=errors,
        provenance={"verifier": _VERIFIER, "checked_at": utc_now(), "ffprobe": os.fspath(ffprobe)}, data=data,
    )


__all__ = ["probe_media", "verify_assembly"]
