"""Render one MiniMax H3 movie job through an injected ComfyUI client.

This module is intentionally a single-job boundary.  It consumes the pure
``RenderJob`` produced by :mod:`comic.movie.render_plan`, builds one backend
workflow, and performs the upload/queue/wait/download sequence.  Batch
selection, retries, resume logic, and network-client construction belong to a
caller and are deliberately not part of this unit.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any

from .backends.minimax_h3 import (
    DEFAULT_MODEL_CONFIG,
    build_workflow,
    frame_count_for_duration,
    resolve_sampling_config,
    resolve_upscale_config,
)
from .fingerprint import (
    DEFAULT_SCHEMA_VERSION,
    DEFAULT_WORKFLOW_VERSION,
    FINGERPRINT_VERSION,
    compute_fingerprint,
    hash_file,
)
from .render_plan import RenderJob


DEFAULT_UPLOAD_SUBFOLDER = "sd_comic_ext/movie"
"""Portable ComfyUI input subfolder used by the single-job renderer."""

DEFAULT_REMOTE_OUTPUT_ROOT = "sd_comic_ext/movie"
"""Remote ComfyUI output prefix root; it is not a local filesystem path."""


class MovieRenderError(RuntimeError):
    """Raised when one planned panel cannot be rendered or recorded safely."""


RenderError = MovieRenderError


def source_image_sha256(source: str | os.PathLike[str]) -> str:
    """Return the SHA-256 hex digest of a source image.

    Hashing is performed before upload so the manifest identifies exactly the
    local source that was submitted to ComfyUI.
    """

    path = Path(source)
    if not path.is_file():
        raise MovieRenderError(f"source image does not exist or is not a file: {path}")
    try:
        return hash_file(path)
    except (OSError, ValueError, TypeError) as exc:
        raise MovieRenderError(f"cannot read source image {path}: {exc}") from exc


sha256_file = source_image_sha256


def utc_now() -> str:
    """Return a machine-readable UTC completion timestamp."""

    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _resolved_model_settings(model_config: Mapping[str, Any] | None) -> dict[str, Any]:
    """Return canonical model settings for the report without mutating input."""

    if model_config is None:
        supplied: Mapping[str, Any] = {}
    elif isinstance(model_config, Mapping):
        supplied = model_config
    else:
        raise TypeError("model_config must be a mapping or None")

    aliases = {
        "unet_name": ("unet_name", "unet", "model"),
        "clip_name": ("clip_name", "text_encoder", "clip"),
        "video_vae_name": ("video_vae_name", "video_vae", "vae_name", "vae"),
        "audio_vae_name": ("audio_vae_name", "audio_vae"),
    }
    resolved: dict[str, Any] = {}
    for canonical, names in aliases.items():
        selected = next((name for name in names if name in supplied and supplied[name] is not None), None)
        resolved[canonical] = (
            supplied[selected] if selected is not None else DEFAULT_MODEL_CONFIG[canonical]
        )
    return resolved


def _effective_timing(job: RenderJob) -> dict[str, int | float]:
    """Return validated job timing plus the backend's effective frame count."""

    return {
        "duration_s": job.duration_s,
        "fps": job.fps,
        "frame_count": frame_count_for_duration(job.duration_s, job.fps),
    }


def _fingerprint_model_settings(
    job: RenderJob,
    model_config: Mapping[str, Any] | None,
    sampling_config: Mapping[str, Any] | None,
    upscale_config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Combine backend and canonical model settings for fingerprinting."""

    timing = _effective_timing(job)
    return {
        "backend_settings": dict(job.backend_settings),
        "model_settings": _resolved_model_settings(model_config),
        "sampling_settings": resolve_sampling_config(sampling_config),
        "upscale_settings": resolve_upscale_config(upscale_config),
        "timing": timing,
    }


def render_job_fingerprint(
    job: RenderJob,
    model_config: Mapping[str, Any] | None = None,
    *,
    sampling_config: Mapping[str, Any] | None = None,
    upscale_config: Mapping[str, Any] | None = None,
    workflow_version: str | int = DEFAULT_WORKFLOW_VERSION,
    schema_version: str | int = DEFAULT_SCHEMA_VERSION,
) -> str:
    """Return the material-input fingerprint used for resume decisions."""

    if not isinstance(job, RenderJob):
        raise TypeError("job must be a RenderJob")
    return compute_fingerprint(
        source_image=job.source_image,
        compiled_prompt=job.compiled_prompt,
        image_seed=job.image_seed,
        video_seed=job.video_seed,
        backend=job.backend,
        model_settings=_fingerprint_model_settings(
            job, model_config, sampling_config, upscale_config
        ),
        duration_s=job.duration_s,
        dimensions=job.target_dimensions,
        workflow_version=workflow_version,
        schema_version=schema_version,
    )


compute_job_fingerprint = render_job_fingerprint
fingerprint_render_job = render_job_fingerprint


def _call_upload(client: Any, source: Path, subfolder: str) -> str:
    method = getattr(client, "upload_image", None)
    if not callable(method):
        raise MovieRenderError("ComfyUI client must provide upload_image(source, subfolder)")
    uploaded = method(source, subfolder)
    if not isinstance(uploaded, str) or not uploaded.strip():
        raise MovieRenderError(f"ComfyUI upload returned an invalid image key: {uploaded!r}")
    return uploaded


def _call_queue(client: Any, workflow: Mapping[str, Any]) -> str:
    method = getattr(client, "queue_workflow", None)
    if not callable(method):
        method = getattr(client, "queue", None)
    if not callable(method):
        method = getattr(client, "queue_prompt", None)
    if not callable(method):
        raise MovieRenderError("ComfyUI client must provide queue_workflow(workflow)")
    prompt_id = method(workflow)
    if not isinstance(prompt_id, str) or not prompt_id.strip():
        raise MovieRenderError(f"ComfyUI queue returned an invalid prompt ID: {prompt_id!r}")
    return prompt_id


def _call_wait(
    client: Any,
    prompt_id: str,
    timeout: float | None,
    poll_interval: float | None,
) -> Any:
    method = getattr(client, "wait_for_video", None)
    if not callable(method):
        method = getattr(client, "wait_for_media", None)
    if not callable(method):
        raise MovieRenderError("ComfyUI client must provide wait_for_video(prompt_id)")
    kwargs: dict[str, Any] = {}
    if timeout is not None:
        kwargs["timeout"] = timeout
    if poll_interval is not None:
        kwargs["poll_interval"] = poll_interval
    return method(prompt_id, **kwargs)


def _call_download(client: Any, media: Any, destination: Path) -> Path:
    method = getattr(client, "download_video", None)
    if not callable(method):
        method = getattr(client, "download_media", None)
    if not callable(method):
        # Older local adapters called the same media download operation
        # ``download_image`` even when the returned artifact was a video.
        method = getattr(client, "download_image", None)
    if not callable(method):
        raise MovieRenderError("ComfyUI client must provide download_video(media, destination)")

    downloaded = method(media, destination)
    if isinstance(downloaded, (bytes, bytearray)):
        destination.write_bytes(bytes(downloaded))
        downloaded_path = destination
    elif downloaded is None:
        downloaded_path = destination
    else:
        try:
            downloaded_path = Path(downloaded)
        except TypeError as exc:
            raise MovieRenderError(
                f"ComfyUI download returned an invalid path: {downloaded!r}"
            ) from exc

    # The production client returns destination.  A test double or compatible
    # client may return another local path; copy it into the private staging
    # directory before the final atomic replace so a network/client failure can
    # never write directly over the accepted output.
    if downloaded_path != destination:
        if not downloaded_path.is_file():
            raise MovieRenderError(
                f"ComfyUI download returned a missing file: {downloaded_path}"
            )
        try:
            shutil.copyfile(downloaded_path, destination)
        except OSError as exc:
            raise MovieRenderError(
                f"cannot stage downloaded video {downloaded_path}: {exc}"
            ) from exc
    return destination


def _require_nonempty_download(path: Path) -> None:
    try:
        if not path.is_file():
            raise MovieRenderError(f"downloaded video was not created: {path}")
        if path.stat().st_size <= 0:
            raise MovieRenderError(f"downloaded video is empty: {path}")
    except OSError as exc:
        raise MovieRenderError(f"cannot inspect downloaded video {path}: {exc}") from exc


def _plain(value: Any) -> Any:
    """Convert paths and read-only mappings to JSON-compatible data."""

    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    return value


def _write_json_atomically(destination: Path, payload: Mapping[str, Any]) -> Path:
    """Write one manifest using a sibling temporary file and atomic replace."""

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            json.dump(_plain(payload), stream, indent=2, ensure_ascii=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    except OSError as exc:
        raise MovieRenderError(f"cannot write render report {destination}: {exc}") from exc
    finally:
        if temporary is not None and temporary.exists():
            try:
                temporary.unlink()
            except OSError:
                pass
    return destination


def _read_previous_report(destination: Path) -> dict[str, Any] | None:
    """Read an existing JSON manifest for embedded attempt history.

    A malformed or non-object manifest is ignored for planning purposes.  The
    file remains in place until a successful replacement is ready, so a failed
    render cannot destroy whatever historical evidence was already present.
    """

    if not destination.is_file():
        return None
    try:
        value = json.loads(destination.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    return dict(value) if isinstance(value, Mapping) else None


def _remote_output_prefix(job: RenderJob) -> str:
    return f"{DEFAULT_REMOTE_OUTPUT_ROOT}/{job.panel_id}_attempt{job.attempt}"


def _report_path(job: RenderJob, report_path: str | os.PathLike[str] | None) -> Path:
    destination = Path(report_path) if report_path is not None else Path(job.output_path).with_suffix(".json")
    if destination.resolve() == Path(job.output_path).resolve():
        raise MovieRenderError("report_path must not be the final clip path")
    return destination


def _coerce_job_client(job: Any, client: Any) -> tuple[RenderJob, Any]:
    # Accept the intuitive (job, client) order as the primary API and the
    # equivalent (client, job) order for small integrations written around the
    # client-first style.  Both still require the exact immutable RenderJob.
    if isinstance(client, RenderJob) and not isinstance(job, RenderJob):
        job, client = client, job
    if not isinstance(job, RenderJob):
        raise TypeError("job must be a RenderJob")
    if client is None:
        raise TypeError("client must be an injected ComfyUI client")
    return job, client


def render_panel(
    job: RenderJob,
    client: Any,
    *,
    model_config: Mapping[str, Any] | None = None,
    sampling_config: Mapping[str, Any] | None = None,
    upscale_config: Mapping[str, Any] | None = None,
    upload_subfolder: str = DEFAULT_UPLOAD_SUBFOLDER,
    report_path: str | os.PathLike[str] | None = None,
    timeout: float | None = None,
    poll_interval: float | None = None,
    remote_output_prefix: str | None = None,
    workflow_version: str | int = DEFAULT_WORKFLOW_VERSION,
    schema_version: str | int = DEFAULT_SCHEMA_VERSION,
    history: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Render one planned MiniMax H3 panel and write its JSON manifest.

    The source is uploaded, a workflow is queued, and the first completed
    video media record is downloaded into a private sibling staging directory.
    Only a non-empty staged artifact is atomically replaced into
    ``job.output_path``.  Any exception before that replace leaves an existing
    final clip unchanged and cleans temporary artifacts.
    """

    job, client = _coerce_job_client(job, client)
    if job.backend != "minimax_h3":
        raise MovieRenderError(f"unsupported movie backend for panel {job.panel_id!r}: {job.backend!r}")
    if not isinstance(upload_subfolder, str) or not upload_subfolder.strip():
        raise ValueError("upload_subfolder must be a nonempty string")
    timing = _effective_timing(job)

    final_path = Path(job.output_path)
    manifest_path = _report_path(job, report_path)
    source = Path(job.source_image)
    digest = source_image_sha256(source)
    model_settings = _resolved_model_settings(model_config)
    sampling_settings = resolve_sampling_config(sampling_config)
    upscale_settings = resolve_upscale_config(upscale_config)
    fingerprint = render_job_fingerprint(
        job,
        model_config,
        sampling_config=sampling_settings,
        upscale_config=upscale_settings,
        workflow_version=workflow_version,
        schema_version=schema_version,
    )
    previous_report = _read_previous_report(manifest_path)
    report_history: list[Mapping[str, Any]] = []
    if history is not None:
        if isinstance(history, (str, bytes, bytearray)):
            raise TypeError("history must be a sequence of report mappings")
        for index, entry in enumerate(history):
            if not isinstance(entry, Mapping):
                raise TypeError(f"history[{index}] must be a report mapping")
            report_history.append(dict(entry))
    if previous_report is not None:
        report_history.append(previous_report)

    try:
        final_path.parent.mkdir(parents=True, exist_ok=True)
        image_key = _call_upload(client, source, upload_subfolder)
        workflow = build_workflow(
            image_key=image_key,
            compiled_prompt=job.compiled_prompt,
            width=job.target_width,
            height=job.target_height,
            seed=job.video_seed,
            output_prefix=(
                remote_output_prefix
                if remote_output_prefix is not None
                else _remote_output_prefix(job)
            ),
            model_config=model_config,
            native_audio=job.native_audio,
            duration_s=timing["duration_s"],
            fps=timing["fps"],
            sampling_config=sampling_settings,
            upscale_config=upscale_settings,
        )
        prompt_id = _call_queue(client, workflow)
        media = _call_wait(client, prompt_id, timeout, poll_interval)

        # A private temporary directory under the final directory guarantees
        # that os.replace remains atomic on the same filesystem.  It is never
        # exposed as an accepted output path.
        with tempfile.TemporaryDirectory(
            dir=final_path.parent,
            prefix=f".{job.panel_id}.attempt{job.attempt}.",
        ) as staging_name:
            staging_path = Path(staging_name) / "download.mp4"
            _call_download(client, media, staging_path)
            _require_nonempty_download(staging_path)
            os.replace(staging_path, final_path)

        effective_backend_settings = {
            **dict(job.backend_settings),
            "duration_s": timing["duration_s"],
            "fps": timing["fps"],
            "frame_count": timing["frame_count"],
        }
        report: dict[str, Any] = {
            "panel_id": job.panel_id,
            "state": "generated",
            "source_image": str(source),
            "source_image_sha256": digest,
            "source_sha256": digest,
            "compiled_prompt": job.compiled_prompt,
            "prompt": job.compiled_prompt,
            "image_seed": job.image_seed,
            "video_seed": job.video_seed,
            "attempt": job.attempt,
            "backend": job.backend,
            "backend_settings": effective_backend_settings,
            "model_settings": model_settings,
            "sampling_settings": sampling_settings,
            "upscale_settings": upscale_settings,
            "model_config": dict(model_config) if model_config is not None else dict(model_settings),
            "comfy_prompt_id": prompt_id,
            "prompt_id": prompt_id,
            "comfy_media": _plain(media),
            "output_path": str(final_path),
            "output": str(final_path),
            "report_path": str(manifest_path),
            "target_width": job.target_width,
            "target_height": job.target_height,
            "duration_s": job.duration_s,
            "duration_scale": job.duration_scale,
            "interpolation_factor": job.interpolation_factor,
            "timeline_duration_s": job.timeline_duration_s,
            "fps": job.fps,
            "frame_count": timing["frame_count"],
            "timing": dict(timing),
            "native_audio": job.native_audio,
            "fingerprint": fingerprint,
            "fingerprint_version": FINGERPRINT_VERSION,
            "workflow_version": workflow_version,
            "schema_version": schema_version,
            "completed_at": utc_now(),
        }
        if report_history:
            report["history"] = [_plain(entry) for entry in report_history]
        _write_json_atomically(manifest_path, report)
        return report
    except MovieRenderError:
        raise
    except Exception as exc:
        raise MovieRenderError(
            f"render failed for panel {job.panel_id!r} attempt {job.attempt}: {exc}"
        ) from exc


# Descriptive aliases keep one implementation discoverable to callers without
# adding batch/retry behavior in this unit.
render_job = render_panel
render_movie_job = render_panel
render_one_panel = render_panel
render_single_panel = render_panel
render_movie_panel = render_panel
render_one = render_panel
RendererError = MovieRenderError


__all__ = [
    "DEFAULT_REMOTE_OUTPUT_ROOT",
    "DEFAULT_UPLOAD_SUBFOLDER",
    "MovieRenderError",
    "RenderError",
    "RendererError",
    "compute_job_fingerprint",
    "fingerprint_render_job",
    "render_job",
    "render_movie_job",
    "render_movie_panel",
    "render_one",
    "render_one_panel",
    "render_single_panel",
    "render_panel",
    "sha256_file",
    "render_job_fingerprint",
    "source_image_sha256",
    "utc_now",
]
