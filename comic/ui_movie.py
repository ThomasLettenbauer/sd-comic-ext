"""Movie-tab handlers with a pure dry-run path and lazy live controls.

The Movie sub-tab keeps the plan compiler pure and also exposes explicit live
actions for rendering and assembly.  The shared Comic tab script remains the
source of truth; runtime paths, ComfyUI settings, and tool overrides are never
written into that script.

Only the standard library is imported at module load time.  The movie planner
is imported inside :func:`compile_movie_preview` so the surrounding Comic UI
can still load when an optional movie dependency is unavailable.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
import json
import os
from pathlib import Path
import threading
import textwrap
from typing import Any
import uuid


_DEFAULT_COMFY_URL = "http://127.0.0.1:8188"
_RUN_EVENTS: dict[str, threading.Event] = {}
_RUN_EVENTS_LOCK = threading.RLock()


def parse_script_value(script_value: str | Mapping[str, Any]) -> Mapping[str, Any]:
    """Parse the shared script-editor value without mutating it.

    The UI supplies JSON text, while accepting a mapping keeps the handler
    straightforward to exercise in tests and from other Python callers.
    """

    if isinstance(script_value, Mapping):
        return dict(script_value)
    if not isinstance(script_value, str):
        raise TypeError("script JSON must be text or an object/mapping")
    text = script_value.strip()
    if not text:
        raise ValueError("script JSON is empty")
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"invalid script JSON: {exc.msg} (line {exc.lineno}, column {exc.colno})"
        ) from exc
    if not isinstance(parsed, Mapping):
        raise ValueError("script JSON must contain an object at the top level")
    return parsed


def normalize_selected_panel_ids(
    value: Iterable[str] | str | None,
) -> tuple[str, ...] | None:
    """Normalize the UI's space/comma-separated panel-ID field.

    A blank value means all animated panels.  The planner retains script order,
    so this function intentionally does not sort or otherwise reorder IDs.
    """

    if value is None:
        return None
    if isinstance(value, str):
        selected = tuple(part for part in value.replace(",", " ").split() if part)
        return selected or None
    if isinstance(value, (bytes, bytearray)):
        raise TypeError("selected panel IDs must be text or an iterable of strings")
    try:
        selected = tuple(value)
    except TypeError as exc:
        raise TypeError("selected panel IDs must be text or an iterable of strings") from exc
    if not all(isinstance(panel_id, str) for panel_id in selected):
        raise TypeError("selected panel IDs must contain strings")
    selected = tuple(panel_id.strip() for panel_id in selected)
    if any(not panel_id for panel_id in selected):
        raise ValueError("selected panel IDs cannot contain empty IDs")
    return selected or None


def _optional_path(value: str | os.PathLike[str] | None, name: str) -> str | os.PathLike[str] | None:
    if value is None:
        return None
    if isinstance(value, str):
        value = value.strip()
        return value or None
    if isinstance(value, os.PathLike):
        return value
    raise TypeError(f"{name} must be a path-like value or blank")


def _runtime_url(value: str | None) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        raise TypeError("ComfyUI URL must be text")
    return value.strip()


def _runtime_attempt(value: Any) -> Any:
    """Accept the integral float a Gradio slider may send for an integer."""

    if value is None or (isinstance(value, str) and not value.strip()):
        return 0
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def _job_value(job: Any, name: str, default: Any = None) -> Any:
    if isinstance(job, Mapping):
        return job.get(name, default)
    return getattr(job, name, default)


def _size_text(width: Any, height: Any) -> str:
    if width is None or height is None:
        return "unknown"
    return f"{width} x {height}"


def _job_dimensions(job: Any) -> str:
    source_width = _job_value(job, "source_width")
    source_height = _job_value(job, "source_height")
    target_width = _job_value(job, "target_width")
    target_height = _job_value(job, "target_height")

    source_dimensions = _job_value(job, "source_dimensions")
    if source_dimensions is not None and (source_width is None or source_height is None):
        try:
            source_width, source_height = source_dimensions
        except (TypeError, ValueError):
            pass

    target_dimensions = _job_value(job, "target_dimensions")
    if target_dimensions is None:
        target_dimensions = _job_value(job, "dimensions")
    if target_dimensions is not None and (target_width is None or target_height is None):
        try:
            target_width, target_height = target_dimensions
        except (TypeError, ValueError):
            pass

    aspect = _job_value(job, "aspect_ratio_label")
    suffix = f" ({aspect})" if aspect else ""
    return (
        f"source {_size_text(source_width, source_height)}; "
        f"target {_size_text(target_width, target_height)}{suffix}"
    )


def _duration_text(value: Any) -> str:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return f"{value:g} s"
    return f"{value} s"


def format_movie_plan(
    plan: Iterable[Any],
    *,
    comfy_url: str = "",
    panel_dir: str | os.PathLike[str] | None = None,
    output_dir: str | os.PathLike[str] | None = None,
    selected_panel_ids: Iterable[str] | str | None = None,
    attempt: int = 0,
) -> str:
    """Render an ordered, human-readable dry-run report for *plan*.

    Every compiled prompt is included in full.  The function accepts
    RenderJob instances as well as mapping-like fakes, which keeps formatting
    independent from the optional movie planner import.
    """

    jobs = tuple(plan)
    try:
        selected = normalize_selected_panel_ids(selected_panel_ids)
        selected_text = "all animated panels" if selected is None else ", ".join(selected)
    except Exception:
        selected_text = str(selected_panel_ids)
    url_text = comfy_url or "(not set; no network is used by dry run)"
    panel_text = str(panel_dir) if panel_dir is not None else "(not set)"
    output_text = str(output_dir) if output_dir is not None else "(planner default)"

    lines = [
        "MOVIE COMPILE / DRY RUN",
        "No network calls made; no clips generated.",
        f"ComfyUI URL (runtime-only; not written to script): {url_text}",
        f"Panel directory: {panel_text}",
        f"Output directory: {output_text}",
        f"Selected panel IDs: {selected_text}",
        f"Attempt: {attempt}",
        "Validation: OK",
        f"Ordered animated jobs: {len(jobs)}",
    ]
    if not jobs:
        lines.append("No animated panels were selected or found in the script.")
        return "\n".join(lines)

    for index, job in enumerate(jobs, start=1):
        panel_id = _job_value(job, "panel_id", _job_value(job, "id", "(unknown)"))
        source_image = _job_value(job, "source_image", _job_value(job, "source_path", "(unknown)"))
        resolved_shot = _job_value(job, "resolved_shot", _job_value(job, "shot", "(unknown)"))
        duration = _job_value(job, "duration_s", _job_value(job, "duration", "(unknown)"))
        duration_scale = _job_value(job, "duration_scale", 1)
        interpolation_factor = _job_value(job, "interpolation_factor", 1)
        timeline_duration = _job_value(job, "timeline_duration_s")
        if timeline_duration is None:
            try:
                timeline_duration = float(duration) * float(duration_scale)
            except (TypeError, ValueError):
                timeline_duration = "(unknown)"
        image_seed = _job_value(job, "image_seed", "(unknown)")
        video_seed = _job_value(job, "video_seed", "(unknown)")
        output_path = _job_value(job, "output_path")
        prompt = _job_value(job, "compiled_prompt", _job_value(job, "prompt", ""))

        lines.extend(
            [
                "",
                f"{index}. Panel {panel_id}",
                f"   Source image: {source_image}",
                f"   Resolved shot: {resolved_shot}",
                f"   Generated duration: {_duration_text(duration)}",
                f"   Duration scale: {duration_scale:g}x",
                f"   Timeline duration: {_duration_text(timeline_duration)}",
                f"   Interpolation factor: {interpolation_factor}x",
                f"   Image seed: {image_seed}",
                f"   Video seed: {video_seed}",
                f"   Dimensions: {_job_dimensions(job)}",
            ]
        )
        if output_path is not None:
            lines.append(f"   Output clip: {output_path}")
        lines.append("   Compiled prompt:")
        lines.append(textwrap.indent(str(prompt), "      "))

    return "\n".join(lines)


def _error_report(
    error: Exception,
    *,
    comfy_url: str,
    panel_dir: str | os.PathLike[str] | None,
    output_dir: str | os.PathLike[str] | None,
    selected_panel_ids: Iterable[str] | str | None,
    attempt: Any,
) -> str:
    """Format a validation/planner failure without exposing a traceback."""

    try:
        selected = normalize_selected_panel_ids(selected_panel_ids)
        selected_text = "all animated panels" if selected is None else ", ".join(selected)
    except Exception:
        selected_text = str(selected_panel_ids)
    url_text = comfy_url or "(not set; no network is used by dry run)"
    lines = [
        "MOVIE COMPILE / DRY RUN",
        "No network calls made; no clips generated.",
        f"ComfyUI URL (runtime-only; not written to script): {url_text}",
        f"Panel directory: {panel_dir if panel_dir is not None else '(not set)'}",
        f"Output directory: {output_dir if output_dir is not None else '(planner default)'}",
        f"Selected panel IDs: {selected_text}",
        f"Attempt: {attempt}",
        "Validation errors:",
    ]
    error_lines = str(error).splitlines() or [error.__class__.__name__]
    lines.extend(line if line.startswith("-") else f"- {line}" for line in error_lines)
    lines.append("No render plan generated.")
    return "\n".join(lines)


def _live_error_report(
    error: Exception,
    *,
    context: str,
    panel_ids: Iterable[str] | None = None,
    comfy_url: str = "",
) -> str:
    """Format a live-operation error without leaking a traceback to the UI."""

    ids = tuple(str(panel_id) for panel_id in (panel_ids or ()) if str(panel_id))
    lines = [
        context,
        f"ComfyUI URL (runtime-only; not written to script): {comfy_url or _DEFAULT_COMFY_URL}",
        "Errors:",
    ]
    detail = str(error).strip() or error.__class__.__name__
    if ids:
        lines.extend(f"- panel {panel_id}: {detail}" for panel_id in ids)
    else:
        lines.append(f"- {detail}")
    return "\n".join(lines)


def _runtime_max_attempts(value: Any) -> int:
    """Accept the integral number Gradio may return for an attempts slider."""

    if value is None or (isinstance(value, str) and not value.strip()):
        return 1
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError("max attempts must be a positive integer")
    if value <= 0:
        raise ValueError("max attempts must be greater than zero")
    return value


def _run_token(value: Any) -> str:
    if isinstance(value, str):
        return value.strip()
    return ""


def _begin_movie_run(value: Any = None) -> tuple[str, threading.Event]:
    """Create a per-run cooperative-stop token for the UI callbacks."""

    token = _run_token(value) or uuid.uuid4().hex
    event = threading.Event()
    with _RUN_EVENTS_LOCK:
        _RUN_EVENTS[token] = event
    return token, event


def _finish_movie_run(token: str) -> None:
    with _RUN_EVENTS_LOCK:
        _RUN_EVENTS.pop(token, None)


def request_movie_stop(run_token: str | None = None) -> str:
    """Request a cooperative stop for the currently streamed movie run.

    The renderer/batch APIs are synchronous, so an in-flight HTTP request is
    allowed to finish.  The callback is checked before the next panel and
    before a retry, which avoids leaving a partially written clip behind.
    """

    token = _run_token(run_token)
    if not token:
        return "No active movie run; nothing to stop."
    with _RUN_EVENTS_LOCK:
        event = _RUN_EVENTS.get(token)
    if event is None:
        return "No active movie run; nothing to stop."
    event.set()
    return "Stop requested; the current panel will finish before the next panel is skipped."


def _result_item(result: Any) -> Any | None:
    """Extract the first ordered panel result from batch-like fakes/results."""

    if isinstance(result, Mapping):
        values = result.get("items", result.get("results"))
        if values is not None and not isinstance(values, (str, bytes, Mapping)):
            try:
                return tuple(values)[0]
            except (IndexError, TypeError):
                return None
        return result
    values = getattr(result, "items", None)
    if values is not None and not callable(values):
        try:
            return tuple(values)[0]
        except (IndexError, TypeError):
            return None
    try:
        return result[0]
    except (IndexError, KeyError, TypeError):
        return result


def _result_status(result: Any) -> str:
    value = _job_value(result, "status", _job_value(result, "state", "unknown"))
    status = str(value or "unknown").strip().lower()
    return {
        "success": "generated",
        "completed": "generated",
        "done": "generated",
        "succeeded": "generated",
    }.get(status, status)


def _result_error(result: Any) -> str:
    value = _job_value(result, "error")
    return str(value).strip() if value else "render failed"


def _result_output(result: Any) -> Path | None:
    value = _job_value(result, "output_path", _job_value(result, "output"))
    if value is None or value == "":
        return None
    try:
        return Path(value)
    except (TypeError, ValueError):
        return None


def _result_attempt(result: Any) -> Any:
    return _job_value(result, "attempt")


def _movie_update(
    lines: list[str],
    gallery: list[str],
    failed_panel_ids: list[str],
    token: str,
) -> tuple[str, list[str], list[str], str]:
    """Build the stable output tuple used by all streaming Gradio callbacks."""

    return "\n".join(lines), list(gallery), list(failed_panel_ids), token


def _render_mode(value: Any) -> str:
    mode = str(value or "selected").strip().lower().replace("-", "_")
    if mode not in {"selected", "resume_all", "retry_failed"}:
        raise ValueError(f"unknown movie render mode: {mode!r}")
    return mode


def test_comfy_connection(
    comfy_url: str | None = "",
    *,
    timeout: float | None = None,
) -> str:
    """Run a live ComfyUI health check and return a user-facing status."""

    try:
        runtime_url = _runtime_url(comfy_url)
        from comic.movie.comfy_client import ComfyClient

        client_kwargs: dict[str, Any] = {}
        if timeout is not None:
            client_kwargs["timeout"] = timeout
        health = ComfyClient(runtime_url or _DEFAULT_COMFY_URL, **client_kwargs).health_check()
        try:
            detail = json.dumps(health, ensure_ascii=False, sort_keys=True)
        except (TypeError, ValueError):
            detail = str(health)
        return (
            f"ComfyUI connection OK: {runtime_url or _DEFAULT_COMFY_URL}\n"
            f"System stats: {detail}"
        )
    except Exception as exc:
        detail = str(exc).strip() or exc.__class__.__name__
        return (
            f"ComfyUI connection failed: {detail}\n"
            f"URL (runtime-only): {_runtime_url(comfy_url) if isinstance(comfy_url, str) and comfy_url.strip() else _DEFAULT_COMFY_URL}"
        )


# Compatibility spellings keep the callback convenient for callers that use
# ``check`` rather than the visible button's ``test`` wording.
check_comfy_connection = test_comfy_connection
check_comfyui_connection = test_comfy_connection


def render_movie_stream(
    script_value: str | Mapping[str, Any],
    comfy_url: str | None = "",
    panel_dir: str | os.PathLike[str] | None = "",
    output_dir: str | os.PathLike[str] | None = "",
    selected_panel_ids: Iterable[str] | str | None = "",
    attempt: int = 0,
    force: bool = False,
    max_attempts: int = 1,
    mode: str = "selected",
    failed_panel_ids: Iterable[str] | str | None = None,
    run_token: str | None = "",
):
    """Stream ordered panel rendering through the shared movie pipeline.

    Each panel is submitted as a one-item batch so the existing fingerprinted
    resume/retry logic remains authoritative while the UI receives a status
    update before and after every panel.  This is intentionally a generator:
    Gradio can stream its output, and :func:`request_movie_stop` can mark the
    run between those cooperative checkpoints.
    """

    incoming_token = _run_token(run_token)
    try:
        render_mode = _render_mode(mode)
        script = parse_script_value(script_value)
        runtime_url = _runtime_url(comfy_url)
        panel_root = _optional_path(panel_dir, "panel_dir")
        output_root = _optional_path(output_dir, "output_dir")
        retry_attempt = _runtime_attempt(attempt)
        attempt_limit = _runtime_max_attempts(max_attempts)
        if not isinstance(force, bool):
            raise TypeError("force must be a boolean")
        selected = normalize_selected_panel_ids(selected_panel_ids)
        if render_mode == "resume_all":
            selected = None
            force = False
        elif render_mode == "retry_failed":
            selected = normalize_selected_panel_ids(failed_panel_ids)
            if selected is None:
                raise ValueError("no failed panels are available to retry")
            force = True

        # Keep this import lazy: importing the Comic UI must not load the
        # network client or optional media runner dependencies.
        from comic.movie.render_plan import compile_render_plan

        jobs = tuple(
            compile_render_plan(
                script,
                panel_dir=panel_root,
                output_dir=output_root,
                selected_panel_ids=selected,
                attempt=retry_attempt,
            )
        )
    except Exception as exc:
        yield (
            _live_error_report(
                exc,
                context="MOVIE RENDER VALIDATION FAILED",
                panel_ids=(selected_panel_ids,) if isinstance(selected_panel_ids, str) and selected_panel_ids.strip() else (),
                comfy_url=_runtime_url(comfy_url) if isinstance(comfy_url, str) else str(comfy_url),
            ),
            [],
            [],
            incoming_token,
        )
        return

    if not jobs:
        yield (
            "MOVIE RENDER\n"
            "No animated panels were selected or found in the script; no clips generated.",
            [],
            [],
            incoming_token,
        )
        return

    token, stop_event = _begin_movie_run(incoming_token)
    lines = [
        "MOVIE RENDER",
        f"Mode: {render_mode}",
        f"ComfyUI URL (runtime-only; not written to script): {runtime_url or _DEFAULT_COMFY_URL}",
        f"Panels: {len(jobs)}",
        f"Force regenerate: {'yes' if force else 'no'}",
        f"Maximum attempts per panel: {attempt_limit}",
    ]
    gallery: list[str] = []
    failed: list[str] = []
    stopped = False

    try:
        yield _movie_update(lines, gallery, failed, token)
        try:
            from comic.movie.comfy_client import ComfyClient

            client = ComfyClient(runtime_url or _DEFAULT_COMFY_URL)
        except Exception as exc:
            detail = str(exc).strip() or exc.__class__.__name__
            failed.extend(job.panel_id for job in jobs)
            lines.extend(
                [f"FAILED panel {job.panel_id}: ComfyUI client could not start: {detail}" for job in jobs]
            )
            lines.append(f"Completed with {len(failed)} failed panel(s).")
            yield _movie_update(lines, gallery, failed, token)
            return

        # Import the batch orchestrator only on the live path.  Tests and
        # callers may replace it with a deterministic fake without networking.
        from comic.movie.batch import render_batch

        for index, job in enumerate(jobs):
            if stop_event.is_set():
                stopped = True
                lines.append(f"STOPPED before panel {job.panel_id}")
                break

            lines.append(f"RUNNING panel {job.panel_id}")
            yield _movie_update(lines, gallery, failed, token)
            try:
                result = render_batch(
                    (job,),
                    client,
                    force=force,
                    max_attempts=attempt_limit,
                    should_stop=stop_event.is_set,
                    upscale_config={"enabled": True},
                )
                item = _result_item(result)
                status = _result_status(item) if item is not None else "failed"
                attempt_value = _result_attempt(item) if item is not None else None
                suffix = f" (attempt {attempt_value})" if attempt_value is not None else ""
                if status in {"generated", "skipped"}:
                    lines.append(f"{status.upper()} panel {job.panel_id}{suffix}")
                    output = _result_output(item)
                    if output is not None and str(output) not in gallery:
                        gallery.append(str(output))
                elif status == "stopped":
                    stopped = True
                    lines.append(f"STOPPED panel {job.panel_id}: {_result_error(item)}")
                else:
                    failed.append(job.panel_id)
                    lines.append(f"FAILED panel {job.panel_id}: {_result_error(item)}")
                if bool(getattr(result, "stopped", False)) or status == "stopped":
                    stopped = True
            except Exception as exc:
                failed.append(job.panel_id)
                detail = str(exc).strip() or exc.__class__.__name__
                lines.append(f"FAILED panel {job.panel_id}: {detail}")

            yield _movie_update(lines, gallery, failed, token)
            if stopped:
                remaining = jobs[index + 1 :]
                if remaining:
                    lines.append(
                        "STOPPED before remaining panel(s): "
                        + ", ".join(next_job.panel_id for next_job in remaining)
                    )
                break

        if stopped:
            lines.append("Movie render stopped cooperatively; completed panels were preserved.")
        elif failed:
            lines.append(f"Completed with {len(failed)} failed panel(s).")
        else:
            lines.append(f"COMPLETE {len(jobs)} panel clip(s)")
        yield _movie_update(lines, gallery, failed, token)
    finally:
        _finish_movie_run(token)


def generate_selected_movie(
    script_value: str | Mapping[str, Any],
    comfy_url: str | None = "",
    panel_dir: str | os.PathLike[str] | None = "",
    output_dir: str | os.PathLike[str] | None = "",
    selected_panel_ids: Iterable[str] | str | None = "",
    attempt: int = 0,
    force: bool = False,
    max_attempts: int = 1,
    failed_panel_ids: Iterable[str] | str | None = None,
    run_token: str | None = "",
):
    """Generate the selected panels, optionally bypassing resume manifests."""

    yield from render_movie_stream(
        script_value,
        comfy_url,
        panel_dir,
        output_dir,
        selected_panel_ids,
        attempt,
        force=force,
        max_attempts=max_attempts,
        mode="selected",
        failed_panel_ids=failed_panel_ids,
        run_token=run_token,
    )


def resume_all_movie(
    script_value: str | Mapping[str, Any],
    comfy_url: str | None = "",
    panel_dir: str | os.PathLike[str] | None = "",
    output_dir: str | os.PathLike[str] | None = "",
    selected_panel_ids: Iterable[str] | str | None = "",
    attempt: int = 0,
    force: bool = False,
    max_attempts: int = 1,
    failed_panel_ids: Iterable[str] | str | None = None,
    run_token: str | None = "",
):
    """Resume all animated panels, skipping matching completed clips."""

    yield from render_movie_stream(
        script_value,
        comfy_url,
        panel_dir,
        output_dir,
        selected_panel_ids,
        attempt,
        force=False,
        max_attempts=max_attempts,
        mode="resume_all",
        failed_panel_ids=failed_panel_ids,
        run_token=run_token,
    )


def retry_failed_movie(
    script_value: str | Mapping[str, Any],
    comfy_url: str | None = "",
    panel_dir: str | os.PathLike[str] | None = "",
    output_dir: str | os.PathLike[str] | None = "",
    selected_panel_ids: Iterable[str] | str | None = "",
    attempt: int = 0,
    force: bool = False,
    max_attempts: int = 1,
    failed_panel_ids: Iterable[str] | str | None = None,
    run_token: str | None = "",
):
    """Force-regenerate only the failed panel IDs from the prior run."""

    yield from render_movie_stream(
        script_value,
        comfy_url,
        panel_dir,
        output_dir,
        selected_panel_ids,
        attempt,
        force=True,
        max_attempts=max_attempts,
        mode="retry_failed",
        failed_panel_ids=failed_panel_ids,
        run_token=run_token,
    )


def _panel_records(script: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    """Index raw panel metadata for subtitle generation without reordering it."""

    records: dict[str, Mapping[str, Any]] = {}
    pages = script.get("pages", ())
    if pages is None or isinstance(pages, (str, bytes)) or not isinstance(pages, Iterable):
        return records
    for page in pages:
        if not isinstance(page, Mapping):
            continue
        panels = page.get("panels", ())
        if panels is None or isinstance(panels, (str, bytes)) or not isinstance(panels, Iterable):
            continue
        for panel in panels:
            if not isinstance(panel, Mapping):
                continue
            panel_id = panel.get("id", panel.get("panel_id"))
            if isinstance(panel_id, str) and panel_id.strip():
                records[panel_id.strip()] = panel
    return records


def _subtitle_inputs(
    script: Mapping[str, Any],
    jobs: Iterable[Any],
) -> tuple[list[Mapping[str, Any]], dict[str, tuple[float, float]]]:
    """Build ordered subtitle metadata and clip timing windows."""

    metadata = _panel_records(script)
    panels: list[Mapping[str, Any]] = []
    windows: dict[str, tuple[float, float]] = {}
    cursor = 0.0
    for job in jobs:
        panel_id = str(_job_value(job, "panel_id", _job_value(job, "id", "")))
        panels.append(metadata.get(panel_id, {"id": panel_id}))
        duration = _job_value(job, "timeline_duration_s")
        if duration is None:
            generated_duration = float(
                _job_value(job, "duration_s", _job_value(job, "duration", 0))
            )
            duration = generated_duration * float(_job_value(job, "duration_scale", 1))
        duration = float(duration)
        windows[panel_id] = (cursor, cursor + duration)
        cursor += duration
    return panels, windows


def _assembly_paths(jobs: tuple[Any, ...], output_dir: str | os.PathLike[str] | None) -> tuple[Path, Path]:
    if output_dir is not None:
        root = Path(output_dir)
    elif jobs:
        root = Path(_job_value(jobs[0], "output_path")).parent
    else:
        raise ValueError("cannot assemble an empty movie plan")
    return root / "movie.mp4", root / "movie.ass"


def assemble_movie_stream(
    script_value: str | Mapping[str, Any],
    panel_dir: str | os.PathLike[str] | None = "",
    output_dir: str | os.PathLike[str] | None = "",
    selected_panel_ids: Iterable[str] | str | None = "",
    attempt: int = 0,
    ffmpeg_path: str | os.PathLike[str] | None = "",
    ffprobe_path: str | os.PathLike[str] | None = "",
):
    """Compile the current plan, write ASS subtitles, and assemble its clips."""

    yield ("MOVIE ASSEMBLY\nPreparing the ordered plan and subtitle timeline...", None)
    try:
        script = parse_script_value(script_value)
        panel_root = _optional_path(panel_dir, "panel_dir")
        output_root = _optional_path(output_dir, "output_dir")
        selected = normalize_selected_panel_ids(selected_panel_ids)
        retry_attempt = _runtime_attempt(attempt)
        from comic.movie.render_plan import compile_render_plan

        jobs = tuple(
            compile_render_plan(
                script,
                panel_dir=panel_root,
                output_dir=output_root,
                selected_panel_ids=selected,
                attempt=retry_attempt,
            )
        )
        if not jobs:
            yield ("MOVIE ASSEMBLY\nNo animated panels selected; assembly skipped.", None)
            return

        from comic.movie.assembler import ClipJob, assemble_movie
        from comic.movie.subtitles import write_ass

        movie_output, subtitle_path = _assembly_paths(jobs, output_root)
        subtitle_panels, shot_windows = _subtitle_inputs(script, jobs)
        write_ass(subtitle_panels, shot_windows, subtitle_path)
        clip_jobs = tuple(
            ClipJob(
                str(_job_value(job, "panel_id", _job_value(job, "id", ""))),
                Path(_job_value(job, "output_path")),
                float(_job_value(job, "duration_s", _job_value(job, "duration", 0))),
                float(_job_value(job, "duration_scale", 1)),
                int(_job_value(job, "interpolation_factor", 1)),
            )
            for job in jobs
        )
        assembly_kwargs: dict[str, Any] = {
            "subtitle_path": subtitle_path,
            "fps": int(_job_value(jobs[0], "fps", 24)),
        }
        ffmpeg = _optional_path(ffmpeg_path, "ffmpeg_path")
        ffprobe = _optional_path(ffprobe_path, "ffprobe_path")
        if ffmpeg is not None:
            assembly_kwargs["ffmpeg_path"] = ffmpeg
        if ffprobe is not None:
            assembly_kwargs["ffprobe_path"] = ffprobe
        result = assemble_movie(clip_jobs, movie_output, **assembly_kwargs)
        assembled_path = Path(_job_value(result, "output_path", movie_output))
        yield (f"ASSEMBLED movie: {assembled_path}", str(assembled_path))
    except Exception as exc:
        panel_ids: tuple[str, ...] = ()
        try:
            panel_ids = tuple(
                str(_job_value(job, "panel_id", _job_value(job, "id", "")))
                for job in locals().get("jobs", ())
            )
        except Exception:
            pass
        detail = str(exc).strip() or exc.__class__.__name__
        panel_text = f" for panel(s) {', '.join(panel_ids)}" if panel_ids else ""
        yield (f"MOVIE ASSEMBLY FAILED{panel_text}: {detail}", None)


def assemble_movie_from_plan(*args: Any, **kwargs: Any) -> tuple[str, str | None]:
    """Return the final status/video pair from :func:`assemble_movie_stream`."""

    updates = list(assemble_movie_stream(*args, **kwargs))
    return updates[-1] if updates else ("MOVIE ASSEMBLY FAILED: no result", None)


def compile_movie_preview(
    script_value: str | Mapping[str, Any],
    comfy_url: str | None = "",
    panel_dir: str | os.PathLike[str] | None = "",
    output_dir: str | os.PathLike[str] | None = "",
    selected_panel_ids: Iterable[str] | str | None = "",
    attempt: int = 0,
) -> str:
    """Compile and format a movie plan without network or media generation.

    ``comfy_url`` is accepted as a runtime-only control for the future runner;
    it is displayed for confirmation but intentionally never passed to, or
    written into, the portable script.
    """

    try:
        script = parse_script_value(script_value)
        runtime_url = _runtime_url(comfy_url)
        panel_root = _optional_path(panel_dir, "panel_dir")
        output_root = _optional_path(output_dir, "output_dir")
        selected = normalize_selected_panel_ids(selected_panel_ids)
        retry_attempt = _runtime_attempt(attempt)

        # Keep this import lazy: importing the Comic UI must not require movie
        # runner/backend dependencies just to render the other sub-tabs.
        from comic.movie.render_plan import compile_render_plan

        plan = compile_render_plan(
            script,
            panel_dir=panel_root,
            output_dir=output_root,
            selected_panel_ids=selected,
            attempt=retry_attempt,
        )
        return format_movie_plan(
            plan,
            comfy_url=runtime_url,
            panel_dir=panel_root,
            output_dir=output_root,
            selected_panel_ids=selected,
            attempt=retry_attempt,
        )
    except Exception as exc:
        # RenderPlanError, schema errors, malformed editor JSON, and missing
        # optional planner dependencies all belong in the visible dry-run
        # report.  This handler must not start a network or media operation.
        try:
            report_url = _runtime_url(comfy_url)
        except Exception:
            report_url = str(comfy_url)
        try:
            report_panel_dir = _optional_path(panel_dir, "panel_dir")
        except Exception:
            report_panel_dir = panel_dir
        try:
            report_output_dir = _optional_path(output_dir, "output_dir")
        except Exception:
            report_output_dir = output_dir
        try:
            report_selected = normalize_selected_panel_ids(selected_panel_ids)
        except Exception:
            report_selected = selected_panel_ids
        return _error_report(
            exc,
            comfy_url=report_url,
            panel_dir=report_panel_dir,
            output_dir=report_output_dir,
            selected_panel_ids=report_selected,
            attempt=attempt,
        )


# Descriptive aliases keep the pure handler discoverable to callers using
# either “preview” or “dry run” terminology.
compile_movie_dry_run = compile_movie_preview
dry_run_movie = compile_movie_preview
_compile_movie_plan = compile_movie_preview
format_plan = format_movie_plan


def create_movie_tab_content(script_editor_target: Any) -> None:
    """Build dry-run and live Movie controls around the shared script editor.

    Gradio is imported only when the Movie tab is actually built.  None of the
    pure handlers above import ComfyUI, ffmpeg, or media libraries at module
    import time, so the existing Comic tab remains usable on a minimal setup.
    """

    # Gradio is an application dependency, so import it only when this tab is
    # actually registered.  The pure parser/formatter remain importable in a
    # headless test environment.
    import gradio as gr

    gr.Markdown(
        "### Movie Render Plan and Controls\n"
        "The shared Comic Script Editor is the source of truth. Compile / Dry "
        "Run validates and prints the ordered plan without network or media "
        "side effects. Live actions use the ComfyUI URL and runtime folders "
        "below; none of those values are written into the script."
    )
    with gr.Row():
        comfy_url = gr.Textbox(
            label="ComfyUI URL (runtime only)",
            value=_DEFAULT_COMFY_URL,
            info="Used only by Test connection and live generation; Compile / Dry Run makes no network calls.",
            scale=2,
        )
        attempt = gr.Slider(
            label="Attempt number",
            minimum=0,
            maximum=99,
            step=1,
            value=0,
            info="Used only for deterministic retry seed/prompt resolution.",
            scale=1,
        )
    with gr.Row():
        panel_dir = gr.Textbox(
            label="Panel directory",
            placeholder="Directory containing generated panel images",
            scale=1,
        )
        output_dir = gr.Textbox(
            label="Output directory",
            placeholder="Optional; blank uses the planner default",
            scale=1,
        )
    selected_panel_ids = gr.Textbox(
        label="Selected panel IDs",
        placeholder="Optional, space- or comma-separated; blank = all animated panels",
    )
    with gr.Row():
        compile_button = gr.Button("Compile / Dry Run", variant="secondary")
        test_connection_button = gr.Button("Test ComfyUI connection")
        connection_status = gr.Textbox(
            label="Connection status",
            interactive=False,
            scale=2,
        )
    plan_output = gr.Textbox(
        label="Validation and ordered movie plan",
        lines=36,
        interactive=False,
    )

    compile_button.click(
        fn=compile_movie_preview,
        inputs=[
            script_editor_target,
            comfy_url,
            panel_dir,
            output_dir,
            selected_panel_ids,
            attempt,
        ],
        outputs=[plan_output],
    )

    gr.Markdown(
        "#### Live panel rendering\n"
        "Generate Selected uses the selected-ID field. Resume All renders every "
        "animated panel while reusing matching completed clips. Retry Failed "
        "force-regenerates the failed IDs from the previous run. Stop is "
        "cooperative: an in-flight panel is allowed to finish."
    )
    with gr.Row():
        force_regenerate = gr.Checkbox(
            label="Force regenerate selected panels",
            value=False,
            info="Bypasses matching resume manifests for Generate Selected.",
        )
        max_attempts = gr.Slider(
            label="Max attempts per panel",
            minimum=1,
            maximum=5,
            step=1,
            value=1,
            info="Bounded retries are handled by the shared movie batch runner.",
        )
    with gr.Row():
        generate_selected_button = gr.Button("Generate Selected", variant="primary")
        resume_all_button = gr.Button("Resume All")
        retry_failed_button = gr.Button("Retry Failed")
        stop_button = gr.Button("Stop", variant="stop")
    stop_notice = gr.Textbox(label="Stop status", interactive=False)
    live_log = gr.Textbox(
        label="Live panel status / log",
        lines=18,
        interactive=False,
    )
    clip_gallery = gr.Gallery(
        label="Rendered clips",
        interactive=False,
    )

    # State is runtime-only and carries neither script fields nor ComfyUI
    # settings.  The token lets Stop target one run without sharing an Event
    # between separate browser sessions.
    failed_panel_state = gr.State([])
    run_token_state = gr.State("")
    live_inputs = [
        script_editor_target,
        comfy_url,
        panel_dir,
        output_dir,
        selected_panel_ids,
        attempt,
        force_regenerate,
        max_attempts,
        failed_panel_state,
        run_token_state,
    ]
    live_outputs = [live_log, clip_gallery, failed_panel_state, run_token_state]

    test_connection_button.click(
        fn=test_comfy_connection,
        inputs=[comfy_url],
        outputs=[connection_status],
    )
    generate_selected_button.click(
        fn=generate_selected_movie,
        inputs=live_inputs,
        outputs=live_outputs,
    )
    resume_all_button.click(
        fn=resume_all_movie,
        inputs=live_inputs,
        outputs=live_outputs,
    )
    retry_failed_button.click(
        fn=retry_failed_movie,
        inputs=live_inputs,
        outputs=live_outputs,
    )
    stop_button.click(
        fn=request_movie_stop,
        inputs=[run_token_state],
        outputs=[stop_notice],
    )

    gr.Markdown(
        "#### Assemble Movie\n"
        "Assembly uses the ordered plan, writes portable ASS subtitles from the "
        "panel caption/dialogue fields, and invokes the existing ffmpeg-based "
        "assembler. Leave tool paths blank to discover ffmpeg/ffprobe through PATH."
    )
    with gr.Row():
        ffmpeg_path = gr.Textbox(
            label="ffmpeg path (optional)",
            placeholder="Blank = discover ffmpeg through PATH",
        )
        ffprobe_path = gr.Textbox(
            label="ffprobe path (optional)",
            placeholder="Blank = discover ffprobe through PATH",
        )
    assemble_button = gr.Button("Assemble Movie", variant="primary")
    assembly_status = gr.Textbox(label="Assembly status", lines=3, interactive=False)
    video_component = getattr(gr, "Video", None)
    if video_component is None:
        video_component = getattr(gr, "File")
    assembly_video = video_component(label="Assembled movie", interactive=False)
    assemble_button.click(
        fn=assemble_movie_stream,
        inputs=[
            script_editor_target,
            panel_dir,
            output_dir,
            selected_panel_ids,
            attempt,
            ffmpeg_path,
            ffprobe_path,
        ],
        outputs=[assembly_status, assembly_video],
    )


__all__ = [
    "_compile_movie_plan",
    "compile_movie_dry_run",
    "compile_movie_preview",
    "create_movie_tab_content",
    "dry_run_movie",
    "format_movie_plan",
    "format_plan",
    "assemble_movie_from_plan",
    "assemble_movie_stream",
    "check_comfy_connection",
    "check_comfyui_connection",
    "generate_selected_movie",
    "normalize_selected_panel_ids",
    "parse_script_value",
    "render_movie_stream",
    "request_movie_stop",
    "resume_all_movie",
    "retry_failed_movie",
    "test_comfy_connection",
]
