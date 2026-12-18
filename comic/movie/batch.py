"""Fingerprint-aware resume, retry, and ordered batch orchestration.

The functions here intentionally operate on immutable :class:`RenderJob`
records and an injected single-job renderer/client.  They do not construct a
network client, alter the script, or implement a command-line interface.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
import json
import os
from pathlib import Path
from types import MappingProxyType
from typing import Any

from .fingerprint import (
    DEFAULT_SCHEMA_VERSION,
    DEFAULT_WORKFLOW_VERSION,
    FINGERPRINT_VERSION,
    compare_manifest_fingerprint,
)
from .render_plan import RenderJob
from .prompt_builder import compile_movie_prompt
from .renderer import render_job_fingerprint, render_panel
from .seeds import derive_video_seed


DEFAULT_MAX_ATTEMPTS = 1


class MovieBatchError(RuntimeError):
    """Raised for invalid batch arguments or cooperative-stop failures."""


@dataclass(frozen=True, slots=True)
class PanelBatchResult:
    """Immutable status record for one ordered panel job."""

    panel_id: str
    status: str
    attempts: int
    attempt: int | None
    output_path: Path
    fingerprint: str | None = None
    report: Mapping[str, Any] | None = None
    error: str | None = None

    @property
    def output(self) -> Path:
        return self.output_path

    @property
    def skipped(self) -> bool:
        return self.status == "skipped"

    @property
    def state(self) -> str:
        """Alias matching the renderer's report terminology."""

        return self.status

    @property
    def succeeded(self) -> bool:
        return self.status in {"generated", "skipped"}

    def as_dict(self) -> dict[str, Any]:
        return {
            "panel_id": self.panel_id,
            "status": self.status,
            "state": self.status,
            "attempts": self.attempts,
            "attempt": self.attempt,
            "output_path": self.output_path,
            "fingerprint": self.fingerprint,
            "report": dict(self.report) if self.report is not None else None,
            "error": self.error,
        }

    to_dict = as_dict

    def __getitem__(self, key: str) -> Any:
        return self.as_dict()[key]


BatchPanelResult = PanelBatchResult


@dataclass(frozen=True, slots=True)
class BatchResult(Sequence[PanelBatchResult]):
    """Ordered immutable batch statuses with mapping-like conveniences."""

    items: tuple[PanelBatchResult, ...]
    stopped: bool = False

    def __iter__(self):
        return iter(self.items)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, key: int | slice | str):
        if isinstance(key, str):
            for item in self.items:
                if item.panel_id == key:
                    return item
            raise KeyError(key)
        return self.items[key]

    @property
    def statuses(self) -> Mapping[str, str]:
        return MappingProxyType({item.panel_id: item.status for item in self.items})

    @property
    def reports(self) -> Mapping[str, Mapping[str, Any]]:
        return MappingProxyType(
            {
                item.panel_id: item.report
                for item in self.items
                if item.report is not None
            }
        )

    @property
    def completed(self) -> tuple[PanelBatchResult, ...]:
        return tuple(item for item in self.items if item.succeeded)

    @property
    def failed(self) -> tuple[PanelBatchResult, ...]:
        return tuple(item for item in self.items if item.status == "failed")

    def as_dict(self) -> dict[str, Any]:
        return {
            "stopped": self.stopped,
            "panels": [item.as_dict() for item in self.items],
            "results": [item.as_dict() for item in self.items],
        }

    to_dict = as_dict


RenderBatchResult = BatchResult


def _path_for_report(job: RenderJob, report_dir: str | os.PathLike[str] | None) -> Path:
    if report_dir is None:
        return Path(job.output_path).with_suffix(".json")
    if not isinstance(report_dir, (str, os.PathLike)):
        raise TypeError("report_dir must be a path-like value")
    return Path(report_dir) / f"{job.panel_id}.json"


def _read_report(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    return dict(value) if isinstance(value, Mapping) else None


def _nonempty_file(path: Path) -> bool:
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def _resume_fingerprint_matches(
    job: RenderJob,
    manifest: Mapping[str, Any] | None,
    expected_fingerprint: str,
    *,
    workflow_version: str | int,
    schema_version: str | int,
) -> bool:
    if manifest is None:
        return False
    # The digest includes versions, but checking the recorded version fields
    # explicitly keeps a hand-edited/partially migrated manifest from being
    # treated as resumable merely because it retained an old digest string.
    if manifest.get("fingerprint_version") != FINGERPRINT_VERSION:
        return False
    if manifest.get("workflow_version") != workflow_version:
        return False
    if manifest.get("schema_version") != schema_version:
        return False
    return compare_manifest_fingerprint(manifest, expected_fingerprint)


def _accepted_resume_fingerprint(
    job: RenderJob,
    manifest: Mapping[str, Any] | None,
    *,
    model_config: Mapping[str, Any] | None,
    sampling_config: Mapping[str, Any] | None,
    upscale_config: Mapping[str, Any] | None,
    workflow_version: str | int,
    schema_version: str | int,
) -> tuple[bool, str, int]:
    """Check the baseline job and any accepted retry in a manifest."""

    baseline = render_job_fingerprint(
        job,
        model_config,
        sampling_config=sampling_config,
        upscale_config=upscale_config,
        workflow_version=workflow_version,
        schema_version=schema_version,
    )
    if _resume_fingerprint_matches(
        job,
        manifest,
        baseline,
        workflow_version=workflow_version,
        schema_version=schema_version,
    ):
        return True, baseline, job.attempt

    # A successful retry has a different deterministic video seed and thus a
    # different fingerprint. Reconstruct that accepted attempt so a later
    # invocation preserves the completed clip instead of starting over at the
    # original attempt. Other material inputs still come from the current job
    # and therefore invalidate the old manifest as required.
    accepted_attempt = manifest.get("attempt") if isinstance(manifest, Mapping) else None
    if (
        isinstance(accepted_attempt, int)
        and not isinstance(accepted_attempt, bool)
        and accepted_attempt > job.attempt
    ):
        accepted_job = _retry_job(job, accepted_attempt)
        accepted_fingerprint = render_job_fingerprint(
            accepted_job,
            model_config,
            sampling_config=sampling_config,
            upscale_config=upscale_config,
            workflow_version=workflow_version,
            schema_version=schema_version,
        )
        if _resume_fingerprint_matches(
            accepted_job,
            manifest,
            accepted_fingerprint,
            workflow_version=workflow_version,
            schema_version=schema_version,
        ):
            return True, accepted_fingerprint, accepted_attempt
    return False, baseline, job.attempt


def _coerce_jobs(jobs: Iterable[RenderJob] | RenderJob) -> tuple[RenderJob, ...]:
    if isinstance(jobs, RenderJob):
        values = (jobs,)
    else:
        if isinstance(jobs, (str, bytes, bytearray)):
            raise TypeError("jobs must be an iterable of RenderJob objects")
        try:
            values = tuple(jobs)
        except TypeError as exc:
            raise TypeError("jobs must be an iterable of RenderJob objects") from exc
    seen: set[str] = set()
    for index, job in enumerate(values):
        if not isinstance(job, RenderJob):
            raise TypeError(f"jobs[{index}] must be a RenderJob")
        if job.panel_id in seen:
            raise MovieBatchError(f"duplicate panel id in batch: {job.panel_id!r}")
        seen.add(job.panel_id)
    return values


def _validate_attempt_limit(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError("max_attempts must be a positive integer")
    if value <= 0:
        raise ValueError("max_attempts must be greater than 0")
    return value


def _retry_job(job: RenderJob, attempt: int) -> RenderJob:
    """Return a retry job with attempt-specific seed and prompt safeguards."""

    if attempt == job.attempt:
        return job
    if job.explicit_video_seed is not None:
        video_seed = job.explicit_video_seed
    else:
        video_seed = derive_video_seed(
            job.image_seed,
            job.panel_id,
            job.backend,
            attempt,
        )

    prompt = job.compiled_prompt
    prompt_inputs = job.prompt_inputs
    if attempt > 1 and prompt_inputs is not None:
        script, panel, animation, resolved_shot = prompt_inputs
        prompt = compile_movie_prompt(
            script,
            panel,
            animation,
            resolved_shot_type=resolved_shot,
            attempt=attempt,
        )
    return replace(job, attempt=attempt, video_seed=video_seed, compiled_prompt=prompt)


def retry_job(job: RenderJob, attempt: int | None = None) -> RenderJob:
    """Public helper for deterministic retry-job construction."""

    if not isinstance(job, RenderJob):
        raise TypeError("job must be a RenderJob")
    selected_attempt = job.attempt + 1 if attempt is None else attempt
    if isinstance(selected_attempt, bool) or not isinstance(selected_attempt, int):
        raise TypeError("attempt must be a nonnegative integer")
    if selected_attempt < 0:
        raise ValueError("attempt must be nonnegative")
    if selected_attempt < job.attempt:
        raise ValueError("retry attempt cannot be less than the current job attempt")
    return _retry_job(job, selected_attempt)


def _stop_requested(
    callback: Callable[..., Any] | None,
    job: RenderJob,
    result: PanelBatchResult | None = None,
) -> bool:
    if callback is None:
        return False
    # The documented callback is zero-argument.  A one-argument form is useful
    # to callers that want to inspect the next job; support it without making
    # the normal path depend on introspection.
    try:
        return bool(callback())
    except TypeError as first_error:
        try:
            return bool(callback(job))
        except TypeError:
            if result is not None:
                try:
                    return bool(callback(job, result))
                except TypeError:
                    pass
            raise first_error


def _stopped_result(job: RenderJob, *, attempts: int = 0, attempt: int | None = None, error: str | None = None) -> PanelBatchResult:
    return PanelBatchResult(
        panel_id=job.panel_id,
        status="stopped",
        attempts=attempts,
        attempt=attempt,
        output_path=Path(job.output_path),
        error=error,
    )


def render_batch(
    jobs: Iterable[RenderJob] | RenderJob,
    client: Any,
    *,
    model_config: Mapping[str, Any] | None = None,
    sampling_config: Mapping[str, Any] | None = None,
    upscale_config: Mapping[str, Any] | None = None,
    report_dir: str | os.PathLike[str] | None = None,
    force: bool = False,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    max_retries: int | None = None,
    retries: int | None = None,
    should_stop: Callable[..., Any] | None = None,
    timeout: float | None = None,
    poll_interval: float | None = None,
    upload_subfolder: str | None = None,
    workflow_version: str | int = DEFAULT_WORKFLOW_VERSION,
    schema_version: str | int = DEFAULT_SCHEMA_VERSION,
) -> BatchResult:
    """Render ordered jobs with fingerprinted resume and bounded retries.

    A job is skipped only when its non-empty final clip and manifest both match
    the current fingerprint and version values.  ``force`` bypasses that
    check.  Failed attempts are recorded in the returned status and leave the
    renderer's accepted clip/report untouched; a successful rerender embeds
    prior report history through :func:`render_panel`.
    """

    if client is None:
        raise TypeError("client must be an injected ComfyUI client")
    if not isinstance(force, bool):
        raise TypeError("force must be a boolean")
    if max_retries is not None and retries is not None:
        raise ValueError("pass only one of max_retries or retries")
    retry_alias = max_retries if max_retries is not None else retries
    if retry_alias is not None:
        if max_attempts != DEFAULT_MAX_ATTEMPTS:
            raise ValueError("pass only one of max_attempts or max_retries/retries")
        if isinstance(retry_alias, bool) or not isinstance(retry_alias, int):
            raise TypeError("max_retries must be a nonnegative integer")
        if retry_alias < 0:
            raise ValueError("max_retries must be nonnegative")
        max_attempts = retry_alias + 1
    attempt_limit = _validate_attempt_limit(max_attempts)
    if upload_subfolder is not None and (
        not isinstance(upload_subfolder, str) or not upload_subfolder.strip()
    ):
        raise ValueError("upload_subfolder must be a nonempty string")
    ordered_jobs = _coerce_jobs(jobs)
    results: list[PanelBatchResult] = []
    stopped = False

    for index, original_job in enumerate(ordered_jobs):
        if _stop_requested(should_stop, original_job):
            stopped = True
            results.extend(_stopped_result(job) for job in ordered_jobs[index:])
            break

        report_path = _path_for_report(original_job, report_dir)
        try:
            manifest = _read_report(report_path)
            accepted, resume_fingerprint, accepted_attempt = _accepted_resume_fingerprint(
                original_job,
                manifest,
                model_config=model_config,
                sampling_config=sampling_config,
                upscale_config=upscale_config,
                workflow_version=workflow_version,
                schema_version=schema_version,
            )
            if (
                not force
                and _nonempty_file(Path(original_job.output_path))
                and accepted
            ):
                results.append(
                    PanelBatchResult(
                        panel_id=original_job.panel_id,
                        status="skipped",
                        attempts=0,
                        attempt=accepted_attempt,
                        output_path=Path(original_job.output_path),
                        fingerprint=resume_fingerprint,
                        report=MappingProxyType(dict(manifest or {})),
                    )
                )
                continue
        except Exception as exc:
            # A source read/fingerprint problem is a per-panel failure; keep
            # later ordered jobs available to the caller.
            results.append(
                PanelBatchResult(
                    panel_id=original_job.panel_id,
                    status="failed",
                    attempts=0,
                    attempt=original_job.attempt,
                    output_path=Path(original_job.output_path),
                    error=str(exc),
                )
            )
            continue

        last_error: str | None = None
        last_attempt = original_job.attempt
        generated_report: Mapping[str, Any] | None = None
        generated_fingerprint: str | None = None
        attempts_done = 0
        attempt_history: list[dict[str, Any]] = []
        for offset in range(attempt_limit):
            current_attempt = original_job.attempt + offset
            current_job = _retry_job(original_job, current_attempt)
            last_attempt = current_attempt
            render_kwargs: dict[str, Any] = {
                "model_config": model_config,
                "report_path": report_path,
                "timeout": timeout,
                "poll_interval": poll_interval,
                "workflow_version": workflow_version,
                "schema_version": schema_version,
            }
            if sampling_config is not None:
                render_kwargs["sampling_config"] = sampling_config
            if upscale_config is not None:
                render_kwargs["upscale_config"] = upscale_config
            if upload_subfolder is not None:
                render_kwargs["upload_subfolder"] = upload_subfolder
            if attempt_history:
                render_kwargs["history"] = tuple(attempt_history)
            try:
                generated_report = render_panel(current_job, client, **render_kwargs)
                generated_fingerprint = generated_report.get("fingerprint")
                attempts_done += 1
                break
            except Exception as exc:
                attempts_done += 1
                last_error = str(exc)
                attempt_history.append(
                    {
                        "panel_id": original_job.panel_id,
                        "state": "failed",
                        "attempt": current_attempt,
                        "error": last_error,
                    }
                )
                if offset + 1 >= attempt_limit:
                    break
                if _stop_requested(should_stop, current_job):
                    stopped = True
                    last_error = f"{last_error}; stopped before retry"
                    break

        if generated_report is not None:
            results.append(
                PanelBatchResult(
                    panel_id=original_job.panel_id,
                    status="generated",
                    attempts=attempts_done,
                    attempt=last_attempt,
                    output_path=Path(original_job.output_path),
                    fingerprint=(
                        generated_fingerprint
                        if isinstance(generated_fingerprint, str)
                        else render_job_fingerprint(
                            _retry_job(original_job, last_attempt),
                            model_config,
                            sampling_config=sampling_config,
                            upscale_config=upscale_config,
                            workflow_version=workflow_version,
                            schema_version=schema_version,
                        )
                    ),
                    report=MappingProxyType(dict(generated_report)),
                )
            )
        else:
            results.append(
                PanelBatchResult(
                    panel_id=original_job.panel_id,
                    status="stopped" if stopped and last_error and "stopped before retry" in last_error else "failed",
                    attempts=attempts_done,
                    attempt=last_attempt,
                    output_path=Path(original_job.output_path),
                    error=last_error,
                )
            )
            if stopped:
                results.extend(_stopped_result(job) for job in ordered_jobs[index + 1 :])
                break

    return BatchResult(tuple(results), stopped=stopped)


def render_with_resume(
    job: RenderJob,
    client: Any,
    **kwargs: Any,
) -> PanelBatchResult:
    """Convenience wrapper returning the one-panel batch status."""

    result = render_batch((job,), client, **kwargs)
    return result[0]


# Descriptive aliases keep one implementation discoverable without adding a
# second batch/resume code path.
batch_render = render_batch
render_jobs = render_batch
render_batch_jobs = render_batch
resume_or_render = render_with_resume
render_one_with_resume = render_with_resume


__all__ = [
    "BatchPanelResult",
    "BatchResult",
    "DEFAULT_MAX_ATTEMPTS",
    "MovieBatchError",
    "PanelBatchResult",
    "RenderBatchResult",
    "batch_render",
    "render_batch",
    "render_batch_jobs",
    "render_jobs",
    "render_one_with_resume",
    "render_with_resume",
    "resume_or_render",
    "retry_job",
]
