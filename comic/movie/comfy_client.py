"""Small, dependency-free client for the ComfyUI HTTP API.

The movie pipeline only needs a narrow part of ComfyUI's API: checking that a
server is responding, uploading an input image, queueing an API-format
workflow, waiting for a history record, finding rendered video metadata, and
downloading that media.  Keeping those operations here means movie scripts do
not need to know about HTTP details or import a UI/runtime integration.

The client deliberately uses only Python's standard library.  ``opener`` and
``sleeper`` are injectable so callers (and tests) can provide deterministic
fakes without making a live request.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
import json
import math
import mimetypes
import os
from pathlib import Path
import time
from typing import Any, BinaryIO
import urllib.error
import urllib.parse
import urllib.request
import uuid


PathLike = str | os.PathLike[str]
Response = Any
OpenCallable = Callable[..., Response]
SleepCallable = Callable[[float], None]

VIDEO_EXTENSIONS = frozenset({".mp4", ".webm"})
_ERROR_STATUS_VALUES = frozenset({
    "cancelled",
    "canceled",
    "error",
    "failed",
    "failure",
})
_SUCCESS_STATUS_VALUES = frozenset({
    "completed",
    "done",
    "success",
    "succeeded",
})


class ComfyUIError(RuntimeError):
    """Base exception for HTTP, queue, and execution errors from ComfyUI."""


class ComfyHTTPError(ComfyUIError):
    """An HTTP request to ComfyUI failed."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class ComfyJobError(ComfyUIError):
    """A queued ComfyUI job reported an execution error."""

    def __init__(
        self,
        message: str,
        *,
        prompt_id: str | None = None,
        history: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.prompt_id = prompt_id
        self.history = history


class ComfyTimeoutError(TimeoutError, ComfyUIError):
    """A ComfyUI job did not finish before the configured deadline."""


def _nonempty(value: Any) -> bool:
    """Return whether an error-like payload contains useful information."""

    return value is not None and value != "" and value != {} and value != []


def _format_detail(value: Any) -> str:
    """Format an API error without assuming its shape."""

    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    except (TypeError, ValueError):
        return repr(value)


def _finite_nonnegative(value: Any, name: str, *, allow_none: bool = False) -> Any:
    """Validate a timeout-like value without allowing non-finite numbers."""

    if value is None:
        if allow_none:
            return None
        raise TypeError(f"{name} must be a finite non-negative number")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite non-negative number")
    try:
        finite = math.isfinite(float(value))
    except (OverflowError, ValueError):
        finite = False
    if not finite:
        raise ValueError(f"{name} must be finite")
    if value < 0:
        raise ValueError(f"{name} must be non-negative")
    return value


def _message_error(messages: Any) -> Any | None:
    """Extract an error from ComfyUI's tagged execution messages.

    Successful history records commonly contain messages such as
    ``["execution_cached", ...]``.  Only tags that explicitly look like an
    error are treated as failures, so ordinary status messages are ignored.
    """

    if isinstance(messages, Mapping):
        for key in ("error", "exception", "exception_message", "message"):
            value = messages.get(key)
            if _nonempty(value) and key != "message":
                return value
        message = messages.get("message")
        tag = messages.get("type") or messages.get("status")
        if isinstance(tag, str) and any(
            marker in tag.lower() for marker in ("error", "exception", "fail")
        ):
            return message if _nonempty(message) else messages
        return None

    if isinstance(messages, (list, tuple)):
        if not messages:
            return None
        first = messages[0]
        if isinstance(first, str) and any(
            marker in first.lower() for marker in ("error", "exception", "fail")
        ):
            return messages[1] if len(messages) > 1 else messages
        # Some versions return a list of message objects rather than a single
        # tagged pair.
        for child in messages:
            found = _message_error(child)
            if found is not None:
                return found
        return None

    if isinstance(messages, str) and any(
        marker in messages.lower() for marker in ("error", "exception", "failed")
    ):
        return messages
    return None


def detect_comfy_error(value: Any) -> str | None:
    """Return a human-readable ComfyUI error found in ``value``.

    The queue and history endpoints use a few different error shapes.  This
    helper handles the common ``status.status_str``, ``error``,
    ``node_errors``, exception, traceback, and tagged-message forms while
    ignoring empty fields.  ``None`` means no error was found.
    """

    if isinstance(value, Mapping):
        status = value.get("status")
        if isinstance(status, Mapping):
            status_value = status.get("status_str") or status.get("status")
            if isinstance(status_value, str) and status_value.strip().lower() in _ERROR_STATUS_VALUES:
                detail = (
                    status.get("messages")
                    or status.get("message")
                    or status.get("exception_message")
                    or status
                )
                return _format_detail(detail)
            message_error = _message_error(status.get("messages"))
            if message_error is not None:
                return _format_detail(message_error)
        elif isinstance(status, str) and status.strip().lower() in _ERROR_STATUS_VALUES:
            return status

        for key in (
            "error",
            "errors",
            "node_errors",
            "exception_message",
            "exception_type",
            "traceback",
        ):
            candidate = value.get(key)
            if _nonempty(candidate):
                return _format_detail(candidate)

        message_error = _message_error(value.get("messages"))
        if message_error is not None:
            return _format_detail(message_error)

        for child in value.values():
            found = detect_comfy_error(child)
            if found is not None:
                return found
        return None

    if isinstance(value, (list, tuple)):
        for child in value:
            found = detect_comfy_error(child)
            if found is not None:
                return found
    return None


def is_comfy_error(value: Any) -> bool:
    """Return ``True`` when ``value`` contains a ComfyUI execution error."""

    return detect_comfy_error(value) is not None


def _media_record(value: Mapping[str, Any]) -> dict[str, str] | None:
    filename = value.get("filename")
    if not isinstance(filename, str):
        return None
    if Path(filename).suffix.lower() not in VIDEO_EXTENSIONS:
        return None
    return {
        "filename": filename,
        "subfolder": str(value.get("subfolder", "")),
        "type": str(value.get("type", "output")),
    }


def discover_video_media(value: Any) -> list[dict[str, str]]:
    """Recursively collect Comfy output records for ``.mp4``/``.webm`` media.

    ComfyUI output records may be nested under arbitrary node IDs and may use
    either lists or mappings.  The returned records are normalized to the
    fields accepted by the ``/view`` endpoint and retain traversal order.
    """

    found: list[dict[str, str]] = []
    active: set[int] = set()

    def visit(item: Any) -> None:
        if isinstance(item, Mapping):
            identity = id(item)
            if identity in active:
                return
            active.add(identity)
            media = _media_record(item)
            if media is not None:
                found.append(media)
            else:
                for child in item.values():
                    visit(child)
            active.remove(identity)
        elif isinstance(item, (list, tuple, set, frozenset)):
            identity = id(item)
            if identity in active:
                return
            active.add(identity)
            for child in item:
                visit(child)
            active.remove(identity)

    visit(value)
    return found


def find_video_media(value: Any) -> dict[str, str] | None:
    """Return the first recursively discovered video record, if any."""

    records = discover_video_media(value)
    return records[0] if records else None


# Existing movie prototypes call this helper ``find_media``.  Keep the name at
# module scope so migration to this reusable module can be incremental.
find_media = find_video_media


def _quote_multipart(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"')


def _as_bytes_and_name(source: PathLike | bytes | bytearray | BinaryIO) -> tuple[bytes, str, str]:
    """Read an upload source and return bytes, filename, and MIME type."""

    if isinstance(source, (bytes, bytearray)):
        data = bytes(source)
        filename = "image.png"
    elif isinstance(source, (str, os.PathLike)):
        path = Path(source)
        data = path.read_bytes()
        filename = path.name or "image.png"
    else:
        data = source.read()
        if not isinstance(data, (bytes, bytearray)):
            raise TypeError("image source.read() must return bytes")
        raw_name = getattr(source, "name", "image.png")
        filename = Path(str(raw_name)).name or "image.png"
        data = bytes(data)

    content_type = mimetypes.guess_type(filename)[0] or "application/octet-stream"
    return data, filename, content_type


def _multipart_body(
    *,
    data: bytes,
    filename: str,
    content_type: str,
    image_type: str,
    subfolder: str,
    overwrite: bool,
    boundary: str,
) -> bytes:
    chunks: list[bytes] = []

    def add_field(name: str, value: str) -> None:
        chunks.extend(
            (
                f"--{boundary}\r\n".encode("ascii"),
                (
                    f'Content-Disposition: form-data; name="{_quote_multipart(name)}"'
                    "\r\n\r\n"
                ).encode("utf-8"),
                value.encode("utf-8"),
                b"\r\n",
            )
        )

    chunks.extend(
        (
            f"--{boundary}\r\n".encode("ascii"),
            (
                f'Content-Disposition: form-data; name="image"; '
                f'filename="{_quote_multipart(filename)}"\r\n'
                f"Content-Type: {content_type}\r\n\r\n"
            ).encode("utf-8"),
            data,
            b"\r\n",
        )
    )
    add_field("type", image_type)
    add_field("subfolder", subfolder)
    add_field("overwrite", "true" if overwrite else "false")
    chunks.append(f"--{boundary}--\r\n".encode("ascii"))
    return b"".join(chunks)


def _normalize_subfolder(value: Any) -> str:
    return str(value or "").replace("\\", "/").strip("/")


def _normalize_media(value: Mapping[str, Any] | PathLike | str) -> dict[str, str]:
    if isinstance(value, Mapping):
        filename = value.get("filename")
        if not isinstance(filename, str) or not filename:
            raise ValueError(f"Video media record has no filename: {value!r}")
        return {
            "filename": filename,
            "subfolder": _normalize_subfolder(value.get("subfolder", "")),
            "type": str(value.get("type", "output")),
        }
    return {"filename": os.fspath(value), "subfolder": "", "type": "output"}


@dataclass
class ComfyClient:
    """A small synchronous ComfyUI API client.

    ``timeout`` is the per-request timeout and, unless ``job_timeout`` is set,
    also the default total wait deadline for a queued job.  ``poll_interval``
    controls history polling.  A separate ``request_timeout`` can be supplied
    when a caller wants a longer or shorter socket timeout than the job
    deadline.
    """

    base_url: str = "http://127.0.0.1:8188"
    timeout: float | None = 60.0
    poll_interval: float = 2.0
    client_id: str | None = None
    opener: OpenCallable | None = field(default=None, repr=False)
    sleeper: SleepCallable | None = field(default=None, repr=False)
    job_timeout: float | None = None
    request_timeout: float | None = None

    def __post_init__(self) -> None:
        self.base_url = self.base_url.rstrip("/")
        if not self.base_url:
            raise ValueError("base_url must not be empty")
        _finite_nonnegative(self.poll_interval, "poll_interval")
        _finite_nonnegative(self.timeout, "timeout", allow_none=True)
        _finite_nonnegative(self.job_timeout, "job_timeout", allow_none=True)
        _finite_nonnegative(self.request_timeout, "request_timeout", allow_none=True)
        self.client_id = self.client_id or str(uuid.uuid4())

    def _url(self, path: str) -> str:
        if path.startswith("http://") or path.startswith("https://"):
            return path
        return f"{self.base_url}/{path.lstrip('/')}"

    def _open(self, request: urllib.request.Request) -> Response:
        opener = self.opener or urllib.request.urlopen
        request_timeout = self.request_timeout if self.request_timeout is not None else self.timeout
        return opener(request, timeout=request_timeout)

    @staticmethod
    def _read_response(response: Response) -> bytes:
        content = response.read()
        if isinstance(content, str):
            return content.encode("utf-8")
        if not isinstance(content, (bytes, bytearray)):
            raise TypeError("ComfyUI response.read() must return bytes")
        return bytes(content)

    def _request_bytes(
        self,
        path: str,
        *,
        data: bytes | None = None,
        method: str | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> bytes:
        request = urllib.request.Request(
            self._url(path),
            data=data,
            headers=dict(headers or {}),
            method=method,
        )
        try:
            response = self._open(request)
            try:
                return self._read_response(response)
            finally:
                close = getattr(response, "close", None)
                if callable(close):
                    close()
        except ComfyUIError:
            raise
        except urllib.error.HTTPError as exc:
            detail = self._read_response(exc).decode("utf-8", errors="replace")
            raise ComfyHTTPError(
                f"ComfyUI HTTP {exc.code} for {path}: {detail}",
                status_code=exc.code,
            ) from exc
        except urllib.error.URLError as exc:
            reason = getattr(exc, "reason", exc)
            raise ComfyHTTPError(
                f"Cannot reach ComfyUI at {self.base_url}: {reason}"
            ) from exc
        except OSError as exc:
            raise ComfyHTTPError(
                f"Cannot reach ComfyUI at {self.base_url}: {exc}"
            ) from exc

    def _request_json(
        self,
        path: str,
        *,
        payload: Mapping[str, Any] | None = None,
        data: bytes | None = None,
        method: str | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> Any:
        if payload is not None and data is not None:
            raise TypeError("pass only one of payload and data")
        request_headers = dict(headers or {})
        body = data
        if payload is not None:
            body = json.dumps(payload).encode("utf-8")
            request_headers.setdefault("Content-Type", "application/json")
            method = method or "POST"
        raw = self._request_bytes(path, data=body, method=method, headers=request_headers)
        if not raw:
            return None
        try:
            return json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ComfyUIError(f"ComfyUI returned invalid JSON for {path}") from exc

    @staticmethod
    def _raise_api_error(value: Any, *, context: str) -> None:
        detail = detect_comfy_error(value)
        if detail is not None:
            raise ComfyUIError(f"ComfyUI {context} failed: {detail}")

    def health_check(self) -> dict[str, Any]:
        """Fetch ``/system_stats`` and return its decoded response."""

        result = self._request_json("/system_stats", method="GET")
        self._raise_api_error(result, context="health check")
        if not isinstance(result, dict):
            raise ComfyUIError(f"ComfyUI health check returned {result!r}")
        return result

    # Common spellings retained as tiny aliases for callers migrating from a
    # prototype script.
    check_health = health_check
    server_health = health_check
    system_stats = health_check
    health = health_check
    check_server = health_check

    def is_healthy(self) -> bool:
        try:
            self.health_check()
        except ComfyUIError:
            return False
        return True

    def upload_image(
        self,
        source: PathLike | bytes | bytearray | BinaryIO,
        subfolder: str = "",
        *,
        image_type: str = "input",
        overwrite: bool = True,
    ) -> str:
        """Upload an image and return ComfyUI's ``subfolder/name`` key."""

        data, filename, content_type = _as_bytes_and_name(source)
        boundary = f"----sdcomicext{uuid.uuid4().hex}"
        body = _multipart_body(
            data=data,
            filename=filename,
            content_type=content_type,
            image_type=image_type,
            subfolder=subfolder,
            overwrite=overwrite,
            boundary=boundary,
        )
        result = self._request_json(
            "/upload/image",
            data=body,
            method="POST",
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        )
        self._raise_api_error(result, context="image upload")
        if not isinstance(result, Mapping):
            raise ComfyUIError(f"ComfyUI image upload returned {result!r}")
        name = str(result.get("name") or result.get("filename") or "").strip()
        if not name:
            raise ComfyUIError(f"ComfyUI image upload returned no filename: {result!r}")
        returned_subfolder = _normalize_subfolder(result.get("subfolder", ""))
        return f"{returned_subfolder}/{name}" if returned_subfolder else name

    def upload_image_response(
        self,
        source: PathLike | bytes | bytearray | BinaryIO,
        subfolder: str = "",
        *,
        image_type: str = "input",
        overwrite: bool = True,
    ) -> dict[str, Any]:
        """Upload an image and return the raw response metadata.

        ``upload_image`` intentionally returns the LoadImage key for direct
        use in workflows; this companion is useful when the caller also needs
        the server's returned type or subfolder fields.
        """

        data, filename, content_type = _as_bytes_and_name(source)
        boundary = f"----sdcomicext{uuid.uuid4().hex}"
        body = _multipart_body(
            data=data,
            filename=filename,
            content_type=content_type,
            image_type=image_type,
            subfolder=subfolder,
            overwrite=overwrite,
            boundary=boundary,
        )
        result = self._request_json(
            "/upload/image",
            data=body,
            method="POST",
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        )
        self._raise_api_error(result, context="image upload")
        if not isinstance(result, dict):
            raise ComfyUIError(f"ComfyUI image upload returned {result!r}")
        if not str(result.get("name") or result.get("filename") or "").strip():
            raise ComfyUIError(f"ComfyUI image upload returned no filename: {result!r}")
        return result

    def queue_workflow(self, workflow: Mapping[str, Any]) -> str:
        """Queue an API-format workflow and return its ``prompt_id``."""

        if not isinstance(workflow, Mapping):
            raise TypeError("workflow must be a mapping")
        payload = {"prompt": workflow, "client_id": self.client_id}
        result = self._request_json("/prompt", payload=payload, method="POST")
        self._raise_api_error(result, context="workflow queue")
        if not isinstance(result, Mapping):
            raise ComfyUIError(f"ComfyUI queue returned {result!r}")
        prompt_id = result.get("prompt_id")
        if not prompt_id:
            raise ComfyUIError(f"ComfyUI did not return a prompt_id: {result!r}")
        return str(prompt_id)

    queue = queue_workflow
    queue_prompt = queue_workflow
    submit_workflow = queue_workflow

    def history(self, prompt_id: str) -> dict[str, Any] | None:
        """Fetch one history record, or ``None`` while it is not available."""

        prompt_key = str(prompt_id)
        encoded = urllib.parse.quote(prompt_key, safe="")
        result = self._request_json(f"/history/{encoded}", method="GET")
        if not isinstance(result, Mapping):
            return None
        item = result.get(prompt_key)
        if isinstance(item, dict):
            return item
        # A few compatible servers return the history record directly.
        if "status" in result or "outputs" in result:
            return dict(result)
        return None

    get_history = history
    history_for = history

    @staticmethod
    def _completed(record: Mapping[str, Any]) -> bool:
        status = record.get("status")
        if isinstance(status, Mapping):
            if status.get("completed") is True:
                return True
            status_value = status.get("status_str") or status.get("status")
            if isinstance(status_value, str) and status_value.strip().lower() in _SUCCESS_STATUS_VALUES:
                return True
        elif isinstance(status, str) and status.strip().lower() in _SUCCESS_STATUS_VALUES:
            return True
        # Output-only records are accepted for compatibility with simple
        # Comfy-compatible test servers and older API responses.
        return "status" not in record and bool(record.get("outputs"))

    def wait_for_job(
        self,
        prompt_id: str,
        timeout: float | None = None,
        poll_interval: float | None = None,
        *,
        poll_seconds: float | None = None,
    ) -> dict[str, Any]:
        """Poll history until a job succeeds, fails, or reaches its deadline."""

        if poll_seconds is not None:
            if poll_interval is not None:
                raise TypeError("pass only one of poll_interval and poll_seconds")
            poll_interval = poll_seconds
        interval = self.poll_interval if poll_interval is None else poll_interval
        _finite_nonnegative(interval, "poll_interval")
        deadline_timeout = self.job_timeout if timeout is None and self.job_timeout is not None else timeout
        if deadline_timeout is None:
            deadline_timeout = self.timeout
        _finite_nonnegative(deadline_timeout, "timeout", allow_none=True)
        started = time.monotonic()

        while True:
            record = self.history(prompt_id)
            if record is not None:
                detail = detect_comfy_error(record)
                if detail is not None:
                    raise ComfyJobError(
                        f"ComfyUI job {prompt_id} failed: {detail}",
                        prompt_id=str(prompt_id),
                        history=record,
                    )
                if self._completed(record):
                    return record

            elapsed = time.monotonic() - started
            if deadline_timeout is not None and elapsed >= deadline_timeout:
                raise ComfyTimeoutError(
                    f"Timed out waiting for ComfyUI job {prompt_id} after "
                    f"{deadline_timeout:g} seconds"
                )

            sleep_for = interval
            if deadline_timeout is not None:
                sleep_for = min(sleep_for, max(0.0, deadline_timeout - elapsed))
            if sleep_for > 0:
                (self.sleeper or time.sleep)(sleep_for)

    wait_for_completion = wait_for_job
    wait_for_history = wait_for_job

    @staticmethod
    def discover_video_media(value: Any) -> list[dict[str, str]]:
        return discover_video_media(value)

    @staticmethod
    def find_video_media(value: Any) -> dict[str, str] | None:
        return find_video_media(value)

    find_media = find_video_media

    def wait_for_video(
        self,
        prompt_id: str,
        timeout: float | None = None,
        poll_interval: float | None = None,
        *,
        poll_seconds: float | None = None,
    ) -> dict[str, str]:
        """Wait for a successful job and return its first video media record."""

        record = self.wait_for_job(
            prompt_id,
            timeout=timeout,
            poll_interval=poll_interval,
            poll_seconds=poll_seconds,
        )
        media = find_video_media(record.get("outputs", record))
        if media is None:
            raise ComfyJobError(
                f"ComfyUI job {prompt_id} completed without video media",
                prompt_id=str(prompt_id),
                history=record,
            )
        return media

    wait_for_media = wait_for_video

    def download_video(
        self,
        media: Mapping[str, Any] | PathLike,
        destination: PathLike,
    ) -> Path:
        """Download a Comfy video media record to ``destination`` atomically."""

        normalized = _normalize_media(media)
        query = urllib.parse.urlencode(normalized)
        request = urllib.request.Request(self._url(f"/view?{query}"), method="GET")
        destination_path = Path(destination)
        destination_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination_path.with_suffix(destination_path.suffix + ".part")
        try:
            response = self._open(request)
            try:
                content = self._read_response(response)
            finally:
                close = getattr(response, "close", None)
                if callable(close):
                    close()
            temporary.write_bytes(content)
            temporary.replace(destination_path)
        except ComfyUIError:
            raise
        except urllib.error.HTTPError as exc:
            detail = self._read_response(exc).decode("utf-8", errors="replace")
            raise ComfyHTTPError(
                f"ComfyUI video download failed with HTTP {exc.code}: {detail}",
                status_code=exc.code,
            ) from exc
        except urllib.error.URLError as exc:
            reason = getattr(exc, "reason", exc)
            raise ComfyHTTPError(f"Cannot download video from ComfyUI: {reason}") from exc
        except OSError as exc:
            raise ComfyHTTPError(f"Cannot download video from ComfyUI: {exc}") from exc
        finally:
            if temporary.exists() and not destination_path.exists():
                try:
                    temporary.unlink()
                except OSError:
                    pass
        return destination_path

    # Older movie prototypes called this video operation 'download_image';
    # retain that spelling so they can migrate to the reusable client without
    # changing their download call sites.
    download_image = download_video
    download_media = download_video


__all__ = [
    "ComfyClient",
    "ComfyHTTPError",
    "ComfyJobError",
    "ComfyTimeoutError",
    "ComfyUIError",
    "VIDEO_EXTENSIONS",
    "detect_comfy_error",
    "discover_video_media",
    "find_media",
    "find_video_media",
    "is_comfy_error",
]
