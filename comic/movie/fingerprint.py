"""Pure, deterministic fingerprints for movie render jobs.

The fingerprint is SHA-256 over a canonical JSON payload.  The payload stores
the source image's content digest rather than its path, so moving an unchanged
image does not look like a material render change.  It also includes the
compiled prompt, image/video seeds, backend and model settings, duration,
dimensions, and workflow/schema versions.

This module intentionally stops at fingerprint calculation and comparison.  It
does not decide whether to resume a render, read a manifest from disk, or run a
renderer.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
import hmac
import json
import math
import os
from pathlib import Path
from typing import Any


FINGERPRINT_VERSION = "movie-render-fingerprint-v1"
DEFAULT_WORKFLOW_VERSION = "minimax_h3-workflow-v1"
DEFAULT_SCHEMA_VERSION = "movie-schema-v1"
DEFAULT_HASH_ALGORITHM = "sha256"
_DEFAULT_CHUNK_SIZE = 1024 * 1024


def _require_text(value: Any, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    if not value.strip():
        raise ValueError(f"{name} must not be empty or whitespace")
    return value


def _require_integer(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    return value


def _require_positive_integer(value: Any, name: str) -> int:
    number = _require_integer(value, name)
    if number <= 0:
        raise ValueError(f"{name} must be greater than 0")
    return number


def _require_duration(value: Any) -> int | float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("duration_s must be a finite positive number")
    if not math.isfinite(float(value)) or value <= 0:
        raise ValueError("duration_s must be finite and greater than 0")
    return value


def _require_version(value: Any, name: str) -> str | int:
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise TypeError(f"{name} must be a nonempty string or integer")
    if isinstance(value, str):
        if not value.strip():
            raise ValueError(f"{name} must not be empty or whitespace")
    elif value < 0:
        raise ValueError(f"{name} must be nonnegative")
    return value


def _canonical_value(value: Any, path: str = "settings") -> Any:
    """Convert JSON-compatible values to a recursively canonical shape."""

    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{path} contains a non-finite number")
        return value
    if isinstance(value, Mapping):
        canonical: dict[str, Any] = {}
        for key, child in value.items():
            if not isinstance(key, str):
                raise TypeError(f"{path} mapping keys must be strings")
            canonical[key] = _canonical_value(child, f"{path}.{key}")
        return canonical
    if isinstance(value, (list, tuple)):
        return [
            _canonical_value(child, f"{path}[{index}]")
            for index, child in enumerate(value)
        ]
    raise TypeError(
        f"{path} contains unsupported value type {type(value).__name__}; "
        "expected JSON-compatible data"
    )


def canonicalize_settings(settings: Any) -> str:
    """Serialize nested JSON-compatible settings with stable key ordering.

    Mapping keys are sorted at every depth by the compact JSON serializer;
    tuples are represented as JSON arrays.  NaN and infinity are rejected so
    the same settings cannot acquire runtime-dependent spellings.
    """

    canonical = _canonical_value(settings)
    return json.dumps(
        canonical,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    )


def hash_file(
    path: str | os.PathLike[str], *, chunk_size: int = _DEFAULT_CHUNK_SIZE
) -> str:
    """Return the SHA-256 hex digest of a file's bytes.

    Missing paths raise :class:`FileNotFoundError` with a source-specific
    message; directories and other non-files raise :class:`ValueError`.
    """

    if not isinstance(path, (str, os.PathLike)):
        raise TypeError("path must be a filesystem path")
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int):
        raise TypeError("chunk_size must be a positive integer")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")

    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"source image file does not exist: {source}")
    if not source.is_file():
        raise ValueError(f"source image path is not a file: {source}")

    digest = hashlib.sha256()
    try:
        with source.open("rb") as stream:
            while True:
                chunk = stream.read(chunk_size)
                if not chunk:
                    break
                digest.update(chunk)
    except OSError as exc:
        raise OSError(f"cannot read source image file {source}: {exc}") from exc
    return digest.hexdigest()


def _resolve_dimensions(
    dimensions: Any,
    width: Any,
    height: Any,
) -> list[int]:
    if dimensions is not None and (width is not None or height is not None):
        raise ValueError("pass dimensions or width/height, not both")
    if dimensions is None:
        if width is None or height is None:
            raise TypeError("dimensions or both width and height are required")
        return [
            _require_positive_integer(width, "width"),
            _require_positive_integer(height, "height"),
        ]

    if isinstance(dimensions, Mapping):
        if "width" not in dimensions or "height" not in dimensions:
            raise ValueError("dimensions mapping must contain width and height")
        width_value = dimensions["width"]
        height_value = dimensions["height"]
    else:
        if isinstance(dimensions, (str, bytes, bytearray)) or not isinstance(
            dimensions, Sequence
        ):
            raise TypeError("dimensions must be a two-item sequence or mapping")
        if len(dimensions) != 2:
            raise ValueError("dimensions must contain exactly width and height")
        width_value, height_value = dimensions
    return [
        _require_positive_integer(width_value, "width"),
        _require_positive_integer(height_value, "height"),
    ]


def _resolve_alias(
    primary: Any,
    alias: Any,
    primary_name: str,
    alias_name: str,
) -> Any:
    if primary is not None and alias is not None:
        raise ValueError(f"pass only one of {primary_name} or {alias_name}")
    return primary if primary is not None else alias


def build_fingerprint_payload(
    source_image: str | os.PathLike[str] | None = None,
    compiled_prompt: str | None = None,
    image_seed: int | None = None,
    video_seed: int | None = None,
    backend: str | None = None,
    model_settings: Any = None,
    duration_s: int | float | None = None,
    dimensions: Sequence[int] | Mapping[str, Any] | None = None,
    workflow_version: str | int = DEFAULT_WORKFLOW_VERSION,
    schema_version: str | int = DEFAULT_SCHEMA_VERSION,
    *,
    source_image_path: str | os.PathLike[str] | None = None,
    prompt: str | None = None,
    backend_settings: Any = None,
    model_config: Any = None,
    width: int | None = None,
    height: int | None = None,
) -> dict[str, Any]:
    """Build the normalized payload used by :func:`compute_fingerprint`.

    Keyword aliases support callers that use ``source_image_path``/``prompt``
    or ``backend_settings``/``model_config`` without creating another payload
    format.  The source path is read only to hash its content and is never
    included in the returned payload.
    """

    source = _resolve_alias(source_image, source_image_path, "source_image", "source_image_path")
    if source is None:
        raise TypeError("source_image is required")
    prompt_value = _resolve_alias(compiled_prompt, prompt, "compiled_prompt", "prompt")
    if prompt_value is None:
        raise TypeError("compiled_prompt is required")
    settings_value = _resolve_alias(
        model_settings,
        backend_settings,
        "model_settings",
        "backend_settings",
    )
    settings_value = _resolve_alias(
        settings_value,
        model_config,
        "model_settings",
        "model_config",
    )

    source_path = source
    prompt_text = _require_text(prompt_value, "compiled_prompt")
    image_seed_value = _require_integer(image_seed, "image_seed")
    video_seed_value = _require_integer(video_seed, "video_seed")
    backend_text = _require_text(backend, "backend")
    duration_value = _require_duration(duration_s)
    dimensions_value = _resolve_dimensions(dimensions, width, height)
    workflow_value = _require_version(workflow_version, "workflow_version")
    schema_value = _require_version(schema_version, "schema_version")

    # Validate/canonicalize settings before building the payload so errors
    # identify unsupported values at the call boundary, not during hashing.
    settings_canonical = _canonical_value({} if settings_value is None else settings_value)

    return {
        "fingerprint_version": FINGERPRINT_VERSION,
        "source_image_sha256": hash_file(source_path),
        "compiled_prompt": prompt_text,
        "image_seed": image_seed_value,
        "video_seed": video_seed_value,
        "backend": backend_text,
        "model_settings": settings_canonical,
        "duration_s": duration_value,
        "dimensions": dimensions_value,
        "workflow_version": workflow_value,
        "schema_version": schema_value,
    }


def compute_fingerprint(
    source_image: str | os.PathLike[str] | None = None,
    compiled_prompt: str | None = None,
    image_seed: int | None = None,
    video_seed: int | None = None,
    backend: str | None = None,
    model_settings: Any = None,
    duration_s: int | float | None = None,
    dimensions: Sequence[int] | Mapping[str, Any] | None = None,
    workflow_version: str | int = DEFAULT_WORKFLOW_VERSION,
    schema_version: str | int = DEFAULT_SCHEMA_VERSION,
    *,
    source_image_path: str | os.PathLike[str] | None = None,
    prompt: str | None = None,
    backend_settings: Any = None,
    model_config: Any = None,
    width: int | None = None,
    height: int | None = None,
) -> str:
    """Return the SHA-256 fingerprint for one render-job input set."""

    payload = build_fingerprint_payload(
        source_image,
        compiled_prompt,
        image_seed,
        video_seed,
        backend,
        model_settings,
        duration_s,
        dimensions,
        workflow_version,
        schema_version,
        source_image_path=source_image_path,
        prompt=prompt,
        backend_settings=backend_settings,
        model_config=model_config,
        width=width,
        height=height,
    )
    canonical = canonicalize_settings(payload).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def compare_manifest_fingerprint(
    manifest: Mapping[str, Any] | str,
    fingerprint: str | Mapping[str, Any],
) -> bool:
    """Return whether a manifest mapping contains the expected fingerprint.

    The normal call is ``compare_manifest_fingerprint(manifest, expected)``.
    Reversed arguments are accepted for convenience when the expected value is
    passed first; no manifest file is opened or interpreted here.
    """

    if isinstance(manifest, str) and isinstance(fingerprint, Mapping):
        manifest, fingerprint = fingerprint, manifest
    if not isinstance(manifest, Mapping):
        raise TypeError("manifest must be a mapping")
    if not isinstance(fingerprint, str):
        raise TypeError("fingerprint must be a string")
    if not fingerprint.strip():
        raise ValueError("fingerprint must not be empty or whitespace")
    actual = manifest.get("fingerprint")
    return isinstance(actual, str) and hmac.compare_digest(actual, fingerprint)


# Descriptive aliases keep the foundation discoverable without duplicating
# payload or comparison logic.
canonicalize = canonicalize_settings
canonical_json = canonicalize_settings
hash_source_image = hash_file
hash_image_file = hash_file
compute_render_fingerprint = compute_fingerprint
fingerprint_render_job = compute_fingerprint
manifest_matches_fingerprint = compare_manifest_fingerprint
fingerprint_matches_manifest = compare_manifest_fingerprint
matches_manifest_fingerprint = compare_manifest_fingerprint


__all__ = [
    "DEFAULT_HASH_ALGORITHM",
    "DEFAULT_SCHEMA_VERSION",
    "DEFAULT_WORKFLOW_VERSION",
    "FINGERPRINT_VERSION",
    "build_fingerprint_payload",
    "canonical_json",
    "canonicalize",
    "canonicalize_settings",
    "compare_manifest_fingerprint",
    "compute_fingerprint",
    "compute_render_fingerprint",
    "fingerprint_matches_manifest",
    "fingerprint_render_job",
    "hash_file",
    "hash_image_file",
    "hash_source_image",
    "manifest_matches_fingerprint",
    "matches_manifest_fingerprint",
]
