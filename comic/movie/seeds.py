"""Deterministic seed derivation for movie/video generation.

Video backends commonly accept a signed 32-bit seed.  This module derives a
stable seed from the corresponding image seed and the identity of the panel,
backend, and attempt without changing the image-generation seed hierarchy.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Optional


MAX_VIDEO_SEED = 2_147_483_647
"""Largest seed accepted by the supported video backends."""

_VIDEO_SEED_SPACE = MAX_VIDEO_SEED + 1
_HASH_ALGORITHM = "sha256"
_HASH_VERSION = 1


def _require_integer(value: Any, name: str) -> int:
    """Return *value* as an integer after rejecting ambiguous types."""

    # bool is an int subclass, but accepting True/False as seeds or attempts
    # makes malformed configuration surprisingly appear valid.
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    return value


def _require_text(value: Any, name: str) -> str:
    """Return a non-blank text identifier or raise a useful error."""

    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    if not value.strip():
        raise ValueError(f"{name} must not be empty or whitespace")
    return value


def _validate_explicit_video_seed(value: Any) -> int:
    """Validate an explicitly supplied backend-compatible video seed."""

    seed = _require_integer(value, "explicit_video_seed")
    if not 0 <= seed <= MAX_VIDEO_SEED:
        raise ValueError(
            "explicit_video_seed must be between 0 and "
            f"{MAX_VIDEO_SEED} (inclusive)"
        )
    return seed


def derive_video_seed(
    image_seed: int,
    panel_id: str,
    backend: str,
    attempt: int,
    explicit_video_seed: Optional[int] = None,
) -> int:
    """Return a deterministic, backend-compatible video seed.

    An explicit seed takes precedence and must be an integer in the inclusive
    range ``0..2_147_483_647``.  Without one, the function hashes a canonical
    JSON representation of ``image_seed``, ``panel_id``, ``backend``, and
    ``attempt`` with SHA-256 (versioned as ``1``), then reduces the digest into
    the same 31-bit seed space.  JSON's sorted keys and compact separators make
    the bytes independent of dictionary ordering or process/runtime state.

    ``image_seed`` may be any integer, including the extension's existing
    ``-1`` random-seed sentinel; ``attempt`` is a zero-based nonnegative retry
    number.  Panel and backend identifiers must be non-blank strings.

    Raises:
        TypeError: if an argument has the wrong type.
        ValueError: if an identifier is blank, an attempt is negative, or an
            explicit seed is outside the supported range.
    """

    image_seed = _require_integer(image_seed, "image_seed")
    panel_id = _require_text(panel_id, "panel_id")
    backend = _require_text(backend, "backend")
    attempt = _require_integer(attempt, "attempt")
    if attempt < 0:
        raise ValueError("attempt must be nonnegative")

    if explicit_video_seed is not None:
        return _validate_explicit_video_seed(explicit_video_seed)

    # Keep the serialized input unambiguous (e.g. panel/backend values cannot
    # accidentally merge at a delimiter) while preserving Unicode identifiers.
    payload = json.dumps(
        {
            "attempt": attempt,
            "backend": backend,
            "image_seed": image_seed,
            "panel_id": panel_id,
            "version": _HASH_VERSION,
        },
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest, byteorder="big") % _VIDEO_SEED_SPACE


__all__ = ["MAX_VIDEO_SEED", "derive_video_seed"]
