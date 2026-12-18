"""Pure normalization and validation for the optional movie script blocks."""

from __future__ import annotations

from collections.abc import Mapping
import math
from typing import Any


MOVIE_DEFAULTS: dict[str, Any] = {
    "backend": "minimax_h3",
    "fps": 24,
    "default_duration_s": 5,
    "seed_strategy": "derive_from_image",
    "native_audio": False,
}
"""Defaults applied when the optional root movie object omits a field."""

SUPPORTED_BACKENDS = frozenset({"minimax_h3"})
SUPPORTED_SEED_STRATEGIES = frozenset({"derive_from_image"})

# MiniMax H3 can render longer latent sequences, but keeping the default
# segment deliberately short makes a chain restart from a real last frame
# instead of asking one provider request to carry an entire scene. These
# values are additive and intentionally stay out of MOVIE_DEFAULTS so callers
# relying on the original normalized mapping shape remain compatible.
DEFAULT_MAX_SEGMENT_DURATION_S = 8
DEFAULT_CHAIN_OVERLAP_S = 0
SUPPORTED_CHAIN_MODES = frozenset({"continuous", "segmented", "single"})
SUPPORTED_CHAIN_STAGE_TYPES = frozenset(
    {"still", "still_image", "image", "hold", "animation", "img2video", "video"}
)

# These are the human-readable values used by the contract. The field is
# intentionally optional; None means that the renderer receives no additional
# camera-direction instruction.
SUPPORTED_CAMERA_MOTIONS = frozenset(
    {
        "locked off",
        "slow lateral track left",
        "slow lateral track right",
        "gentle push in",
        "slow push in",
        "gentle pull out",
        "slow pull out",
        "pan left",
        "pan right",
        "tilt up",
        "tilt down",
        "zoom in",
        "zoom out",
    }
)

MOVIE_FIELDS = frozenset(MOVIE_DEFAULTS)
ANIMATION_FIELDS = frozenset(
    {
        "prompt",
        "negative_prompt",
        "camera_motion",
        "duration_s",
        "duration_scale",
        "interpolation_factor",
        "seed",
        "audio_prompt",
        # Additive chain controls. Detailed expansion lives in chain.py.
        "chain",
        "stages",
        "segments",
        "continuous",
        "segment_duration_s",
        "overlap_s",
        "start_still_s",
        "end_still_s",
        "seed_stride",
    }
)
MOVIE_FIELDS = frozenset(
    set(MOVIE_FIELDS)
    | {"max_segment_duration_s", "chain_overlap_s", "timeline"}
)
MAX_INTERPOLATION_FACTOR = 4
"""Largest supported assembly-time frame interpolation multiplier."""
# Keep private aliases for the internal validator names used below.
_MOVIE_FIELDS = MOVIE_FIELDS
_ANIMATION_FIELDS = ANIMATION_FIELDS
_MISSING = object()


def _require_mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be an object/mapping, got {type(value).__name__}")
    return value


def _reject_unknown_fields(
    value: Mapping[str, Any], allowed: frozenset[str], name: str
) -> None:
    unknown = [key for key in value if key not in allowed and key != "_comment"]
    if not unknown:
        return
    rendered = ", ".join(repr(key) for key in sorted(unknown, key=repr))
    if name == "animation" and "avoid" in unknown:
        raise ValueError(
            "animation contains unsupported field 'avoid'; "
            "use 'negative_prompt' instead"
        )
    raise ValueError(f"{name} contains unsupported field(s): {rendered}")


def _require_string(value: Any, field: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{field} must be a string, got {type(value).__name__}")
    return value


def _require_nonempty_string(value: Any, field: str) -> str:
    text = _require_string(value, field)
    if not text.strip():
        raise ValueError(f"{field} must be a nonempty string")
    return text


def _positive_number(value: Any, field: str) -> int | float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(
            f"{field} must be a positive number, got {type(value).__name__}"
        )
    if not math.isfinite(float(value)):
        raise ValueError(f"{field} must be finite")
    if value <= 0:
        raise ValueError(f"{field} must be greater than 0")
    return value


def _positive_integer(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field} must be a positive integer, got {type(value).__name__}")
    if value <= 0:
        raise ValueError(f"{field} must be greater than 0")
    return value


def _nonnegative_number(value: Any, field: str) -> int | float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(
            f"{field} must be a nonnegative number, got {type(value).__name__}"
        )
    if not math.isfinite(float(value)):
        raise ValueError(f"{field} must be finite")
    if value < 0:
        raise ValueError(f"{field} must be nonnegative")
    return value


def _supported_string(value: Any, field: str, supported: frozenset[str]) -> str:
    text = _require_string(value, field)
    if text not in supported:
        choices = ", ".join(sorted(supported))
        raise ValueError(f"{field} must be one of: {choices}; got {text!r}")
    return text


def _optional_string(
    value: Mapping[str, Any], field: str, default: str | None = None
) -> str | None:
    raw = value.get(field, _MISSING)
    if raw is _MISSING:
        return default
    return _require_string(raw, f"animation.{field}")


def normalize_movie_config(movie: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Return a complete movie configuration without mutating movie.

    movie is the value of the optional root movie property, not the complete
    legacy script. None and an empty object both resolve to the contract
    defaults. Unknown fields are rejected so misspelled settings cannot
    silently change rendering behavior.
    """

    if movie is None:
        return dict(MOVIE_DEFAULTS)
    source = _require_mapping(movie, "movie")
    _reject_unknown_fields(source, _MOVIE_FIELDS, "movie")

    normalized = dict(MOVIE_DEFAULTS)
    if "backend" in source:
        normalized["backend"] = _supported_string(
            source["backend"], "movie.backend", SUPPORTED_BACKENDS
        )
    if "fps" in source:
        normalized["fps"] = _positive_integer(source["fps"], "movie.fps")
    if "default_duration_s" in source:
        normalized["default_duration_s"] = _positive_number(
            source["default_duration_s"], "movie.default_duration_s"
        )
    if "seed_strategy" in source:
        normalized["seed_strategy"] = _supported_string(
            source["seed_strategy"],
            "movie.seed_strategy",
            SUPPORTED_SEED_STRATEGIES,
        )
    if "native_audio" in source:
        native_audio = source["native_audio"]
        if not isinstance(native_audio, bool):
            raise TypeError(
                "movie.native_audio must be a boolean, "
                f"got {type(native_audio).__name__}"
            )
        normalized["native_audio"] = native_audio
    # Optional chain/timeline controls are emitted only when authored. This
    # preserves the exact legacy normalized shape while allowing a script to
    # opt into segmented continuous shots.
    if "max_segment_duration_s" in source:
        normalized["max_segment_duration_s"] = _positive_number(
            source["max_segment_duration_s"], "movie.max_segment_duration_s"
        )
    if "chain_overlap_s" in source:
        normalized["chain_overlap_s"] = _nonnegative_number(
            source["chain_overlap_s"], "movie.chain_overlap_s"
        )
    if "timeline" in source:
        timeline = _require_mapping(source["timeline"], "movie.timeline")
        allowed_timeline = frozenset(
            {"enabled", "transition_s", "width", "height", "fps", "format"}
        )
        _reject_unknown_fields(timeline, allowed_timeline, "movie.timeline")
        normalized_timeline = dict(timeline)
        if "enabled" in timeline and not isinstance(timeline["enabled"], bool):
            raise TypeError("movie.timeline.enabled must be a boolean")
        if "transition_s" in timeline:
            normalized_timeline["transition_s"] = _nonnegative_number(
                timeline["transition_s"], "movie.timeline.transition_s"
            )
        for field in ("width", "height", "fps"):
            if field in timeline:
                normalized_timeline[field] = _positive_integer(
                    timeline[field], f"movie.timeline.{field}"
                )
        if "format" in timeline:
            normalized_timeline["format"] = _require_nonempty_string(
                timeline["format"], "movie.timeline.format"
            )
        normalized["timeline"] = normalized_timeline
    return normalized


def normalize_animation_config(
    animation: Mapping[str, Any] | None,
    movie: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Normalize one panel's optional animation object.

    None means the panel has no animation block and is returned unchanged as
    None. Once the object is present, prompt is required and must contain
    non-whitespace text. Duration inherits from the normalized movie
    configuration, while omitted seed/camera/audio values remain None. Neither
    input mapping is mutated.
    """

    if animation is None:
        return None
    source = _require_mapping(animation, "animation")
    _reject_unknown_fields(source, _ANIMATION_FIELDS, "animation")
    movie_config = normalize_movie_config(movie)

    if "prompt" not in source:
        raise ValueError(
            "animation.prompt is required and must be a nonempty string "
            "for an enabled animation block"
        )
    prompt = _require_nonempty_string(source["prompt"], "animation.prompt")

    negative_prompt = _optional_string(source, "negative_prompt", "")

    camera_motion: str | None
    if "camera_motion" not in source:
        camera_motion = None
    else:
        camera_motion = _supported_string(
            source["camera_motion"],
            "animation.camera_motion",
            SUPPORTED_CAMERA_MOTIONS,
        )

    if "duration_s" in source:
        duration_s = _positive_number(source["duration_s"], "animation.duration_s")
    else:
        duration_s = movie_config["default_duration_s"]

    if "duration_scale" in source:
        duration_scale = _positive_number(
            source["duration_scale"], "animation.duration_scale"
        )
    else:
        duration_scale = 1

    if "interpolation_factor" in source:
        interpolation_factor = _positive_integer(
            source["interpolation_factor"], "animation.interpolation_factor"
        )
        if interpolation_factor > MAX_INTERPOLATION_FACTOR:
            raise ValueError(
                "animation.interpolation_factor must be between 1 and "
                f"{MAX_INTERPOLATION_FACTOR}"
            )
    else:
        interpolation_factor = 1

    seed: int | None
    if "seed" not in source:
        seed = None
    else:
        seed = source["seed"]
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise TypeError(
                "animation.seed must be a nonnegative integer, "
                f"got {type(seed).__name__}"
            )
        if seed < 0:
            raise ValueError("animation.seed must be nonnegative")

    audio_prompt = _optional_string(source, "audio_prompt")

    normalized: dict[str, Any] = {
        "prompt": prompt,
        "negative_prompt": negative_prompt,
        "camera_motion": camera_motion,
        "duration_s": duration_s,
        "duration_scale": duration_scale,
        "interpolation_factor": interpolation_factor,
        "seed": seed,
        "audio_prompt": audio_prompt,
    }

    # Keep new keys absent for legacy animation blocks so existing callers
    # receive the same stable dictionary. Detailed stage validation and
    # automatic segmentation live in comic.movie.chain.
    if "chain" in source:
        _require_mapping(source["chain"], "animation.chain")
        normalized["chain"] = dict(source["chain"])
    for field in ("stages", "segments"):
        if field in source:
            value = source[field]
            if isinstance(value, (str, bytes, bytearray)) or not isinstance(
                value, (list, tuple)
            ):
                raise TypeError(f"animation.{field} must be an array of stage objects")
            normalized[field] = [
                dict(item) if isinstance(item, Mapping) else item for item in value
            ]
    if "continuous" in source:
        continuous = source["continuous"]
        if not isinstance(continuous, bool):
            raise TypeError("animation.continuous must be a boolean")
        normalized["continuous"] = continuous
    if "segment_duration_s" in source:
        normalized["segment_duration_s"] = _positive_number(
            source["segment_duration_s"], "animation.segment_duration_s"
        )
    for field in ("start_still_s", "end_still_s"):
        if field in source:
            normalized[field] = _nonnegative_number(
                source[field], f"animation.{field}"
            )
    if "overlap_s" in source:
        normalized["overlap_s"] = _nonnegative_number(
            source["overlap_s"], "animation.overlap_s"
        )
    if "seed_stride" in source:
        normalized["seed_stride"] = _positive_integer(
            source["seed_stride"], "animation.seed_stride"
        )
    return normalized


def normalize_panel_animation(
    panel: Mapping[str, Any], movie: Mapping[str, Any] | None = None
) -> dict[str, Any] | None:
    """Normalize a panel's animation field while preserving legacy panels."""

    source = _require_mapping(panel, "panel")
    return normalize_animation_config(source.get("animation"), movie)


# Short aliases keep the public API discoverable without duplicating logic.
normalize_movie = normalize_movie_config
normalize_animation = normalize_animation_config


__all__ = [
    "DEFAULT_CHAIN_OVERLAP_S",
    "DEFAULT_MAX_SEGMENT_DURATION_S",
    "MOVIE_DEFAULTS",
    "MOVIE_FIELDS",
    "ANIMATION_FIELDS",
    "MAX_INTERPOLATION_FACTOR",
    "SUPPORTED_BACKENDS",
    "SUPPORTED_CHAIN_MODES",
    "SUPPORTED_CHAIN_STAGE_TYPES",
    "SUPPORTED_CAMERA_MOTIONS",
    "SUPPORTED_SEED_STRATEGIES",
    "normalize_animation",
    "normalize_animation_config",
    "normalize_movie",
    "normalize_movie_config",
    "normalize_panel_animation",
]
