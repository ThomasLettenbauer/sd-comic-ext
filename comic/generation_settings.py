"""Shared validation and resolution for script-wide generation settings."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any


DEFAULT_LATENT_HIRES_SCALE = 1.5
DEFAULT_LATENT_HIRES_DENOISE = 0.5
_MISSING = object()


@dataclass(frozen=True)
class LatentHiresSettings:
    """Resolved latent hires parameters for one script or panel."""

    enabled: bool = False
    scale: float = DEFAULT_LATENT_HIRES_SCALE
    denoise: float = DEFAULT_LATENT_HIRES_DENOISE
    configured: bool = False

    def __post_init__(self) -> None:
        if not math.isfinite(self.scale) or self.scale <= 0:
            raise ValueError("latent hires scale must be a finite number greater than 0")
        if not math.isfinite(self.denoise) or not 0.0 < self.denoise <= 1.0:
            raise ValueError("latent hires denoise must be in (0, 1]")

    def as_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "scale": self.scale,
            "denoise": self.denoise,
        }


def parse_latent_hires(value: Any, *, configured: bool = True) -> LatentHiresSettings:
    """Parse a ``generation.latent_hires`` value.

    The canonical form is ``{"enabled": true, "scale": 1.5, "denoise": 0.5}``.
    ``true`` enables the defaults, ``false`` disables it, and a numeric value is
    accepted as a shorthand for an enabled scale.
    """
    if isinstance(value, LatentHiresSettings):
        return value
    if value is None or value is False:
        return LatentHiresSettings(configured=configured)
    if value is True:
        return LatentHiresSettings(enabled=True, configured=configured)

    if isinstance(value, Mapping):
        enabled = value.get("enabled", True)
        if not isinstance(enabled, bool):
            raise ValueError("latent hires enabled must be a boolean")
        scale = value.get(
            "scale",
            value.get("scale_by", value.get("hr_scale", DEFAULT_LATENT_HIRES_SCALE)),
        )
        denoise = value.get(
            "denoise",
            value.get(
                "denoising_strength",
                value.get("hr_denoise", DEFAULT_LATENT_HIRES_DENOISE),
            ),
        )
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        enabled = True
        scale = value
        denoise = DEFAULT_LATENT_HIRES_DENOISE
    else:
        raise ValueError(
            "latent hires must be false, true, a numeric scale, or an object"
        )

    try:
        resolved_scale = float(scale)
        resolved_denoise = float(denoise)
    except (TypeError, ValueError) as exc:
        raise ValueError("latent hires scale and denoise must be numeric") from exc

    return LatentHiresSettings(
        enabled=enabled,
        scale=resolved_scale,
        denoise=resolved_denoise,
        configured=configured,
    )


def resolve_latent_hires(generation: Any) -> LatentHiresSettings:
    """Resolve the optional script-wide ``generation.latent_hires`` setting."""
    if not isinstance(generation, Mapping):
        return LatentHiresSettings(configured=False)
    value = generation.get("latent_hires", _MISSING)
    if value is _MISSING:
        return LatentHiresSettings(configured=False)
    return parse_latent_hires(value, configured=True)
