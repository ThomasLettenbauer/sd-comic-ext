"""Provider-neutral, conservative defaults for resolved movie shot types.

The still-image vocabulary in :mod:`comic.prompt_builder` remains authoritative
for shot names and framing phrases.  These defaults only describe how to
preserve that framing while allowing restrained motion; they never select a
camera move such as a pan, dolly, or zoom.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


GENERIC_SHOT_DEFAULT = (
    "Preserve the resolved framing and all spatial relationships; allow only "
    "motion explicitly requested by the animation instructions."
)


SHOT_DEFAULTS: dict[str, str] = {
    "extreme_close_up": (
        "Preserve the extreme close-up and fine detail; allow only restrained "
        "micro-motion in the pictured feature or material, keeping the tight crop "
        "and spatial relationships stable unless explicit animation instructions "
        "request a change."
    ),
    "close_up": (
        "Preserve the close framing, identity, and facial detail; allow only "
        "restrained micro-motion in the pictured subject or material, without broad "
        "composition changes unless explicit animation instructions request them."
    ),
    "medium_close": (
        "Preserve the medium-close upper-body framing and facial/torso continuity; "
        "keep movement subtle and localized, with the crop and subject-to-background "
        "relationship stable unless explicit animation instructions request a change."
    ),
    "medium": (
        "Preserve the medium waist-up framing and subject-to-background spacing; "
        "keep motion restrained and localized while maintaining the resolved crop "
        "unless explicit animation instructions request a change."
    ),
    "full_body": (
        "Preserve full-body framing, complete anatomy, and whole-body continuity; "
        "keep head-to-toe visibility, proportions, and limb count stable unless "
        "explicit animation instructions request a change."
    ),
    "wide": (
        "Preserve stable geography, horizon, landmarks, and subject-to-environment "
        "scale; favor natural environmental motion while keeping spatial relationships "
        "fixed unless explicit animation instructions request a camera or composition change."
    ),
    "low_angle": (
        "Preserve the low-angle perspective, scale, and horizon relationship; keep "
        "the camera perspective and vertical relationships coherent while allowing "
        "only the motion explicitly requested by the animation instructions."
    ),
    "high_angle": (
        "Preserve the high-angle perspective, scale, and horizon relationship; keep "
        "the camera perspective and ground-plane relationships coherent while allowing "
        "only the motion explicitly requested by the animation instructions."
    ),
    "from_behind": (
        "Preserve the rear-view orientation and silhouette; prohibit identity-revealing "
        "turns or face reveals unless the timed animation explicitly requests one, "
        "and keep the rear-facing composition stable."
    ),
    "side_profile": (
        "Preserve the side-profile orientation and silhouette; keep the facial "
        "orientation in profile and do not rotate to a frontal or rear view unless "
        "explicit animation instructions request it."
    ),
    "insert": (
        "Preserve the tight object or detail framing and allow only restrained "
        "micro-motion or object motion; keep object identity, edges, and scale stable "
        "unless explicit animation instructions request a change."
    ),
}


def get_shot_default(shot_type: Any) -> str:
    """Return the conservative default for a resolved shot type.

    Unknown non-empty shot names receive a generic preservation rule.  This
    mirrors the legacy shot-token helper's safe generic fallback while keeping
    this table provider-neutral and free of automatic camera movement.
    """

    if not isinstance(shot_type, str):
        raise TypeError("shot_type must be a string")
    if not shot_type.strip():
        raise ValueError("shot_type must not be empty")
    return SHOT_DEFAULTS.get(shot_type, GENERIC_SHOT_DEFAULT)


# Read-only-style alias for callers that want to emphasize the lookup nature;
# the public mapping remains an ordinary dict for straightforward inspection.
SHOT_TYPE_DEFAULTS: Mapping[str, str] = SHOT_DEFAULTS


__all__ = [
    "GENERIC_SHOT_DEFAULT",
    "SHOT_DEFAULTS",
    "SHOT_TYPE_DEFAULTS",
    "get_shot_default",
]
