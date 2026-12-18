"""Prompt compilation for MiniMax H3 movie clips.

This module turns an already-normalized animation request into one complete
prompt.  It deliberately does not normalize script data or choose backend
defaults; those responsibilities stay with the movie schema and renderer.
"""

from __future__ import annotations

from collections.abc import Mapping
import math
from typing import Any

from comic.prompt_builder import get_shot_token
from comic.movie.shot_defaults import get_shot_default


_COMMON_TEMPORAL_SAFEGUARDS = (
    "Temporal safeguards: make this one continuous coherent shot with smooth motion; "
    "preserve identity, anatomy, object count, world geometry, materials, and palette. "
    "Permit the screen position, parallax, perspective, and apparent size changes "
    "caused by the authored camera move and subject action. "
    "No cuts, no scene changes, no identity drift, no morphing, no warping, no flicker, "
    "no jitter, no frame popping, no duplicated subjects, no invented objects, "
    "no motion reversal, and no loop reset. Do not replace requested motion with "
    "a static hold; a smooth settled ending is allowed after the action completes."
)

_PRESERVATION_PREFIX = (
    "Continuity and preservation: begin from the reference comic panel's pictured "
    "pose and composition. Preserve exact identities, anatomy, physical proportions, "
    "wardrobe, object count, materials, world-space relationships, and the established "
    "light sources. Animate the explicit subject or material action and execute the "
    "authored camera move. Starting-frame preservation is not a command to freeze "
    "the frame: pose, occlusion, framing, perspective, and screen-space scale may "
    "change coherently as a result of that action or camera move. Do not invent "
    "new subjects or scenery."
)

# Describe a physical path, not merely a verb that global preservation rules
# can cancel. Authored camera_motion remains authoritative; defaults never
# choose a move on behalf of a script.
_CAMERA_PATHS = {
    "slow lateral track left": (
        "Translate the camera slowly to its left, parallel to the pictured action "
        "plane. Near edges slide against farther landmarks with coherent parallax; "
        "keep camera heading and focal length steady. This is a lateral track, not "
        "a pan, orbit, or zoom."
    ),
    "slow lateral track right": (
        "Translate the camera slowly to its right, parallel to the pictured action "
        "plane. Near edges slide against farther landmarks with coherent parallax; "
        "keep camera heading and focal length steady. This is a lateral track, not "
        "a pan, orbit, or zoom."
    ),
    "gentle push in": (
        "Dolly gently forward toward the pictured focal subject or contact. Let it "
        "grow slightly in frame with natural depth parallax; keep focal length "
        "steady and retain the important surrounding evidence."
    ),
    "slow push in": (
        "Dolly slowly forward along the existing viewing axis toward the pictured "
        "focal subject. Let its apparent size increase with depth parallax; do not "
        "substitute a digital zoom or rotate around it."
    ),
    "gentle pull out": (
        "Dolly gently backward along the viewing axis. Let the focal subject become "
        "slightly smaller in relation to the already visible surroundings; preserve "
        "their depth and do not invent objects beyond the reference."
    ),
    "slow pull out": (
        "Dolly slowly backward along the existing viewing axis, widening the "
        "relationship between subject and already pictured setting with natural "
        "depth parallax and constant focal length."
    ),
    "pan left": (
        "Rotate the camera heading slowly to its left from a fixed camera position. "
        "Existing landmarks travel right through the frame; keep the horizon level "
        "and focal length constant. Do not translate or orbit the camera."
    ),
    "pan right": (
        "Rotate the camera heading slowly to its right from a fixed camera position. "
        "Existing landmarks travel left through the frame; keep the horizon level "
        "and focal length constant. Do not translate or orbit the camera."
    ),
    "tilt up": (
        "Rotate the camera's viewing angle slowly upward from a fixed position, "
        "following the already pictured vertical structure. Lower details move "
        "down in frame; keep roll and focal length steady."
    ),
    "tilt down": (
        "Rotate the camera's viewing angle slowly downward from a fixed position, "
        "following the already pictured vertical structure or working surface. "
        "Upper details move up in frame; keep roll and focal length steady."
    ),
    "zoom in": (
        "Increase lens magnification slowly from a fixed camera position. The "
        "pictured focal detail grows in frame without dolly parallax; keep the "
        "viewing axis steady and do not move objects to fake the zoom."
    ),
    "zoom out": (
        "Decrease lens magnification slowly from a fixed camera position. The "
        "pictured focal detail becomes smaller without dolly parallax; retain "
        "the established setting and do not invent off-frame subjects."
    ),
}

_LOCKED_CAMERA_INSTRUCTION = (
    "Camera motion: locked off. Keep the camera completely fixed with no camera drift, no drift, no pan, "
    "no tilt, no zoom, no shake, no dolly, no reframing, or perspective change."
)


def _require_mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping")
    return value


def _optional_text(value: Any, name: str) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string or None")
    return value.strip()


def _sentence(value: Any, name: str) -> str:
    text = _optional_text(value, name).strip(" ,;")
    if not text:
        return ""
    text = text[0].upper() + text[1:]
    if text[-1] not in ".!?":
        return text + "."
    return text


def _resolve_character(
    script: Mapping[str, Any], panel: Mapping[str, Any]
) -> Mapping[str, Any] | None:
    """Resolve the panel character without importing a runner or touching files."""

    if panel.get("no_character") is True:
        return None
    characters = script.get("characters")
    if isinstance(characters, Mapping):
        candidate = characters.get(panel.get("character"))
        if isinstance(candidate, Mapping):
            return candidate
    candidate = script.get("character")
    return candidate if isinstance(candidate, Mapping) else None


def _native_audio_enabled(
    script: Mapping[str, Any], animation: Mapping[str, Any]
) -> bool:
    movie = script.get("movie")
    if isinstance(movie, Mapping) and "native_audio" in movie:
        return movie.get("native_audio") is True
    # The normalized animation contract currently keeps this setting at the
    # movie level, but accepting it here makes the pure compiler composable
    # with callers that pass a fully resolved settings mapping.
    return animation.get("native_audio") is True


def _camera_instruction(camera_motion: Any) -> str:
    camera = _optional_text(camera_motion, "animation.camera_motion")
    if not camera:
        return (
            "Camera motion: none beyond the resolved framing; hold the composition "
            "stable and avoid unintended movement. Animate the authored subject "
            "or material action within this fixed view."
        )
    if camera == "locked off":
        return _LOCKED_CAMERA_INSTRUCTION
    path = _CAMERA_PATHS.get(
        camera,
        "Execute only the specified camera path, preserving coherent world geometry.",
    )
    return (
        f"Camera motion: {camera}. {path} "
        "Make the move visible and continuous through the action, with a smooth "
        "start and finish and no reversal or restart. Unless the authored direction "
        "specifies another extent, use a modest but readable move of roughly "
        "5-10 percent of frame width or height, smaller for a tight detail. Keep "
        "the focal subject and essential contact in view. Reframing and perspective "
        "changes produced by this move are intentional and take precedence over "
        "generic crop-preservation defaults. No accidental shake, extra camera "
        "moves, or teleporting perspective."
    )


def _timed_animation_instruction(animation: Mapping[str, Any]) -> str:
    prompt = _sentence(animation.get("prompt"), "animation.prompt")
    if not prompt:
        raise ValueError("animation.prompt must be a nonempty string")

    duration = animation.get("duration_s")
    if isinstance(duration, bool) or not isinstance(duration, (int, float)):
        raise TypeError("animation.duration_s must be a finite number")
    if not math.isfinite(float(duration)) or duration <= 0:
        raise ValueError("animation.duration_s must be finite and greater than 0")
    return f"Timed animation instructions ({duration:g} seconds): {prompt}"


def _render_negative_prompt(animation: Mapping[str, Any]) -> str:
    negative = _optional_text(animation.get("negative_prompt", ""), "animation.negative_prompt")
    if not negative:
        return ""
    return f"Hard exclusions from negative_prompt (do not include or introduce): {negative}."


def _retry_suffix(attempt: Any) -> str:
    if isinstance(attempt, bool) or not isinstance(attempt, int):
        raise TypeError("attempt must be a nonnegative integer")
    if attempt < 0:
        raise ValueError("attempt must be nonnegative")
    if attempt <= 1:
        return ""
    return (
        f"Retry attempt {attempt}: correct the previous render conservatively. "
        "Make the requested motion more literal and restrained while preserving "
        "the exact identity, world geometry, initial shot, authored camera path, "
        "and all hard exclusions above. Do not turn a moving shot into a locked shot."
    )


def compile_movie_prompt(
    script: Mapping[str, Any],
    panel: Mapping[str, Any],
    animation: Mapping[str, Any] | None = None,
    resolved_shot_type: str | None = None,
    attempt: int = 0,
    *,
    animation_settings: Mapping[str, Any] | None = None,
    shot_type: str | None = None,
) -> str:
    """Compile one complete, backend-ready MiniMax H3 animation prompt.

    ``animation`` is expected to be the normalized animation mapping produced
    by :mod:`comic.movie.schema`; ``animation_settings`` is an equivalent
    keyword accepted for callers that use that descriptive name.  The shot
    type is already resolved by the caller and is passed to the existing
    :func:`comic.prompt_builder.get_shot_token` helper plus a data-driven,
    provider-neutral framing-preservation default.  ``attempt`` is zero-based;
    attempts greater than one receive a conservative retry suffix.

    Legacy ``dialogue`` and ``caption`` fields are intentionally never read.
    Native-audio metadata is appended only when ``script['movie']`` (or an
    explicitly fully-resolved animation mapping) enables ``native_audio``.
    """

    script = _require_mapping(script, "script")
    panel = _require_mapping(panel, "panel")
    if animation is not None and animation_settings is not None:
        raise ValueError("pass only one of animation or animation_settings")
    settings_value = animation if animation is not None else animation_settings
    animation = _require_mapping(settings_value, "animation")

    if resolved_shot_type is not None and shot_type is not None:
        raise ValueError("pass only one of resolved_shot_type or shot_type")
    selected_shot = resolved_shot_type if resolved_shot_type is not None else shot_type
    if not isinstance(selected_shot, str):
        raise TypeError("resolved_shot_type must be a string")
    if not selected_shot.strip():
        raise ValueError("resolved_shot_type must not be empty")

    # get_shot_token is the existing source of framing vocabulary.  Calling it
    # with variant 0 keeps retries focused on motion rather than shot wording.
    shot_phrase = get_shot_token(selected_shot, 0)
    paragraphs: list[str] = [_PRESERVATION_PREFIX]

    generation = script.get("generation")
    if isinstance(generation, Mapping):
        style = _sentence(generation.get("base_positive"), "generation.base_positive")
        if style:
            paragraphs.append(f"Visual style continuity: {style}")

    character = _resolve_character(script, panel)
    if character is None:
        paragraphs.append(
            "This is a no-character environment or object panel. Do not introduce "
            "new people, humans, faces, bodies, limbs, silhouettes, or reflections of people."
        )
    else:
        activation = _sentence(character.get("activation"), "character.activation")
        if activation:
            paragraphs.append(f"Character continuity: {activation}")

    scene = _sentence(panel.get("scene"), "panel.scene")
    if scene:
        paragraphs.append(f"Reference scene: {scene}")
    positive_extra = _sentence(panel.get("positive_extra"), "panel.positive_extra")
    if positive_extra:
        paragraphs.append(f"Composition details: {positive_extra}")

    paragraphs.append(f"Camera and framing: {shot_phrase}.")
    paragraphs.append(f"Shot-specific framing default: {get_shot_default(selected_shot)}")
    paragraphs.append(
        "Direction priority: use the shot default as the starting composition. "
        "Explicit subject action and camera_motion override generic instructions "
        "to keep a crop or perspective unchanged; unrequested movement stays prohibited."
    )
    paragraphs.append(_camera_instruction(animation.get("camera_motion")))
    paragraphs.append(_timed_animation_instruction(animation))

    negative = _render_negative_prompt(animation)
    if negative:
        paragraphs.append(negative)
    paragraphs.append(_COMMON_TEMPORAL_SAFEGUARDS)

    retry = _retry_suffix(attempt)
    if retry:
        paragraphs.append(retry)

    if _native_audio_enabled(script, animation):
        soundscape = _optional_text(animation.get("audio_prompt"), "animation.audio_prompt")
        paragraphs.append(
            "overall_soundscape:\n"
            + (soundscape if soundscape else "No specific diegetic soundscape; keep audio natural and restrained.")
        )
        paragraphs.append("non_diegetic_music:\nN/A")

    return "\n\n".join(paragraph for paragraph in paragraphs if paragraph)


# Descriptive aliases keep the pure compiler easy to discover without
# maintaining multiple implementations or subtly different prompt formats.
compile_minimax_h3_prompt = compile_movie_prompt
compile_animation_prompt = compile_movie_prompt
compile_prompt = compile_movie_prompt
build_prompt = compile_movie_prompt
build_movie_prompt = compile_movie_prompt


__all__ = [
    "build_prompt",
    "build_movie_prompt",
    "compile_animation_prompt",
    "compile_minimax_h3_prompt",
    "compile_movie_prompt",
    "compile_prompt",
]
