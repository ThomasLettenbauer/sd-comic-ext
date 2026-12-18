"""Pure helpers for producing portable Advanced SubStation Alpha subtitles.

The movie assembler owns video concatenation and subtitle burn-in.  This module
only turns ordered panel dictionaries and their timeline windows into ASS text
or an ASS file.  It deliberately has no ffmpeg, image, or UI dependency so the
subtitle content can be tested and inspected independently.
"""

from __future__ import annotations

from collections.abc import Mapping
import math
import os
from pathlib import Path
import textwrap
from typing import Any


PLAY_RES_X = 1920
PLAY_RES_Y = 1080
DEFAULT_INSET_SECONDS = 0.28
DEFAULT_CAPTION_WIDTH = 52
DEFAULT_DIALOGUE_WIDTH = 42
DEFAULT_CAPTION_FONT_SIZE = 30
DEFAULT_DIALOGUE_FONT_SIZE = 28

# These logical families are widely available through fontconfig and the
# standard DejaVu package.  libass can substitute a local sans/serif face when
# one is not installed, unlike machine-specific Windows-only family names.
DEFAULT_CAPTION_FONT = "DejaVu Serif"
DEFAULT_DIALOGUE_FONT = "DejaVu Sans"

_DEFAULT_CAPTION_ANCHOR = "top-center"
_DEFAULT_DIALOGUE_ANCHOR = "bottom-center"
_MISSING = object()

# ASS alignment numbers follow numpad positions: 1–3 bottom, 4–6 middle,
# 7–9 top.  Coordinates are intentionally kept inside the 1920x1080 frame.
ANCHOR_PLACEMENTS: dict[str, tuple[int, int, int]] = {
    "bottom-left": (1, 120, 1000),
    "bottom-center": (2, 960, 1000),
    "bottom-right": (3, 1800, 1000),
    "center-left": (4, 120, 540),
    "center": (5, 960, 540),
    "center-right": (6, 1800, 540),
    "top-left": (7, 120, 76),
    "top-center": (8, 960, 76),
    "top-right": (9, 1800, 76),
}
_ANCHOR_ALIASES = {
    "top": "top-center",
    "upper": "top-center",
    "upper-left": "top-left",
    "upper-right": "top-right",
    "middle": "center",
    "middle-left": "center-left",
    "middle-right": "center-right",
    "left": "center-left",
    "right": "center-right",
    "bottom": "bottom-center",
    "lower": "bottom-center",
    "lower-left": "bottom-left",
    "lower-right": "bottom-right",
}


def _text_value(value: Any) -> str:
    """Normalize legacy scalar/list lettering values to one text string."""

    if isinstance(value, list):
        return " ".join(str(item) for item in value if str(item).strip()).strip()
    return str(value).strip() if value else ""


def text_value(value: Any) -> str:
    """Public compatibility wrapper for legacy caption/dialogue normalization."""

    return _text_value(value)


def ass_time(seconds: float | int) -> str:
    """Format seconds as an ASS timestamp with centisecond precision."""

    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)):
        raise TypeError("seconds must be a finite number")
    if not math.isfinite(float(seconds)):
        raise ValueError("seconds must be finite")
    centiseconds = max(0, round(float(seconds) * 100))
    hours, remainder = divmod(centiseconds, 360000)
    minutes, remainder = divmod(remainder, 6000)
    secs, centiseconds = divmod(remainder, 100)
    return f"{hours}:{minutes:02d}:{secs:02d}.{centiseconds:02d}"


def _wrap_text(text: str, width: int) -> str:
    # Wrapping each explicit line separately keeps user-authored line breaks
    # while making ordinary long captions readable in the 1920x1080 canvas.
    paragraphs = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    lines: list[str] = []
    for paragraph in paragraphs:
        wrapped = textwrap.wrap(
            paragraph,
            width=width,
            break_long_words=False,
            break_on_hyphens=False,
        )
        lines.extend(wrapped or [""])
    return r"\N".join(lines)


def _safe_width(width: Any, default: int) -> int:
    if isinstance(width, bool) or not isinstance(width, (int, float)):
        return default
    if not math.isfinite(float(width)) or width <= 0:
        return default
    return max(1, round(float(width)))


def ass_escape(text: Any, width: int | float = DEFAULT_CAPTION_WIDTH) -> str:
    """Wrap and escape subtitle text for an ASS event.

    Newlines become ASS ``\\N`` line breaks and braces are escaped so input
    text cannot accidentally become an ASS override tag.  Lists retain the
    existing movie-script convention of joining non-empty items with spaces.
    """

    value = _text_value(text)
    wrapped = _wrap_text(value, _safe_width(width, DEFAULT_CAPTION_WIDTH))
    return wrapped.replace("{", r"\{").replace("}", r"\}")


def _safe_font_size(font_size: Any, default: int) -> int:
    if isinstance(font_size, bool) or not isinstance(font_size, (int, float)):
        return default
    if not math.isfinite(float(font_size)) or font_size <= 0:
        return default
    return max(1, round(float(font_size)))


def _safe_font_name(font_name: Any, default: str) -> str:
    if not isinstance(font_name, str) or not font_name.strip():
        return default
    # A font name is one comma-separated ASS field.  Do not allow a caller's
    # optional override to corrupt the style row or inject a newline.
    return " ".join(font_name.replace(",", " ").replace("\r", " ").replace("\n", " ").split())


def _anchor_name(anchor: Any, default: str = _DEFAULT_DIALOGUE_ANCHOR) -> str:
    if not isinstance(anchor, str):
        return default
    name = anchor.strip().lower()
    name = _ANCHOR_ALIASES.get(name, name)
    return name if name in ANCHOR_PLACEMENTS else default


def ass_placement(
    anchor: Any,
    font_size: Any,
    dialogue: bool = False,
) -> str:
    """Return ASS override tags for a legacy 9-grid anchor and font size."""

    if not isinstance(dialogue, bool):
        raise TypeError("dialogue must be a boolean")
    name = _anchor_name(anchor)
    alignment, x, y = ANCHOR_PLACEMENTS[name]
    default_size = DEFAULT_DIALOGUE_FONT_SIZE if dialogue else DEFAULT_CAPTION_FONT_SIZE
    base_size = _safe_font_size(font_size, default_size)
    scaled_size = max(34, round(base_size * (1.65 if dialogue else 1.55)))
    fade = r"\fad(140,220)" if dialogue else r"\fad(220,260)"
    return rf"{{\an{alignment}\pos({x},{y})\fs{scaled_size}{fade}}}"


def ass_header(
    *,
    play_res_x: int = PLAY_RES_X,
    play_res_y: int = PLAY_RES_Y,
    caption_font: str = DEFAULT_CAPTION_FONT,
    dialogue_font: str = DEFAULT_DIALOGUE_FONT,
) -> str:
    """Return a portable ASS header with caption and dialogue styles."""

    if isinstance(play_res_x, bool) or not isinstance(play_res_x, int) or play_res_x <= 0:
        raise ValueError("play_res_x must be a positive integer")
    if isinstance(play_res_y, bool) or not isinstance(play_res_y, int) or play_res_y <= 0:
        raise ValueError("play_res_y must be a positive integer")
    caption_font = _safe_font_name(caption_font, DEFAULT_CAPTION_FONT)
    dialogue_font = _safe_font_name(dialogue_font, DEFAULT_DIALOGUE_FONT)
    return (
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        f"PlayResX: {play_res_x}\n"
        f"PlayResY: {play_res_y}\n"
        "ScaledBorderAndShadow: yes\n"
        "WrapStyle: 2\n"
        "\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
        "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, "
        "ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Caption,{caption_font},46,&H00F2F5F8,&H000000FF,&HCC07101A,"
        "&H8803090F,0,-1,0,0,100,100,0.3,0,3,8,1,8,150,150,58,1\n"
        f"Style: Dialogue,{dialogue_font},50,&H00FFFFFF,&H000000FF,&HDD05080D,"
        "&H9803080C,0,-1,0,0,100,100,0,0,3,9,1,2,170,170,70,1\n"
        "\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, "
        "Effect, Text\n"
    )


# Useful for callers that only need the default header, while ass_header keeps
# custom resolutions/families available.
ASS_HEADER = ass_header()


def _panel_id(panel: Mapping[str, Any]) -> tuple[str, Any]:
    raw_id = panel.get("id", _MISSING)
    if raw_id is _MISSING:
        raw_id = panel.get("panel_id", _MISSING)
    if raw_id is _MISSING or raw_id is None or not str(raw_id).strip():
        raise KeyError("panel is missing an id")
    return str(raw_id), raw_id


def _number(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field} must be a finite number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{field} must be finite")
    return number


def _window(
    panel_id: str,
    raw_id: Any,
    shot_windows: Mapping[Any, Any],
) -> tuple[float, float]:
    try:
        values = shot_windows[panel_id]
    except (KeyError, TypeError):
        try:
            values = shot_windows[raw_id]
        except (KeyError, TypeError):
            raise KeyError(f"missing subtitle timing window for panel {panel_id!r}") from None
    if isinstance(values, (str, bytes)):
        raise ValueError(f"subtitle timing window for panel {panel_id!r} must be (start, end)")
    try:
        start, end = values
    except (TypeError, ValueError):
        raise ValueError(
            f"subtitle timing window for panel {panel_id!r} must be (start, end)"
        ) from None
    start = _number(start, f"{panel_id}.start_seconds")
    end = _number(end, f"{panel_id}.end_seconds")
    if start < 0:
        raise ValueError(f"subtitle start for panel {panel_id!r} must be nonnegative")
    if end <= start:
        raise ValueError(f"subtitle end for panel {panel_id!r} must be after its start")
    return start, end


def _inset_window(start: float, end: float, inset_seconds: Any) -> tuple[float, float]:
    inset = _number(inset_seconds, "inset_seconds")
    if inset < 0:
        raise ValueError("inset_seconds must be nonnegative")
    duration = end - start
    # Keep the event wholly inside even for unusually short clips.  Normal
    # movie clips retain the requested 0.28-second head/tail breathing room.
    inset = min(inset, duration / 2)
    event_start = start + inset
    event_end = end - inset
    if event_end <= event_start:
        return start, end
    return event_start, event_end


def _event(
    *,
    start: float,
    end: float,
    style: str,
    text: Any,
    anchor: Any,
    width: Any,
    font_size: Any,
    dialogue: bool,
) -> str:
    return (
        "Dialogue: 0,"
        f"{ass_time(start)},{ass_time(end)},{style},,0,0,0,,"
        f"{ass_placement(anchor, font_size, dialogue=dialogue)}"
        f"{ass_escape(text, _safe_width(width, DEFAULT_DIALOGUE_WIDTH if dialogue else DEFAULT_CAPTION_WIDTH))}"
    )


def build_ass_text(
    panels: list[Mapping[str, Any]] | tuple[Mapping[str, Any], ...],
    shot_windows: Mapping[Any, Any],
    *,
    inset_seconds: float = DEFAULT_INSET_SECONDS,
    play_res_x: int = PLAY_RES_X,
    play_res_y: int = PLAY_RES_Y,
    caption_font: str = DEFAULT_CAPTION_FONT,
    dialogue_font: str = DEFAULT_DIALOGUE_FONT,
) -> str:
    """Build complete ASS text from ordered panels and clip windows.

    Panels are emitted in the exact order supplied.  Within one panel a
    caption event is emitted before its dialogue event.  Every event uses the
    panel's own window and is inset from both clip edges when the clip permits.
    """

    if not isinstance(panels, (list, tuple)):
        raise TypeError("panels must be an ordered list or tuple of mappings")
    if not isinstance(shot_windows, Mapping):
        raise TypeError("shot_windows must be a mapping")
    # Validate once up front so an invalid inset fails even when no panel has
    # text, and so file generation never produces a partially valid artifact.
    _number(inset_seconds, "inset_seconds")
    if float(inset_seconds) < 0:
        raise ValueError("inset_seconds must be nonnegative")

    events: list[str] = []
    for panel in panels:
        if not isinstance(panel, Mapping):
            raise TypeError("each panel must be a mapping")
        panel_id, raw_id = _panel_id(panel)
        start, end = _window(panel_id, raw_id, shot_windows)
        event_start, event_end = _inset_window(start, end, inset_seconds)

        caption = _text_value(panel.get("caption"))
        if caption:
            events.append(
                _event(
                    start=event_start,
                    end=event_end,
                    style="Caption",
                    text=caption,
                    anchor=panel.get("caption_anchor") or _DEFAULT_CAPTION_ANCHOR,
                    width=panel.get("caption_width") or DEFAULT_CAPTION_WIDTH,
                    font_size=panel.get("caption_font_size") or DEFAULT_CAPTION_FONT_SIZE,
                    dialogue=False,
                )
            )

        dialogue = _text_value(panel.get("dialogue"))
        if dialogue:
            events.append(
                _event(
                    start=event_start,
                    end=event_end,
                    style="Dialogue",
                    text=dialogue,
                    anchor=panel.get("dialogue_anchor") or _DEFAULT_DIALOGUE_ANCHOR,
                    width=panel.get("dialogue_width") or DEFAULT_DIALOGUE_WIDTH,
                    font_size=panel.get("dialogue_font_size") or DEFAULT_DIALOGUE_FONT_SIZE,
                    dialogue=True,
                )
            )

    header = ass_header(
        play_res_x=play_res_x,
        play_res_y=play_res_y,
        caption_font=caption_font,
        dialogue_font=dialogue_font,
    )
    return header + "\n".join(events) + "\n"


# Short aliases make the pure component easy to discover and retain the name
# used by the existing assembly prototype.
build_ass = build_ass_text
render_ass = build_ass_text
ass_text = build_ass_text
subtitle_text = build_ass_text
generate_ass = build_ass_text


def write_ass(
    panels: list[Mapping[str, Any]] | tuple[Mapping[str, Any], ...],
    shot_windows: Mapping[Any, Any],
    destination: os.PathLike[str] | str,
    *,
    encoding: str = "utf-8-sig",
    **kwargs: Any,
) -> Path:
    """Write complete ASS content to ``destination`` and return its path."""

    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(build_ass_text(panels, shot_windows, **kwargs), encoding=encoding)
    return path


write_ass_file = write_ass
save_ass = write_ass


__all__ = [
    "ANCHOR_PLACEMENTS",
    "ASS_HEADER",
    "DEFAULT_CAPTION_FONT",
    "DEFAULT_CAPTION_FONT_SIZE",
    "DEFAULT_CAPTION_WIDTH",
    "DEFAULT_DIALOGUE_FONT",
    "DEFAULT_DIALOGUE_FONT_SIZE",
    "DEFAULT_DIALOGUE_WIDTH",
    "DEFAULT_INSET_SECONDS",
    "PLAY_RES_X",
    "PLAY_RES_Y",
    "ass_escape",
    "ass_header",
    "ass_placement",
    "ass_text",
    "ass_time",
    "build_ass",
    "build_ass_text",
    "generate_ass",
    "render_ass",
    "save_ass",
    "subtitle_text",
    "text_value",
    "write_ass",
    "write_ass_file",
]
