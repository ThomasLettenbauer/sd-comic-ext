"""Page-level sequential inlay assembly for the comic movie workflow.

The ordinary movie assembler creates one full-frame shot per animated panel.
This module adds the second presentation pass used by the comic viewer:

* one full-resolution comic page remains on screen for the page's panel
  timeline;
* panel clips start in script order, one at a time;
* each started clip loops visually until the page changes;
* only the first, time-scaled pass contributes audio, so later visual loops
  are silent;
* lettering and panel borders are rendered above the moving inlays.

The compositor is deliberately separate from :mod:`comic.movie.assembler` so
the established 1920x1080 panel movie remains an unchanged deliverable.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any

from PIL import Image, ImageDraw, ImageStat

from comic.assembler import (
    SCRIPT_BG,
    SCRIPT_PAGE_MARGIN,
    SCRIPT_PAGE_WIDTH,
    SCRIPT_PANEL_GAP,
    compute_layout,
    fit_image_to_slot,
    render_panel_lettering,
)

from .render_plan import find_clean_panel_image
from .schema import normalize_animation_config, normalize_movie_config


DEFAULT_PAGE_INLAY_OUTPUT = "movie_page_inlaid.mp4"
DEFAULT_PAGE_LAYERS_DIR = "page_inlay_layers"
DEFAULT_PAGE_SEGMENTS_DIR = "page_inlay_segments"
DEFAULT_PAGE_FPS = 24
DEFAULT_BORDER_INSET = 2
DEFAULT_CRF = 18


class PageInlayError(RuntimeError):
    """Base error raised by page-level inlay planning or rendering."""


class PageInlayPlanError(PageInlayError, ValueError):
    """The page, panel, clip, or timing inputs cannot form a valid plan."""


class PageInlayToolError(PageInlayError):
    """FFmpeg or FFprobe could not execute a page-level operation."""


def _positive_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PageInlayPlanError(f"{name} must be a finite number greater than zero")
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise PageInlayPlanError(f"{name} must be finite and greater than zero")
    return result


def _positive_integer(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise PageInlayPlanError(f"{name} must be a positive integer")
    return value


def _path(value: Any, name: str) -> Path:
    if not isinstance(value, (str, os.PathLike)):
        raise TypeError(f"{name} must be a path-like value")
    result = Path(value)
    if not str(result):
        raise ValueError(f"{name} must not be empty")
    return result


def _number(value: int | float) -> str:
    return f"{float(value):.12g}"


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _jsonable(child) for key, child in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(child) for child in value]
    return value


def _script_tag(script: Mapping[str, Any]) -> str:
    title = script.get("title", "Untitled")
    return re.sub(r"[^\w]", "_", str(title))[:20]


def _atempo_chain(rate: float) -> list[str]:
    """Return atempo filters whose product is *rate*.

    FFmpeg accepts an ``atempo`` value between 0.5 and 2.0. Page timing
    scales are normally close to 1, but splitting extreme values keeps this
    utility valid for authored scripts outside the current target range.
    """

    if not math.isfinite(rate) or rate <= 0:
        raise PageInlayPlanError("audio tempo rate must be finite and greater than zero")
    factors: list[float] = []
    remaining = rate
    while remaining > 2.0:
        factors.append(2.0)
        remaining /= 2.0
    while remaining < 0.5:
        factors.append(0.5)
        remaining /= 0.5
    factors.append(remaining)
    return [f"atempo={_number(factor)}" for factor in factors]


def _concat_quote(path: Path) -> str:
    rendered = str(path).replace("\\", "/")
    return rendered.replace("'", "'\\''")


@dataclass(frozen=True, slots=True)
class PageInlayPanel:
    """One panel clip's page rectangle and sequential timeline window."""

    panel_id: str
    clip_path: Path
    box: tuple[int, int, int, int]
    offset_s: float
    duration_s: float
    duration_scale: float
    timeline_duration_s: float
    interpolation_factor: int

    @property
    def end_s(self) -> float:
        return self.offset_s + self.timeline_duration_s

    def as_dict(self) -> dict[str, Any]:
        return _jsonable(asdict(self))


@dataclass(frozen=True, slots=True)
class PageInlayPage:
    """One full comic page and the panel clips it contains."""

    page_number: int
    page_path: Path
    page_width: int
    page_height: int
    duration_s: float
    panels: tuple[PageInlayPanel, ...]
    clean_layer_path: Path
    lettering_layer_path: Path
    page_y: int

    def as_dict(self) -> dict[str, Any]:
        return _jsonable(asdict(self))


@dataclass(frozen=True, slots=True)
class PageInlayPlan:
    """Immutable plan for the complete page-level inlay movie."""

    pages: tuple[PageInlayPage, ...]
    panel_dir: Path
    clip_dir: Path
    output_dir: Path
    output_path: Path
    plan_path: Path
    canvas_width: int
    canvas_height: int
    fps: int
    native_audio: bool
    page_width: int
    page_margin: int
    panel_gap: int

    @property
    def duration_s(self) -> float:
        return sum(page.duration_s for page in self.pages)

    @property
    def panel_count(self) -> int:
        return sum(len(page.panels) for page in self.pages)

    def as_dict(self) -> dict[str, Any]:
        return _jsonable(asdict(self) | {
            "duration_s": self.duration_s,
            "panel_count": self.panel_count,
        })


@dataclass(frozen=True, slots=True)
class PageInlayResult:
    """Files and timing metadata emitted by :func:`assemble_page_inlays`."""

    output_path: Path
    plan_path: Path
    page_segments: tuple[Path, ...]
    concat_manifest: Path
    duration_s: float
    canvas_width: int
    canvas_height: int
    fps: int
    page_windows: dict[int, tuple[float, float]]

    def as_dict(self) -> dict[str, Any]:
        return _jsonable(asdict(self))


def _image_size(path: Path) -> tuple[int, int]:
    try:
        with Image.open(path) as image:
            return image.size
    except (OSError, ValueError) as exc:
        raise PageInlayPlanError(f"cannot read page image dimensions: {path}: {exc}") from exc


def _page_file(page_dir: Path, script: Mapping[str, Any], page_number: int) -> Path:
    path = page_dir / f"comic_{_script_tag(script)}_p{page_number:03d}.png"
    if not path.is_file():
        raise PageInlayPlanError(f"missing full comic page image: {path}")
    return path


def _clip_file(clip_dir: Path, panel_id: str) -> Path:
    for suffix in (".mp4", ".webm"):
        candidate = clip_dir / f"{panel_id}{suffix}"
        if candidate.is_file() and candidate.stat().st_size > 0:
            return candidate
    raise PageInlayPlanError(
        f"missing rendered movie clip for panel {panel_id!r} in {clip_dir}"
    )


def compile_page_inlay_plan(
    script: Mapping[str, Any],
    *,
    page_dir: str | os.PathLike[str],
    panel_dir: str | os.PathLike[str],
    clip_dir: str | os.PathLike[str],
    output_dir: str | os.PathLike[str],
    page_width: int = SCRIPT_PAGE_WIDTH,
    page_margin: int = SCRIPT_PAGE_MARGIN,
    panel_gap: int = SCRIPT_PANEL_GAP,
    fps: int | None = None,
) -> PageInlayPlan:
    """Compile page geometry and sequential timing without running FFmpeg.

    Geometry mirrors :func:`comic.assembler.assemble_scripted_page` exactly:
    panel images are cover-fitted into their classic-layout slots, while the
    generated lettering layer is composited above the animated clip.
    """

    if not isinstance(script, Mapping):
        raise TypeError("script must be an object/mapping")
    page_root = _path(page_dir, "page_dir")
    panel_root = _path(panel_dir, "panel_dir")
    clip_root = _path(clip_dir, "clip_dir")
    output_root = _path(output_dir, "output_dir")
    if not page_root.is_dir():
        raise PageInlayPlanError(f"page_dir is not a directory: {page_root}")
    if not panel_root.is_dir():
        raise PageInlayPlanError(f"panel_dir is not a directory: {panel_root}")
    if not clip_root.is_dir():
        raise PageInlayPlanError(f"clip_dir is not a directory: {clip_root}")

    movie = normalize_movie_config(script.get("movie"))
    resolved_fps = _positive_integer(movie["fps"] if fps is None else fps, "fps")
    resolved_page_width = _positive_integer(page_width, "page_width")
    resolved_margin = _positive_integer(page_margin, "page_margin")
    resolved_gap = _positive_integer(panel_gap, "panel_gap")

    pages_value = script.get("pages")
    if not isinstance(pages_value, Sequence) or isinstance(pages_value, (str, bytes)):
        raise PageInlayPlanError("script.pages must be a sequence")
    if not pages_value:
        raise PageInlayPlanError("script.pages must contain at least one page")

    layer_root = output_root / DEFAULT_PAGE_LAYERS_DIR
    pages: list[PageInlayPage] = []
    max_width = 0
    max_height = 0

    for page_number, page_value in enumerate(pages_value, start=1):
        if not isinstance(page_value, Mapping):
            raise PageInlayPlanError(f"page {page_number} must be an object/mapping")
        panels_value = page_value.get("panels")
        if not isinstance(panels_value, Sequence) or isinstance(panels_value, (str, bytes)):
            raise PageInlayPlanError(f"page {page_number}.panels must be a sequence")
        if not panels_value:
            raise PageInlayPlanError(f"page {page_number} has no panels")

        page_path = _page_file(page_root, script, page_number)
        actual_width, actual_height = _image_size(page_path)
        if actual_width != resolved_page_width:
            raise PageInlayPlanError(
                f"page {page_number} width is {actual_width}, expected {resolved_page_width}"
            )
        max_width = max(max_width, actual_width)
        max_height = max(max_height, actual_height)

        layout = str(page_value.get("layout", "two_row"))
        usable_width = resolved_page_width - resolved_margin * 2
        if usable_width <= 0:
            raise PageInlayPlanError("page margins leave no usable panel width")
        slots, content_height = compute_layout(
            layout, usable_width, resolved_gap, len(panels_value)
        )
        expected_height = content_height + resolved_margin * 2
        if actual_height != expected_height:
            raise PageInlayPlanError(
                f"page {page_number} height is {actual_height}, expected {expected_height} "
                f"for layout {layout!r}"
            )
        if len(slots) < len(panels_value):
            raise PageInlayPlanError(
                f"layout {layout!r} does not provide a slot for every panel on page {page_number}"
            )

        page_panels: list[PageInlayPanel] = []
        cursor = 0.0
        for panel_index, panel_value in enumerate(panels_value):
            if not isinstance(panel_value, Mapping):
                raise PageInlayPlanError(
                    f"page {page_number} panel {panel_index + 1} must be an object/mapping"
                )
            panel_id = panel_value.get("id")
            if not isinstance(panel_id, str) or not panel_id.strip():
                raise PageInlayPlanError(
                    f"page {page_number} panel {panel_index + 1} must have a nonempty id"
                )
            panel_id = panel_id.strip()
            animation = normalize_animation_config(panel_value.get("animation"), movie)
            if animation is None:
                continue
            try:
                clip_path = _clip_file(clip_root, panel_id)
            except OSError as exc:
                raise PageInlayPlanError(
                    f"cannot inspect clip for panel {panel_id!r}: {exc}"
                ) from exc
            sx, sy, sw, sh = slots[panel_index]
            duration_s = _positive_number(animation["duration_s"], f"{panel_id}.duration_s")
            duration_scale = _positive_number(
                animation["duration_scale"], f"{panel_id}.duration_scale"
            )
            timeline_duration = duration_s * duration_scale
            page_panels.append(
                PageInlayPanel(
                    panel_id=panel_id,
                    clip_path=clip_path,
                    box=(resolved_margin + sx, resolved_margin + sy, sw, sh),
                    offset_s=cursor,
                    duration_s=duration_s,
                    duration_scale=duration_scale,
                    timeline_duration_s=timeline_duration,
                    interpolation_factor=int(animation["interpolation_factor"]),
                )
            )
            cursor += timeline_duration

        if not page_panels:
            raise PageInlayPlanError(
                f"page {page_number} has no animated panels and cannot form an inlay shot"
            )

        pages.append(
            PageInlayPage(
                page_number=page_number,
                page_path=page_path,
                page_width=actual_width,
                page_height=actual_height,
                duration_s=cursor,
                panels=tuple(page_panels),
                clean_layer_path=layer_root / f"page_{page_number:03d}_clean.png",
                lettering_layer_path=layer_root / f"page_{page_number:03d}_lettering.png",
                page_y=0,
            )
        )

    # H.264 requires even dimensions for yuv420p. All target pages are
    # already even, but round up safely for future scripts.
    canvas_width = max_width + (max_width % 2)
    canvas_height = max_height + (max_height % 2)
    pages = [
        replace(page, page_y=(canvas_height - page.page_height) // 2)
        for page in pages
    ]
    plan_path = output_root / "page_inlay_plan.json"
    plan = PageInlayPlan(
        pages=tuple(pages),
        panel_dir=panel_root,
        clip_dir=clip_root,
        output_dir=output_root,
        output_path=output_root / DEFAULT_PAGE_INLAY_OUTPUT,
        plan_path=plan_path,
        canvas_width=canvas_width,
        canvas_height=canvas_height,
        fps=resolved_fps,
        native_audio=bool(movie["native_audio"]),
        page_width=resolved_page_width,
        page_margin=resolved_margin,
        panel_gap=resolved_gap,
    )
    return plan


def write_page_inlay_plan(plan: PageInlayPlan) -> Path:
    """Write the portable page-inlay timing/geometry plan."""

    if not isinstance(plan, PageInlayPlan):
        raise TypeError("plan must be a PageInlayPlan")
    plan.plan_path.parent.mkdir(parents=True, exist_ok=True)
    plan.plan_path.write_text(
        json.dumps(plan.as_dict(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return plan.plan_path


def _transparent_layer(panel: Mapping[str, Any], width: int, height: int) -> Image.Image:
    layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    render_panel_lettering(layer, dict(panel))
    return layer


def prepare_page_layers(
    script: Mapping[str, Any],
    plan: PageInlayPlan,
) -> dict[int, dict[str, Any]]:
    """Build clean page plates and transparent lettering layers with PIL."""

    if not isinstance(plan, PageInlayPlan):
        raise TypeError("plan must be a PageInlayPlan")
    pages_value = script.get("pages")
    if not isinstance(pages_value, Sequence) or isinstance(pages_value, (str, bytes)):
        raise PageInlayPlanError("script.pages must be a sequence")
    if len(pages_value) != len(plan.pages):
        raise PageInlayPlanError("script and page-inlay plan contain different page counts")

    reports: dict[int, dict[str, Any]] = {}
    for page, page_value in zip(plan.pages, pages_value):
        if not isinstance(page_value, Mapping):
            raise PageInlayPlanError(f"page {page.page_number} must be an object/mapping")
        panels_value = page_value.get("panels")
        if not isinstance(panels_value, Sequence) or isinstance(panels_value, (str, bytes)):
            raise PageInlayPlanError(f"page {page.page_number}.panels must be a sequence")

        clean = Image.new("RGBA", (page.page_width, page.page_height), SCRIPT_BG + (255,))
        lettering = Image.new("RGBA", (page.page_width, page.page_height), (0, 0, 0, 0))
        draw = ImageDraw.Draw(clean, "RGBA")
        slots, _ = compute_layout(
            str(page_value.get("layout", "two_row")),
            plan.page_width - plan.page_margin * 2,
            plan.panel_gap,
            len(panels_value),
        )
        if len(slots) < len(panels_value):
            raise PageInlayPlanError(
                f"page {page.page_number} layout has fewer slots than panels"
            )

        for panel_index, panel_value in enumerate(panels_value):
            if not isinstance(panel_value, Mapping):
                raise PageInlayPlanError(
                    f"page {page.page_number} panel {panel_index + 1} must be an object/mapping"
                )
            panel_id = str(panel_value.get("id", "")).strip()
            if not panel_id:
                raise PageInlayPlanError(
                    f"page {page.page_number} panel {panel_index + 1} has no id"
                )
            sx, sy, sw, sh = slots[panel_index]
            px, py = plan.page_margin + sx, plan.page_margin + sy
            source = find_clean_panel_image(plan.panel_dir, panel_id)
            with Image.open(source) as source_image:
                fitted = fit_image_to_slot(source_image, sw, sh)
            clean.paste(fitted, (px, py))
            draw.rectangle(
                [(px - 1, py - 1), (px + sw, py + sh)],
                outline=(255, 255, 255, 140),
                width=2,
            )
            lettering.alpha_composite(_transparent_layer(panel_value, sw, sh), (px, py))

        page.clean_layer_path.parent.mkdir(parents=True, exist_ok=True)
        clean.save(page.clean_layer_path, format="PNG", compress_level=1)
        lettering.save(page.lettering_layer_path, format="PNG", compress_level=1)

        # The rebuilt static page should match the already-delivered page
        # image. The metric is recorded for QA; it is not a hard failure
        # because older exports may have been produced by a different Pillow
        # version while retaining the same panel geometry.
        with Image.open(page.page_path) as original:
            reconstructed = Image.alpha_composite(clean, lettering).convert("RGB")
            original_rgb = original.convert("RGB")
            difference = ImageStat.Stat(
                ImageChops_difference(reconstructed, original_rgb)
            )
            mean_abs_error = sum(difference.mean) / len(difference.mean)
        reports[page.page_number] = {
            "page_path": page.page_path,
            "clean_layer_path": page.clean_layer_path,
            "lettering_layer_path": page.lettering_layer_path,
            "static_mean_abs_error": mean_abs_error,
        }

    write_page_inlay_plan(plan)
    return reports


def ImageChops_difference(left: Image.Image, right: Image.Image) -> Image.Image:
    """Small local wrapper keeping the PIL import surface explicit."""

    from PIL import ImageChops

    return ImageChops.difference(left, right)


def _probe_has_audio(path: Path, ffprobe_path: str) -> bool:
    command = [
        ffprobe_path,
        "-v",
        "error",
        "-select_streams",
        "a:0",
        "-show_entries",
        "stream=index",
        "-of",
        "csv=p=0",
        str(path),
    ]
    try:
        result = subprocess.run(command, check=True, capture_output=True, text=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        detail = getattr(exc, "stderr", "") or str(exc)
        raise PageInlayToolError(f"ffprobe could not inspect audio for {path}: {detail}") from exc
    return bool(result.stdout.strip())


def build_page_ffmpeg_command(
    page: PageInlayPage,
    *,
    ffmpeg_path: str | os.PathLike[str],
    ffprobe_path: str | os.PathLike[str],
    canvas_width: int,
    canvas_height: int,
    fps: int,
    native_audio: bool,
    border_inset: int = DEFAULT_BORDER_INSET,
    crf: int = DEFAULT_CRF,
) -> list[str]:
    """Build one page-segment FFmpeg command for inspection or execution."""

    canvas_width = _positive_integer(canvas_width, "canvas_width")
    canvas_height = _positive_integer(canvas_height, "canvas_height")
    fps = _positive_integer(fps, "fps")
    border_inset = max(0, int(border_inset))
    crf = max(0, int(crf))
    page_duration = _positive_number(page.duration_s, "page.duration_s")

    command: list[str] = [
        os.fspath(ffmpeg_path),
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-loop",
        "1",
        "-framerate",
        str(fps),
        "-i",
        str(page.clean_layer_path),
    ]
    for panel in page.panels:
        command.extend(["-stream_loop", "-1", "-i", str(panel.clip_path)])
    lettering_input = 1 + len(page.panels)
    command.extend(
        [
            "-loop",
            "1",
            "-framerate",
            str(fps),
            "-i",
            str(page.lettering_layer_path),
            "-f",
            "lavfi",
            "-i",
            "anullsrc=channel_layout=stereo:sample_rate=48000",
        ]
    )
    silent_input = lettering_input + 1

    filters: list[str] = [
        (
            f"[0:v]format=rgba,pad={canvas_width}:{canvas_height}:0:{page.page_y}:"
            f"color=0x0a0a0f,setsar=1,fps={fps},trim=duration={_number(page_duration)},"
            "setpts=PTS-STARTPTS[base]"
        )
    ]
    current = "base"
    audio_labels: list[str] = []
    for index, panel in enumerate(page.panels, start=1):
        x, y, width, height = panel.box
        inner_width = max(2, width - border_inset * 2)
        inner_height = max(2, height - border_inset * 2)
        inner_x = x + border_inset
        inner_y = page.page_y + y + border_inset
        video_label = f"ov{index}"
        filters.append(
            (
                f"[{index}:v]fps={fps},scale={inner_width}:{inner_height}:"
                "force_original_aspect_ratio=increase,"
                f"crop={inner_width}:{inner_height},setsar=1,"
                f"setpts=PTS*{_number(panel.duration_scale)}+{_number(panel.offset_s)}/TB"
                f"[{video_label}]"
            )
        )
        next_label = f"mix{index}"
        filters.append(
            (
                f"[{current}][{video_label}]overlay={inner_x}:{inner_y}:"
                "format=auto:eof_action=pass:repeatlast=0:"
                f"enable='between(t,{_number(panel.offset_s)},{_number(page_duration)})'"
                f"[{next_label}]"
            )
        )
        current = next_label

        if native_audio and _probe_has_audio(panel.clip_path, os.fspath(ffprobe_path)):
            audio_label = f"aud{index}"
            audio_filters = [
                f"atrim=duration={_number(panel.duration_s)}",
                "asetpts=PTS-STARTPTS",
                *_atempo_chain(1.0 / panel.duration_scale),
                "apad",
                f"atrim=duration={_number(panel.timeline_duration_s)}",
                "asetpts=PTS-STARTPTS",
                "aresample=48000",
                "aformat=channel_layouts=stereo",
                f"adelay={round(panel.offset_s * 1000)}|{round(panel.offset_s * 1000)}",
            ]
            filters.append(f"[{index}:a]" + ",".join(audio_filters) + f"[{audio_label}]")
            audio_labels.append(audio_label)

    filters.append(
        f"[{lettering_input}:v]format=rgba,setsar=1,fps={fps},trim=duration={_number(page_duration)},"
        "setpts=PTS-STARTPTS[letters]"
    )
    filters.append(
        f"[{current}][letters]overlay=0:{page.page_y}:format=auto:"
        "eof_action=pass:repeatlast=0:"
        f"enable='between(t,0,{_number(page_duration)})'[vout]"
    )

    silent_label = "silent"
    filters.append(
        f"[{silent_input}:a]atrim=duration={_number(page_duration)},"
        f"asetpts=PTS-STARTPTS[{silent_label}]"
    )
    all_audio = [*audio_labels, silent_label]
    if len(all_audio) == 1:
        filters.append(f"[{all_audio[0]}]aresample=48000,aformat=channel_layouts=stereo[aout]")
    else:
        joined = "".join(f"[{label}]" for label in all_audio)
        filters.append(
            f"{joined}amix=inputs={len(all_audio)}:duration=longest:"
            "dropout_transition=0:normalize=0,"
            f"atrim=duration={_number(page_duration)},asetpts=PTS-STARTPTS[aout]"
        )

    destination = page.clean_layer_path.parent.parent / DEFAULT_PAGE_SEGMENTS_DIR / (
        f"page_{page.page_number:03d}.mp4"
    )
    return command + [
        "-filter_complex",
        ";".join(filters),
        "-map",
        "[vout]",
        "-map",
        "[aout]",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        str(crf),
        "-pix_fmt",
        "yuv420p",
        "-r",
        str(fps),
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-ar",
        "48000",
        "-ac",
        "2",
        "-t",
        _number(page_duration),
        "-movflags",
        "+faststart",
        str(destination),
    ]


def _run(command: Sequence[str]) -> None:
    try:
        result = subprocess.run(command, check=True, capture_output=True, text=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        stderr = getattr(exc, "stderr", "") or str(exc)
        raise PageInlayToolError(
            f"movie tool failed: {' '.join(map(str, command))}\n{stderr.strip()}"
        ) from exc
    if result.returncode:
        raise PageInlayToolError(
            f"movie tool failed ({result.returncode}): {' '.join(map(str, command))}\n"
            f"{(result.stderr or '').strip()}"
        )


def _discover_tool(path: str | os.PathLike[str] | None, name: str) -> str:
    if path is not None:
        rendered = os.fspath(path)
        if not rendered:
            raise ValueError(f"{name} path must not be empty")
        return rendered
    found = shutil.which(name)
    if not found:
        raise PageInlayToolError(f"could not find {name}; pass an explicit path")
    return found


def assemble_page_inlays(
    script: Mapping[str, Any],
    plan: PageInlayPlan,
    *,
    ffmpeg_path: str | os.PathLike[str] | None = None,
    ffprobe_path: str | os.PathLike[str] | None = None,
    prepare_layers: bool = True,
    border_inset: int = DEFAULT_BORDER_INSET,
    crf: int = DEFAULT_CRF,
    keep_segments: bool = True,
) -> PageInlayResult:
    """Render page segments and concatenate them into the inlaid movie."""

    if not isinstance(plan, PageInlayPlan):
        raise TypeError("plan must be a PageInlayPlan")
    ffmpeg = _discover_tool(ffmpeg_path, "ffmpeg")
    ffprobe = _discover_tool(ffprobe_path, "ffprobe")
    plan.output_dir.mkdir(parents=True, exist_ok=True)
    if prepare_layers:
        prepare_page_layers(script, plan)
    else:
        for page in plan.pages:
            if not page.clean_layer_path.is_file() or not page.lettering_layer_path.is_file():
                raise PageInlayPlanError(
                    f"page layers are missing for page {page.page_number}; enable prepare_layers"
                )
    write_page_inlay_plan(plan)

    segment_root = plan.output_dir / DEFAULT_PAGE_SEGMENTS_DIR
    segment_root.mkdir(parents=True, exist_ok=True)
    segment_paths: list[Path] = []
    page_windows: dict[int, tuple[float, float]] = {}
    cursor = 0.0
    for page in plan.pages:
        command = build_page_ffmpeg_command(
            page,
            ffmpeg_path=ffmpeg,
            ffprobe_path=ffprobe,
            canvas_width=plan.canvas_width,
            canvas_height=plan.canvas_height,
            fps=plan.fps,
            native_audio=plan.native_audio,
            border_inset=border_inset,
            crf=crf,
        )
        segment_path = segment_root / f"page_{page.page_number:03d}.mp4"
        # The command builder derives the same path from the layer root. Keep
        # the assertion explicit so a future layout change cannot silently
        # write a segment somewhere else.
        if Path(command[-1]) != segment_path:
            raise PageInlayError(
                f"unexpected segment path for page {page.page_number}: {command[-1]}"
            )
        _run(command)
        segment_paths.append(segment_path)
        page_windows[page.page_number] = (cursor, cursor + page.duration_s)
        cursor += page.duration_s

    manifest = plan.output_dir / "page_inlay_concat.txt"
    manifest.write_text(
        "\n".join(f"file '{_concat_quote(path)}'" for path in segment_paths) + "\n",
        encoding="utf-8",
    )
    concat_command = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(manifest),
        "-map",
        "0:v:0",
        "-map",
        "0:a:0?",
        "-c",
        "copy",
        "-movflags",
        "+faststart",
        str(plan.output_path),
    ]
    _run(concat_command)

    report_path = plan.output_dir / "page_inlay_report.json"
    report_path.write_text(
        json.dumps(
            {
                "output_path": str(plan.output_path),
                "plan_path": str(plan.plan_path),
                "page_segments": [str(path) for path in segment_paths],
                "concat_manifest": str(manifest),
                "duration_s": cursor,
                "canvas_width": plan.canvas_width,
                "canvas_height": plan.canvas_height,
                "fps": plan.fps,
                "native_audio": plan.native_audio,
                "page_windows": page_windows,
                "behavior": {
                    "sequence": "script_order_within_each_page",
                    "visual_loop": "each_started_inlay_loops_until_page_transition",
                    "audio": "first_time_scaled_pass_only_then_silent",
                    "page_transition": "all_inlays_stop_and_next_page_resets_sequence",
                },
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    if not keep_segments:
        for segment in segment_paths:
            try:
                segment.unlink()
            except OSError:
                pass

    return PageInlayResult(
        output_path=plan.output_path,
        plan_path=plan.plan_path,
        page_segments=tuple(segment_paths),
        concat_manifest=manifest,
        duration_s=cursor,
        canvas_width=plan.canvas_width,
        canvas_height=plan.canvas_height,
        fps=plan.fps,
        page_windows=page_windows,
    )


__all__ = [
    "DEFAULT_PAGE_INLAY_OUTPUT",
    "DEFAULT_PAGE_LAYERS_DIR",
    "DEFAULT_PAGE_SEGMENTS_DIR",
    "DEFAULT_CRF",
    "PageInlayError",
    "PageInlayPage",
    "PageInlayPanel",
    "PageInlayPlan",
    "PageInlayPlanError",
    "PageInlayResult",
    "PageInlayToolError",
    "assemble_page_inlays",
    "build_page_ffmpeg_command",
    "compile_page_inlay_plan",
    "prepare_page_layers",
    "write_page_inlay_plan",
]
