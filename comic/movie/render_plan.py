"""Pure compilation of ordered movie render jobs.

The planner is deliberately the boundary between a portable comic script and
the machine-specific movie runner.  It reads panel images to determine their
aspect, compiles the already-normalized movie prompt, and derives the video
seed.  It does not contact a backend, create directories, or write render
artifacts.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import struct
from types import MappingProxyType
from typing import Any, TypeAlias

from comic.prompt_builder import infer_shot_type

from .prompt_builder import compile_movie_prompt
from .schema import normalize_animation_config, normalize_movie_config
from .seeds import derive_video_seed


VIDEO_SUFFIX = ".mp4"
"""Default suffix for a planned movie clip."""

DEFAULT_OUTPUT_SUBDIR = "movie"
"""Output subdirectory used when the caller does not provide one."""

SUPPORTED_IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp"})
"""Image formats that may be used as clean panel sources."""

LANDSCAPE_TARGET = (832, 480)
PORTRAIT_TARGET = (480, 832)
SQUARE_TARGET = (640, 640)

_LANDSCAPE_THRESHOLD = 1.15
_PORTRAIT_THRESHOLD = 0.87
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_CLEAN_VARIANT_RE = re.compile(r"(?:^|[_-])(bg|char|mask)(?:$|[_-])", re.IGNORECASE)


class RenderPlanError(ValueError):
    """Raised when a portable script cannot be turned into render jobs."""


class PanelImageError(RenderPlanError):
    """Raised for missing, ambiguous, or unreadable panel source images."""


@dataclass(frozen=True, slots=True)
class RenderJob:
    """Immutable, backend-neutral data for one animated panel.

    ``image_seed`` is the legacy still-panel seed (``-1`` is the extension's
    existing random-seed sentinel).  ``video_seed`` is the derived or explicit
    animation seed.  Paths are runtime values supplied to the planner and are
    never read from the JSON script.
    """

    panel_id: str
    source_image: Path
    resolved_shot: str
    compiled_prompt: str
    duration_s: int | float
    source_width: int
    source_height: int
    aspect_ratio: float
    aspect_ratio_label: str
    target_width: int
    target_height: int
    image_seed: int
    video_seed: int
    output_path: Path
    backend: str
    fps: int
    native_audio: bool
    seed_strategy: str
    attempt: int
    backend_settings: Mapping[str, Any]
    negative_prompt: str
    camera_motion: str | None
    audio_prompt: str | None
    duration_scale: int | float = 1
    interpolation_factor: int = 1
    # Runtime-only provenance lets the batch retry path preserve an explicit
    # animation seed and recompile the prompt for later attempts.  Both fields
    # are optional so callers constructing the pre-existing RenderJob shape
    # remain valid; they are intentionally omitted from serialized plan data.
    explicit_video_seed: int | None = None
    prompt_inputs: tuple[Mapping[str, Any], Mapping[str, Any], Mapping[str, Any], str] | None = field(
        default=None,
        repr=False,
        compare=False,
    )

    @property
    def source_path(self) -> Path:
        """Alias used by runners that call the reference image a source path."""

        return self.source_image

    @property
    def duration(self) -> int | float:
        """Short alias for the contract's ``duration_s`` field."""

        return self.duration_s

    @property
    def timeline_duration_s(self) -> float:
        """Final assembly duration after applying ``duration_scale``."""

        return float(self.duration_s) * float(self.duration_scale)

    @property
    def prompt(self) -> str:
        """Short alias for the backend-ready compiled prompt."""

        return self.compiled_prompt

    @property
    def target_dimensions(self) -> tuple[int, int]:
        return self.target_width, self.target_height

    @property
    def dimensions(self) -> tuple[int, int]:
        """Alias for the target width/height pair."""

        return self.target_dimensions

    @property
    def width(self) -> int:
        return self.target_width

    @property
    def height(self) -> int:
        return self.target_height

    @property
    def output_paths(self) -> Mapping[str, Path]:
        """Read-only named output paths for future runners.

        Planning currently has one artifact per panel, the video path.  The
        named mapping leaves room for a runner to add previews or metadata
        without changing the JSON contract.
        """

        return MappingProxyType({"video": self.output_path})

    @property
    def output_prefix(self) -> Path:
        """Path prefix corresponding to ``output_path`` without its suffix."""

        return self.output_path.with_suffix("")

    def as_dict(self) -> dict[str, Any]:
        """Return a plain dictionary view without exposing mutable settings."""

        return {
            "panel_id": self.panel_id,
            "source_image": self.source_image,
            "resolved_shot": self.resolved_shot,
            "compiled_prompt": self.compiled_prompt,
            "duration_s": self.duration_s,
            "duration_scale": self.duration_scale,
            "interpolation_factor": self.interpolation_factor,
            "timeline_duration_s": self.timeline_duration_s,
            "source_width": self.source_width,
            "source_height": self.source_height,
            "aspect_ratio": self.aspect_ratio,
            "aspect_ratio_label": self.aspect_ratio_label,
            "target_width": self.target_width,
            "target_height": self.target_height,
            "target_dimensions": self.target_dimensions,
            "image_seed": self.image_seed,
            "video_seed": self.video_seed,
            "output_path": self.output_path,
            "output_paths": dict(self.output_paths),
            "backend": self.backend,
            "fps": self.fps,
            "native_audio": self.native_audio,
            "seed_strategy": self.seed_strategy,
            "backend_settings": dict(self.backend_settings),
            "attempt": self.attempt,
            "negative_prompt": self.negative_prompt,
            "camera_motion": self.camera_motion,
            "audio_prompt": self.audio_prompt,
        }

    to_dict = as_dict

    def __getitem__(self, key: str) -> Any:
        """Allow plain-data consumers to access fields by name."""

        return self.as_dict()[key]


RenderPlan: TypeAlias = tuple[RenderJob, ...]


def _require_image_dimension(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value <= 0:
        raise ValueError(f"{name} must be greater than 0")
    return value


def _png_dimensions(path: Path) -> tuple[int, int] | None:
    with path.open("rb") as stream:
        header = stream.read(24)
    if len(header) < 24 or header[:8] != _PNG_SIGNATURE:
        return None
    width, height = struct.unpack(">II", header[16:24])
    if width <= 0 or height <= 0:
        raise ValueError("PNG has invalid dimensions")
    return width, height


def _jpeg_dimensions(path: Path) -> tuple[int, int] | None:
    """Read JPEG dimensions without requiring Pillow."""

    with path.open("rb") as stream:
        if stream.read(2) != b"\xff\xd8":
            return None
        while True:
            byte = stream.read(1)
            if not byte:
                return None
            if byte != b"\xff":
                continue
            marker = stream.read(1)
            while marker == b"\xff":
                marker = stream.read(1)
            if not marker:
                return None
            marker_value = marker[0]
            if marker_value in (0xD8, 0xD9):
                return None
            length_bytes = stream.read(2)
            if len(length_bytes) != 2:
                return None
            segment_length = struct.unpack(">H", length_bytes)[0]
            if segment_length < 2:
                return None
            # SOF markers (excluding the restart and differential markers)
            # contain precision, height, and width at this offset.
            is_sof = (
                0xC0 <= marker_value <= 0xC3
                or 0xC5 <= marker_value <= 0xC7
                or 0xC9 <= marker_value <= 0xCB
                or 0xCD <= marker_value <= 0xCF
            )
            if is_sof:
                frame = stream.read(5)
                if len(frame) != 5:
                    return None
                height, width = struct.unpack(">xHH", frame)
                if width <= 0 or height <= 0:
                    raise ValueError("JPEG has invalid dimensions")
                return width, height
            stream.seek(segment_length - 2, os.SEEK_CUR)


def read_image_dimensions(source: str | os.PathLike[str]) -> tuple[int, int]:
    """Read a source image's dimensions using stdlib parsers where possible.

    PNG and JPEG dimensions are parsed without importing optional libraries.
    Pillow is used as a fallback for WebP/BMP and any other supported format
    only when it is already installed in the runtime.
    """

    path = Path(source)
    if not path.is_file():
        raise PanelImageError(f"source image does not exist or is not a file: {path}")

    try:
        dimensions = _png_dimensions(path)
        if dimensions is not None:
            return dimensions
        dimensions = _jpeg_dimensions(path)
        if dimensions is not None:
            return dimensions
    except OSError as exc:
        raise PanelImageError(f"cannot read source image {path}: {exc}") from exc

    try:
        from PIL import Image  # type: ignore[import-not-found]
    except ImportError as exc:
        raise PanelImageError(
            f"cannot determine dimensions for {path}; install Pillow for {path.suffix} images"
        ) from exc

    try:
        with Image.open(path) as image:
            width, height = image.size
    except Exception as exc:  # Pillow uses several format-specific exceptions.
        raise PanelImageError(f"cannot read source image {path}: {exc}") from exc
    return _require_image_dimension(width, f"source image {path} width"), _require_image_dimension(
        height, f"source image {path} height"
    )


def target_dimensions(width: int | str | os.PathLike[str], height: int | None = None) -> tuple[int, int]:
    """Return MiniMax H3 target dimensions from source aspect.

    The three targets intentionally match the backend's practical landscape,
    portrait, and near-square sizes.  Passing a path reads its dimensions;
    passing two integers keeps this helper pure and easy to test.
    """

    if height is None:
        if isinstance(width, bool) or isinstance(width, int):
            raise TypeError("height is required when width is an integer")
        source_width, source_height = read_image_dimensions(width)
    else:
        source_width = _require_image_dimension(width, "width")
        source_height = _require_image_dimension(height, "height")

    ratio = source_width / source_height
    if ratio > _LANDSCAPE_THRESHOLD:
        return LANDSCAPE_TARGET
    if ratio < _PORTRAIT_THRESHOLD:
        return PORTRAIT_TARGET
    return SQUARE_TARGET


def aspect_target_dimensions(width: int, height: int) -> tuple[int, int]:
    """Descriptive alias for :func:`target_dimensions`."""

    return target_dimensions(width, height)


def _aspect_label(ratio: float) -> str:
    if ratio > _LANDSCAPE_THRESHOLD:
        return "16:9"
    if ratio < _PORTRAIT_THRESHOLD:
        return "9:16"
    return "1:1"


def _is_supported_image(path: Path) -> bool:
    return path.is_file() and path.suffix.casefold() in SUPPORTED_IMAGE_SUFFIXES


def _resolve_reuse_image(
    panel: Mapping[str, Any], panel_dir: Path
) -> Path | None:
    """Resolve an optional legacy ``panel['reuse']`` image path.

    A reuse path is an exact runtime path, never a pattern.  Absolute paths
    are accepted as-is when they name an existing supported regular image;
    relative paths are anchored to ``panel_dir`` and may not escape that
    directory.  The movie script is a mapping rather than a script-file
    object, so there is no implicit script-directory or current-working-
    directory fallback.

    ``None`` means that the panel has no reuse path and should use the normal
    panel-ID discovery.  Any supplied nonempty path that is missing, unsafe,
    unsupported, or not a regular file raises a clear validation error so the
    caller cannot silently choose a different image.
    """

    if "reuse" not in panel or panel["reuse"] is None:
        return None
    raw_path = panel["reuse"]
    if isinstance(raw_path, str) and not raw_path.strip():
        raise ValueError("reuse image path must not be empty or whitespace")
    if not isinstance(raw_path, (str, os.PathLike)):
        raise TypeError("reuse image path must be a string or path-like value")
    try:
        requested = Path(raw_path)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"reuse image path is invalid: {raw_path!r}") from exc

    if requested.is_absolute():
        candidate = requested
    else:
        candidate = panel_dir / requested
        try:
            panel_root = panel_dir.resolve()
            resolved_candidate = candidate.resolve()
            resolved_candidate.relative_to(panel_root)
        except (OSError, RuntimeError) as exc:
            raise ValueError(f"reuse image path cannot be resolved safely: {requested}") from exc
        except ValueError as exc:
            raise ValueError("relative reuse image path must remain under panel_dir") from exc

    if not candidate.is_file():
        raise ValueError(
            f"reuse image does not exist or is not a regular file: {candidate}"
        )
    if candidate.suffix.casefold() not in SUPPORTED_IMAGE_SUFFIXES:
        supported = ", ".join(sorted(SUPPORTED_IMAGE_SUFFIXES))
        raise ValueError(
            f"reuse image must use a supported image suffix ({supported}): {candidate}"
        )
    return candidate


def _is_clean_panel_stem(stem: str) -> bool:
    return _CLEAN_VARIANT_RE.search(stem) is None


def _matches_panel_stem(stem: str, panel_id: str) -> bool:
    stem = stem.casefold()
    panel_id = panel_id.casefold()
    # Generated panel names conventionally end in _<panel_id> (or are exactly
    # the id).  Requiring the suffix prevents p0101_backup from being mistaken
    # for the clean p0101 source.
    return stem == panel_id or stem.endswith(f"_{panel_id}") or stem.endswith(f"-{panel_id}")


def find_clean_panel_images(
    panel_dir: str | os.PathLike[str], panel_id: str
) -> tuple[Path, ...]:
    """Return all clean image candidates for *panel_id*, in stable order.

    The function does not select a candidate: callers must enforce exactly one
    match so stale copies or ambiguous variants cannot silently render.
    """

    directory = Path(panel_dir)
    if not directory.is_dir():
        return ()
    try:
        entries = sorted(directory.iterdir(), key=lambda path: path.name.casefold())
    except OSError:
        return ()
    return tuple(
        path
        for path in entries
        if _is_supported_image(path)
        and _is_clean_panel_stem(path.stem)
        and _matches_panel_stem(path.stem, panel_id)
    )


def find_clean_panel_image(
    panel_dir: str | os.PathLike[str], panel_id: str
) -> Path:
    """Return the only clean image for a panel or raise a clear error."""

    matches = find_clean_panel_images(panel_dir, panel_id)
    if not matches:
        raise PanelImageError(
            f"panel {panel_id!r}: missing clean panel image in {Path(panel_dir)}"
        )
    if len(matches) != 1:
        rendered = ", ".join(str(path) for path in matches)
        raise PanelImageError(
            f"panel {panel_id!r}: ambiguous clean panel images ({rendered})"
        )
    return matches[0]


# Short aliases make the image-locator API discoverable without duplicate logic.
locate_clean_panel_image = find_clean_panel_image
panel_image_path = find_clean_panel_image


def _iter_script_panels(script: Mapping[str, Any]):
    pages = script.get("pages", ())
    if pages is None:
        return
    if isinstance(pages, (str, bytes)) or not isinstance(pages, Iterable):
        raise TypeError("script.pages must be an iterable of page objects")
    for page_index, page in enumerate(pages):
        if not isinstance(page, Mapping):
            raise TypeError(f"script.pages[{page_index}] must be an object/mapping")
        panels = page.get("panels", ())
        if panels is None:
            continue
        if isinstance(panels, (str, bytes)) or not isinstance(panels, Iterable):
            raise TypeError(f"script.pages[{page_index}].panels must be an iterable")
        for panel_index, panel in enumerate(panels):
            if not isinstance(panel, Mapping):
                raise TypeError(
                    f"script.pages[{page_index}].panels[{panel_index}] must be an object/mapping"
                )
            yield page_index, panel_index, panel, page


def _panel_id(panel: Mapping[str, Any], page_index: int, panel_index: int) -> str:
    value = panel.get("id")
    if not isinstance(value, str):
        raise TypeError(
            f"panel at pages[{page_index}].panels[{panel_index}] id must be a string"
        )
    panel_id = value.strip()
    if not panel_id:
        raise ValueError(
            f"panel at pages[{page_index}].panels[{panel_index}] id must not be empty"
        )
    if "/" in panel_id or "\\" in panel_id or panel_id in {".", ".."}:
        raise ValueError(f"panel {panel_id!r} id cannot contain path separators")
    return panel_id


def _selected_ids(value: Iterable[str] | str | None) -> set[str] | None:
    if value is None:
        return None
    if isinstance(value, str):
        values: Iterable[Any] = value.split()
    else:
        if isinstance(value, (bytes, bytearray)):
            raise TypeError("selected_panel_ids must contain strings")
        try:
            values = iter(value)
        except TypeError as exc:
            raise TypeError("selected_panel_ids must be an iterable of strings") from exc
    selected: set[str] = set()
    for item in values:
        if not isinstance(item, str):
            raise TypeError("selected_panel_ids must contain strings")
        text = item.strip()
        if not text:
            raise ValueError("selected_panel_ids cannot contain empty IDs")
        selected.add(text)
    return selected


def _attempt_value(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError("attempt must be a nonnegative integer")
    if value < 0:
        raise ValueError("attempt must be nonnegative")
    return value


def _resolve_shot(panel: Mapping[str, Any], panel_id: str) -> str:
    value = panel.get("shot")
    if value is None or (isinstance(value, str) and not value.strip()):
        scene = panel.get("scene", "")
        positive_extra = panel.get("positive_extra", "")
        no_character = panel.get("no_character", False)
        if not isinstance(scene, str):
            raise TypeError(f"panel {panel_id!r} scene must be a string when resolving shot")
        if not isinstance(positive_extra, str):
            raise TypeError(
                f"panel {panel_id!r} positive_extra must be a string when resolving shot"
            )
        return infer_shot_type(scene, positive_extra, no_character is True)
    if not isinstance(value, str):
        raise TypeError(f"panel {panel_id!r} shot must be a string")
    return value.strip()


def _image_seed(panel: Mapping[str, Any], panel_id: str) -> int:
    # ``seed`` is the existing still-panel seed.  ``image_seed`` is accepted
    # as a runtime-friendly alias but is not written into or required by the
    # movie script contract.
    value = panel.get("seed", panel.get("image_seed", -1))
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"panel {panel_id!r} image seed must be an integer")
    return value


def _aggregate_image_errors(errors: list[str]) -> PanelImageError:
    panel_names = ", ".join(re.findall(r"panel '([^']+)'", " ".join(errors)))
    heading = "Unable to resolve clean panel images"
    if panel_names:
        heading += f" for: {panel_names}"
    return PanelImageError(heading + "\n" + "\n".join(f"- {error}" for error in errors))


def compile_render_plan(
    script: Mapping[str, Any],
    panel_dir: str | os.PathLike[str] | None = None,
    output_dir: str | os.PathLike[str] | None = None,
    selected_panel_ids: Iterable[str] | str | None = None,
    attempt: int = 0,
    *,
    panel_directory: str | os.PathLike[str] | None = None,
    only_panel_ids: Iterable[str] | str | None = None,
) -> RenderPlan:
    """Compile an ordered, immutable render plan without generating anything.

    ``panel_dir`` and ``output_dir`` are runtime inputs; no path is read from
    the script.  Only panels with a present animation object become jobs, and
    script order is retained after optional selection filtering.  A source
    directory must contain exactly one clean image for every selected animated
    panel without a legacy ``reuse`` path; all missing/ambiguous/invalid image
    errors are reported together.  A legacy ``panel['reuse']`` path is an
    exact runtime image path: absolute paths are allowed, while relative
    paths are resolved only against ``panel_dir`` because this mapping does
    not carry a script-file directory.  Invalid reuse paths never fall back to
    panel-ID discovery.

    ``panel_directory`` and ``only_panel_ids`` are descriptive keyword aliases
    for callers that prefer those names.  They cannot be supplied alongside
    their shorter counterparts.
    """

    if not isinstance(script, Mapping):
        raise TypeError("script must be an object/mapping")
    if panel_dir is not None and panel_directory is not None:
        raise ValueError("pass only one of panel_dir or panel_directory")
    if selected_panel_ids is not None and only_panel_ids is not None:
        raise ValueError("pass only one of selected_panel_ids or only_panel_ids")

    chosen_dir_value = panel_dir if panel_dir is not None else panel_directory
    selected_value = (
        selected_panel_ids if selected_panel_ids is not None else only_panel_ids
    )
    selected = _selected_ids(selected_value)
    retry_attempt = _attempt_value(attempt)
    movie = normalize_movie_config(script.get("movie"))

    records: list[tuple[str, Mapping[str, Any], dict[str, Any]]] = []
    all_ids: list[str] = []
    seen_ids: set[str] = set()
    for page_index, panel_index, panel, _page in _iter_script_panels(script):
        raw_animation = panel.get("animation")
        # A legacy panel may omit an id because the existing parser does not
        # need it.  It can never become a movie job without an animation block.
        if raw_animation is None and (selected is None or "id" not in panel):
            continue
        panel_id = _panel_id(panel, page_index, panel_index)
        all_ids.append(panel_id)
        if panel_id in seen_ids:
            raise RenderPlanError(f"duplicate panel id {panel_id!r} in script")
        seen_ids.add(panel_id)
        if selected is not None and panel_id not in selected:
            continue
        if raw_animation is None:
            continue
        try:
            animation = normalize_animation_config(raw_animation, movie)
        except (TypeError, ValueError) as exc:
            raise RenderPlanError(f"panel {panel_id!r} animation is invalid: {exc}") from exc
        # ``raw_animation`` is non-None, so the normalizer must return an
        # object.  Keep the guard for custom Mapping implementations.
        if animation is None:
            continue
        records.append((panel_id, panel, animation))

    if selected is not None:
        unknown = sorted(selected - set(all_ids))
        if unknown:
            rendered = ", ".join(repr(panel_id) for panel_id in unknown)
            raise RenderPlanError(f"selected panel ID(s) not found in script: {rendered}")

    # A legacy script (or a script selecting only still panels) needs no image
    # directory at all and returns the immutable empty plan immediately.
    if not records:
        return ()

    if chosen_dir_value is None:
        raise TypeError("panel_dir is required when the script contains animated panels")
    if not isinstance(chosen_dir_value, (str, os.PathLike)):
        raise TypeError("panel_dir must be a path-like value")
    source_root = Path(chosen_dir_value)
    if output_dir is None:
        output_root = source_root / DEFAULT_OUTPUT_SUBDIR
    elif isinstance(output_dir, (str, os.PathLike)):
        output_root = Path(output_dir)
    else:
        raise TypeError("output_dir must be a path-like value")

    image_errors: list[str] = []
    sources: dict[str, Path] = {}
    for panel_id, panel, _animation in records:
        try:
            reuse_source = _resolve_reuse_image(panel, source_root)
        except (TypeError, ValueError) as exc:
            image_errors.append(f"panel {panel_id!r}: {exc}")
            continue
        if reuse_source is not None:
            sources[panel_id] = reuse_source
            continue

        matches = find_clean_panel_images(source_root, panel_id)
        if not matches:
            image_errors.append(
                f"panel {panel_id!r}: missing clean panel image in {source_root}"
            )
        elif len(matches) != 1:
            rendered = ", ".join(str(path) for path in matches)
            image_errors.append(
                f"panel {panel_id!r}: ambiguous clean panel images ({rendered})"
            )
        else:
            sources[panel_id] = matches[0]
    if image_errors:
        raise _aggregate_image_errors(image_errors)

    dimensions: dict[str, tuple[int, int]] = {}
    dimension_errors: list[str] = []
    for panel_id, source in sources.items():
        try:
            dimensions[panel_id] = read_image_dimensions(source)
        except (OSError, PanelImageError, ValueError) as exc:
            dimension_errors.append(f"panel {panel_id!r}: {exc}")
    if dimension_errors:
        raise _aggregate_image_errors(dimension_errors)

    backend = movie["backend"]
    jobs: list[RenderJob] = []
    backend_settings = MappingProxyType(dict(movie))
    for panel_id, panel, animation in records:
        try:
            source_width, source_height = dimensions[panel_id]
            ratio = source_width / source_height
            target_width, target_height = target_dimensions(source_width, source_height)
            resolved_shot = _resolve_shot(panel, panel_id)
            compiled_prompt = compile_movie_prompt(
                script,
                panel,
                animation,
                resolved_shot_type=resolved_shot,
                attempt=retry_attempt,
            )
            image_seed = _image_seed(panel, panel_id)
            video_seed = derive_video_seed(
                image_seed,
                panel_id,
                backend,
                retry_attempt,
                explicit_video_seed=animation.get("seed"),
            )
        except (TypeError, ValueError, KeyError) as exc:
            raise RenderPlanError(f"panel {panel_id!r} cannot be planned: {exc}") from exc

        jobs.append(
            RenderJob(
                panel_id=panel_id,
                source_image=sources[panel_id],
                resolved_shot=resolved_shot,
                compiled_prompt=compiled_prompt,
                duration_s=animation["duration_s"],
                source_width=source_width,
                source_height=source_height,
                aspect_ratio=ratio,
                aspect_ratio_label=_aspect_label(ratio),
                target_width=target_width,
                target_height=target_height,
                image_seed=image_seed,
                video_seed=video_seed,
                output_path=output_root / f"{panel_id}{VIDEO_SUFFIX}",
                backend=backend,
                fps=movie["fps"],
                native_audio=movie["native_audio"],
                seed_strategy=movie["seed_strategy"],
                attempt=retry_attempt,
                backend_settings=backend_settings,
                negative_prompt=animation["negative_prompt"],
                camera_motion=animation["camera_motion"],
                audio_prompt=animation["audio_prompt"],
                duration_scale=animation["duration_scale"],
                interpolation_factor=animation["interpolation_factor"],
                explicit_video_seed=animation.get("seed"),
                prompt_inputs=(
                    deepcopy(dict(script)),
                    deepcopy(dict(panel)),
                    deepcopy(dict(animation)),
                    resolved_shot,
                ),
            )
        )
    return tuple(jobs)


# Descriptive aliases preserve one implementation while accommodating callers
# that use "build" or "plan" for the same pure operation.
build_render_plan = compile_render_plan
plan_render_jobs = compile_render_plan
compile_movie_render_plan = compile_render_plan


def compile_chain_render_plan(
    script: Mapping[str, Any],
    panel_dir: str | os.PathLike[str] | None = None,
    output_dir: str | os.PathLike[str] | None = None,
    selected_panel_ids: Iterable[str] | str | None = None,
    attempt: int = 0,
    *,
    panel_directory: str | os.PathLike[str] | None = None,
    only_panel_ids: Iterable[str] | str | None = None,
) -> tuple[Any, ...]:
    """Compile one :class:`~comic.movie.chain.ChainPlan` per animated panel.

    This is the opt-in bridge between the established one-clip planner and
    the chain planner.  It retains all existing image/seed/prompt resolution,
    then expands only panels whose animation block requests chain stages (or
    whose duration exceeds the configured segment limit).  No backend or
    ffmpeg work is performed.  The local import keeps the legacy render-plan
    module acyclic and lets callers continue importing ``RenderJob`` alone.
    """

    jobs = compile_render_plan(
        script,
        panel_dir=panel_dir,
        output_dir=output_dir,
        selected_panel_ids=selected_panel_ids,
        attempt=attempt,
        panel_directory=panel_directory,
        only_panel_ids=only_panel_ids,
    )
    from .chain import build_chain_plan

    movie = script.get("movie") if isinstance(script, Mapping) else None
    return tuple(build_chain_plan(job, movie=movie) for job in jobs)


build_chain_render_plan = compile_chain_render_plan
plan_chain_render_jobs = compile_chain_render_plan


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    return value


def write_render_plan(
    plan: Iterable[RenderJob], destination: str | os.PathLike[str]
) -> Path:
    """Explicitly serialize a plan; compilation itself never writes files."""

    if not isinstance(destination, (str, os.PathLike)):
        raise TypeError("destination must be a path-like value")
    path = Path(destination)
    jobs = tuple(plan)
    if not all(isinstance(job, RenderJob) for job in jobs):
        raise TypeError("plan must contain RenderJob objects")
    payload = {"jobs": [_jsonable(job.as_dict()) for job in jobs]}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


__all__ = [
    "DEFAULT_OUTPUT_SUBDIR",
    "LANDSCAPE_TARGET",
    "PanelImageError",
    "PORTRAIT_TARGET",
    "RenderJob",
    "RenderPlan",
    "RenderPlanError",
    "SQUARE_TARGET",
    "SUPPORTED_IMAGE_SUFFIXES",
    "aspect_target_dimensions",
    "build_chain_render_plan",
    "build_render_plan",
    "compile_movie_render_plan",
    "compile_chain_render_plan",
    "compile_render_plan",
    "find_clean_panel_image",
    "find_clean_panel_images",
    "locate_clean_panel_image",
    "panel_image_path",
    "plan_chain_render_jobs",
    "plan_render_jobs",
    "read_image_dimensions",
    "target_dimensions",
    "write_render_plan",
]
