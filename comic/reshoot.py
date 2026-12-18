"""Durable, source-preserving configuration for comic panel reshoots.

This module preserves review/configuration evidence and can submit explicit,
isolated candidate-generation rounds. It never replaces canonical panel images
or assembles pages. A config is one JSON document for one comic; source scripts,
manifests, PNGs, and the fixed comic export are captured as read-only
evidence when the document is initialized.

The public functions are deliberately small so a Gradio review helper, a CLI,
and an LLM editor can share the same persistence rules::

    initialize_config(repo_root, script_path, panel_dir, fixed_comic_dir,
                      config_path)
    load_config(path)
    effective_prompt(panel)
    validate_config(config, check_sources=False)
    save_panel_updates(config_path, updates, expected_panel_revisions,
                       actor="ui")

Panel revisions provide optimistic concurrency at panel granularity.  The
config revision is a document-level audit counter, while immutable source
evidence lives below ``source`` and is never writable through the update API.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import stat
import tempfile
from collections.abc import Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

try:  # Pillow is already a project dependency, but keep import errors clear.
    from PIL import Image
except Exception:  # pragma: no cover - exercised only in minimal environments
    Image = None  # type: ignore[assignment]


SCHEMA_VERSION = 1
VALID_STATUSES = ("unreviewed", "keep", "reshoot", "needs_detail")
VALID_PRIORITIES = ("low", "medium", "high", "critical")
UPDATE_FIELDS = frozenset(
    {
        "user_notes",
        "qa_notes",
        "issues",
        "priority",
        "selected_for_reshoot",
        "status",
        "prompt_text",
        "llm_notes",
        "mark_prompt_reviewed",
    }
)
_REQUIRED_PANEL_SOURCE = (
    "image_path",
    "image_sha256",
    "original_prompt",
    "workflow",
    "settings",
)
_REQUIRED_PANEL_INTENTION = (
    "scene",
    "shot",
    "character",
    "characters",
    "caption",
    "dialogue",
    "first_frame_action",
    "source_page",
    "source_panel_index",
)
_PANEL_FILE_SUFFIX = re.compile(r"(?:^|[_-])(?P<panel_id>[^/\\]+)$")
_PAGE_FILE_SUFFIX = re.compile(r"(?:^|_)p(?P<page>\d+)\.png$", re.IGNORECASE)


class ReshootConfigError(ValueError):
    """Base error for malformed, unsafe, or conflicting config operations."""


class ConfigValidationError(ReshootConfigError):
    """Raised when initialization or persistence would create an invalid config."""

    def __init__(self, errors: list[str] | tuple[str, ...]):
        self.errors = list(errors)
        super().__init__("; ".join(self.errors) or "invalid reshoot config")


class RevisionConflictError(ReshootConfigError):
    """Raised when a panel changed after a caller's expected revision."""

    def __init__(self, conflicts: Mapping[str, Any]):
        self.conflicts = dict(conflicts)
        details = ", ".join(
            f"{panel_id} expected {values.get('expected')} but is "
            f"{values.get('current')}"
            for panel_id, values in self.conflicts.items()
        )
        super().__init__(f"panel revision conflict: {details}")


def hash_file(path: str | os.PathLike[str]) -> str:
    """Return a streaming SHA-256 digest for *path*."""

    value = Path(path)
    digest = hashlib.sha256()
    with value.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_json(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _json_hash(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value)).hexdigest()


def _deepcopy(value: Any) -> Any:
    return copy.deepcopy(value)


def _as_path(value: str | os.PathLike[str], *, base: Path | None = None) -> Path:
    try:
        path = Path(value)
    except (TypeError, ValueError, OSError) as exc:
        raise ReshootConfigError(f"invalid path {value!r}: {exc}") from exc
    if base is not None and not path.is_absolute():
        path = base / path
    try:
        return path.resolve(strict=False)
    except (OSError, RuntimeError) as exc:
        raise ReshootConfigError(f"could not resolve path {value!r}: {exc}") from exc


def _lexical_path(value: str | os.PathLike[str], *, base: Path | None = None) -> Path:
    """Return an absolute normalized path without resolving reparse targets."""
    path = Path(value)
    if base is not None and not path.is_absolute():
        path = base / path
    return Path(os.path.abspath(os.path.normpath(os.fspath(path))))


def _is_reparse_point(path: Path) -> bool:
    if path.is_symlink():
        return True
    try:
        attributes = getattr(os.lstat(path), "st_file_attributes", 0)
    except OSError:
        return False
    flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
    return bool(flag and attributes & flag)


def _reject_reparse_components(path: Path, *, label: str) -> None:
    """Reject existing symlink/junction components before canonical resolution."""
    current = _lexical_path(path)
    while True:
        if os.path.lexists(current) and _is_reparse_point(current):
            raise ReshootConfigError(f"{label} contains a symlink/reparse component: {current}")
        if current.parent == current:
            break
        current = current.parent


def _within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def _relative(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return str(path)


def resolve_config_path(config: Mapping[str, Any], value: str | os.PathLike[str]) -> Path:
    """Resolve a config path against its declared repository root.

    Paths in generated configs are absolute for convenient local UI serving,
    and each relevant record also contains a ``*_relative`` alias.  This
    helper is useful to callers that receive a hand-authored relative config.
    """

    source = config.get("source") if isinstance(config, Mapping) else None
    root_value = source.get("repo_root") if isinstance(source, Mapping) else None
    root = _as_path(root_value or Path.cwd())
    return _as_path(value, base=root)


def _valid_panel_id(value: Any) -> bool:
    if not isinstance(value, str) or not value.strip():
        return False
    if value in {".", ".."} or "/" in value or "\\" in value:
        return False
    return True


def _panel_filename_matches(panel_id: str, path: Path) -> bool:
    stem = path.stem
    return stem == panel_id or stem.endswith("_" + panel_id) or stem.endswith("-" + panel_id)


def _load_json(path: Path, label: str) -> Any:
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except FileNotFoundError as exc:
        raise ReshootConfigError(f"{label} does not exist: {path}") from exc
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ReshootConfigError(f"could not read {label} {path}: {exc}") from exc


def _manifest_records(value: Any) -> list[dict[str, Any]]:
    """Normalize the supported prompt manifest containers without mutating it."""

    if isinstance(value, list):
        records = value
    elif isinstance(value, Mapping):
        records_value: Any = None
        for key in ("records", "panels", "items"):
            if key in value:
                records_value = value[key]
                break
        if records_value is None and value and all(
            isinstance(item, Mapping) for item in value.values()
        ):
            records_value = [dict(item, panel_id=key) if "panel_id" not in item else item
                             for key, item in value.items()]
        records = records_value if records_value is not None else []
    else:
        raise ReshootConfigError("prompt manifest must be a list or mapping")
    if not isinstance(records, list):
        raise ReshootConfigError("prompt manifest records must be a list")
    normalized: list[dict[str, Any]] = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise ReshootConfigError(f"prompt manifest record {index} is not an object")
        normalized.append(dict(record))
    return normalized


def _script_panels(script: Mapping[str, Any]) -> list[tuple[int, int, dict[str, Any], dict[str, Any]]]:
    pages = script.get("pages")
    if not isinstance(pages, list):
        raise ReshootConfigError("script.pages must be a list")
    result: list[tuple[int, int, dict[str, Any], dict[str, Any]]] = []
    for page_number, page in enumerate(pages, 1):
        if not isinstance(page, Mapping):
            raise ReshootConfigError(f"script page {page_number} is not an object")
        panels = page.get("panels")
        if not isinstance(panels, list):
            raise ReshootConfigError(f"script page {page_number}.panels must be a list")
        for panel_number, panel in enumerate(panels, 1):
            if not isinstance(panel, Mapping):
                raise ReshootConfigError(
                    f"script page {page_number} panel {panel_number} is not an object"
                )
            result.append((page_number, panel_number, dict(panel), dict(page)))
    return result


def _resolve_manifest_output(
    record: Mapping[str, Any], panel_dir: Path, repo_root: Path
) -> Path:
    raw = record.get("output")
    if not isinstance(raw, str) or not raw:
        raise ReshootConfigError(
            f"manifest record {record.get('panel_id')!r} has no output path"
        )
    try:
        candidate = Path(raw)
    except (TypeError, ValueError, OSError) as exc:
        raise ReshootConfigError(f"invalid output path {raw!r}: {exc}") from exc
    lexical = (
        [_lexical_path(candidate)]
        if candidate.is_absolute()
        else [_lexical_path(candidate, base=panel_dir), _lexical_path(candidate, base=repo_root)]
    )
    for item in lexical:
        _reject_reparse_components(
            item, label=f"manifest output for {record.get('panel_id')!r}"
        )
    if candidate.is_absolute():
        return _as_path(lexical[0])
    possible = [_as_path(item) for item in lexical]
    existing = []
    for item in possible:
        if item.exists() and item not in existing:
            existing.append(item)
    if len(existing) > 1:
        raise ReshootConfigError(
            f"manifest output path {raw!r} resolves ambiguously to {existing}"
        )
    return existing[0] if existing else possible[0]


def _read_png_evidence(path: Path) -> dict[str, Any]:
    """Read dimensions and ComfyUI prompt metadata without writing the PNG."""

    if Image is None:
        return {
            "size": None,
            "png_info_keys": [],
            "workflow": None,
            "workflow_raw": None,
            "embedded_prompts": [],
            "samplers": [],
            "loaders": [],
        }
    try:
        with Image.open(path) as image:
            size = [int(image.width), int(image.height)]
            info = dict(image.info)
    except Exception as exc:
        raise ReshootConfigError(f"cannot decode source PNG {path}: {exc}") from exc

    raw_value = info.get("prompt")
    raw: str | None
    if isinstance(raw_value, bytes):
        try:
            raw = raw_value.decode("utf-8")
        except UnicodeDecodeError:
            raw = None
    elif isinstance(raw_value, str):
        raw = raw_value
    else:
        raw = None

    workflow: Any = None
    if isinstance(raw_value, Mapping):
        workflow = _deepcopy(raw_value)
    elif raw:
        try:
            parsed = json.loads(raw)
        except (TypeError, ValueError, json.JSONDecodeError):
            parsed = None
        if isinstance(parsed, Mapping):
            workflow = parsed

    embedded_prompts: list[str] = []
    samplers: list[dict[str, Any]] = []
    loaders: list[dict[str, Any]] = []
    if isinstance(workflow, Mapping):
        for node in workflow.values():
            if not isinstance(node, Mapping):
                continue
            class_type = node.get("class_type")
            inputs = node.get("inputs")
            if not isinstance(inputs, Mapping):
                continue
            if class_type == "CLIPTextEncode" and isinstance(inputs.get("text"), str):
                embedded_prompts.append(inputs["text"])
            elif class_type == "KSampler":
                samplers.append(_deepcopy(dict(inputs)))
            elif class_type in {
                "UNETLoader",
                "CheckpointLoaderSimple",
                "CLIPLoader",
                "VAELoader",
            }:
                loaders.append({"class_type": class_type, "inputs": _deepcopy(dict(inputs))})

    return {
        "size": size,
        "png_info_keys": sorted(str(key) for key in info),
        "workflow": _deepcopy(dict(workflow)) if isinstance(workflow, Mapping) else None,
        "workflow_raw": raw if workflow is None and raw else None,
        "embedded_prompts": embedded_prompts,
        "samplers": samplers,
        "loaders": loaders,
    }


def _settings_from_evidence(
    record: Mapping[str, Any], evidence: Mapping[str, Any]
) -> dict[str, Any]:
    """Capture direct and nested generation settings from manifest and graph."""

    samplers = evidence.get("samplers")
    sampler = samplers[0] if isinstance(samplers, list) and samplers else {}
    if not isinstance(sampler, Mapping):
        sampler = {}

    width: Any = None
    height: Any = None
    workflow = evidence.get("workflow")
    if isinstance(workflow, Mapping):
        for node in workflow.values():
            if not isinstance(node, Mapping) or node.get("class_type") != "EmptyLatentImage":
                continue
            inputs = node.get("inputs")
            if isinstance(inputs, Mapping):
                width = inputs.get("width", width)
                height = inputs.get("height", height)
    settings: dict[str, Any] = {
        "seed": record.get("seed", sampler.get("seed")),
        "steps": sampler.get("steps"),
        "cfg": sampler.get("cfg"),
        "sampler_name": sampler.get("sampler_name"),
        "scheduler": sampler.get("scheduler"),
        "denoise": sampler.get("denoise"),
        "width": width,
        "height": height,
        "aspect_ratio": record.get("aspect_ratio"),
        "latent_hires": _deepcopy(record.get("latent_hires")),
        "samplers": _deepcopy(evidence.get("samplers", [])),
        "loaders": _deepcopy(evidence.get("loaders", [])),
        # Retain the exact source manifest record, including future fields.
        "manifest_record": _deepcopy(dict(record)),
    }
    return settings


def _path_fields(path: Path, root: Path) -> tuple[str, str]:
    return str(path), _relative(path, root)


def _snapshot_fixed_pages(fixed_root: Path) -> list[dict[str, Any]]:
    if not fixed_root.exists() or not fixed_root.is_dir():
        return []
    pages: list[tuple[int, Path]] = []
    unnumbered: list[Path] = []
    for path in sorted(fixed_root.glob("*.png")):
        match = _PAGE_FILE_SUFFIX.search(path.name)
        if match:
            pages.append((int(match.group("page")), path))
        else:
            unnumbered.append(path)
    pages.sort(key=lambda item: (item[0], item[1].name.lower()))
    output: list[dict[str, Any]] = []
    for page_number, path in pages:
        item: dict[str, Any] = {
            "page": page_number,
            "path": str(path.resolve()),
            "filename": path.name,
            "sha256": hash_file(path),
        }
        if Image is not None:
            try:
                with Image.open(path) as image:
                    item["size"] = [int(image.width), int(image.height)]
            except Exception as exc:
                item["decode_error"] = str(exc)
        output.append(item)
    if unnumbered:
        output.append(
            {
                "unnumbered_pngs": [str(path.resolve()) for path in unnumbered],
                "warning": "PNG filenames do not expose a fixed page number",
            }
        )
    return output


def _empty_fixed_mapping(panel_ids: list[str]) -> dict[str, dict[str, Any]]:
    return {
        panel_id: {
            "source_page": None,
            "source_panel_index": None,
            "fixed_page": None,
            "fixed_panel_index": None,
            "box": None,
            "page_size": None,
            "fit": None,
            "verified": False,
        }
        for panel_id in panel_ids
    }


def _build_assembly_snapshot(
    script: Mapping[str, Any],
    panel_ids: list[str],
    fixed_root: Path,
    repo_root: Path,
    panel_positions: Mapping[str, tuple[int, int]] | None = None,
) -> dict[str, Any]:
    page_records = _snapshot_fixed_pages(fixed_root)
    page_width: int | None = None
    for page in page_records:
        size = page.get("size")
        if isinstance(size, list) and size and isinstance(size[0], int):
            page_width = size[0]
            break
    if page_width is None:
        page_width = 3600 if "classic" in fixed_root.parent.name.lower() else None
    profile = "classic" if "classic" in fixed_root.parent.name.lower() else None
    page_layouts: list[dict[str, Any]] = []
    pages = script.get("pages")
    if isinstance(pages, list):
        for page_number, page in enumerate(pages, 1):
            if not isinstance(page, Mapping):
                continue
            panel_list = page.get("panels")
            page_layouts.append(
                {
                    "source_page": page_number,
                    "layout": page.get("layout"),
                    "panel_order": [
                        item.get("id")
                        for item in panel_list
                        if isinstance(item, Mapping) and isinstance(item.get("id"), str)
                    ]
                    if isinstance(panel_list, list)
                    else [],
                }
            )
    source_to_fixed = _empty_fixed_mapping(panel_ids)
    for panel_id, position in (panel_positions or {}).items():
        if panel_id in source_to_fixed:
            source_to_fixed[panel_id]["source_page"] = position[0]
            source_to_fixed[panel_id]["source_panel_index"] = position[1]
    fixed_page_paths = {
        str(item["page"]): {
            "page": item["page"],
            "path": item.get("path"),
            "sha256": item.get("sha256"),
            "size": item.get("size"),
        }
        for item in page_records
        if isinstance(item, Mapping) and "page" in item
    }
    return {
        "protected_fixed_export_root": str(fixed_root),
        "protected_fixed_export_root_relative": _relative(fixed_root, repo_root),
        "protected_path": str(fixed_root),
        "fixed_export_root": str(fixed_root),
        "profile": profile,
        "layout_profile": profile,
        "page_width": page_width,
        "recipe_status": "unresolved" if not page_records else "unresolved",
        "recipe_path": None,
        "recipe_sha256": None,
        "recipe_snapshot": {
            "profile": profile,
            "page_width": page_width,
            "page_count": len([p for p in page_records if "page" in p]),
            "pages": page_records,
            "source_page_layouts": page_layouts,
        },
        "verified_pages": [],
        "fixed_page_paths": fixed_page_paths,
        "source_to_fixed": source_to_fixed,
        "source_to_fixed_mapping": source_to_fixed,
        "source_to_fixed_panel_mapping": source_to_fixed,
        "mapping": source_to_fixed,
        "panel_order": list(panel_ids),
    }


def _discover_assembly_evidence(repo_root: Path, script_sha256: str) -> Path | None:
    """Find the optional review evidence in the local workspace.

    This is intentionally conservative and only accepts the evidence when
    its script digest matches.  It makes the Aenar 1 pilot convenient while
    leaving other comics unresolved until their recipe is explicitly supplied.
    """

    candidates = [repo_root / "aenar_review" / "aenar01_fixed_recipe_verification.json"]
    # The review artifacts live beside this repository in the normal desktop
    # workspace.  Do not require this location for generic/test repositories.
    try:
        candidates.append(
            repo_root.parents[1]
            / "Documents"
            / "comics"
            / "aenar_review"
            / "aenar01_fixed_recipe_verification.json"
        )
    except IndexError:
        pass
    for candidate in candidates:
        if not candidate.is_file():
            continue
        try:
            evidence = _load_json(candidate, "assembly verification evidence")
        except ReshootConfigError:
            continue
        if isinstance(evidence, Mapping) and evidence.get("script_sha256") == script_sha256:
            return candidate.resolve()
    return None


def attach_assembly_verification(
    config: dict[str, Any], evidence_path: str | os.PathLike[str]
) -> dict[str, Any]:
    """Attach a verified, read-only assembly recipe snapshot to a config.

    The helper is separate because recipe evidence may be produced by a QA
    process after config initialization.  It mutates only the in-memory config
    mapping; callers should save the returned mapping through their own atomic
    config write or initialize before first use.  It never writes to the fixed
    export directory.
    """

    if not isinstance(config, dict):
        raise ReshootConfigError("config must be a mutable mapping")
    source = config.get("source")
    assembly = config.get("assembly")
    if not isinstance(source, Mapping) or not isinstance(assembly, dict):
        raise ReshootConfigError("config is missing source or assembly metadata")
    evidence_file = _as_path(evidence_path)
    evidence = _load_json(evidence_file, "assembly verification evidence")
    if not isinstance(evidence, Mapping):
        raise ReshootConfigError("assembly verification evidence must be an object")
    if evidence.get("script_sha256") != source.get("script_sha256"):
        raise ReshootConfigError("assembly evidence script hash does not match config")
    profile = evidence.get("profile")
    page_width = evidence.get("page_width")
    if not isinstance(profile, str) or not profile:
        raise ReshootConfigError("assembly evidence has no profile")
    if isinstance(page_width, bool) or not isinstance(page_width, int) or page_width <= 0:
        raise ReshootConfigError("assembly evidence has an invalid page width")
    fixed_root_value = assembly.get("protected_fixed_export_root")
    fixed_root = _as_path(fixed_root_value) if isinstance(fixed_root_value, str) else None
    if fixed_root is None:
        raise ReshootConfigError("config has no protected fixed export root")

    panel_ids = list(config.get("panel_order", config.get("panels", {}).keys()))
    mapping = evidence.get("mapping")
    if not isinstance(mapping, Mapping):
        raise ReshootConfigError("assembly evidence has no panel mapping")
    if set(mapping) != set(panel_ids):
        raise ReshootConfigError("assembly evidence panel IDs do not match config")

    pages = evidence.get("pages")
    if not isinstance(pages, list):
        raise ReshootConfigError("assembly evidence pages must be a list")
    page_snapshots: list[dict[str, Any]] = []
    for page in pages:
        if not isinstance(page, Mapping):
            raise ReshootConfigError("assembly evidence contains a non-object page")
        raw_file = page.get("fixed_file")
        if not isinstance(raw_file, str):
            raise ReshootConfigError("assembly evidence page has no fixed_file")
        fixed_file = _as_path(raw_file)
        if not _within(fixed_file, fixed_root):
            raise ReshootConfigError(f"assembly evidence escapes fixed root: {fixed_file}")
        if not fixed_file.is_file():
            raise ReshootConfigError(f"assembly evidence page is missing: {fixed_file}")
        snap = _deepcopy(dict(page))
        snap["fixed_file"] = str(fixed_file)
        snap["fixed_sha256"] = hash_file(fixed_file)
        if Image is not None:
            try:
                with Image.open(fixed_file) as image:
                    snap["actual_size"] = [int(image.width), int(image.height)]
            except Exception as exc:
                raise ReshootConfigError(f"cannot decode fixed page {fixed_file}: {exc}") from exc
        page_snapshots.append(snap)

    verified_all = evidence.get("all_pages_match") is True
    assembly["profile"] = profile
    assembly["layout_profile"] = profile
    assembly["page_width"] = page_width
    assembly["recipe_status"] = "verified" if verified_all else "partial_verified"
    assembly["recipe_path"] = str(evidence_file)
    assembly["recipe_sha256"] = hash_file(evidence_file)
    assembly["verified_pages"] = [
        page.get("page")
        for page in page_snapshots
        if page.get("pixel_match") is True
    ]
    assembly["recipe_snapshot"] = {
        "evidence_file": str(evidence_file),
        "evidence_sha256": assembly["recipe_sha256"],
        "evidence": _deepcopy(dict(evidence)),
        "pages": page_snapshots,
    }
    assembled_mapping: dict[str, dict[str, Any]] = {}
    for panel_id in panel_ids:
        item = mapping[panel_id]
        if not isinstance(item, Mapping):
            raise ReshootConfigError(f"assembly mapping for {panel_id} is not an object")
        assembled = _deepcopy(dict(item))
        assembled["verified"] = bool(verified_all and item.get("fixed_page") is not None)
        assembled_mapping[panel_id] = assembled
    fixed_page_paths = {
        str(page.get("page")): {
            "page": page.get("page"),
            "path": page.get("fixed_file"),
            "sha256": page.get("fixed_sha256"),
            "size": page.get("actual_size", page.get("size")),
        }
        for page in page_snapshots
        if page.get("page") is not None
    }
    for item in assembled_mapping.values():
        fixed_page = item.get("fixed_page")
        if fixed_page is not None and str(fixed_page) in fixed_page_paths:
            item.setdefault("fixed_file", fixed_page_paths[str(fixed_page)].get("path"))
            item.setdefault("page_size", fixed_page_paths[str(fixed_page)].get("size"))
            item.setdefault("box_format", "xywh")
    assembly["fixed_page_paths"] = fixed_page_paths
    assembly["source_to_fixed"] = assembled_mapping
    assembly["source_to_fixed_mapping"] = assembled_mapping
    assembly["source_to_fixed_panel_mapping"] = assembled_mapping
    assembly["mapping"] = assembled_mapping
    assembly["panel_order"] = panel_ids
    config["panel_order"] = panel_ids
    return config


def _ensure_config_write_path(
    config_path: Path, repo_root: Path, comic_id: str
) -> Path:
    """Reject config writes outside ``_local/reshoots/<comic_id>``.

    This guard runs before lock-file creation, directory creation, or atomic
    temporary files.  Resolving the complete path also rejects a reparse point
    that leads outside the selected comic's reshoot directory.
    """

    if not _valid_panel_id(comic_id):
        raise ReshootConfigError(f"invalid comic_id for config path: {comic_id!r}")
    root = _as_path(repo_root)
    expected_lexical = root / "_local" / "reshoots" / comic_id
    # A symlink/junction in the destination chain could make an apparently
    # safe config path target a source or fixed-export directory.  Resolve it
    # for containment and reject explicit symlink components before any write.
    for component in (expected_lexical, *expected_lexical.parents):
        if component == root:
            break
        if component.exists() and component.is_symlink():
            raise ReshootConfigError(
                f"config destination contains a symlink/reparse component: {component}"
            )
    expected_root = _as_path(expected_lexical)
    if not _within(expected_root, root):
        raise ReshootConfigError("config destination escapes declared repo_root")
    resolved = _as_path(config_path)
    if not _within(resolved, expected_root) or resolved == expected_root:
        raise ReshootConfigError(
            "config path must stay inside _local/reshoots/<comic_id>"
        )
    if resolved.suffix.lower() != ".json":
        raise ReshootConfigError("reshoot config path must have a .json suffix")
    return resolved


def _find_prompt_manifest(panel_dir: Path) -> Path:
    manifest = panel_dir / "prompts.json"
    if not manifest.is_file():
        raise ReshootConfigError(f"prompt manifest does not exist: {manifest}")
    return manifest


def initialize_config(
    repo_root: str | os.PathLike[str],
    script_path: str | os.PathLike[str],
    panel_dir: str | os.PathLike[str],
    fixed_comic_dir: str | os.PathLike[str],
    config_path: str | os.PathLike[str],
) -> dict[str, Any]:
    """Initialize one durable config from one script/manifest/panel set.

    Initialization refuses duplicate/missing/ambiguous panel mappings and
    refuses to overwrite an existing config.  Source files are opened only for
    reading; the sole write is the new config under ``config_path``.
    """

    root = _as_path(repo_root)
    script = _as_path(script_path, base=root)
    panel_root = _as_path(panel_dir, base=root)
    fixed_root = _as_path(fixed_comic_dir, base=root)
    config_file = _as_path(config_path, base=root)
    if not root.is_dir():
        raise ReshootConfigError(f"repository root does not exist: {root}")
    if not script.is_file():
        raise ReshootConfigError(f"script does not exist: {script}")
    if not panel_root.is_dir():
        raise ReshootConfigError(f"panel directory does not exist: {panel_root}")
    _ensure_config_write_path(config_file, root, script.stem)
    if config_file.exists():
        raise FileExistsError(f"reshoot config already exists: {config_file}")

    script_data = _load_json(script, "script")
    if not isinstance(script_data, Mapping):
        raise ReshootConfigError("script JSON must be an object")
    script_data = _deepcopy(dict(script_data))
    script_items = _script_panels(script_data)
    script_by_id: dict[str, tuple[int, int, dict[str, Any], dict[str, Any]]] = {}
    for page_number, panel_number, panel, page in script_items:
        panel_id = panel.get("id")
        if not _valid_panel_id(panel_id):
            raise ReshootConfigError(
                f"invalid or missing script panel ID at page {page_number}, panel {panel_number}"
            )
        if panel_id in script_by_id:
            raise ReshootConfigError(f"duplicate script panel ID: {panel_id}")
        script_by_id[panel_id] = (page_number, panel_number, panel, page)

    manifest_path = _find_prompt_manifest(panel_root)
    manifest_data = _load_json(manifest_path, "prompt manifest")
    manifest_records = _manifest_records(manifest_data)
    manifest_by_id: dict[str, dict[str, Any]] = {}
    for index, record in enumerate(manifest_records):
        panel_id = record.get("panel_id")
        if not _valid_panel_id(panel_id):
            raise ReshootConfigError(f"invalid or missing manifest panel ID at record {index}")
        if panel_id in manifest_by_id:
            raise ReshootConfigError(f"duplicate manifest panel ID: {panel_id}")
        if not isinstance(record.get("prompt"), str):
            raise ReshootConfigError(f"manifest record {panel_id} has no string prompt")
        if "script" in record and isinstance(record["script"], str):
            if Path(record["script"]).name != script.name:
                raise ReshootConfigError(
                    f"manifest record {panel_id} points to a different script {record['script']!r}"
                )
        manifest_by_id[panel_id] = record

    script_ids = set(script_by_id)
    manifest_ids = set(manifest_by_id)
    if script_ids != manifest_ids:
        missing = sorted(script_ids - manifest_ids)
        extra = sorted(manifest_ids - script_ids)
        raise ReshootConfigError(
            f"script/manifest panel IDs differ (missing={missing}, extra={extra})"
        )

    image_paths: dict[str, Path] = {}
    for panel_id, record in manifest_by_id.items():
        image_path = _resolve_manifest_output(record, panel_root, root)
        if image_path.suffix.lower() != ".png":
            raise ReshootConfigError(f"panel {panel_id} output is not a PNG: {image_path}")
        if not _within(image_path, panel_root):
            raise ReshootConfigError(
                f"panel {panel_id} output escapes panel directory: {image_path}"
            )
        if not image_path.is_file():
            raise ReshootConfigError(f"panel {panel_id} image is missing: {image_path}")
        if image_path.is_symlink():
            # Resolve above already checked the target, but an explicit symlink
            # is a useful warning and avoids later target replacement surprises.
            raise ReshootConfigError(f"panel {panel_id} image must not be a symlink: {image_path}")
        if not _panel_filename_matches(panel_id, image_path):
            raise ReshootConfigError(
                f"panel {panel_id} does not match output filename {image_path.name!r}"
            )
        if image_path in image_paths.values():
            duplicate = next(pid for pid, path in image_paths.items() if path == image_path)
            raise ReshootConfigError(
                f"manifest IDs {duplicate} and {panel_id} point to the same PNG {image_path}"
            )
        image_paths[panel_id] = image_path

    png_entries = list(panel_root.glob("*.png"))
    for entry in png_entries:
        if os.path.lexists(entry) and _is_reparse_point(entry):
            raise ReshootConfigError(
                f"panel directory contains a symlinked PNG: {entry.name}"
            )
    png_files = [path.resolve() for path in png_entries if path.is_file()]
    expected_paths = set(image_paths.values())
    extras = sorted(path for path in png_files if path not in expected_paths)
    if extras:
        raise ReshootConfigError(
            "panel directory contains PNGs without an unambiguous manifest ID: "
            + ", ".join(path.name for path in extras)
        )

    repo_hash = hash_file(script)
    manifest_hash = hash_file(manifest_path)
    panel_records: dict[str, dict[str, Any]] = {}
    discrepancies: list[str] = []
    for panel_id in sorted(script_by_id, key=lambda item: (
        script_by_id[item][0], script_by_id[item][1]
    )):
        page_number, panel_number, panel, page = script_by_id[panel_id]
        record = manifest_by_id[panel_id]
        if "page" in record and (
            isinstance(record["page"], bool)
            or not isinstance(record["page"], int)
            or record["page"] != page_number
        ):
            raise ReshootConfigError(
                f"panel {panel_id} manifest page {record['page']!r} != script page {page_number}"
            )
        if "panel_index" in record and (
            isinstance(record["panel_index"], bool)
            or not isinstance(record["panel_index"], int)
            or record["panel_index"] != panel_number
        ):
            raise ReshootConfigError(
                f"panel {panel_id} manifest panel_index {record['panel_index']!r} != {panel_number}"
            )

        image_path = image_paths[panel_id]
        image_evidence = _read_png_evidence(image_path)
        embedded_prompts = image_evidence["embedded_prompts"]
        original_prompt = record["prompt"]
        if embedded_prompts and embedded_prompts != [original_prompt]:
            discrepancies.append(panel_id)
        character_id = panel.get("character") if isinstance(panel.get("character"), str) else None
        character_defs = script_data.get("characters")
        character_traits: dict[str, Any] = {}
        if character_id and isinstance(character_defs, Mapping) and character_id in character_defs:
            character_traits[character_id] = _deepcopy(character_defs[character_id])
        animation = panel.get("animation")
        if not isinstance(animation, Mapping):
            animation = {}
        image_path_str, image_path_relative = _path_fields(image_path, root)
        workflow = image_evidence.get("workflow")
        source = {
            "image_path": image_path_str,
            "image_path_relative": image_path_relative,
            "image_sha256": hash_file(image_path),
            "image_size": _deepcopy(image_evidence.get("size")),
            "original_prompt": original_prompt,
            "embedded_prompt": embedded_prompts[0] if len(embedded_prompts) == 1 else None,
            "embedded_prompts": _deepcopy(embedded_prompts),
            "embedded_prompt_matches": embedded_prompts == [original_prompt]
            if embedded_prompts
            else None,
            "workflow": _deepcopy(workflow),
            "workflow_raw": image_evidence.get("workflow_raw"),
            "workflow_sha256": _json_hash(workflow) if workflow is not None else None,
            "settings": _settings_from_evidence(record, image_evidence),
            "manifest_record": _deepcopy(record),
            "png_metadata": {
                "png_info_keys": _deepcopy(image_evidence.get("png_info_keys", [])),
                "embedded_prompts": _deepcopy(embedded_prompts),
            },
        }
        intention = {
            "scene": panel.get("scene", "") if isinstance(panel.get("scene", ""), str) else "",
            "shot": panel.get("shot", "") if isinstance(panel.get("shot", ""), str) else "",
            "character": character_id,
            "characters": [character_id] if character_id else [],
            "character_traits": character_traits,
            "caption": panel.get("caption", "") if isinstance(panel.get("caption", ""), str) else "",
            "dialogue": panel.get("dialogue", "") if isinstance(panel.get("dialogue", ""), str) else "",
            "first_frame_action": animation.get("prompt", "")
            if isinstance(animation.get("prompt", ""), str)
            else "",
            "source_page": page_number,
            "source_panel_index": panel_number,
            "source_page_layout": page.get("layout"),
            "page_comment": page.get("_comment", ""),
            "panel_comment": panel.get("_comment", ""),
            "scene_tag": panel.get("scene_tag"),
            "aspect_ratio": panel.get("aspect_ratio"),
            "positive_extra": panel.get("positive_extra", ""),
            "required_objects": [],
            "relationships": [],
            "no_character": bool(panel.get("no_character", False)),
            "lettering": _deepcopy(panel.get("lettering", [])),
            "animation": _deepcopy(dict(animation)),
            # Keep every original panel field discoverable without making it
            # editable through the flat update API.
            "source_panel": _deepcopy(panel),
        }
        panel_records[panel_id] = {
            "source": source,
            "intention": intention,
            "review": {
                "status": "unreviewed",
                "issues": [],
                "qa_notes": "",
                "user_notes": "",
                "llm_notes": "",
                "priority": "low",
                "selected_for_reshoot": False,
            },
            "prompt_override": {
                "text": None,
                "revision": 0,
                "reviewed_revision": None,
                "reviewed_by": None,
            },
            "generation_override": None,
            "candidates": [],
            "selected_candidate": None,
            "revision": 0,
        }

    script_path_str, script_path_relative = _path_fields(script, root)
    manifest_path_str, manifest_path_relative = _path_fields(manifest_path, root)
    panel_root_str, panel_root_relative = _path_fields(panel_root, root)
    source_meta: dict[str, Any] = {
        "repo_root": str(root),
        "script_path": script_path_str,
        "script_path_relative": script_path_relative,
        "script_sha256": repo_hash,
        "prompt_manifest_path": manifest_path_str,
        "prompt_manifest_path_relative": manifest_path_relative,
        "prompt_manifest_sha256": manifest_hash,
        "panel_root": panel_root_str,
        "panel_root_relative": panel_root_relative,
        "panel_count": len(panel_records),
        "script_snapshot": _deepcopy(script_data),
        "prompt_manifest_snapshot": _deepcopy(manifest_data),
        "prompt_manifest_records": _deepcopy(manifest_records),
        "panel_ids": list(panel_records),
        "prompt_discrepancies": discrepancies,
    }
    panel_positions = {
        panel_id: (script_by_id[panel_id][0], script_by_id[panel_id][1])
        for panel_id in panel_records
    }
    assembly = _build_assembly_snapshot(
        script_data, list(panel_records), fixed_root, root, panel_positions
    )
    config: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "comic_id": script.stem,
        "title": script_data.get("title", script.stem),
        "revision": 0,
        "source": source_meta,
        "assembly": assembly,
        "panel_order": list(panel_records),
        "panels": panel_records,
    }

    evidence_path = _discover_assembly_evidence(root, repo_hash)
    if evidence_path is not None:
        try:
            # A mismatching fixed path is left unresolved rather than making a
            # generic initialization fail because unrelated review evidence is
            # present on the host.
            evidence = _load_json(evidence_path, "assembly verification evidence")
            expected_fixed = evidence.get("pages", []) if isinstance(evidence, Mapping) else []
            if expected_fixed:
                first_fixed = expected_fixed[0].get("fixed_file") if isinstance(expected_fixed[0], Mapping) else None
                if isinstance(first_fixed, str) and _within(_as_path(first_fixed), fixed_root):
                    attach_assembly_verification(config, evidence_path)
        except (ReshootConfigError, OSError, ValueError):
            # Recipe attachment is optional at initialization.  The immutable
            # path/page snapshot above remains useful and visibly unresolved.
            pass

    errors = validate_config(config, check_sources=False)
    if errors:
        raise ConfigValidationError(errors)
    config_file.parent.mkdir(parents=True, exist_ok=True)
    with _file_lock(config_file):
        if config_file.exists():
            raise FileExistsError(f"reshoot config already exists: {config_file}")
        _atomic_write_json(config_file, config)
    return _deepcopy(config)


def load_config(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Load a config document without changing it."""

    config_path = _as_path(path)
    value = _load_json(config_path, "reshoot config")
    if not isinstance(value, Mapping):
        raise ReshootConfigError("reshoot config JSON must be an object")
    return _deepcopy(dict(value))


def effective_prompt(panel: Mapping[str, Any]) -> str:
    """Return the exact saved full override, or the immutable original prompt."""

    if not isinstance(panel, Mapping):
        raise TypeError("panel must be a mapping")
    override = panel.get("prompt_override")
    if isinstance(override, Mapping) and override.get("text") is not None:
        text = override.get("text")
        if not isinstance(text, str):
            raise ReshootConfigError("prompt_override.text must be a string or null")
        return text
    source = panel.get("source")
    if not isinstance(source, Mapping) or not isinstance(source.get("original_prompt"), str):
        raise ReshootConfigError("panel has no immutable original prompt")
    return source["original_prompt"]


def _validate_hash(value: Any, label: str, errors: list[str]) -> None:
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", value):
        errors.append(f"{label} must be a 64-character SHA-256 hex digest")


def _validate_panel_id_set(config: Mapping[str, Any], errors: list[str]) -> list[str]:
    panels = config.get("panels")
    if not isinstance(panels, Mapping):
        errors.append("panels must be an object keyed by panel ID")
        return []
    ids = list(panels.keys())
    for panel_id in ids:
        if not _valid_panel_id(panel_id):
            errors.append(f"invalid panel ID {panel_id!r}")
    order = config.get("panel_order")
    if not isinstance(order, list):
        assembly = config.get("assembly")
        order = assembly.get("panel_order") if isinstance(assembly, Mapping) else None
    if not isinstance(order, list):
        errors.append("panel_order must be a list")
    else:
        if any(not isinstance(item, str) for item in order):
            errors.append("panel_order entries must be strings")
        else:
            if len(order) != len(set(order)):
                errors.append("panel_order contains duplicate IDs")
            if set(order) != set(ids):
                errors.append("panel_order does not match panel IDs")
    return [str(item) for item in ids]


def _validate_review(review: Any, panel_id: str, errors: list[str]) -> None:
    if not isinstance(review, Mapping):
        errors.append(f"{panel_id}: review must be an object")
        return
    status = review.get("status")
    if status not in VALID_STATUSES:
        errors.append(f"{panel_id}: invalid review.status {status!r}")
    if not isinstance(review.get("issues"), (list, str)):
        errors.append(f"{panel_id}: review.issues must be a list or string")
    for key in ("qa_notes", "user_notes", "llm_notes"):
        if not isinstance(review.get(key), str):
            errors.append(f"{panel_id}: review.{key} must be a string")
    priority = review.get("priority")
    if priority is not None and priority not in VALID_PRIORITIES:
        errors.append(f"{panel_id}: invalid review.priority {priority!r}")
    if not isinstance(review.get("selected_for_reshoot"), bool):
        errors.append(f"{panel_id}: review.selected_for_reshoot must be boolean")


def _workflow_prompts(workflow: Any) -> list[str]:
    prompts: list[str] = []
    if not isinstance(workflow, Mapping):
        return prompts
    for node in workflow.values():
        if not isinstance(node, Mapping) or node.get("class_type") != "CLIPTextEncode":
            continue
        inputs = node.get("inputs")
        if isinstance(inputs, Mapping) and isinstance(inputs.get("text"), str):
            prompts.append(inputs["text"])
    return prompts


def _validate_snapshot_consistency(
    config: Mapping[str, Any], errors: list[str]
) -> None:
    """Cross-check parsed snapshots so immutable fields cannot drift apart."""

    source = config.get("source")
    panels = config.get("panels")
    if not isinstance(source, Mapping) or not isinstance(panels, Mapping):
        return
    try:
        manifest_records = _manifest_records(source.get("prompt_manifest_snapshot"))
    except ReshootConfigError as exc:
        errors.append(f"source prompt manifest snapshot is invalid: {exc}")
        return
    manifest_by_id: dict[str, Mapping[str, Any]] = {}
    for record in manifest_records:
        panel_id = record.get("panel_id")
        if not isinstance(panel_id, str):
            errors.append(f"source prompt manifest snapshot has invalid panel ID {panel_id!r}")
            continue
        if panel_id in manifest_by_id:
            errors.append(f"source prompt manifest snapshot duplicates {panel_id!r}")
        else:
            manifest_by_id[panel_id] = record

    saved_records = source.get("prompt_manifest_records")
    if isinstance(saved_records, list):
        saved_by_id = {
            record.get("panel_id"): record
            for record in saved_records
            if isinstance(record, Mapping) and isinstance(record.get("panel_id"), str)
        }
        if set(saved_by_id) != set(manifest_by_id):
            errors.append("source.prompt_manifest_records IDs differ from snapshot")
        for panel_id in set(saved_by_id) & set(manifest_by_id):
            if saved_by_id[panel_id] != manifest_by_id[panel_id]:
                errors.append(f"source manifest record snapshot differs for {panel_id}")

    script_by_id: dict[str, tuple[int, int, Mapping[str, Any], Mapping[str, Any]]] = {}
    script_snapshot = source.get("script_snapshot")
    if isinstance(script_snapshot, Mapping):
        try:
            for page, panel_index, panel, page_data in _script_panels(script_snapshot):
                panel_id = panel.get("id")
                if not isinstance(panel_id, str):
                    errors.append(f"source script snapshot has invalid panel ID {panel_id!r}")
                    continue
                if panel_id in script_by_id:
                    errors.append(f"source script snapshot duplicates {panel_id!r}")
                else:
                    script_by_id[panel_id] = (page, panel_index, panel, page_data)
        except ReshootConfigError as exc:
            errors.append(f"source script snapshot is invalid: {exc}")

    discrepancies = source.get("prompt_discrepancies", [])
    discrepancy_ids: set[str] = set()
    if isinstance(discrepancies, list):
        for value in discrepancies:
            if isinstance(value, str):
                discrepancy_ids.add(value)
            else:
                errors.append("source.prompt_discrepancies must contain strings")
    else:
        errors.append("source.prompt_discrepancies must be a list")

    for panel_id, panel in panels.items():
        if not isinstance(panel, Mapping):
            continue
        panel_source = panel.get("source")
        intention = panel.get("intention")
        record = manifest_by_id.get(panel_id)
        if not isinstance(panel_source, Mapping):
            continue
        if record is None:
            errors.append(f"{panel_id}: no matching immutable manifest snapshot record")
        else:
            original = panel_source.get("original_prompt")
            if original != record.get("prompt"):
                errors.append(f"{panel_id}: original_prompt differs from manifest snapshot")
            if panel_source.get("manifest_record") != record:
                errors.append(f"{panel_id}: source manifest record differs from snapshot")
            settings = panel_source.get("settings")
            if isinstance(settings, Mapping) and settings.get("manifest_record") != record:
                errors.append(f"{panel_id}: source settings manifest record differs from snapshot")
        workflow = panel_source.get("workflow")
        workflow_hash = panel_source.get("workflow_sha256")
        if workflow is None:
            if workflow_hash is not None:
                errors.append(f"{panel_id}: null workflow must have a null workflow hash")
        elif workflow_hash != _json_hash(workflow):
            errors.append(f"{panel_id}: workflow hash differs from workflow snapshot")

        stored_embedded = panel_source.get("embedded_prompts", [])
        if not isinstance(stored_embedded, list):
            continue
        workflow_prompts = _workflow_prompts(panel_source.get("workflow"))
        if workflow_prompts != stored_embedded:
            errors.append(f"{panel_id}: embedded prompt list differs from workflow snapshot")
        expected_match = bool(stored_embedded and stored_embedded == [panel_source.get("original_prompt")])
        if panel_source.get("embedded_prompt_matches") is not None and panel_source.get("embedded_prompt_matches") != expected_match:
            errors.append(f"{panel_id}: embedded prompt match flag is inconsistent")
        if len(stored_embedded) == 1 and panel_source.get("embedded_prompt") != stored_embedded[0]:
            errors.append(f"{panel_id}: embedded_prompt differs from embedded prompt list")
        if len(stored_embedded) != 1 and panel_source.get("embedded_prompt") is not None:
            errors.append(f"{panel_id}: embedded_prompt must be null for zero or multiple prompts")
        expected_discrepancy = bool(stored_embedded and stored_embedded != [panel_source.get("original_prompt")])
        if (panel_id in discrepancy_ids) != expected_discrepancy:
            errors.append(f"{panel_id}: prompt discrepancy index is inconsistent")

        script_item = script_by_id.get(panel_id)
        if script_item is not None and isinstance(intention, Mapping):
            page, panel_index, script_panel, _page_data = script_item
            for key in ("scene", "shot", "character"):
                if intention.get(key) != script_panel.get(key):
                    errors.append(f"{panel_id}: intention.{key} differs from script snapshot")
            if intention.get("source_page") != page or intention.get("source_panel_index") != panel_index:
                errors.append(f"{panel_id}: source position differs from script snapshot")
            animation = script_panel.get("animation")
            expected_action = animation.get("prompt", "") if isinstance(animation, Mapping) else ""
            if intention.get("first_frame_action") != expected_action:
                errors.append(f"{panel_id}: first_frame_action differs from script snapshot")

def _validate_declared_path_safety(
    config: Mapping[str, Any], errors: list[str]
) -> None:
    """Check path types and containment without touching source files."""

    source = config.get("source")
    if not isinstance(source, Mapping):
        return
    root_value = source.get("repo_root")
    if not isinstance(root_value, str):
        return
    try:
        root = _as_path(root_value)
    except ReshootConfigError as exc:
        errors.append(str(exc))
        return
    for field in ("script_path", "prompt_manifest_path", "panel_root"):
        value = source.get(field)
        if not isinstance(value, str):
            continue
        try:
            path = _as_path(value, base=root)
        except ReshootConfigError as exc:
            errors.append(str(exc))
            continue
        if not _within(path, root):
            errors.append(f"source.{field} escapes declared repo_root")
    assembly = config.get("assembly")
    if isinstance(assembly, Mapping):
        fixed_value = assembly.get("protected_fixed_export_root")
        if isinstance(fixed_value, str):
            try:
                fixed_root = _as_path(fixed_value, base=root)
                if not _within(fixed_root, root):
                    errors.append("assembly protected fixed root escapes declared repo_root")
            except ReshootConfigError as exc:
                errors.append(str(exc))
    panel_root_value = source.get("panel_root")
    if not isinstance(panel_root_value, str):
        return
    try:
        panel_root = _as_path(panel_root_value, base=root)
    except ReshootConfigError:
        return
    panels = config.get("panels")
    if not isinstance(panels, Mapping):
        return
    for panel_id, panel in panels.items():
        panel_source = panel.get("source") if isinstance(panel, Mapping) else None
        image_value = panel_source.get("image_path") if isinstance(panel_source, Mapping) else None
        if not isinstance(image_value, str):
            continue
        try:
            image_path = _as_path(image_value, base=root)
        except ReshootConfigError as exc:
            errors.append(f"{panel_id}: {exc}")
            continue
        if not _within(image_path, panel_root):
            errors.append(f"{panel_id}: image path escapes panel root")


def _validate_sources(config: Mapping[str, Any], errors: list[str]) -> None:
    source = config.get("source")
    if not isinstance(source, Mapping):
        return
    root_value = source.get("repo_root")
    try:
        root = _as_path(root_value) if isinstance(root_value, str) else Path.cwd().resolve()
    except ReshootConfigError as exc:
        errors.append(str(exc))
        return
    for key, label in (
        ("script_path", "source script"),
        ("prompt_manifest_path", "prompt manifest"),
        ("panel_root", "panel root"),
    ):
        value = source.get(key)
        if not isinstance(value, str):
            errors.append(f"source.{key} is missing")
            continue
        try:
            path = _as_path(value, base=root)
        except ReshootConfigError as exc:
            errors.append(str(exc))
            continue
        if not _within(path, root):
            errors.append(f"source.{key} escapes declared repo_root")
        elif not path.exists():
            errors.append(f"{label} is missing: {path}")
    script_path = None
    manifest_path = None
    panel_root = None
    for field in ("script_path", "prompt_manifest_path", "panel_root"):
        value = source.get(field)
        if not isinstance(value, str):
            continue
        try:
            resolved = _as_path(value, base=root)
        except ReshootConfigError:
            continue
        if field == "script_path":
            script_path = resolved
        elif field == "prompt_manifest_path":
            manifest_path = resolved
        else:
            panel_root = resolved
    if script_path and script_path.is_file():
        expected = source.get("script_sha256")
        if isinstance(expected, str):
            try:
                if hash_file(script_path) != expected:
                    errors.append("source script hash differs from immutable snapshot")
            except OSError as exc:
                errors.append(f"cannot hash source script: {exc}")
    if manifest_path and manifest_path.is_file():
        expected = source.get("prompt_manifest_sha256")
        if isinstance(expected, str):
            try:
                if hash_file(manifest_path) != expected:
                    errors.append("prompt manifest hash differs from immutable snapshot")
            except OSError as exc:
                errors.append(f"cannot hash prompt manifest: {exc}")

    panels = config.get("panels")
    if not isinstance(panels, Mapping):
        return
    for panel_id, panel in panels.items():
        if not isinstance(panel, Mapping):
            continue
        panel_source = panel.get("source")
        if not isinstance(panel_source, Mapping):
            continue
        raw_path = panel_source.get("image_path")
        if not isinstance(raw_path, str):
            continue
        try:
            image_path = _as_path(raw_path, base=root)
        except ReshootConfigError as exc:
            errors.append(f"{panel_id}: {exc}")
            continue
        if panel_root and not _within(image_path, panel_root):
            errors.append(f"{panel_id}: image path escapes panel root")
        if image_path.is_symlink():
            errors.append(f"{panel_id}: source image is a symlink")
        if not image_path.is_file():
            errors.append(f"{panel_id}: source image is missing: {image_path}")
            continue
        expected_hash = panel_source.get("image_sha256")
        if isinstance(expected_hash, str):
            try:
                if hash_file(image_path) != expected_hash:
                    errors.append(f"{panel_id}: source image hash differs from snapshot")
            except OSError as exc:
                errors.append(f"{panel_id}: cannot hash source image: {exc}")
        if Image is not None:
            try:
                with Image.open(image_path) as image:
                    expected_size = panel_source.get("image_size")
                    if isinstance(expected_size, list) and len(expected_size) == 2:
                        if [image.width, image.height] != expected_size:
                            errors.append(f"{panel_id}: source image dimensions differ from snapshot")
            except Exception as exc:
                errors.append(f"{panel_id}: source PNG cannot be decoded: {exc}")
        try:
            current_evidence = _read_png_evidence(image_path)
            current_embedded = current_evidence.get("embedded_prompts", [])
            saved_embedded = panel_source.get("embedded_prompts", [])
            if current_embedded != saved_embedded:
                errors.append(f"{panel_id}: embedded prompt metadata differs from snapshot")
            if current_evidence.get("workflow") != panel_source.get("workflow"):
                errors.append(f"{panel_id}: embedded workflow differs from snapshot")
        except ReshootConfigError as exc:
            errors.append(str(exc))

    # A verified recipe records protected page hashes.  Check those hashes
    # when requested, but never write or repair the fixed output.
    assembly = config.get("assembly")
    if isinstance(assembly, Mapping):
        fixed_value = assembly.get("protected_fixed_export_root")
        if isinstance(fixed_value, str):
            try:
                fixed_root = _as_path(fixed_value, base=root)
                if not _within(fixed_root, root):
                    errors.append("assembly protected fixed root escapes declared repo_root")
                if assembly.get("recipe_status") in {"verified", "partial_verified"}:
                    snapshot = assembly.get("recipe_snapshot")
                    pages = snapshot.get("pages") if isinstance(snapshot, Mapping) else []
                    for page in pages if isinstance(pages, list) else []:
                        if not isinstance(page, Mapping):
                            continue
                        page_path = page.get("fixed_file", page.get("path"))
                        expected_hash = page.get("fixed_sha256", page.get("sha256"))
                        if not isinstance(page_path, str) or not isinstance(expected_hash, str):
                            continue
                        path = _as_path(page_path, base=fixed_root)
                        if not _within(path, fixed_root):
                            errors.append("assembly recipe page escapes protected fixed root")
                        elif not path.is_file():
                            errors.append(f"assembly recipe page is missing: {path}")
                        elif hash_file(path) != expected_hash:
                            errors.append(f"assembly recipe page hash differs: {path.name}")
            except ReshootConfigError as exc:
                errors.append(str(exc))


def validate_config(config: Mapping[str, Any], check_sources: bool = False) -> list[str]:
    """Return structural/source errors without mutating the config.

    ``check_sources=False`` is safe for a UI load and checks only the JSON
    shape and immutable-field consistency.  ``check_sources=True`` additionally
    hashes current scripts, manifests, PNGs, embedded workflows, and verified
    fixed-page evidence to expose source drift before any future operation.
    """

    errors: list[str] = []
    if not isinstance(config, Mapping):
        return ["config must be an object"]
    if config.get("schema_version") != SCHEMA_VERSION:
        errors.append(f"unsupported schema_version {config.get('schema_version')!r}")
    if not isinstance(config.get("comic_id"), str) or not config.get("comic_id"):
        errors.append("comic_id must be a nonempty string")
    for key in ("revision",):
        value = config.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            errors.append(f"{key} must be a nonnegative integer")
    source = config.get("source")
    if not isinstance(source, Mapping):
        errors.append("source must be an object")
    else:
        for key in ("repo_root", "script_path", "prompt_manifest_path", "panel_root"):
            if not isinstance(source.get(key), str) or not source.get(key):
                errors.append(f"source.{key} must be a nonempty string")
        _validate_hash(source.get("script_sha256"), "source.script_sha256", errors)
        _validate_hash(
            source.get("prompt_manifest_sha256"),
            "source.prompt_manifest_sha256",
            errors,
        )
        if not isinstance(source.get("script_snapshot"), Mapping):
            errors.append("source.script_snapshot must be an object")
        if not isinstance(source.get("prompt_manifest_snapshot"), (list, Mapping)):
            errors.append("source.prompt_manifest_snapshot must be a list or object")
    _validate_declared_path_safety(config, errors)
    panel_ids = _validate_panel_id_set(config, errors)
    panels = config.get("panels")
    if isinstance(panels, Mapping):
        for panel_id, panel in panels.items():
            if not isinstance(panel, Mapping):
                errors.append(f"{panel_id}: panel must be an object")
                continue
            panel_source = panel.get("source")
            if not isinstance(panel_source, Mapping):
                errors.append(f"{panel_id}: source must be an object")
            else:
                for key in _REQUIRED_PANEL_SOURCE:
                    if key not in panel_source:
                        errors.append(f"{panel_id}: source.{key} is missing")
                if not isinstance(panel_source.get("image_path"), str):
                    errors.append(f"{panel_id}: source.image_path must be a string")
                _validate_hash(panel_source.get("image_sha256"), f"{panel_id}: image_sha256", errors)
                if not isinstance(panel_source.get("original_prompt"), str):
                    errors.append(f"{panel_id}: source.original_prompt must be a string")
                if panel_source.get("embedded_prompts") is not None and not isinstance(panel_source.get("embedded_prompts"), list):
                    errors.append(f"{panel_id}: source.embedded_prompts must be a list")
            intention = panel.get("intention")
            if not isinstance(intention, Mapping):
                errors.append(f"{panel_id}: intention must be an object")
            else:
                for key in _REQUIRED_PANEL_INTENTION:
                    if key not in intention:
                        errors.append(f"{panel_id}: intention.{key} is missing")
                if not isinstance(intention.get("characters"), list):
                    errors.append(f"{panel_id}: intention.characters must be a list")
            _validate_review(panel.get("review"), str(panel_id), errors)
            override = panel.get("prompt_override")
            if not isinstance(override, Mapping):
                errors.append(f"{panel_id}: prompt_override must be an object")
            else:
                if override.get("text") is not None and not isinstance(override.get("text"), str):
                    errors.append(f"{panel_id}: prompt_override.text must be a string or null")
                for key in ("revision",):
                    value = override.get(key)
                    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                        errors.append(f"{panel_id}: prompt_override.{key} must be nonnegative integer")
                reviewed = override.get("reviewed_revision")
                if reviewed is not None and (
                    isinstance(reviewed, bool) or not isinstance(reviewed, int) or reviewed < 0
                ):
                    errors.append(f"{panel_id}: prompt_override.reviewed_revision is invalid")
                if isinstance(reviewed, int) and isinstance(override.get("revision"), int) and reviewed > override["revision"]:
                    errors.append(f"{panel_id}: prompt_override.reviewed_revision is ahead of revision")
                if (
                    isinstance(reviewed, int)
                    and reviewed == override.get("revision")
                    and (override.get("text") is None or isinstance(override.get("text"), str))
                ):
                    try:
                        if effective_prompt(panel) == "":
                            errors.append(f"{panel_id}: empty effective prompt cannot be certified reviewed")
                    except ReshootConfigError as exc:
                        errors.append(f"{panel_id}: {exc}")
            generation_override = panel.get("generation_override")
            if generation_override is not None and not isinstance(generation_override, Mapping):
                errors.append(f"{panel_id}: generation_override must be an object or null")
            if not isinstance(panel.get("candidates"), list):
                errors.append(f"{panel_id}: candidates must be a list")
            selected = panel.get("selected_candidate")
            if selected is not None and not isinstance(selected, str):
                errors.append(f"{panel_id}: selected_candidate must be a string or null")
            if not isinstance(panel.get("revision"), int) or isinstance(panel.get("revision"), bool) or panel.get("revision", -1) < 0:
                errors.append(f"{panel_id}: revision must be a nonnegative integer")
    if isinstance(source, Mapping) and isinstance(panels, Mapping):
        _validate_snapshot_consistency(config, errors)
        snapshot_records = source.get("prompt_manifest_records")
        if isinstance(snapshot_records, list):
            ids = [record.get("panel_id") for record in snapshot_records if isinstance(record, Mapping)]
            if len(ids) != len(set(ids)):
                errors.append("source.prompt_manifest_records contains duplicate IDs")
            if set(ids) != set(panel_ids):
                errors.append("source.prompt_manifest_records does not match panel IDs")
    if check_sources:
        _validate_sources(config, errors)
    return errors


@contextmanager
def _file_lock(config_path: Path) -> Iterator[None]:
    """Take a small cross-platform advisory lock beside a config file."""

    config_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = config_path.with_name(config_path.name + ".lock")
    handle = lock_path.open("a+b")
    try:
        if os.name == "nt":
            import msvcrt

            handle.seek(0)
            # msvcrt.locking requires at least one byte in the locked range.
            handle.write(b"0")
            handle.flush()
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
        else:  # pragma: no cover - exercised by CI on Unix
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        yield
    finally:
        try:
            if os.name == "nt":
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:  # pragma: no cover - exercised by CI on Unix
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        finally:
            handle.close()


def _atomic_write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, raw_temp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    temp = Path(raw_temp)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, path)
    finally:
        if temp.exists():
            try:
                temp.unlink()
            except OSError:
                pass


def _text_value(value: Any, field: str) -> str:
    if not isinstance(value, str):
        raise ReshootConfigError(f"{field} must be a string")
    return value


def _apply_panel_patch(panel: dict[str, Any], patch: Mapping[str, Any], actor: str) -> None:
    unknown = sorted(set(patch) - UPDATE_FIELDS)
    if unknown:
        raise ReshootConfigError(f"unknown panel update fields: {unknown}")
    marker = patch.get("mark_prompt_reviewed", False)
    if not isinstance(marker, bool):
        raise ReshootConfigError("mark_prompt_reviewed must be boolean")
    if marker and actor != "llm":
        raise ReshootConfigError("only actor='llm' may mark a prompt reviewed")

    review = panel.get("review")
    override = panel.get("prompt_override")
    if not isinstance(review, dict) or not isinstance(override, dict):
        raise ReshootConfigError("panel has malformed review or prompt_override")
    review_inputs_changed = False
    prompt_changed = False
    if "user_notes" in patch:
        review["user_notes"] = _text_value(patch["user_notes"], "user_notes")
        review_inputs_changed = True
    if "qa_notes" in patch:
        review["qa_notes"] = _text_value(patch["qa_notes"], "qa_notes")
        review_inputs_changed = True
    if "llm_notes" in patch:
        review["llm_notes"] = _text_value(patch["llm_notes"], "llm_notes")
        review_inputs_changed = True
    if "issues" in patch:
        issues = patch["issues"]
        if not isinstance(issues, (list, str)):
            raise ReshootConfigError("issues must be a list or string")
        review["issues"] = _deepcopy(issues)
        review_inputs_changed = True
    if "priority" in patch:
        priority = patch["priority"]
        if priority == "":
            priority = None
        if priority is not None and priority not in VALID_PRIORITIES:
            raise ReshootConfigError(f"invalid priority {priority!r}")
        review["priority"] = priority
    if "selected_for_reshoot" in patch:
        selected = patch["selected_for_reshoot"]
        if not isinstance(selected, bool):
            raise ReshootConfigError("selected_for_reshoot must be boolean")
        review["selected_for_reshoot"] = selected
        review_inputs_changed = True
    if "status" in patch:
        status = patch["status"]
        if status not in VALID_STATUSES:
            raise ReshootConfigError(f"invalid status {status!r}")
        review["status"] = status
        review_inputs_changed = True
    if "prompt_text" in patch:
        prompt_text = patch["prompt_text"]
        if prompt_text is not None and not isinstance(prompt_text, str):
            raise ReshootConfigError("prompt_text must be a string or null")
        prompt_changed = override.get("text") != prompt_text
        override["text"] = prompt_text
        if prompt_changed:
            current_revision = override.get("revision", 0)
            if isinstance(current_revision, bool) or not isinstance(current_revision, int):
                raise ReshootConfigError("prompt_override.revision is malformed")
            override["revision"] = current_revision + 1
            override["reviewed_revision"] = None
            override["reviewed_by"] = None
            candidates = panel.get("candidates")
            if isinstance(candidates, list):
                for candidate in candidates:
                    if isinstance(candidate, dict):
                        candidate["eligible"] = False
                        candidate["invalidated_reason"] = "prompt_override_changed"
                        candidate["invalidated_prompt_revision"] = override["revision"]
    if review_inputs_changed:
        override["reviewed_revision"] = None
        override["reviewed_by"] = None
    if marker:
        if effective_prompt(panel) == "":
            raise ReshootConfigError("an empty effective prompt cannot be marked reviewed")
        override["reviewed_revision"] = override.get("revision", 0)
        override["reviewed_by"] = actor


def save_panel_updates(
    config_path: str | os.PathLike[str],
    updates: Mapping[str, Mapping[str, Any]],
    expected_panel_revisions: Mapping[str, int],
    actor: str = "ui",
) -> dict[str, Any]:
    """Atomically merge flat review updates using per-panel optimistic locks.

    Only fields listed in ``UPDATE_FIELDS`` are accepted.  A stale revision on
    one touched panel rejects the operation, while a stale revision on an
    untouched panel is irrelevant; this permits disjoint browser/LLM edits to
    proceed safely.  The returned mapping is the complete saved config.
    """

    if not isinstance(updates, Mapping):
        raise TypeError("updates must be a mapping keyed by panel ID")
    if not isinstance(expected_panel_revisions, Mapping):
        raise TypeError("expected_panel_revisions must be a mapping keyed by panel ID")
    if not isinstance(actor, str) or not actor.strip():
        raise ReshootConfigError("actor must be a nonempty string")
    actor = actor.strip().lower()
    path = _as_path(config_path)
    # Read once without a lock solely to establish the declared root/comic.
    # The path is checked against those values before creating the lock file;
    # the document is read and checked again after the lock is held.
    probe = load_config(path)
    probe_source = probe.get("source")
    if not isinstance(probe_source, Mapping) or not isinstance(probe.get("comic_id"), str):
        raise ReshootConfigError("config has no declared repo_root/comic_id")
    _ensure_config_write_path(path, _as_path(probe_source.get("repo_root")), probe["comic_id"])
    with _file_lock(path):
        config = load_config(path)
        source_after_lock = config.get("source")
        if not isinstance(source_after_lock, Mapping) or not isinstance(config.get("comic_id"), str):
            raise ReshootConfigError("config has no declared repo_root/comic_id")
        _ensure_config_write_path(
            path, _as_path(source_after_lock.get("repo_root")), config["comic_id"]
        )
        shape_errors = validate_config(config, check_sources=False)
        if shape_errors:
            raise ConfigValidationError(shape_errors)
        panels = config["panels"]
        unknown_ids = sorted(set(updates) - set(panels))
        if unknown_ids:
            raise ReshootConfigError(f"unknown panel IDs in update: {unknown_ids}")
        expected_unknown = sorted(set(expected_panel_revisions) - set(panels))
        if expected_unknown:
            raise ReshootConfigError(
                f"unknown panel IDs in expected revisions: {expected_unknown}"
            )
        missing_expected = sorted(set(updates) - set(expected_panel_revisions))
        if missing_expected:
            raise RevisionConflictError(
                {panel_id: {"expected": None, "current": panels[panel_id].get("revision")}
                 for panel_id in missing_expected}
            )
        conflicts: dict[str, dict[str, Any]] = {}
        for panel_id in updates:
            expected = expected_panel_revisions[panel_id]
            if isinstance(expected, bool) or not isinstance(expected, int) or expected < 0:
                raise ReshootConfigError(
                    f"expected revision for {panel_id} must be a nonnegative integer"
                )
            current = panels[panel_id].get("revision")
            if current != expected:
                conflicts[panel_id] = {"expected": expected, "current": current}
        if conflicts:
            raise RevisionConflictError(conflicts)

        saved = _deepcopy(config)
        saved_panels = saved["panels"]
        for panel_id, patch in updates.items():
            if not isinstance(patch, Mapping):
                raise ReshootConfigError(f"update for {panel_id} must be a mapping")
            _apply_panel_patch(saved_panels[panel_id], patch, actor)
            saved_panels[panel_id]["revision"] += 1
        if updates:
            saved["revision"] += 1
            saved["last_operation"] = {
                "actor": actor,
                "revision": saved["revision"],
                "panels": list(updates),
            }
        final_errors = validate_config(saved, check_sources=False)
        if final_errors:
            raise ConfigValidationError(final_errors)
        if updates:
            _atomic_write_json(path, saved)
        return _deepcopy(saved)


__all__ = [
    "ConfigValidationError",
    "RevisionConflictError",
    "ReshootConfigError",
    "SCHEMA_VERSION",
    "VALID_PRIORITIES",
    "VALID_STATUSES",
    "attach_assembly_verification",
    "effective_prompt",
    "hash_file",
    "initialize_config",
    "load_config",
    "resolve_config_path",
    "save_panel_updates",
    "validate_config",
]

# ---------------------------------------------------------------------------
# Isolated candidate generation support
# ---------------------------------------------------------------------------

CANDIDATE_SCHEMA_VERSION = 1
_CANDIDATE_SAFE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


class CandidateGenerationError(ReshootConfigError):
    """A candidate request failed or needs explicit operator reconciliation."""


def _safe_candidate_component(value: Any, label: str) -> str:
    if not isinstance(value, str) or not _CANDIDATE_SAFE_RE.fullmatch(value):
        raise ReshootConfigError(
            f"{label} must contain only letters, numbers, dot, underscore, or hyphen"
        )
    return value


def _reshoot_root_for_config(config: Mapping[str, Any]) -> Path:
    source = config.get("source")
    comic_id = config.get("comic_id")
    if not isinstance(source, Mapping) or not isinstance(source.get("repo_root"), str):
        raise ReshootConfigError("config has no declared repo_root")
    if not isinstance(comic_id, str) or not _valid_panel_id(comic_id):
        raise ReshootConfigError("config has no valid comic_id")
    root = _as_path(source["repo_root"])
    return _as_path(root / "_local" / "reshoots" / comic_id)


def _reshoot_path_for_config(config: Mapping[str, Any], value: str | os.PathLike[str]) -> Path:
    source = config.get("source")
    if not isinstance(source, Mapping) or not isinstance(source.get("repo_root"), str):
        raise ReshootConfigError("config has no declared repo_root")
    root = _as_path(source["repo_root"])
    path = _as_path(value, base=root)
    allowed = _reshoot_root_for_config(config)
    if not _within(path, allowed):
        raise ReshootConfigError(f"candidate path escapes reshoot directory: {path}")
    return path


def _candidate_image_info(path: Path) -> dict[str, Any]:
    if not path.is_file() or path.is_symlink():
        raise CandidateGenerationError(f"candidate image is missing or unsafe: {path}")
    if path.stat().st_size <= 0:
        raise CandidateGenerationError(f"candidate image is empty: {path}")
    info: dict[str, Any] = {"sha256": hash_file(path)}
    if Image is not None:
        try:
            with Image.open(path) as image:
                image.verify()
            with Image.open(path) as image:
                info["size"] = [int(image.width), int(image.height)]
                info["format"] = str(image.format or "")
        except Exception as exc:
            raise CandidateGenerationError(
                f"candidate image cannot be decoded: {path}: {exc}"
            ) from exc
    return info


def _workflow_without_output_prefix(workflow: Mapping[str, Any]) -> dict[str, Any]:
    value = _deepcopy(dict(workflow))
    for node in value.values():
        if not isinstance(node, Mapping) or node.get("class_type") != "SaveImage":
            continue
        inputs = node.get("inputs")
        if isinstance(inputs, Mapping):
            copied = dict(inputs)
            copied["filename_prefix"] = "<isolated-reshoot-output>"
            node["inputs"] = copied
    return value


def candidate_fingerprint(
    prompt: str, workflow: Mapping[str, Any], settings: Mapping[str, Any] | None = None
) -> str:
    """Hash the exact prompt, stored workflow, and stored settings snapshot."""

    if not isinstance(prompt, str) or not isinstance(workflow, Mapping):
        raise ReshootConfigError("candidate prompt/workflow has an invalid type")
    return _json_hash(
        {
            "prompt": prompt,
            "workflow": _workflow_without_output_prefix(workflow),
            "settings": _deepcopy(dict(settings or {})),
        }
    )


def build_candidate_workflow(
    panel: Mapping[str, Any], prompt: str, filename_prefix: str
) -> dict[str, Any]:
    """Clone the stored Comfy graph, patch positive text and SaveImage prefix."""

    if not isinstance(prompt, str) or not prompt:
        raise ReshootConfigError("candidate prompt must be a nonempty string")
    if not isinstance(filename_prefix, str):
        raise ReshootConfigError("candidate filename prefix must be a string")
    parts = filename_prefix.split("/")
    if not parts or any(not _CANDIDATE_SAFE_RE.fullmatch(part) for part in parts):
        raise ReshootConfigError("candidate filename prefix contains an unsafe component")
    source = panel.get("source")
    if not isinstance(source, Mapping) or not isinstance(source.get("workflow"), Mapping):
        raise ReshootConfigError("panel has no stored workflow")
    workflow = _deepcopy(dict(source["workflow"]))
    positives: list[dict[str, Any]] = []
    saves: list[dict[str, Any]] = []
    for node in workflow.values():
        if not isinstance(node, dict):
            continue
        inputs = node.get("inputs")
        if not isinstance(inputs, dict):
            continue
        if node.get("class_type") == "CLIPTextEncode" and isinstance(inputs.get("text"), str):
            positives.append(node)
        if node.get("class_type") == "SaveImage":
            saves.append(node)
    if not positives:
        raise ReshootConfigError("stored workflow has no positive CLIPTextEncode")
    if len(saves) != 1:
        raise ReshootConfigError(f"stored workflow must have one SaveImage, found {len(saves)}")
    positives[0]["inputs"]["text"] = prompt
    if not isinstance(saves[0]["inputs"].get("filename_prefix"), str):
        raise ReshootConfigError("stored SaveImage has no filename_prefix")
    saves[0]["inputs"]["filename_prefix"] = "/".join(parts)
    return workflow


def _candidate_record_for_save(
    config: Mapping[str, Any], panel_id: str, candidate: Mapping[str, Any]
) -> dict[str, Any]:
    if not isinstance(candidate, Mapping):
        raise ReshootConfigError("candidate must be an object")
    value = _deepcopy(dict(candidate))
    candidate_id = value.get("candidate_id", value.get("id"))
    if not isinstance(candidate_id, str) or not _CANDIDATE_SAFE_RE.fullmatch(candidate_id):
        raise ReshootConfigError("candidate_id must be a safe nonempty string")
    if value.get("panel_id") not in (None, panel_id):
        raise ReshootConfigError("candidate panel_id does not match requested panel")
    value["panel_id"] = panel_id
    value.setdefault("candidate_id", candidate_id)
    value.setdefault("id", candidate_id)
    status = value.get("status", "ready")
    if not isinstance(status, str) or not status:
        raise ReshootConfigError("candidate status must be a nonempty string")
    value["status"] = status
    if "eligible" in value and not isinstance(value["eligible"], bool):
        raise ReshootConfigError("candidate eligible must be boolean")
    image_value = value.get("image_path")
    if image_value is not None:
        if not isinstance(image_value, str):
            raise ReshootConfigError("candidate image_path must be a string")
        image_path = _reshoot_path_for_config(config, image_value)
        value["image_path"] = str(image_path)
        value.setdefault(
            "image_path_relative",
            _relative(image_path, _as_path(config["source"]["repo_root"])),
        )
    if value.get("prompt") is not None and not isinstance(value["prompt"], str):
        raise ReshootConfigError("candidate prompt must be a string")
    if value.get("workflow") is not None and not isinstance(value["workflow"], Mapping):
        raise ReshootConfigError("candidate workflow must be an object")
    return value


def save_candidate(
    config_path: str | os.PathLike[str],
    panel_id: str,
    candidate: Mapping[str, Any],
    expected_panel_revision: int | None = None,
    actor: str = "runner",
) -> dict[str, Any]:
    """Append one immutable candidate record under the config operation lock."""

    if not isinstance(panel_id, str) or not _valid_panel_id(panel_id):
        raise ReshootConfigError(f"invalid panel ID {panel_id!r}")
    path = _as_path(config_path)
    probe = load_config(path)
    source = probe.get("source")
    comic_id = probe.get("comic_id")
    if not isinstance(source, Mapping) or not isinstance(source.get("repo_root"), str):
        raise ReshootConfigError("config has no declared repo_root")
    if not isinstance(comic_id, str):
        raise ReshootConfigError("config has no declared comic_id")
    _ensure_config_write_path(path, _as_path(source["repo_root"]), comic_id)
    with _file_lock(path):
        config = load_config(path)
        errors = validate_config(config, check_sources=False)
        if errors:
            raise ConfigValidationError(errors)
        panels = config["panels"]
        if panel_id not in panels:
            raise ReshootConfigError(f"unknown panel ID: {panel_id}")
        panel = panels[panel_id]
        if not isinstance(panel, dict):
            raise ReshootConfigError(f"panel {panel_id} is malformed")
        if expected_panel_revision is not None and (
            isinstance(expected_panel_revision, bool)
            or not isinstance(expected_panel_revision, int)
            or expected_panel_revision < 0
        ):
            raise ReshootConfigError("expected_panel_revision must be nonnegative or null")
        if expected_panel_revision is not None and panel.get("revision") != expected_panel_revision:
            raise RevisionConflictError({
                panel_id: {
                    "expected": expected_panel_revision,
                    "current": panel.get("revision"),
                }
            })
        value = _candidate_record_for_save(config, panel_id, candidate)
        candidate_id = value["candidate_id"]
        existing_values = panel.get("candidates")
        if not isinstance(existing_values, list):
            raise ReshootConfigError(f"{panel_id}: candidates must be a list")
        for existing in existing_values:
            if not isinstance(existing, Mapping):
                continue
            existing_id = existing.get("candidate_id", existing.get("id"))
            if existing_id != candidate_id:
                continue
            old_fp = existing.get("fingerprint", existing.get("candidate_fingerprint"))
            new_fp = value.get("fingerprint", value.get("candidate_fingerprint"))
            if old_fp == new_fp or new_fp is None:
                return _deepcopy(config)
            raise ReshootConfigError(
                f"candidate {candidate_id!r} already exists with different fingerprint"
            )
        override = panel.get("prompt_override")
        if not isinstance(override, Mapping):
            raise ReshootConfigError(f"{panel_id}: prompt_override is malformed")
        prompt_revision = value.get(
            "prompt_override_revision", value.get("prompt_revision")
        )
        if prompt_revision is not None and (
            isinstance(prompt_revision, bool) or not isinstance(prompt_revision, int)
        ):
            raise ReshootConfigError("candidate prompt revision must be an integer")
        if prompt_revision is not None and prompt_revision != override.get("revision"):
            value["eligible"] = False
            value["candidate_ready"] = False
            value["invalidated_reason"] = "prompt_override_changed"
            value["invalidated_prompt_revision"] = override.get("revision")
        value.setdefault("eligible", False)
        value.setdefault("candidate_ready", value.get("status") == "ready" and value["eligible"])
        value.setdefault("recorded_at", _utc_now())
        value.setdefault("created_by", str(actor or "runner"))
        existing_values.append(value)
        panel["revision"] += 1
        config["revision"] += 1
        config["last_operation"] = {
            "actor": str(actor or "runner"),
            "operation": "candidate_recorded",
            "candidate_id": candidate_id,
            "panels": [panel_id],
            "revision": config["revision"],
        }
        errors = validate_config(config, check_sources=False)
        if errors:
            raise ConfigValidationError(errors)
        _atomic_write_json(path, config)
        return _deepcopy(config)


def _utc_now() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat()


def _candidate_read_json(path: Path) -> dict[str, Any]:
    try:
        value = _load_json(path, "candidate job")
    except ReshootConfigError:
        return {}
    return value if isinstance(value, dict) else {}


def _candidate_write_json(path: Path, value: Mapping[str, Any]) -> None:
    _atomic_write_json(path, value)


def _candidate_client_queue(client: Any, workflow: Mapping[str, Any]) -> str:
    for name in ("queue_workflow", "queue", "queue_prompt", "submit_workflow"):
        method = getattr(client, name, None)
        if callable(method):
            result = method(workflow)
            if result:
                return str(result)
    raise CandidateGenerationError("Comfy client has no queue_workflow/queue method")


def _candidate_client_history(client: Any, prompt_id: str) -> Mapping[str, Any] | None:
    for name in ("history", "get_history", "history_for"):
        method = getattr(client, name, None)
        if callable(method):
            result = method(str(prompt_id))
            return result if isinstance(result, Mapping) else None
    raise CandidateGenerationError("Comfy client has no history method")


def _candidate_client_download(
    client: Any, media: Mapping[str, Any], destination: Path
) -> None:
    for name in ("download_image", "download_media", "download"):
        method = getattr(client, name, None)
        if callable(method):
            result = method(media, destination)
            if result is not None:
                returned = _as_path(result)
                if returned != destination:
                    raise CandidateGenerationError(
                        f"Comfy download returned outside candidate path: {returned}"
                    )
            return
    raise CandidateGenerationError("Comfy client has no download_image method")


def _candidate_media_from_history(
    record: Mapping[str, Any], prompt_id: str
) -> dict[str, str] | None:
    status = record.get("status")
    if isinstance(status, Mapping):
        status_text = str(
            status.get("status_str") or status.get("status") or ""
        ).lower()
        if status_text in {"error", "failed", "failure", "cancelled", "canceled"}:
            raise CandidateGenerationError(
                f"ComfyUI job {prompt_id} failed: {status.get('messages', status)}"
            )
    elif isinstance(status, str) and status.lower() in {
        "error", "failed", "failure", "cancelled", "canceled"
    }:
        raise CandidateGenerationError(f"ComfyUI job {prompt_id} failed: {status}")
    outputs = record.get("outputs")
    if isinstance(outputs, Mapping):
        for output in outputs.values():
            if not isinstance(output, Mapping):
                continue
            images = output.get("images")
            if isinstance(images, list) and images:
                image = images[0]
                if isinstance(image, Mapping) and isinstance(image.get("filename"), str):
                    return {
                        "filename": image["filename"],
                        "subfolder": str(image.get("subfolder", "")),
                        "type": str(image.get("type", "output")),
                    }
    if isinstance(status, Mapping):
        done = status.get("completed") is True or str(
            status.get("status_str") or status.get("status") or ""
        ).lower() in {"completed", "complete", "done", "success", "succeeded"}
    else:
        done = isinstance(status, str) and status.lower() in {
            "completed", "complete", "done", "success", "succeeded"
        }
    if done:
        raise CandidateGenerationError(
            f"ComfyUI job {prompt_id} completed without an image"
        )
    return None


def _wait_candidate(
    client: Any, prompt_id: str, poll_seconds: float, job_timeout: float
) -> dict[str, str]:
    import time
    started = time.monotonic()
    while True:
        record = _candidate_client_history(client, prompt_id)
        if record is not None:
            media = _candidate_media_from_history(record, prompt_id)
            if media is not None:
                return media
        if time.monotonic() - started >= job_timeout:
            raise TimeoutError(
                f"job {prompt_id} is unresolved after {job_timeout:g} seconds; "
                "it was not cancelled and will resume on the next run"
            )
        if poll_seconds:
            time.sleep(poll_seconds)


def _candidate_workflow_from_entry(value: Any) -> Mapping[str, Any] | None:
    if isinstance(value, Mapping):
        for key in ("prompt", "workflow", "graph"):
            item = value.get(key)
            if isinstance(item, Mapping):
                return item
    elif isinstance(value, (list, tuple)):
        for item in value[2:4]:
            if isinstance(item, Mapping):
                return item
    return None


def _candidate_prefix_matches(
    workflow: Mapping[str, Any], prefix: str
) -> bool:
    for node in workflow.values():
        if not isinstance(node, Mapping) or node.get("class_type") != "SaveImage":
            continue
        inputs = node.get("inputs")
        if isinstance(inputs, Mapping) and inputs.get("filename_prefix") == prefix:
            return True
    return False


def _candidate_request(client: Any, path: str) -> Any:
    method = getattr(client, "_request", None)
    if callable(method):
        return method(path)
    method = getattr(client, "_request_json", None)
    if callable(method):
        return method(path, method="GET")
    return None


def _recover_candidate_job(client: Any, prefix: str) -> str:
    matches: set[str] = set()
    queue = _candidate_request(client, "/queue") or {}
    for key in ("queue_running", "queue_pending"):
        entries = queue.get(key, []) if isinstance(queue, Mapping) else []
        if not isinstance(entries, list):
            continue
        for entry in entries:
            workflow = _candidate_workflow_from_entry(entry)
            if not isinstance(workflow, Mapping) or not _candidate_prefix_matches(workflow, prefix):
                continue
            if isinstance(entry, (list, tuple)) and len(entry) > 1:
                matches.add(str(entry[1]))
            elif isinstance(entry, Mapping):
                value = entry.get("prompt_id", entry.get("id"))
                if value:
                    matches.add(str(value))
    history = _candidate_request(client, "/history?max_items=500") or {}
    if isinstance(history, Mapping):
        for prompt_id, item in history.items():
            workflow = _candidate_workflow_from_entry(
                item.get("prompt") if isinstance(item, Mapping) else None
            )
            if isinstance(workflow, Mapping) and _candidate_prefix_matches(workflow, prefix):
                matches.add(str(prompt_id))
    if len(matches) > 1:
        raise CandidateGenerationError(
            f"multiple jobs match isolated prefix {prefix!r}; inspect ComfyUI"
        )
    if not matches:
        raise CandidateGenerationError(
            f"submission for {prefix!r} is uncertain; no matching job found; "
            "automatic resubmission is disabled"
        )
    return next(iter(matches))


def _candidate_attempt_dirs(round_root: Path, panel_id: str) -> list[Path]:
    root = round_root / "candidates" / panel_id
    if not root.is_dir():
        return []
    values = [
        path for path in root.glob("attempt-*")
        if path.is_dir() and re.fullmatch(r"attempt-\d+", path.name)
    ]
    return sorted(values, key=lambda path: int(path.name.split("-", 1)[1]))


def _candidate_next_attempt(round_root: Path, panel_id: str) -> Path:
    attempts = _candidate_attempt_dirs(round_root, panel_id)
    number = (
        max((int(path.name.split("-", 1)[1]) for path in attempts), default=0) + 1
    )
    return round_root / "candidates" / panel_id / f"attempt-{number:03d}"


def _candidate_job_path(attempt_dir: Path) -> Path:
    return attempt_dir / "job.json"


def _candidate_selected_reviewed(panel: Mapping[str, Any]) -> tuple[bool, str]:
    review = panel.get("review")
    override = panel.get("prompt_override")
    if not isinstance(review, Mapping) or not isinstance(override, Mapping):
        return False, "review or prompt_override is malformed"
    if review.get("selected_for_reshoot") is not True:
        return False, "panel is not selected_for_reshoot"
    prompt = effective_prompt(panel)
    if not prompt:
        return False, "effective prompt is empty"
    if override.get("reviewed_revision") != override.get("revision"):
        return False, "effective prompt is not reviewed at its current revision"
    return True, ""


def _candidate_by_fingerprint(
    panel: Mapping[str, Any], fingerprint: str
) -> Mapping[str, Any] | None:
    values = panel.get("candidates")
    if not isinstance(values, list):
        return None
    for value in values:
        if isinstance(value, Mapping) and value.get("fingerprint") == fingerprint:
            return value
    return None


def _candidate_record_ready(
    config: Mapping[str, Any],
    panel_id: str,
    candidate: Mapping[str, Any],
) -> bool:
    if str(candidate.get("status", "")).lower() not in {"ready", "complete"}:
        return False
    image_value = candidate.get("image_path")
    if not isinstance(image_value, str):
        return False
    try:
        image_path = _reshoot_path_for_config(config, image_value)
        info = _candidate_image_info(image_path)
        panel_value = config["panels"].get(panel_id)
        source_value = panel_value.get("source") if isinstance(panel_value, Mapping) else None
        expected = source_value.get("image_size") if isinstance(source_value, Mapping) else None
        if isinstance(expected, list) and len(expected) == 2 and info.get("size") != expected:
            return False
    except (ReshootConfigError, CandidateGenerationError, OSError):
        return False
    return True


def _candidate_request_for_panel(
    config: Mapping[str, Any],
    panel_id: str,
    round_root: Path,
    attempt_dir: Path,
) -> dict[str, Any]:
    panel = config["panels"][panel_id]
    prompt = effective_prompt(panel)
    source = panel["source"]
    settings = source.get("settings")
    if not isinstance(settings, Mapping):
        settings = {}
    prefix = f"sd-comic-reshoots/{round_root.name}/{panel_id}/{attempt_dir.name}"
    workflow = build_candidate_workflow(panel, prompt, prefix)
    fingerprint = candidate_fingerprint(prompt, workflow, settings)
    candidate_id = (
        f"{round_root.name}-{panel_id}-{attempt_dir.name}-{fingerprint[:16]}"
    )
    image_path = (attempt_dir / "candidate.png").resolve()
    root = _as_path(config["source"]["repo_root"])
    return {
        "schema_version": CANDIDATE_SCHEMA_VERSION,
        "comic_id": config["comic_id"],
        "panel_id": panel_id,
        "candidate_id": candidate_id,
        "attempt": attempt_dir.name,
        "round_id": round_root.name,
        "fingerprint": fingerprint,
        "prompt": prompt,
        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        "prompt_override_revision": panel["prompt_override"].get("revision"),
        "source_image_sha256": source.get("image_sha256"),
        "settings": _deepcopy(dict(settings)),
        "settings_sha256": _json_hash(settings),
        "workflow": _deepcopy(workflow),
        "workflow_sha256": _json_hash(workflow),
        "output_prefix": prefix,
        "image_path": str(image_path),
        "image_path_relative": _relative(image_path, root),
    }


def _candidate_summary(
    panel_id: str, attempt_dir: Path, job: Mapping[str, Any]
) -> dict[str, Any]:
    value: dict[str, Any] = {
        "panel_id": panel_id,
        "attempt": attempt_dir.name,
        "state": job.get("state", "planned"),
        "candidate_id": job.get("candidate_id"),
        "prompt_id": job.get("prompt_id"),
        "fingerprint": job.get("fingerprint"),
    }
    for key in ("image_path", "error"):
        if job.get(key):
            value[key] = job[key]
    return value


def _record_candidate_after_run(
    config_path: Path,
    panel_id: str,
    candidate: Mapping[str, Any],
) -> dict[str, Any]:
    config = load_config(config_path)
    panel = config.get("panels", {}).get(panel_id)
    if not isinstance(panel, Mapping):
        raise ReshootConfigError(f"unknown panel ID: {panel_id}")
    return save_candidate(
        config_path,
        panel_id,
        candidate,
        expected_panel_revision=panel.get("revision"),
        actor="runner",
    )


def _run_candidate_panel(
    config_path: Path,
    round_root: Path,
    panel_id: str,
    client: Any,
    *,
    poll_seconds: float,
    job_timeout: float,
    retry_failed: bool,
) -> dict[str, Any]:
    config = load_config(config_path)
    panels = config.get("panels")
    if not isinstance(panels, Mapping) or panel_id not in panels:
        raise ReshootConfigError(f"unknown panel ID: {panel_id}")
    panel = panels[panel_id]
    if not isinstance(panel, Mapping):
        raise ReshootConfigError(f"panel {panel_id} is malformed")
    selected, reason = _candidate_selected_reviewed(panel)
    if not selected:
        raise ReshootConfigError(f"{panel_id}: {reason}")
    prompt = effective_prompt(panel)
    settings = panel["source"].get("settings", {})
    if not isinstance(settings, Mapping):
        settings = {}
    probe = build_candidate_workflow(panel, prompt, "probe")
    fingerprint = candidate_fingerprint(prompt, probe, settings)
    existing = _candidate_by_fingerprint(panel, fingerprint)
    if existing is not None:
        if _candidate_record_ready(config, panel_id, existing):
            return {
                "panel_id": panel_id,
                "state": "skipped",
                "candidate_id": existing.get("candidate_id", existing.get("id")),
                "fingerprint": fingerprint,
                "image_path": existing.get("image_path"),
            }
        if str(existing.get("status", "")).lower() == "failed" and not retry_failed:
            raise CandidateGenerationError(
                f"{panel_id}: a previous attempt failed; use --retry-failed"
            )
    attempt_dir: Path | None = None
    job: dict[str, Any] = {}
    for candidate_dir in reversed(_candidate_attempt_dirs(round_root, panel_id)):
        job_path = _candidate_job_path(candidate_dir)
        value = _candidate_read_json(job_path)
        if value.get("fingerprint") == fingerprint:
            attempt_dir = candidate_dir
            job = value
            break
    if attempt_dir is None or (job.get("state") == "failed" and retry_failed):
        attempt_dir = _candidate_next_attempt(round_root, panel_id)
        job = {}
    attempt_dir.mkdir(parents=True, exist_ok=True)
    request_path = attempt_dir / "request.json"
    request = _candidate_request_for_panel(config, panel_id, round_root, attempt_dir)
    if request_path.is_file():
        saved_request = _candidate_read_json(request_path)
        if saved_request.get("fingerprint") != request["fingerprint"]:
            raise CandidateGenerationError(
                f"{panel_id}: attempt request fingerprint differs from current request"
            )
        request = saved_request
    else:
        _candidate_write_json(request_path, request)
    fingerprint = str(request["fingerprint"])
    workflow = request.get("workflow")
    if not isinstance(workflow, Mapping):
        raise CandidateGenerationError(f"{panel_id}: request workflow is malformed")
    prefix = str(request["output_prefix"])
    candidate_id = str(request["candidate_id"])
    job_path = _candidate_job_path(attempt_dir)
    job.setdefault("schema_version", CANDIDATE_SCHEMA_VERSION)
    job.setdefault("comic_id", config["comic_id"])
    job.setdefault("panel_id", panel_id)
    job.setdefault("candidate_id", candidate_id)
    job.setdefault("attempt", attempt_dir.name)
    job.setdefault("fingerprint", fingerprint)
    job.setdefault("request_path", str(request_path.resolve()))
    job.setdefault("image_path", request["image_path"])
    if job.get("fingerprint") != fingerprint:
        raise CandidateGenerationError(f"{panel_id}: job fingerprint differs from request")
    if job.get("state") == "failed" and not retry_failed:
        raise CandidateGenerationError(
            f"{panel_id}: job failed earlier; use --retry-failed"
        )
    if job.get("state") == "failed" and retry_failed:
        attempt_dir = _candidate_next_attempt(round_root, panel_id)
        attempt_dir.mkdir(parents=True, exist_ok=True)
        request = _candidate_request_for_panel(config, panel_id, round_root, attempt_dir)
        _candidate_write_json(attempt_dir / "request.json", request)
        workflow = request["workflow"]
        prefix = str(request["output_prefix"])
        candidate_id = str(request["candidate_id"])
        job_path = _candidate_job_path(attempt_dir)
        job = {
            "schema_version": CANDIDATE_SCHEMA_VERSION,
            "comic_id": config["comic_id"],
            "panel_id": panel_id,
            "candidate_id": candidate_id,
            "attempt": attempt_dir.name,
            "fingerprint": request["fingerprint"],
            "request_path": str((attempt_dir / "request.json").resolve()),
            "image_path": request["image_path"],
        }
    prompt_id = job.get("prompt_id")
    if job.get("state") == "submission_uncertain" and not prompt_id:
        prompt_id = _recover_candidate_job(client, prefix)
        job.update({
            "prompt_id": str(prompt_id),
            "state": "queued",
            "recovered_at": _utc_now(),
        })
        _candidate_write_json(job_path, job)
    if not prompt_id:
        job.update({
            "state": "submitting",
            "submitted_at": job.get("submitted_at", _utc_now()),
            "output_prefix": prefix,
        })
        _candidate_write_json(job_path, job)
        try:
            prompt_id = _candidate_client_queue(client, workflow)
        except Exception as exc:
            job.update({
                "state": "submission_uncertain",
                "error": str(exc),
                "updated_at": _utc_now(),
            })
            _candidate_write_json(job_path, job)
            raise CandidateGenerationError(
                f"{panel_id}: submission outcome is uncertain; no automatic retry"
            ) from exc
        job.update({
            "prompt_id": str(prompt_id),
            "state": "queued",
            "updated_at": _utc_now(),
        })
        _candidate_write_json(job_path, job)
    destination = _reshoot_path_for_config(config, request["image_path"])
    try:
        media = job.get("media")
        if not isinstance(media, Mapping):
            job.update({"state": "waiting", "updated_at": _utc_now()})
            _candidate_write_json(job_path, job)
            media = _wait_candidate(client, str(prompt_id), poll_seconds, job_timeout)
            job.update({
                "media": _deepcopy(dict(media)),
                "state": "downloading",
                "updated_at": _utc_now(),
            })
            _candidate_write_json(job_path, job)
        if not destination.is_file():
            _candidate_client_download(client, media, destination)
        info = _candidate_image_info(destination)
        source_value = panel.get("source")
        expected_size = source_value.get("image_size") if isinstance(source_value, Mapping) else None
        if (
            isinstance(expected_size, list)
            and len(expected_size) == 2
            and info.get("size") != expected_size
        ):
            raise CandidateGenerationError(
                f"{panel_id}: candidate dimensions {info.get('size')} "
                f"do not match source dimensions {expected_size}"
            )
        job.update({
            "state": "complete",
            "prompt_id": str(prompt_id),
            "sha256": info["sha256"],
            "size": info.get("size"),
            "completed_at": _utc_now(),
            "updated_at": _utc_now(),
        })
        _candidate_write_json(job_path, job)
    except TimeoutError as exc:
        job.update({"state": "waiting", "error": str(exc), "updated_at": _utc_now()})
        _candidate_write_json(job_path, job)
        raise
    except CandidateGenerationError as exc:
        text = str(exc).lower()
        job.update({
            "state": "failed" if any(word in text for word in ("failed", "cancel")) else "waiting",
            "error": str(exc),
            "updated_at": _utc_now(),
        })
        _candidate_write_json(job_path, job)
        raise
    except Exception as exc:
        job.update({"state": "waiting", "error": str(exc), "updated_at": _utc_now()})
        _candidate_write_json(job_path, job)
        raise CandidateGenerationError(f"{panel_id}: candidate download failed: {exc}") from exc
    candidate = {
        **request,
        "id": candidate_id,
        "candidate_id": candidate_id,
        "status": "ready",
        "job_status": "complete",
        "qa_state": "unreviewed",
        "candidate_ready": False,
        "eligible": False,
        "image_path": str(destination),
        "image_sha256": info["sha256"],
        "image_size": info.get("size"),
        "prompt_id": str(prompt_id),
        "job_id": str(prompt_id),
        "completed_at": job.get("completed_at"),
    }
    saved = _record_candidate_after_run(config_path, panel_id, candidate)
    current = saved.get("panels", {}).get(panel_id, {})
    current_candidate = _candidate_by_fingerprint(current, fingerprint)
    return _candidate_summary(
        panel_id,
        attempt_dir,
        {
            **job,
            "state": "complete",
            "candidate_id": (
                current_candidate.get("candidate_id", candidate_id)
                if isinstance(current_candidate, Mapping)
                else candidate_id
            ),
            "image_path": str(destination),
        },
    )


def run_candidate_generation(
    config_path: str | os.PathLike[str],
    *,
    round_id: str = "round-001",
    panel_ids: Iterable[str] | None = None,
    client: Any | None = None,
    comfy_url: str = "http://127.0.0.1:8188",
    poll_seconds: float = 3.0,
    job_timeout: float = 3600.0,
    retry_failed: bool = False,
    check_sources: bool = True,
    fail_fast: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Generate selected reviewed panels into an isolated reshoot round.

    A durable `job.json` is written before queueing. Known prompt IDs are
    resumed, while uncertain submissions are only reconciled against Comfy's
    queue/history and are never reposted automatically.
    """

    if isinstance(poll_seconds, bool) or not isinstance(poll_seconds, (int, float)):
        raise ReshootConfigError("poll_seconds must be numeric")
    if isinstance(job_timeout, bool) or not isinstance(job_timeout, (int, float)):
        raise ReshootConfigError("job_timeout must be numeric")
    if poll_seconds < 0 or job_timeout < 0:
        raise ReshootConfigError("poll_seconds and job_timeout must be nonnegative")
    _safe_candidate_component(round_id, "round_id")
    path = _as_path(config_path)
    config = load_config(path)
    source = config.get("source")
    comic_id = config.get("comic_id")
    if not isinstance(source, Mapping) or not isinstance(source.get("repo_root"), str):
        raise ReshootConfigError("config has no declared repository root")
    if not isinstance(comic_id, str) or not _valid_panel_id(comic_id):
        raise ReshootConfigError("config has no valid comic_id")
    _ensure_config_write_path(path, _as_path(source["repo_root"]), comic_id)
    errors = validate_config(config, check_sources=check_sources)
    if errors:
        raise ConfigValidationError(errors)
    panels = config.get("panels")
    if not isinstance(panels, Mapping):
        raise ConfigValidationError(["panels must be an object"])
    order = config.get("panel_order")
    if not isinstance(order, list):
        order = list(panels)
    selected = []
    for panel_id in order:
        panel = panels.get(panel_id)
        review = panel.get("review") if isinstance(panel, Mapping) else None
        if isinstance(review, Mapping) and review.get("selected_for_reshoot") is True:
            selected.append(panel_id)
    if panel_ids is not None:
        requested = list(panel_ids)
        if any(not isinstance(value, str) for value in requested):
            raise ReshootConfigError("panel_ids must contain strings")
        unknown = sorted(set(requested) - set(panels))
        if unknown:
            raise ReshootConfigError(f"unknown panel IDs: {unknown}")
        unselected = sorted(set(requested) - set(selected))
        if unselected:
            raise ReshootConfigError(
                f"panel IDs are not selected_for_reshoot: {unselected}"
            )
        wanted = set(requested)
        selected = [panel_id for panel_id in selected if panel_id in wanted]
    reshoot_root = _reshoot_root_for_config(config)
    round_root = reshoot_root / "rounds" / round_id
    if not _within(round_root, reshoot_root):
        raise ReshootConfigError("candidate round path escapes reshoot directory")
    summary: dict[str, Any] = {
        "config_path": str(path),
        "comic_id": comic_id,
        "round_id": round_id,
        "selected_panel_ids": selected,
        "results": [],
        "completed": 0,
        "skipped": 0,
        "failed": 0,
        "dry_run": bool(dry_run),
    }
    if dry_run:
        for panel_id in selected:
            panel = panels[panel_id]
            if not isinstance(panel, Mapping):
                raise ReshootConfigError(f"{panel_id}: panel is malformed")
            allowed, reason = _candidate_selected_reviewed(panel)
            if not allowed:
                raise ReshootConfigError(f"{panel_id}: {reason}")
            prompt = effective_prompt(panel)
            settings = panel["source"].get("settings", {})
            if not isinstance(settings, Mapping):
                settings = {}
            workflow = build_candidate_workflow(panel, prompt, "probe")
            fingerprint = candidate_fingerprint(prompt, workflow, settings)
            attempt = _candidate_next_attempt(round_root, panel_id).name
            summary["results"].append({
                "panel_id": panel_id,
                "state": "planned",
                "attempt": attempt,
                "fingerprint": fingerprint,
                "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            })
        summary["planned"] = len(summary["results"])
        return summary
    round_root.mkdir(parents=True, exist_ok=True)
    run_manifest_path = round_root / "run.json"
    run_manifest = {
        "schema_version": CANDIDATE_SCHEMA_VERSION,
        "comic_id": comic_id,
        "round_id": round_id,
        "config_path": str(path),
        "config_revision_at_start": config.get("revision"),
        "selected_panel_ids": selected,
        "created_at": _utc_now(),
        "retry_failed": bool(retry_failed),
    }
    if run_manifest_path.is_file():
        prior = _candidate_read_json(run_manifest_path)
        if prior.get("comic_id") != comic_id or prior.get("round_id") != round_id:
            raise CandidateGenerationError("existing run manifest belongs to another comic/round")
        if prior.get("selected_panel_ids") not in (None, selected):
            raise CandidateGenerationError(
                "existing run manifest selects a different panel set; choose another round"
            )
        run_manifest = prior
    if client is None:
        try:
            from comic_cli.comfy_krea2_comics import ComfyClient
            client = ComfyClient(comfy_url)
        except Exception as exc:
            raise CandidateGenerationError(f"could not construct ComfyUI client: {exc}") from exc
    with _file_lock(round_root / ".runner_state"):
        if not run_manifest_path.is_file():
            _candidate_write_json(run_manifest_path, run_manifest)
        for panel_id in selected:
            try:
                result = _run_candidate_panel(
                    path,
                    round_root,
                    panel_id,
                    client,
                    poll_seconds=float(poll_seconds),
                    job_timeout=float(job_timeout),
                    retry_failed=retry_failed,
                )
                summary["results"].append(result)
                state = result.get("state")
                if state == "skipped":
                    summary["skipped"] += 1
                elif state in {"complete", "ready", "recovered"}:
                    summary["completed"] += 1
            except Exception as exc:
                summary["failed"] += 1
                summary["results"].append({
                    "panel_id": panel_id,
                    "state": "failed",
                    "error": str(exc),
                })
                if fail_fast:
                    break
    summary["run_manifest_path"] = str(run_manifest_path)
    return summary


__all__.extend([
    "CANDIDATE_SCHEMA_VERSION",
    "CandidateGenerationError",
    "build_candidate_workflow",
    "candidate_fingerprint",
    "run_candidate_generation",
    "save_candidate",
])
