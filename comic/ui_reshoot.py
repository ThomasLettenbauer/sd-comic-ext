"""Local, read-only-first review UI for a single comic reshoot config.

The review helper deliberately has no generation or replacement controls.  It
only reads one config, lets a reviewer edit the full effective prompt and QA
fields, and delegates concurrency-safe saves to :mod:`comic.reshoot`.

The module is kept independent from the A1111/Forge extension.  The backend is
imported lazily so the pure view and patch helpers remain usable in tests and
by the standalone launcher.
"""
from __future__ import annotations

import argparse
import copy
import importlib
import json
import os
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

try:  # Gradio is optional for callers that only use the pure helpers.
    import gradio as gr
except ImportError:  # pragma: no cover - exercised only without the UI extra
    gr = None  # type: ignore[assignment]

try:  # The config backend is added independently of this UI.
    from comic import reshoot as reshoot_backend
except (ImportError, ModuleNotFoundError):  # pragma: no cover - import order
    reshoot_backend = None  # type: ignore[assignment]


BATCH_SIZE = 6
ALL_PAGES = "All source pages"
FILTER_CHOICES = [
    "all",
    "unreviewed",
    "reshoot",
    "prompt-reviewed",
    "candidate-ready",
]
STATUS_CHOICES = ["unreviewed", "keep", "reshoot", "needs_detail"]
PRIORITY_CHOICES = ["", "low", "medium", "high", "critical"]
ROW_FIELDS = (
    "prompt_text",
    "issues",
    "user_notes",
    "qa_notes",
    "priority",
    "selected_for_reshoot",
    "status",
)


def _backend() -> Any:
    """Return the backend module, importing it after module load if needed."""
    global reshoot_backend
    if reshoot_backend is None:
        reshoot_backend = importlib.import_module("comic.reshoot")
    return reshoot_backend


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _panel_map(config: Mapping[str, Any]) -> Mapping[str, Mapping[str, Any]]:
    panels = config.get("panels", {})
    if isinstance(panels, Mapping):
        return panels  # type: ignore[return-value]
    # A list is not the contract, but accepting it makes the viewer useful for
    # a hand-created draft while preserving stable IDs.
    result: dict[str, Mapping[str, Any]] = {}
    if isinstance(panels, Sequence) and not isinstance(panels, (str, bytes)):
        for index, panel in enumerate(panels):
            if isinstance(panel, Mapping):
                panel_id = str(panel.get("panel_id") or panel.get("id") or index)
                result[panel_id] = panel
    return result


def panel_order(config: Mapping[str, Any]) -> list[str]:
    """Return the stable configured order without sorting or renumbering IDs."""
    panels = _panel_map(config)
    configured = config.get("panel_order")
    order: list[str] = []
    if isinstance(configured, Sequence) and not isinstance(configured, (str, bytes)):
        for panel_id in configured:
            key = str(panel_id)
            if key in panels and key not in order:
                order.append(key)
    for panel_id in panels:
        key = str(panel_id)
        if key not in order:
            order.append(key)
    return order


def effective_prompt(panel: Mapping[str, Any]) -> str:
    """Return the exact saved full override, or the immutable original prompt.

    In particular, this function does not strip, compile, append scene text,
    or fall back on a shortened ``positive_extra`` field.
    """
    override = _mapping(panel.get("prompt_override"))
    text = override.get("text")
    if text is not None:
        return str(text)
    source = _mapping(panel.get("source"))
    original = source.get("original_prompt", "")
    return "" if original is None else str(original)


def _source_page(panel: Mapping[str, Any]) -> Any:
    return _mapping(panel.get("intention")).get("source_page")


def _source_panel_index(panel: Mapping[str, Any]) -> Any:
    return _mapping(panel.get("intention")).get("source_panel_index")


def _assembly_mapping(config: Mapping[str, Any], panel_id: str) -> Mapping[str, Any]:
    assembly = _mapping(config.get("assembly"))
    mapping = assembly.get("source_to_fixed")
    if isinstance(mapping, Mapping) and panel_id in mapping:
        value = mapping[panel_id]
        if isinstance(value, Mapping):
            return value
    return {}


def _fixed_page(mapping: Mapping[str, Any]) -> Any:
    for key in ("fixed_page", "fixed_page_number", "page"):
        value = mapping.get(key)
        if value is not None:
            return value
    return None


def _fixed_panel_index(mapping: Mapping[str, Any]) -> Any:
    for key in ("fixed_panel_index", "panel_index", "fixed_index"):
        value = mapping.get(key)
        if value is not None:
            return value
    return None


def fixed_context(config: Mapping[str, Any], panel_id: str) -> dict[str, Any]:
    """Return only explicitly known fixed-layout context.

    A source page is never treated as a fixed page by position.  A fixed
    context appears only when the backend supplied an explicit mapping entry.
    """
    mapping = _assembly_mapping(config, panel_id)
    if not mapping:
        return {"known": False, "page": None, "panel_index": None, "box": None}
    box = mapping.get("box") or mapping.get("crop_box") or mapping.get("fixed_box")
    if isinstance(box, Sequence) and not isinstance(box, (str, bytes)):
        box = list(box)
    else:
        box = None
    return {
        "known": bool(mapping.get("verified") is True and _fixed_page(mapping) is not None),
        "page": _fixed_page(mapping),
        "panel_index": _fixed_panel_index(mapping),
        "box": box,
        "mapping": mapping,
    }


def _path_value(value: Any) -> str | None:
    if isinstance(value, (str, os.PathLike)):
        text = os.fspath(value)
        return text if text else None
    return None


def _candidate_id(candidate: Mapping[str, Any]) -> str:
    return str(
        candidate.get("candidate_id")
        or candidate.get("id")
        or candidate.get("attempt_id")
        or "candidate"
    )


def _candidate_path(candidate: Mapping[str, Any]) -> str | None:
    for key in ("image_path", "output_path", "path", "image", "png"):
        value = _path_value(candidate.get(key))
        if value:
            return value
    return None


def _candidate_is_ready(candidate: Mapping[str, Any]) -> bool:
    if bool(candidate.get("eligible")) or bool(candidate.get("candidate_ready")):
        return True
    state = str(
        candidate.get("qa_state")
        or candidate.get("status")
        or candidate.get("review_status")
        or ""
    ).lower()
    return state in {"ready", "approved", "accepted", "passed", "candidate-ready"}


def _candidates(panel: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    values = panel.get("candidates", [])
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
        return []
    return [value for value in values if isinstance(value, Mapping)]


def _prompt_reviewed(panel: Mapping[str, Any]) -> bool:
    override = _mapping(panel.get("prompt_override"))
    reviewed = override.get("reviewed_revision")
    revision = override.get("revision")
    return reviewed is not None and revision is not None and reviewed == revision


def _matches_filter(panel: Mapping[str, Any], filter_name: str) -> bool:
    filter_name = str(filter_name or "all").lower()
    review = _mapping(panel.get("review"))
    status = str(review.get("status") or "unreviewed").lower()
    if filter_name in ("all", ""):
        return True
    if filter_name == "unreviewed":
        return status == "unreviewed"
    if filter_name == "reshoot":
        return status == "reshoot" or bool(review.get("selected_for_reshoot"))
    if filter_name == "prompt-reviewed":
        return _prompt_reviewed(panel)
    if filter_name == "candidate-ready":
        return any(_candidate_is_ready(candidate) for candidate in _candidates(panel))
    return True


def _matches_page(panel: Mapping[str, Any], page_filter: Any) -> bool:
    if page_filter in (None, "", ALL_PAGES):
        return True
    source_page = _source_page(panel)
    if source_page is None:
        return False
    return str(source_page) == str(page_filter).removeprefix("Script page ")


def filtered_panel_ids(
    config: Mapping[str, Any],
    filter_name: str = "all",
    page_filter: Any = ALL_PAGES,
) -> list[str]:
    panels = _panel_map(config)
    return [
        panel_id
        for panel_id in panel_order(config)
        if _matches_filter(panels[panel_id], filter_name)
        and _matches_page(panels[panel_id], page_filter)
    ]


def page_choices(config: Mapping[str, Any]) -> list[str]:
    pages: list[str] = []
    for panel_id in panel_order(config):
        value = _source_page(_panel_map(config)[panel_id])
        if value is not None and str(value) not in pages:
            pages.append(str(value))
    # Source order is already stable; numeric sorting only affects the display
    # choices and never panel ordering.
    try:
        pages.sort(key=lambda value: (0, int(value)))
    except ValueError:
        pass
    return [ALL_PAGES, *pages]


def batch_ids(
    config: Mapping[str, Any],
    filter_name: str = "all",
    page_filter: Any = ALL_PAGES,
    batch: int = 1,
) -> list[str]:
    ids = filtered_panel_ids(config, filter_name, page_filter)
    try:
        batch_number = max(1, int(batch))
    except (TypeError, ValueError):
        batch_number = 1
    start = (batch_number - 1) * BATCH_SIZE
    return ids[start : start + BATCH_SIZE]


def batch_count(
    config: Mapping[str, Any], filter_name: str = "all", page_filter: Any = ALL_PAGES
) -> int:
    count = len(filtered_panel_ids(config, filter_name, page_filter))
    return max(1, (count + BATCH_SIZE - 1) // BATCH_SIZE)


def _display_path(path: Any) -> str | None:
    value = _path_value(path)
    if not value:
        return None
    return os.path.abspath(value)


def _fixed_page_path(config: Mapping[str, Any], fixed: Mapping[str, Any]) -> str | None:
    mapping = _mapping(fixed.get("mapping"))
    path = _display_path(mapping.get("fixed_file"))
    if path:
        return path

    page = fixed.get("page")
    assembly = _mapping(config.get("assembly"))
    snapshot = _mapping(assembly.get("recipe_snapshot"))
    paths = snapshot.get("pages")
    if isinstance(paths, Mapping) and page is not None:
        value = paths.get(str(page), paths.get(page))
        if isinstance(value, Mapping):
            value = value.get("fixed_file") or value.get("path")
        path = _display_path(value)
        if path:
            return path
    if isinstance(paths, Sequence) and not isinstance(paths, (str, bytes)):
        for value in paths:
            if not isinstance(value, Mapping):
                continue
            if str(value.get("page") or value.get("fixed_page")) != str(page):
                continue
            path = _display_path(value.get("fixed_file") or value.get("path"))
            if path:
                return path
    return None


def _crop_from_fixed_page(config: Mapping[str, Any], fixed: Mapping[str, Any]) -> Any:
    """Return an in-memory crop when a verified explicit page and box exist."""
    if not fixed.get("known"):
        return None
    path = _fixed_page_path(config, fixed)
    box = fixed.get("box")
    if not path or not box or len(box) != 4 or not os.path.isfile(path):
        return path
    try:
        from PIL import Image

        with Image.open(path) as image:
            x, y, width, height = (int(value) for value in box)
            # The captured assembly recipe stores x, y, width, height.  A
            # caller may explicitly mark a right/bottom box if that is its
            # recipe format; never infer this from a page number.
            if str(_mapping(fixed.get("mapping")).get("box_format", "xywh")).lower() in {
                "xyxy",
                "ltrb",
            }:
                right, bottom = width, height
            else:
                right, bottom = x + width, y + height
            return image.crop((x, y, right, bottom)).copy()
    except Exception:
        return path


def _format_value(value: Any) -> str:
    if value is None:
        return "(none)"
    if isinstance(value, Mapping):
        pairs = []
        for key, item in value.items():
            if isinstance(item, Mapping):
                pairs.append(f"{key}: " + ", ".join(f"{k}={v}" for k, v in item.items()))
            elif isinstance(item, Sequence) and not isinstance(item, (str, bytes)):
                pairs.append(f"{key}: " + ", ".join(str(x) for x in item))
            else:
                pairs.append(f"{key}: {item}")
        return "; ".join(pairs) or "(none)"
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return ", ".join(str(item) for item in value) or "(none)"
    text = str(value)
    return text if text else "(none)"


def panel_context(config: Mapping[str, Any], panel_id: str, panel: Mapping[str, Any]) -> str:
    intention = _mapping(panel.get("intention"))
    fixed = fixed_context(config, panel_id)
    source_page = _source_page(panel)
    source_index = _source_panel_index(panel)
    source_position = "unknown"
    if source_page is not None:
        source_position = f"page {source_page}"
        if source_index is not None:
            source_position += f", panel {source_index}"
    fixed_position = "unresolved"
    if fixed.get("known"):
        fixed_position = f"page {fixed.get('page', '?')}"
        if fixed.get("panel_index") is not None:
            fixed_position += f", panel {fixed['panel_index']}"

    cast = intention.get("characters")
    if cast is None:
        cast = intention.get("character")
    if cast is None:
        cast = intention.get("cast")
    traits = intention.get("character_traits")
    if traits:
        cast = f"{_format_value(cast)}; traits: {_format_value(traits)}"
    lines = [
        f"**Source position:** {source_position}",
        f"**Fixed layout position:** {fixed_position}",
        f"**Scene:** {_format_value(intention.get('scene'))}",
        f"**Shot / required action:** {_format_value(intention.get('shot'))}; "
        f"{_format_value(intention.get('first_frame_action'))}",
        f"**Cast and traits:** {_format_value(cast)}",
        f"**Required objects / relationships:** "
        f"{_format_value(intention.get('required_objects') or intention.get('requirements'))}",
        f"**Caption:** {_format_value(intention.get('caption'))}",
        f"**Dialogue:** {_format_value(intention.get('dialogue'))}",
    ]
    return "\n\n".join(lines)


def _overlay_panel(
    panel: Mapping[str, Any], panel_id: str, state: Mapping[str, Any]
) -> dict[str, Any]:
    panel_copy = copy.deepcopy(dict(panel))
    drafts = _mapping(_mapping(state.get("drafts")).get(panel_id))
    if not drafts:
        return panel_copy
    review = dict(_mapping(panel_copy.get("review")))
    override = dict(_mapping(panel_copy.get("prompt_override")))
    for field, value in drafts.items():
        if field == "prompt_text":
            override["text"] = "" if value is None else str(value)
        elif field in {
            "issues",
            "user_notes",
            "qa_notes",
            "priority",
            "selected_for_reshoot",
            "status",
        }:
            review[field] = value
    panel_copy["review"] = review
    panel_copy["prompt_override"] = override
    return panel_copy


def _row_values_for_panel(
    config: Mapping[str, Any], state: Mapping[str, Any], panel_id: str
) -> dict[str, Any]:
    panel = _overlay_panel(_panel_map(config)[panel_id], panel_id, state)
    review = _mapping(panel.get("review"))
    priority = review.get("priority")
    if priority is None:
        priority = ""
    issues = review.get("issues")
    if issues is None:
        issues = []
    elif not isinstance(issues, (list, dict)):
        try:
            parsed = json.loads(str(issues))
        except (TypeError, ValueError, json.JSONDecodeError):
            parsed = []
        issues = parsed if isinstance(parsed, (list, dict)) else []
    return {
        "prompt_text": effective_prompt(panel),
        "issues": copy.deepcopy(issues),
        "user_notes": str(review.get("user_notes") or ""),
        "qa_notes": str(review.get("qa_notes") or ""),
        "priority": priority,
        "selected_for_reshoot": bool(review.get("selected_for_reshoot")),
        "status": str(review.get("status") or "unreviewed"),
    }


def card_data(
    config: Mapping[str, Any], state: Mapping[str, Any], panel_id: str
) -> dict[str, Any]:
    """Build the serializable data needed by one panel row."""
    panel = _overlay_panel(_panel_map(config)[panel_id], panel_id, state)
    source = _mapping(panel.get("source"))
    review = _mapping(panel.get("review"))
    fixed = fixed_context(config, panel_id)
    candidates = _candidates(panel)
    candidate_paths = [path for candidate in candidates if (path := _display_path(_candidate_path(candidate)))]
    candidate_ids = [_candidate_id(candidate) for candidate in candidates]
    selected = panel.get("selected_candidate")
    selected = str(selected) if selected is not None else None
    return {
        "panel_id": panel_id,
        "revision": int(panel.get("revision", 0) or 0),
        "label": (
            f"**{panel_id}** · source {(_source_page(panel) if _source_page(panel) is not None else '?')}"
            f" / panel {(_source_panel_index(panel) if _source_panel_index(panel) is not None else '?')}"
            f" · fixed {('page ' + str(fixed.get('page')) if fixed.get('known') else 'unresolved')}"
            f" · panel revision {panel.get('revision', 0)}"
        ),
        "source_path": _display_path(source.get("image_path")),
        "original_prompt": str(source.get("original_prompt") or ""),
        "context": panel_context(config, panel_id, panel),
        "fixed_preview": _crop_from_fixed_page(config, fixed),
        "candidate_paths": candidate_paths,
        "candidate_ids": candidate_ids,
        "candidate_selected": selected if selected in candidate_ids else None,
        "candidate_meta": "\n".join(
            f"{_candidate_id(candidate)}: "
            f"{candidate.get('qa_state') or candidate.get('status') or 'unreviewed'}"
            for candidate in candidates
        )
        or "No candidate attempts are available. Generation and apply are disabled in this helper.",
        **_row_values_for_panel(config, state, panel_id),
        "llm_notes": str(review.get("llm_notes") or ""),
    }


def make_state(
    config_path: str | os.PathLike[str],
    config: Mapping[str, Any],
    *,
    filter_name: str = "all",
    page_filter: Any = ALL_PAGES,
    batch: int = 1,
) -> dict[str, Any]:
    """Create the server-side draft state used by the Gradio handlers."""
    state: dict[str, Any] = {
        "config_path": os.path.abspath(os.fspath(config_path)),
        "config": copy.deepcopy(dict(config)),
        "filter": filter_name or "all",
        "page": page_filter or ALL_PAGES,
        "batch": max(1, int(batch)),
        "drafts": {},
        "draft_bases": {},
        "field_conflicts": {},
        "rendered_values": {},
        "conflicts": [],
    }
    _set_visible_state(state)
    return state


def _set_visible_state(state: dict[str, Any]) -> None:
    config = _mapping(state.get("config"))
    state["batch_count"] = batch_count(config, state.get("filter", "all"), state.get("page", ALL_PAGES))
    state["batch"] = min(max(1, int(state.get("batch", 1))), state["batch_count"])
    ids = batch_ids(config, state.get("filter", "all"), state.get("page", ALL_PAGES), state["batch"])
    state["visible_ids"] = ids
    rendered: dict[str, dict[str, Any]] = {}
    for panel_id in ids:
        rendered[panel_id] = _row_values_for_panel(config, state, panel_id)
    state["rendered_values"] = rendered


def _empty_card_data() -> dict[str, Any]:
    return {
        "panel_id": "",
        "revision": 0,
        "label": "",
        "source_path": None,
        "original_prompt": "",
        "context": "",
        "fixed_preview": None,
        "candidate_paths": [],
        "candidate_ids": [],
        "candidate_selected": None,
        "candidate_meta": "",
        "prompt_text": "",
        "issues": [],
        "user_notes": "",
        "qa_notes": "",
        "priority": "",
        "selected_for_reshoot": False,
        "status": "unreviewed",
        "llm_notes": "",
    }


def _card_update_values(data: Mapping[str, Any], visible: bool = True) -> list[Any]:
    if gr is None:  # pragma: no cover
        return []
    # Keep this order in lockstep with PanelRow.components().
    return [
        gr.update(visible=visible),
        gr.update(value=data.get("label", "")),
        gr.update(value=data.get("source_path")),
        gr.update(value=data.get("source_path")),
        gr.update(value=data.get("fixed_preview"), visible=bool(data.get("fixed_preview"))),
        gr.update(value=data.get("prompt_text", "")),
        gr.update(value=data.get("original_prompt", "")),
        gr.update(value=data.get("context", "")),
        gr.update(value=data.get("issues", [])),
        gr.update(value=data.get("user_notes", "")),
        gr.update(value=data.get("qa_notes", "")),
        gr.update(value=data.get("priority", "")),
        gr.update(value=bool(data.get("selected_for_reshoot"))),
        gr.update(value=data.get("status", "unreviewed")),
        gr.update(value=data.get("llm_notes", "")),
        gr.update(value=data.get("candidate_paths", [])),
        gr.update(
            choices=data.get("candidate_ids", []),
            value=data.get("candidate_selected"),
            interactive=False,
        ),
        gr.update(value=data.get("candidate_meta", "")),
    ]


def render_state(state: Mapping[str, Any]) -> list[Any]:
    """Return Gradio updates for six rows and update draft display metadata."""
    if gr is None:  # pragma: no cover
        return []
    state_mut = state if isinstance(state, dict) else dict(state)
    config = _mapping(state_mut.get("config"))
    ids = list(state_mut.get("visible_ids", []))
    updates: list[Any] = []
    for index in range(BATCH_SIZE):
        if index < len(ids) and ids[index] in _panel_map(config):
            updates.extend(_card_update_values(card_data(config, state_mut, ids[index])))
        else:
            updates.extend(_card_update_values(_empty_card_data(), visible=False))
    return updates


def _flatten_row_values(values: Sequence[Any]) -> list[Any]:
    # Direct tests and callers may supply one mapping/sequence per row.  The
    # Gradio event path supplies a flat list.
    if len(values) == BATCH_SIZE and all(
        isinstance(value, Mapping)
        or (isinstance(value, Sequence) and not isinstance(value, (str, bytes)))
        for value in values
    ):
        flat: list[Any] = []
        for value in values:
            if isinstance(value, Mapping):
                flat.extend(value.get(field) for field in ROW_FIELDS)
            else:
                flat.extend(list(value)[: len(ROW_FIELDS)])
                flat.extend([None] * (len(ROW_FIELDS) - len(value)))
        return flat
    return list(values)


def _normalise_issues(value: Any) -> list[Any]:
    if value is None or value == "":
        return []
    if isinstance(value, list):
        return copy.deepcopy(value)
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except (TypeError, ValueError, json.JSONDecodeError) as exc:
            raise ValueError("issues must be a valid JSON list") from exc
        if isinstance(parsed, list):
            return parsed
    raise ValueError("issues must be a JSON list of issue records")


def capture_drafts(state: Mapping[str, Any], values: Sequence[Any]) -> dict[str, Any]:
    """Record only fields changed since their last rendered value."""
    result = copy.deepcopy(dict(state))
    result.setdefault("drafts", {})
    result.setdefault("draft_bases", {})
    result.setdefault("field_conflicts", {})
    result.setdefault("rendered_values", {})
    flat = _flatten_row_values(values)
    ids = list(result.get("visible_ids", []))
    panels = _panel_map(_mapping(result.get("config")))
    for index, panel_id in enumerate(ids[:BATCH_SIZE]):
        start = index * len(ROW_FIELDS)
        row = flat[start : start + len(ROW_FIELDS)]
        if len(row) < len(ROW_FIELDS):
            continue
        rendered = _mapping(_mapping(result.get("rendered_values")).get(panel_id))
        draft_fields = result["drafts"].setdefault(panel_id, {})
        conflict_fields = list(_mapping(result["field_conflicts"]).get(panel_id, []))
        for field, value in zip(ROW_FIELDS, row):
            if field in rendered and value == rendered[field]:
                draft_fields.pop(field, None)
                if field in conflict_fields:
                    conflict_fields.remove(field)
                continue
            if field in {"user_notes", "qa_notes"} and value is None:
                value = ""
            if field == "issues" and value is None:
                value = []
            if field == "priority" and value is None:
                value = ""
            if field == "status" and not value:
                value = "unreviewed"
            if field == "selected_for_reshoot":
                value = bool(value)
            if panel_id in panels and panel_id not in result["draft_bases"]:
                result["draft_bases"][panel_id] = copy.deepcopy(panels[panel_id])
            draft_fields[field] = copy.deepcopy(value)
        if conflict_fields:
            result["field_conflicts"][panel_id] = conflict_fields
        else:
            result["field_conflicts"].pop(panel_id, None)
        if not draft_fields:
            result["drafts"].pop(panel_id, None)
            result["draft_bases"].pop(panel_id, None)
    return result


def _field_value(panel: Mapping[str, Any], field: str) -> Any:
    if field == "prompt_text":
        return effective_prompt(panel)
    review = _mapping(panel.get("review"))
    if field == "issues":
        return copy.deepcopy(review.get("issues") or [])
    if field in {"user_notes", "qa_notes"}:
        return str(review.get(field) or "")
    if field == "priority":
        return review.get(field)
    if field == "status":
        return str(review.get("status") or "unreviewed")
    if field == "selected_for_reshoot":
        return bool(review.get("selected_for_reshoot"))
    return review.get(field)


def _build_updates(state: Mapping[str, Any]) -> tuple[dict[str, dict[str, Any]], dict[str, int]]:
    config = _mapping(state.get("config"))
    panels = _panel_map(config)
    updates: dict[str, dict[str, Any]] = {}
    expected: dict[str, int] = {}
    for panel_id, draft_fields in _mapping(state.get("drafts")).items():
        if panel_id not in panels or not isinstance(draft_fields, Mapping):
            continue
        patch: dict[str, Any] = {}
        panel = panels[panel_id]
        for field, value in draft_fields.items():
            if field not in ROW_FIELDS:
                continue
            if field == "issues":
                value = _normalise_issues(value)
            elif field in {"user_notes", "qa_notes", "prompt_text"}:
                value = "" if value is None else str(value)
            elif field == "priority":
                value = None if value in (None, "") else str(value)
            elif field == "selected_for_reshoot":
                value = bool(value)
            elif field == "status":
                value = str(value or "unreviewed")
            current = _field_value(panel, field)
            if value != current:
                patch[field] = value
        if patch:
            updates[str(panel_id)] = patch
            expected[str(panel_id)] = int(panels[panel_id].get("revision", 0) or 0)
    return updates, expected


def _result_config(result: Any, fallback: Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(result, Mapping):
        nested = result.get("config")
        if isinstance(nested, Mapping):
            return copy.deepcopy(dict(nested))
        if "panels" in result:
            return copy.deepcopy(dict(result))
    return copy.deepcopy(dict(fallback))


def _result_conflicts(result: Any) -> Any:
    if not isinstance(result, Mapping):
        return []
    return result.get("conflicts") or result.get("conflict") or []


def _conflict_ids(conflicts: Any) -> set[str]:
    if isinstance(conflicts, Mapping):
        return {str(key) for key in conflicts}
    if isinstance(conflicts, Sequence) and not isinstance(conflicts, (str, bytes)):
        result: set[str] = set()
        for conflict in conflicts:
            if isinstance(conflict, Mapping):
                value = conflict.get("panel_id") or conflict.get("id")
                if value is not None:
                    result.add(str(value))
            elif isinstance(conflict, (str, int)):
                result.add(str(conflict))
        return result
    return set()


def _detect_field_conflicts(
    old_config: Mapping[str, Any],
    fresh_config: Mapping[str, Any],
    state: Mapping[str, Any],
) -> dict[str, list[str]]:
    old_panels = _panel_map(old_config)
    fresh_panels = _panel_map(fresh_config)
    bases = _mapping(state.get("draft_bases"))
    found: dict[str, list[str]] = {}
    for panel_id, draft_fields in _mapping(state.get("drafts")).items():
        if panel_id not in fresh_panels or not isinstance(draft_fields, Mapping):
            continue
        base = _mapping(bases.get(panel_id)) or old_panels.get(panel_id, {})
        remote = fresh_panels[panel_id]
        changed = [
            field for field in draft_fields
            if field in ROW_FIELDS and _field_value(base, field) != _field_value(remote, field)
        ]
        if changed:
            found[str(panel_id)] = changed
    return found


def _set_field_conflicts(state: dict[str, Any], conflicts: Mapping[str, Sequence[str]]) -> None:
    state["field_conflicts"] = {
        str(panel_id): list(fields) for panel_id, fields in conflicts.items() if fields
    }
    state["conflicts"] = [
        {"panel_id": panel_id, "fields": list(fields)}
        for panel_id, fields in state["field_conflicts"].items()
    ]


def _save_once(path: str, updates: Mapping[str, Mapping[str, Any]], expected: Mapping[str, int]) -> Any:
    return _backend().save_panel_updates(path, updates, expected, actor="ui")


def save_state(state: Mapping[str, Any]) -> tuple[dict[str, Any], str, bool]:
    """Save changed panel fields through the shared revision checked backend.

    Returns a tuple containing state, a message, and a conflict flag. Draft
    values remain in state when a conflict is returned so a reviewer can
    resolve it without losing work.
    """
    working = copy.deepcopy(dict(state))
    try:
        updates, expected = _build_updates(working)
    except ValueError as exc:
        return working, f"Save failed: {exc}", True
    unresolved = _mapping(working.get("field_conflicts"))
    if unresolved:
        labels = ", ".join(sorted(str(panel_id) for panel_id in unresolved))
        return working, f"Conflicts for {labels}; local drafts are preserved. Resolve and save again.", True
    if not updates:
        revision = _mapping(working.get("config")).get("revision", 0)
        working["drafts"] = {}
        working["draft_bases"] = {}
        working["field_conflicts"] = {}
        working["conflicts"] = []
        return working, f"No changes to save. Saved revision {revision}.", False
    path = working.get("config_path")
    if not path:
        return working, "Save failed: missing config path.", True
    old_config = copy.deepcopy(_mapping(working.get("config")))
    try:
        result = _save_once(path, updates, expected)
    except Exception as exc:
        remote_conflicts = getattr(exc, "conflicts", None)
        if remote_conflicts is None:
            return working, f"Save failed: {exc}", True
        try:
            fresh = _backend().load_config(path)
        except Exception as load_exc:
            return working, f"Save conflict; could not reload external config: {load_exc}", True
        working["config"] = copy.deepcopy(dict(fresh))
        field_conflicts = _detect_field_conflicts(old_config, fresh, working)
        if field_conflicts:
            _set_field_conflicts(working, field_conflicts)
            revision = _mapping(fresh).get("revision", 0)
            labels = ", ".join(sorted(field_conflicts))
            return working, f"Conflicts for {labels}; local drafts are preserved. External revision is {revision}.", True
        try:
            updates, expected = _build_updates(working)
            result = _save_once(path, updates, expected)
        except Exception as retry_exc:
            return working, f"Save failed after external reload: {retry_exc}", True

    conflicts = _result_conflicts(result)
    if conflicts:
        new_config = _result_config(result, working.get("config", {}))
        working["config"] = new_config
        field_conflicts = _detect_field_conflicts(old_config, new_config, working)
        if not field_conflicts:
            field_conflicts = {
                panel_id: list(_mapping(working.get("drafts")).get(panel_id, {}).keys())
                for panel_id in _conflict_ids(conflicts)
            }
        _set_field_conflicts(working, field_conflicts)
        revision = _mapping(new_config).get("revision", 0)
        labels = ", ".join(sorted(_conflict_ids(conflicts)))
        return working, f"Conflicts for {labels}; local drafts are preserved. External revision is {revision}.", True

    new_config = _result_config(result, working.get("config", {}))
    if new_config == working.get("config") and isinstance(result, Mapping) and "panels" not in result and "config" not in result:
        try:
            new_config = copy.deepcopy(dict(_backend().load_config(path)))
        except Exception:
            pass
    working["config"] = new_config
    working["drafts"] = {}
    working["draft_bases"] = {}
    working["field_conflicts"] = {}
    working["conflicts"] = []
    _set_visible_state(working)
    revision = _mapping(new_config).get("revision", 0)
    return working, f"Saved revision {revision}.", False


def reload_state(state: Mapping[str, Any], values: Sequence[Any]) -> tuple[dict[str, Any], str]:
    """Reload external edits while retaining unsaved local field drafts."""
    working = capture_drafts(state, values)
    path = working.get("config_path")
    if not path:
        return working, "Reload failed: missing config path."
    try:
        fresh = _backend().load_config(path)
    except Exception as exc:
        return working, f"Reload failed: {exc}"
    old_config = copy.deepcopy(_mapping(working.get("config")))
    working["config"] = copy.deepcopy(dict(fresh))
    field_conflicts = _detect_field_conflicts(old_config, fresh, working)
    _set_field_conflicts(working, field_conflicts)
    _set_visible_state(working)
    revision = _mapping(fresh).get("revision", 0)
    if working.get("drafts"):
        if field_conflicts:
            labels = ", ".join(sorted(field_conflicts))
            return working, f"Reloaded external revision {revision}; conflicts for {labels}; drafts preserved."
        return working, f"Reloaded external revision {revision}; unsaved drafts preserved."
    return working, f"Reloaded revision {revision}."


def navigate_state(
    state: Mapping[str, Any], values: Sequence[Any], *,
    batch: int | None = None, filter_name: str | None = None, page_filter: Any = None,
) -> tuple[dict[str, Any], str, bool]:
    """Save before changing batch/filter/page; stay put when conflicts occur."""
    working = capture_drafts(state, values)
    working, message, conflicted = save_state(working)
    if conflicted:
        _set_visible_state(working)
        return working, message, False
    if filter_name is not None:
        working["filter"] = filter_name or "all"
    if page_filter is not None:
        working["page"] = page_filter or ALL_PAGES
    if batch is not None:
        working["batch"] = max(1, int(batch))
    _set_visible_state(working)
    return working, message, True


class PanelRow:
    """The fixed six-row component bundle used by the Blocks app."""

    def __init__(self, index: int, data: Mapping[str, Any] | None = None, *, visible: bool = False) -> None:
        if gr is None:  # pragma: no cover
            raise RuntimeError("Gradio is required to build the review UI")
        data = data or _empty_card_data()
        self.index = index
        with gr.Group(visible=visible) as self.group:
            with gr.Row():
                with gr.Column(scale=1, min_width=260):
                    self.label = gr.Markdown(
                        value=data.get("label", ""), elem_id=f"reshoot_label_{index}"
                    )
                    self.source_thumb = gr.Image(
                        value=data.get("source_path"),
                        label="Uncropped source panel",
                        type="filepath",
                        height=280,
                        interactive=False,
                        elem_id=f"reshoot_source_{index}",
                    )
                    with gr.Accordion("Larger uncropped source", open=False):
                        self.source_large = gr.Image(
                            value=data.get("source_path"),
                            label="Source panel detail",
                            type="filepath",
                            height=520,
                            interactive=False,
                        )
                    with gr.Accordion("Existing fixed-layout crop (optional)", open=False):
                        self.fixed_preview = gr.Image(
                            value=data.get("fixed_preview"),
                            label="Fixed crop preview",
                            type="filepath",
                            height=320,
                            interactive=False,
                            visible=bool(data.get("fixed_preview")),
                        )
                with gr.Column(scale=2, min_width=420):
                    self.prompt = gr.Textbox(
                        value=data.get("prompt_text", ""),
                        label="Full editable effective prompt",
                        lines=13,
                        buttons=["copy"],
                        interactive=True,
                    )
                    with gr.Accordion("Original submitted prompt (read-only)", open=False):
                        self.original_prompt = gr.Textbox(
                            value=data.get("original_prompt", ""),
                            label="Immutable original full prompt",
                            lines=10,
                            interactive=False,
                            buttons=["copy"],
                        )
                    with gr.Accordion("Script intention and cast context", open=False):
                        self.context = gr.Markdown(value=data.get("context", ""))
                    self.issues = gr.JSON(
                        value=data.get("issues", []),
                        label="Visible issues (structured)",
                        height=180,
                        buttons=["copy"],
                        open=False,
                        show_indices=True,
                    )
                    self.user_notes = gr.Textbox(
                        value=data.get("user_notes", ""), label="Feedback / user notes", lines=3
                    )
                    self.qa_notes = gr.Textbox(
                        value=data.get("qa_notes", ""), label="QA notes", lines=3
                    )
                    with gr.Row():
                        self.priority = gr.Dropdown(
                            value=data.get("priority", ""),
                            label="Priority",
                            choices=PRIORITY_CHOICES,
                            allow_custom_value=False,
                        )
                        self.selected_for_reshoot = gr.Checkbox(
                            value=bool(data.get("selected_for_reshoot")),
                            label="Select for reshoot",
                        )
                        self.status = gr.Dropdown(
                            value=data.get("status", "unreviewed"),
                            label="Review state",
                            choices=STATUS_CHOICES,
                        )
                    self.llm_notes = gr.Textbox(
                        value=data.get("llm_notes", ""),
                        label="LLM notes (read-only; this UI cannot certify review)",
                        lines=3,
                        interactive=False,
                    )
                    self.candidate_gallery = gr.Gallery(
                        value=data.get("candidate_paths", []),
                        label="Source / candidate comparison (attempts)",
                        columns=3,
                        height=190,
                        object_fit="contain",
                        type="filepath",
                        interactive=False,
                    )
                    self.candidate_select = gr.Dropdown(
                        value=data.get("candidate_selected"),
                        label="Selected candidate (disabled until candidate support is enabled)",
                        choices=data.get("candidate_ids", []),
                        interactive=False,
                    )
                    self.candidate_meta = gr.Markdown(value=data.get("candidate_meta", ""))

    def components(self) -> list[Any]:
        return [
            self.group,
            self.label,
            self.source_thumb,
            self.source_large,
            self.fixed_preview,
            self.prompt,
            self.original_prompt,
            self.context,
            self.issues,
            self.user_notes,
            self.qa_notes,
            self.priority,
            self.selected_for_reshoot,
            self.status,
            self.llm_notes,
            self.candidate_gallery,
            self.candidate_select,
            self.candidate_meta,
        ]


def _safe_validation(config: Mapping[str, Any]) -> list[str]:
    try:
        return list(_backend().validate_config(config, check_sources=False) or [])
    except Exception as exc:
        return [f"Validation could not run: {exc}"]


def _asset_paths(config: Mapping[str, Any]) -> list[str]:
    """Return exact existing files for Gradio's narrow file allowlist."""
    paths: set[str] = set()
    panels = _panel_map(config)
    for panel in panels.values():
        source = _mapping(panel.get("source"))
        path = _display_path(source.get("image_path"))
        if path and os.path.isfile(path):
            paths.add(path)
        for candidate in _candidates(panel):
            path = _display_path(_candidate_path(candidate))
            if path and os.path.isfile(path):
                paths.add(path)
    for panel_id in panel_order(config):
        fixed = fixed_context(config, panel_id)
        if not fixed.get("known"):
            continue
        path = _fixed_page_path(config, fixed)
        if path and os.path.isfile(path):
            paths.add(path)
    return sorted(paths)


def _status_text(message: str, config: Mapping[str, Any]) -> str:
    errors = _safe_validation(config)
    if errors:
        return message + "\n\nValidation warnings:\n" + "\n".join(f"- {e}" for e in errors)
    return message


def build_app(config_path: str | os.PathLike[str]) -> Any:
    """Build a standalone Gradio 6 review app for exactly one config."""
    if gr is None:  # pragma: no cover
        raise RuntimeError("Gradio 6.26.0 is required to build the review UI")
    path = os.path.abspath(os.fspath(config_path))
    config = _backend().load_config(path)
    if not isinstance(config, Mapping):
        raise ValueError("The review backend returned a non-object config")
    initial_state = make_state(path, config)
    initial_config = copy.deepcopy(dict(config))
    initial_revision = _mapping(config).get("revision", 0)
    initial_validation = _safe_validation(config)
    initial_message = f"Loaded {len(panel_order(config))} panel(s); saved revision {initial_revision}."
    if initial_validation:
        initial_message += "\n\nValidation warnings:\n" + "\n".join(
            f"- {error}" for error in initial_validation
        )

    with gr.Blocks(
        title=f"Comic reshoot review: {_mapping(config).get('comic_id', 'comic')}",
        analytics_enabled=False,
        fill_height=True,
    ) as app:
        gr.Markdown(
            "## Comic reshoot review\n"
            "This helper opens one config at a time. It edits review fields and full prompts only; "
            "generation, candidate selection, apply, and layout changes are intentionally disabled."
        )
        config_path_box = gr.Textbox(
            label="Review config (one comic)", value=path, interactive=False
        )
        with gr.Row():
            filter_dd = gr.Dropdown(
                label="Filter",
                choices=FILTER_CHOICES,
                value="all",
                allow_custom_value=False,
            )
            page_dd = gr.Dropdown(
                label="Source script page",
                choices=page_choices(config),
                value=ALL_PAGES,
                allow_custom_value=False,
            )
            batch_number = gr.Number(
                label="Batch (six panels)", minimum=1, maximum=initial_state["batch_count"], value=1,
                precision=0,
            )
        with gr.Row():
            previous_btn = gr.Button("← Previous batch")
            next_btn = gr.Button("Next batch →")
            save_btn = gr.Button("Save", variant="primary")
            reload_btn = gr.Button("Reload external edits")
        status_box = gr.Markdown(value=initial_message)
        revision_box = gr.Textbox(
            label="Saved revision", value=str(initial_revision), interactive=False
        )
        state = gr.State(initial_state)
        initial_cards = [
            card_data(config, initial_state, panel_id)
            for panel_id in initial_state["visible_ids"]
        ]
        rows: list[PanelRow] = [
            PanelRow(
                index,
                initial_cards[index] if index < len(initial_cards) else _empty_card_data(),
                visible=index < len(initial_cards),
            )
            for index in range(BATCH_SIZE)
        ]
        # Prompt through status are the seven editable row fields. The source
        # and read-only components are intentionally absent from event inputs.
        row_inputs: list[Any] = []
        for row in rows:
            row_inputs.extend([
                row.prompt,
                row.issues,
                row.user_notes,
                row.qa_notes,
                row.priority,
                row.selected_for_reshoot,
                row.status,
            ])
        row_outputs = [component for row in rows for component in row.components()]
        common_outputs = [
            state,
            status_box,
            revision_box,
            batch_number,
            filter_dd,
            page_dd,
            *row_outputs,
        ]

        def _bundle(current_state: Mapping[str, Any], message: str) -> list[Any]:
            revision = _mapping(current_state.get("config")).get("revision", 0)
            return [
                current_state,
                _status_text(message, current_state.get("config", {})),
                str(revision),
                current_state.get("batch", 1),
                current_state.get("filter", "all"),
                current_state.get("page", ALL_PAGES),
                *render_state(current_state),
            ]

        def _save_handler(current_state: Mapping[str, Any], *values: Any) -> list[Any]:
            working = capture_drafts(current_state, values)
            working, message, _ = save_state(working)
            return _bundle(working, message)

        def _reload_handler(current_state: Mapping[str, Any], *values: Any) -> list[Any]:
            working, message = reload_state(current_state, values)
            return _bundle(working, message)

        def _navigation_handler(
            current_state: Mapping[str, Any],
            target_batch: Any,
            target_filter: Any,
            target_page: Any,
            *values: Any,
        ) -> list[Any]:
            try:
                target = max(1, int(target_batch))
            except (TypeError, ValueError):
                target = 1
            working, message, _ = navigate_state(
                current_state,
                values,
                batch=target,
                filter_name=str(target_filter or "all"),
                page_filter=target_page or ALL_PAGES,
            )
            return _bundle(working, message)

        def _previous(current_state: Mapping[str, Any], *values: Any) -> list[Any]:
            target = max(1, int(current_state.get("batch", 1)) - 1)
            return _navigation_handler(
                current_state,
                target,
                current_state.get("filter"),
                current_state.get("page"),
                *values,
            )

        def _next(current_state: Mapping[str, Any], *values: Any) -> list[Any]:
            target = min(
                int(current_state.get("batch_count", 1)),
                int(current_state.get("batch", 1)) + 1,
            )
            return _navigation_handler(
                current_state,
                target,
                current_state.get("filter"),
                current_state.get("page"),
                *values,
            )

        def _filter_or_page(
            current_state: Mapping[str, Any],
            new_filter: Any,
            new_page: Any,
            *values: Any,
        ) -> list[Any]:
            return _navigation_handler(
                current_state,
                1,
                new_filter,
                new_page,
                *values,
            )

        # All mutations share one queue lane.  Render/validation is deliberately
        # substantial for six rows, so a second click must not race an earlier
        # save or navigation update and put an older state back on screen.
        state_event_kwargs = {
            "concurrency_limit": 1,
            "concurrency_id": "reshoot_review_state",
        }
        save_btn.click(
            _save_handler,
            inputs=[state, *row_inputs],
            outputs=common_outputs,
            **state_event_kwargs,
        )
        reload_btn.click(
            _reload_handler,
            inputs=[state, *row_inputs],
            outputs=common_outputs,
            **state_event_kwargs,
        )
        previous_btn.click(
            _previous,
            inputs=[state, *row_inputs],
            outputs=common_outputs,
            **state_event_kwargs,
        )
        next_btn.click(
            _next,
            inputs=[state, *row_inputs],
            outputs=common_outputs,
            **state_event_kwargs,
        )
        filter_dd.change(
            _filter_or_page,
            inputs=[state, filter_dd, page_dd, *row_inputs],
            outputs=common_outputs,
            **state_event_kwargs,
        )
        page_dd.change(
            _filter_or_page,
            inputs=[state, filter_dd, page_dd, *row_inputs],
            outputs=common_outputs,
            **state_event_kwargs,
        )
        batch_number.change(
            lambda current_state, selected_batch, selected_filter, selected_page, *values: _navigation_handler(
                current_state,
                selected_batch,
                selected_filter,
                selected_page,
                *values,
            ),
            inputs=[state, batch_number, filter_dd, page_dd, *row_inputs],
            outputs=common_outputs,
            **state_event_kwargs,
        )

        def _initial_load() -> list[Any]:
            try:
                fresh = _backend().load_config(path)
                current = make_state(path, fresh)
                message = f"Loaded {len(panel_order(fresh))} panel(s); saved revision {_mapping(fresh).get('revision', 0)}."
            except Exception as exc:
                current = initial_state
                message = f"Reload on page load failed: {exc}"
            return _bundle(current, message)

        # A hard browser refresh creates a new session. Read the config again
        # here so a saved prompt/note is visible without restarting the server.
        app.load(_initial_load, outputs=common_outputs, **state_event_kwargs)

        app._reshoot_config_path = path
        app._reshoot_allowed_paths = _asset_paths(config)
        app._reshoot_initial_config = initial_config
        app._reshoot_rows = rows
        app._reshoot_state = initial_state

    return app


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Review one comic reshoot config")
    parser.add_argument("--config", required=True, help="Path to one reshoot JSON config")
    parser.add_argument("--port", type=int, default=8766, help="Loopback HTTP port")
    parser.add_argument("--host", default="127.0.0.1", help="Loopback host (default: 127.0.0.1)")
    args = parser.parse_args(argv)
    if args.host not in {"127.0.0.1", "localhost", "::1"}:
        parser.error("review helper only binds to a loopback host")
    app = build_app(args.config)
    app.launch(
        server_name=args.host,
        server_port=args.port,
        share=False,
        allowed_paths=getattr(app, "_reshoot_allowed_paths", []),
        show_error=True,
    )
    return 0


__all__ = [
    "ALL_PAGES",
    "BATCH_SIZE",
    "FILTER_CHOICES",
    "PRIORITY_CHOICES",
    "ROW_FIELDS",
    "STATUS_CHOICES",
    "PanelRow",
    "batch_count",
    "batch_ids",
    "build_app",
    "card_data",
    "capture_drafts",
    "effective_prompt",
    "filtered_panel_ids",
    "fixed_context",
    "main",
    "make_state",
    "navigate_state",
    "page_choices",
    "panel_context",
    "panel_order",
    "reload_state",
    "render_state",
    "save_state",
]


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
