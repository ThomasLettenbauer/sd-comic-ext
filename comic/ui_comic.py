"""
Gradio UI for the Comic Generator tab.

Sub-tabs:
  1. Comic — JSON editor for authored scripts, generation, and assembly
  2. Movie — render-plan preview, MiniMax clip generation, and movie assembly
  3. Font Editor — visual font, bubble, caption, and sound-effect editor
  4. Touchup — panel review and selective regeneration
  5. Assembly — standalone re-assembly and PDF/CBZ export

Strip scripts are available via the Comic tab's "Load script file" dropdown
(select an "(Example)" preset or load a saved strip script JSON directly).
"""
from collections.abc import Mapping
import json
import os
import threading
from typing import Any, List, Optional, Tuple

import gradio as gr

from PIL import Image, ImageDraw

from comic.shared import EXT_DIR, STRIPS_DIR, DEFAULT_CONFIG
from comic import comic_engine
from comic import assembler
from comic import text_styles
from comic import lettering
from comic.movie.schema import (
    normalize_animation_config,
    normalize_movie_config,
)
from comic.prompt_builder import validate_camera_continuity
from comic.ui_wizard import (
    _build_template,
    _list_characters,
    FORMATS,
    FORMAT_LABELS,
)


# -- shared state -----------------------------------------------------------

_log_lines: List[str] = []
_generating = False
_lock = threading.Lock()


def _log(msg: str):
    with _lock:
        _log_lines.append(msg)


def _get_log() -> str:
    with _lock:
        return "\n".join(_log_lines)


def _clear_log():
    with _lock:
        _log_lines.clear()


def _stop():
    try:
        from modules import shared
        shared.state.interrupted = True
        return "Interrupt requested..."
    except Exception:
        return "Could not send interrupt signal"


# ═══════════════════════════════════════════════════════════════════════════
# LAYOUT / BUILD-PAGE CONSTANTS
# ═══════════════════════════════════════════════════════════════════════════

LAYOUT_PANEL_COUNTS = {
    "splash":    1,
    "wide_focus":1,
    "two_row":   2,
    "three_row": 3,
    "l_right":   3,
    "l_left":    3,
    "grid_2x2":  4,
    "t_top":     4,
    "t_bottom":  4,
}

LAYOUTS = list(LAYOUT_PANEL_COUNTS.keys())

ASSEMBLY_PROFILE_CHOICES = [
    ("From script (classic if unset)", "from_script"),
    ("Cinematic landscape - aspect adaptive", "cinematic_landscape"),
    ("Classic scripted pages", "classic"),
]

SHOT_TYPES = [
    "medium", "close_up", "wide", "full_body", "medium_close",
    "extreme_close_up", "low_angle", "high_angle", "from_behind",
    "side_profile", "insert",
]

# Text-bubble styling choices for the panel form. The "(style default)" anchor
# option leaves placement to the chosen style's own default.
DIALOGUE_STYLE_CHOICES = text_styles.style_choices(text_styles.DIALOGUE_STYLE_NAMES)
CAPTION_STYLE_CHOICES = text_styles.style_choices(text_styles.CAPTION_STYLE_NAMES)
ALL_STYLE_CHOICES = text_styles.style_choices(text_styles.ALL_STYLE_NAMES)
FONT_CHOICES = text_styles.font_choices()
ANCHOR_CHOICES = [("(style default)", "")] + [(a, a) for a in text_styles.ANCHORS]
LETTER_ANCHOR_CHOICES = [(anchor, anchor) for anchor in text_styles.ANCHORS]

# Fields collected per panel from the form, in order, and chunked back out in
# _add_page_to_script. Keep this list and the accordion controls in sync.
PANEL_FIELD_ORDER = [
    "scene", "shot", "dialogue", "caption", "pos", "neg", "no_char", "char_key",
    "dialogue_style", "dialogue_anchor", "caption_style", "caption_anchor",
]
PANEL_FIELD_COUNT = len(PANEL_FIELD_ORDER)


# ═══════════════════════════════════════════════════════════════════════════
# COMIC SUB-TAB — script helpers
# ═══════════════════════════════════════════════════════════════════════════

# Built-in example scripts shown at the top of the load dropdown
_EXAMPLE_STRIP = {
    "title": "Example Strip",
    "character": {
        "lora": "your_lora_name",
        "activation": "your activation text, red dress, long hair",
        "weight": 0.8
    },
    "generation": {
        "steps": 27,
        "cfg": 6.0,
        "width": 1024,
        "height": 1280,
        "sampler": "Euler a",
        "base_positive": "masterpiece, best quality, sharp focus",
        "base_negative": "(low quality, worst quality:1.4)"
    },
    "pages": [
        {
            "layout": "three_row",
            "panels": [
                {
                    "id": "p0101",
                    "scene": "Coffee shop interior, morning light. She sits alone at a small table by the window, staring out at the rain.",
                    "shot": "medium",
                    "dialogue": "",
                    "caption": "Monday again."
                },
                {
                    "id": "p0102",
                    "scene": "Close on her face, tired but amused, as she notices the barista sliding a note under her cup.",
                    "shot": "close_up",
                    "dialogue": "Free refill?",
                    "caption": ""
                },
                {
                    "id": "p0103",
                    "scene": "She smiles for the first time, rain still falling outside, steam rising from the cup.",
                    "shot": "medium",
                    "dialogue": "Maybe Mondays aren't so bad.",
                    "caption": ""
                }
            ]
        }
    ]
}

_EXAMPLE_SHORT = {
    "title": "Example Short Story",
    "character": {
        "lora": "your_lora_name",
        "activation": "your activation text, casual clothes",
        "weight": 0.8
    },
    "generation": {
        "steps": 27,
        "cfg": 6.0,
        "width": 1024,
        "height": 1280,
        "sampler": "Euler a",
        "base_positive": "masterpiece, best quality, sharp focus",
        "base_negative": "(low quality, worst quality:1.4)"
    },
    "pages": [
        {
            "layout": "t_top",
            "panels": [
                {
                    "id": "p0101",
                    "scene": "Wide establishing shot. Rooftop garden at sunset, city skyline behind. She tends to potted herbs.",
                    "shot": "wide",
                    "dialogue": "",
                    "caption": "She'd built something quiet here, above the noise."
                },
                {
                    "id": "p0102",
                    "scene": "Close on her hands pulling weeds, soil-dusted gloves.",
                    "shot": "close_up",
                    "dialogue": "",
                    "caption": ""
                },
                {
                    "id": "p0103",
                    "scene": "She looks up sharply — a pigeon has landed on her prize tomato plant.",
                    "shot": "medium",
                    "dialogue": "Hey!",
                    "caption": ""
                },
                {
                    "id": "p0104",
                    "scene": "The pigeon stares back, unbothered, tomato in its beak.",
                    "shot": "close_up",
                    "dialogue": "",
                    "caption": ""
                }
            ]
        },
        {
            "layout": "three_row",
            "panels": [
                {
                    "id": "p0201",
                    "scene": "She lunges forward, arms wide, trying to shoo the bird away.",
                    "shot": "full_body",
                    "dialogue": "Drop it! That's my best one!",
                    "caption": ""
                },
                {
                    "id": "p0202",
                    "scene": "Wide shot — pigeon flies off, tomato intact. She's left standing with her arms outstretched, hair blown back.",
                    "shot": "wide",
                    "dialogue": "",
                    "caption": "The pigeon was unbothered."
                },
                {
                    "id": "p0203",
                    "scene": "She slumps back into her garden chair, defeated but smiling slightly, looking out at the city.",
                    "shot": "medium",
                    "dialogue": "",
                    "caption": "Some things, you just can't win."
                }
            ]
        }
    ]
}

_EXAMPLE_LIBRARY = {
    "title": "Example — Library After Hours",
    "character": {
        "lora": "your_lora_name",
        "activation": "your activation text, cardigan, reading glasses",
        "weight": 0.8
    },
    "generation": {
        "steps": 27,
        "cfg": 6.0,
        "width": 1024,
        "height": 1280,
        "sampler": "Euler a",
        "base_positive": "masterpiece, best quality, sharp focus",
        "base_negative": "(low quality, worst quality:1.4)"
    },
    "pages": [
        {
            "layout": "three_row",
            "panels": [
                {
                    "id": "p0101",
                    "scene": "Wide library interior at golden hour. She sits curled in a leather armchair, open book on her lap, completely absorbed. Warm reading lamp beside her, tall bookshelves lining every wall.",
                    "shot": "medium",
                    "dialogue": "",
                    "caption": "The library closed ten minutes ago. She hadn't noticed."
                },
                {
                    "id": "p0102",
                    "scene": "She stands on tiptoe in the stacks, arm stretched up to reach a spine on the highest shelf. Late evening light catches her hair. The row of books stretches deep behind her.",
                    "shot": "full_body",
                    "dialogue": "",
                    "caption": ""
                },
                {
                    "id": "p0103",
                    "scene": "She looks back over her shoulder toward the door, book clutched to her chest, a mix of surprise and amusement on her face. The reading lamps behind her are dimming one by one.",
                    "shot": "medium_close",
                    "dialogue": "I didn't hear the door lock.",
                    "caption": ""
                }
            ]
        }
    ]
}

_EXAMPLE_NIGHT_SHIFT = {
    "title": "Example — Night Shift",
    "character": {
        "lora": "your_lora_name",
        "activation": "your activation text, scrubs, stethoscope",
        "weight": 0.8
    },
    "generation": {
        "steps": 27,
        "cfg": 6.0,
        "width": 1024,
        "height": 1280,
        "sampler": "Euler a",
        "base_positive": "masterpiece, best quality, sharp focus",
        "base_negative": "(low quality, worst quality:1.4)"
    },
    "pages": [
        {
            "layout": "t_top",
            "panels": [
                {
                    "id": "p0101",
                    "scene": "Wide empty hospital corridor at 3 AM. Fluorescent lights cast long cold shadows down the hallway. Total silence except for a distant monitor beeping.",
                    "shot": "wide",
                    "dialogue": "",
                    "caption": "3:14 AM. The ward had been quiet for hours."
                },
                {
                    "id": "p0102",
                    "scene": "She stands at the nurses station, leaning over the counter, checking charts. Pen held between her teeth, monitors glowing blue behind her, empty coffee cup at her elbow.",
                    "shot": "medium",
                    "dialogue": "",
                    "caption": ""
                },
                {
                    "id": "p0103",
                    "scene": "Close on a heart monitor screen. Steady green waveform. Her reflection faintly visible in the glass.",
                    "shot": "close_up",
                    "dialogue": "",
                    "caption": ""
                },
                {
                    "id": "p0104",
                    "scene": "She turns sharply in the corridor, startled, hand pressed to her chest. Stethoscope swinging. Privacy curtains lining both walls. Green exit sign glowing far at the end of the hall.",
                    "shot": "full_body",
                    "dialogue": "You scared me. Nobody's supposed to be on this floor.",
                    "caption": ""
                }
            ]
        },
        {
            "layout": "three_row",
            "panels": [
                {
                    "id": "p0201",
                    "scene": "She sits on the edge of a hospital bed in an empty bay, legs dangling, slowly pulling the stethoscope from around her neck. Looking up. Tired but curious.",
                    "shot": "medium",
                    "dialogue": "Visiting hours ended at nine.",
                    "caption": ""
                },
                {
                    "id": "p0202",
                    "scene": "Close on her face. Blue glow from nearby monitors. Eyes distant, thoughtful. A strand of hair escapes her bun.",
                    "shot": "close_up",
                    "dialogue": "",
                    "caption": ""
                },
                {
                    "id": "p0203",
                    "scene": "The pager on the bedside table suddenly lights up. Wide shot: she's already back on her feet, stethoscope back around her neck, walking toward the corridor door without looking back.",
                    "shot": "medium",
                    "dialogue": "",
                    "caption": "The pager buzzed. She was already gone."
                }
            ]
        }
    ]
}

_EXAMPLE_AFTER_SERVICE = {
    "title": "Example — After Service",
    "character": {
        "lora": "your_lora_name",
        "activation": "your activation text, chef coat, apron",
        "weight": 0.8
    },
    "generation": {
        "steps": 27,
        "cfg": 6.0,
        "width": 1024,
        "height": 1280,
        "sampler": "Euler a",
        "base_positive": "masterpiece, best quality, sharp focus",
        "base_negative": "(low quality, worst quality:1.4)"
    },
    "pages": [
        {
            "layout": "t_top",
            "panels": [
                {
                    "id": "p0101",
                    "scene": "Wide shot of a commercial kitchen after the last dinner service. Stainless steel gleams under harsh fluorescent lights. Steam still drifts from the pots. Everything quiet after hours of noise.",
                    "shot": "wide",
                    "dialogue": "",
                    "caption": "Last ticket cleared at 11:47. Clean-down could wait."
                },
                {
                    "id": "p0102",
                    "scene": "She leans against the steel prep counter, chef coat unbuttoned at the collar, wiping her forehead with the back of her hand. Exhausted but satisfied.",
                    "shot": "medium",
                    "dialogue": "",
                    "caption": ""
                },
                {
                    "id": "p0103",
                    "scene": "Close on a perfectly plated dessert ramekin left on the pass. Her finger hovers just above it, deciding.",
                    "shot": "close_up",
                    "dialogue": "",
                    "caption": ""
                },
                {
                    "id": "p0104",
                    "scene": "She sits on an overturned milk crate in the kitchen corner, legs stretched out, untying her apron strings. Copper pots hang above her. She stares at nothing.",
                    "shot": "full_body",
                    "dialogue": "",
                    "caption": ""
                }
            ]
        },
        {
            "layout": "three_row",
            "panels": [
                {
                    "id": "p0201",
                    "scene": "She turns from the dish station, hands still wet, soap suds on her forearms. Surprised to see someone still in the kitchen. Kitchen towel slung over her shoulder.",
                    "shot": "medium_close",
                    "dialogue": "I thought everyone left already.",
                    "caption": ""
                },
                {
                    "id": "p0202",
                    "scene": "She's perched up on the steel prep counter, legs swinging freely, chef coat open. The long kitchen stretches behind her, copper pots and hanging ladles framing the shot.",
                    "shot": "medium",
                    "dialogue": "",
                    "caption": ""
                },
                {
                    "id": "p0203",
                    "scene": "Wide shot. She hops off the counter, apron bundled in her arms, satisfied grin on her face. Behind her, the overhead fluorescent lights click off one by one as she walks toward the exit.",
                    "shot": "wide",
                    "dialogue": "",
                    "caption": "Some nights, the kitchen gives back."
                }
            ]
        }
    ]
}

_BUILT_IN_EXAMPLES = {
    "(Example) 3-Panel Strip": json.dumps(_EXAMPLE_STRIP, indent=2, ensure_ascii=False),
    "(Example) 7-Panel Short Story": json.dumps(_EXAMPLE_SHORT, indent=2, ensure_ascii=False),
    "(Example) Library After Hours": json.dumps(_EXAMPLE_LIBRARY, indent=2, ensure_ascii=False),
    "(Example) Night Shift": json.dumps(_EXAMPLE_NIGHT_SHIFT, indent=2, ensure_ascii=False),
    "(Example) After Service": json.dumps(_EXAMPLE_AFTER_SERVICE, indent=2, ensure_ascii=False),
}


COMICS_DIR = EXT_DIR.parent.parent / "comics"


def _list_script_files() -> List[str]:
    """Return built-in examples first, then any .json files in the comics directory."""
    found = list(_BUILT_IN_EXAMPLES.keys())
    search_dirs = [str(COMICS_DIR), str(EXT_DIR / "configs")]
    for search_dir in search_dirs:
        if not os.path.isdir(search_dir):
            continue
        for root, dirs, files in os.walk(search_dir):
            for f in files:
                if f.endswith(".json"):
                    found.append(os.path.join(root, f))
    return found


def _load_script_file(path: str) -> str:
    """Load a script: built-in examples or file path."""
    if not path:
        return ""
    if path in _BUILT_IN_EXAMPLES:
        return _BUILT_IN_EXAMPLES[path]
    if os.path.isfile(path):
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    return ""


def _save_script_file(json_str: str, filename: str, save_dir_str: str) -> str:
    """Save the current script editor contents to the specified directory."""
    if not json_str.strip():
        return "Nothing to save — editor is empty."
    filename = filename.strip()
    if not filename:
        return "Enter a filename first."
    if not filename.endswith(".json"):
        filename += ".json"
    from pathlib import Path as _Path
    save_dir = _Path(save_dir_str.strip()) if save_dir_str.strip() else COMICS_DIR
    save_dir.mkdir(parents=True, exist_ok=True)
    path = save_dir / filename
    try:
        json.loads(json_str)  # validate JSON before saving
    except json.JSONDecodeError as e:
        return f"JSON error — not saved: {e}"
    with open(path, "w", encoding="utf-8") as f:
        f.write(json_str)
    return f"Saved → {path}"


def _validate_movie_blocks(
    script: Mapping[str, Any],
) -> Tuple[List[str], List[str], int]:
    """Validate optional movie blocks for the editor preview.

    The schema module is intentionally strict: unknown movie/animation keys
    are errors in the editor as well as in direct normalization. The input
    script and its nested blocks are never modified. Warnings are reserved for
    valid, nonempty audio prompts that are inactive while native audio is off.
    """

    warnings: List[str] = []
    errors: List[str] = []

    raw_movie = script.get("movie")
    try:
        movie_config = normalize_movie_config(raw_movie)
    except (TypeError, ValueError) as exc:
        errors.append(f"Movie config: {exc}")
        movie_config = normalize_movie_config()

    animated_count = 0
    for page_index, panel_index, panel, _page in comic_engine.iter_panels(script):
        panel_id = panel.get("id")
        if panel_id is None or panel_id == "":
            panel_id = f"Page {page_index + 1} Panel {panel_index + 1}"

        if "animation" not in panel or panel.get("animation") is None:
            continue
        animated_count += 1
        raw_animation = panel.get("animation")

        try:
            animation_config = normalize_animation_config(raw_animation, movie_config)
        except (TypeError, ValueError) as exc:
            errors.append(f"Panel {panel_id}: {exc}")
            continue

        if (
            isinstance(animation_config, Mapping)
            and isinstance(animation_config.get("audio_prompt"), str)
            and animation_config["audio_prompt"].strip()
            and movie_config.get("native_audio") is False
        ):
            warnings.append(
                f"Panel {panel_id}: animation.audio_prompt is inactive because "
                "movie.native_audio is false"
            )

    return warnings, errors, animated_count


def _validate_script_page_shapes(script: Mapping[str, Any]) -> None:
    """Reject malformed page/panel containers before legacy iteration.

    ``comic_engine.iter_panels`` intentionally assumes the established JSON
    shape. The editor validator must check that shape first so malformed user
    input becomes a normal validation message instead of an ``AttributeError``
    from the iterator.
    """

    pages = script.get("pages")
    if not isinstance(pages, list):
        raise ValueError("script.pages must be a list")
    for page_index, page in enumerate(pages):
        if not isinstance(page, Mapping):
            raise ValueError(
                f"script.pages[{page_index}] must be an object/mapping"
            )
        if "panels" not in page:
            continue
        panels = page.get("panels")
        if not isinstance(panels, list):
            raise ValueError(
                f"script.pages[{page_index}].panels must be a list"
            )
        for panel_index, panel in enumerate(panels):
            if not isinstance(panel, Mapping):
                raise ValueError(
                    f"script.pages[{page_index}].panels[{panel_index}] "
                    "must be an object/mapping"
                )


def _validate_script(json_str: str) -> str:
    if not json_str.strip():
        return (
            '<div style="background:#1a1a2e;border-left:4px solid #888;'
            'padding:8px 14px;border-radius:4px;">No script loaded</div>'
        )
    try:
        script = comic_engine.load_script_from_json(json_str)
    except (json.JSONDecodeError, TypeError, ValueError) as e:
        return (
            '<div style="background:#2a0a0a;border-left:4px solid #f44336;'
            'padding:8px 14px;border-radius:4px;">'
            f"<b>✗ Invalid</b><br><code>{e}</code></div>"
        )

    try:
        _validate_script_page_shapes(script)
    except (TypeError, ValueError) as e:
        return (
            '<div style="background:#2a0a0a;border-left:4px solid #f44336;'
            'padding:8px 14px;border-radius:4px;">'
            "<b>✗ Invalid</b><br><code>"
            + str(e)
            + "</code></div>"
        )

    movie_warnings, movie_errors, animated_count = _validate_movie_blocks(script)
    if movie_errors:
        return (
            '<div style="background:#2a0a0a;border-left:4px solid #f44336;'
            'padding:8px 14px;border-radius:4px;">'
            "<b>✗ Invalid</b><br><code>"
            + "<br>".join(movie_errors)
            + "</code></div>"
        )

    preview = comic_engine.preview_script(script, source_label="Editor")

    # Check layout/panel-count mismatches
    layout_warnings = []
    for i, page in enumerate(script.get("pages", [])):
        layout = page.get("layout", "")
        expected = LAYOUT_PANEL_COUNTS.get(layout)
        actual = len(page.get("panels", []))
        if expected is not None and actual != expected:
            layout_warnings.append(
                f"Page {i+1}: layout <b>{layout}</b> expects {expected} panel(s) but has {actual}"
            )

    warning_blocks = []
    if movie_warnings:
        movie_warn_block = (
            '<div style="background:#2a1f00;border-left:4px solid #ff9800;'
            'padding:8px 14px;border-radius:4px;margin-bottom:10px;">'
            "<b>⚠ Movie schema warnings</b><br>"
            + "<br>".join(movie_warnings)
            + "</div>"
        )
        warning_blocks.append(movie_warn_block)

    valid_header = (
        '<div style="background:#0a2a0a;border-left:4px solid #4caf50;'
        'padding:8px 14px;border-radius:4px;margin-bottom:10px;">'
        "<b>✓ Valid script</b></div>"
    )
    if layout_warnings:
        warn_block = (
            '<div style="background:#2a1f00;border-left:4px solid #ff9800;'
            'padding:8px 14px;border-radius:4px;margin-bottom:10px;">'
            "<b>⚠ Layout/panel count mismatch</b><br>"
            + "<br>".join(layout_warnings)
            + "</div>"
        )
        warning_blocks.append(warn_block)

    movie_summary = f"- Animated panels: {animated_count}"
    return (
        "".join(warning_blocks)
        + valid_header
        + "\n\n"
        + movie_summary
        + "\n\n"
        + preview
    )


def _list_ad_models():
    """Return available ADetailer detector models for the dropdown."""
    try:
        from comic.generation_engine import list_adetailer_models
        return list_adetailer_models()
    except Exception:
        return [
            "face_yolov8n.pt", "face_yolov8s.pt",
            "hand_yolov8n.pt", "person_yolov8n-seg.pt",
            "mediapipe_face_full", "mediapipe_face_short",
        ]


def _generate_comic_panels(
    json_str, output_dir, candidates, cooldown, skip_existing, composite,
    only_panels_str,
    ad_enabled, ad_model, ad_prompt, ad_negative_prompt,
    ad_confidence, ad_denoising_strength,
    ad_mask_blur, ad_dilate_erode,
    ad_inpaint_only_masked, ad_inpaint_only_masked_padding,
):
    global _generating
    _clear_log()

    if not json_str.strip():
        return "No script loaded", []

    try:
        script = comic_engine.load_script_from_json(json_str)
    except (json.JSONDecodeError, ValueError) as e:
        return f"Script error: {e}", []

    if not output_dir.strip():
        title = script.get("title", "untitled")
        tag = comic_engine.make_title_tag(title)
        output_dir = os.path.join("comics", tag, "pages")

    only_panels = None
    if only_panels_str and only_panels_str.strip():
        only_panels = set(only_panels_str.strip().split())

    # Build ADetailer settings dict (None = disabled, let engine use defaults)
    adetailer_settings = None
    if ad_enabled:
        adetailer_settings = {
            "ad_model": ad_model or "face_yolov8n.pt",
        }
        if ad_prompt and ad_prompt.strip():
            adetailer_settings["ad_prompt"] = ad_prompt.strip()
        if ad_negative_prompt and ad_negative_prompt.strip():
            adetailer_settings["ad_negative_prompt"] = ad_negative_prompt.strip()
        adetailer_settings["ad_confidence"] = float(ad_confidence)
        adetailer_settings["ad_denoising_strength"] = float(ad_denoising_strength)
        adetailer_settings["ad_mask_blur"] = int(ad_mask_blur)
        adetailer_settings["ad_dilate_erode"] = int(ad_dilate_erode)
        adetailer_settings["ad_inpaint_only_masked"] = bool(ad_inpaint_only_masked)
        adetailer_settings["ad_inpaint_only_masked_padding"] = int(ad_inpaint_only_masked_padding)

    _generating = True
    try:
        result = comic_engine.run_comic_script(
            script=script,
            output_dir=output_dir,
            cooldown=float(cooldown),
            only_panels=only_panels,
            skip_existing=bool(skip_existing),
            composite=bool(composite),
            num_candidates=int(candidates),
            adetailer_settings=adetailer_settings,
            log=_log,
        )
    except Exception as e:
        _log(f"Error: {e}")
        result = {}
    finally:
        _generating = False

    images = []
    if output_dir and os.path.isdir(output_dir):
        for f in sorted(os.listdir(output_dir)):
            if f.lower().endswith(".png") and not f.endswith(("_bg.png", "_char.png", "_mask.png")):
                images.append(os.path.join(output_dir, f))

    return _get_log(), images


def _assemble_comic_pages(json_str, image_dir, page_width,
                          layout_profile="from_script"):
    if not json_str.strip():
        return "No script loaded", []

    try:
        script = comic_engine.load_script_from_json(json_str)
    except (json.JSONDecodeError, ValueError) as e:
        return f"Script error: {e}", []

    title = script.get("title", "untitled")
    tag = comic_engine.make_title_tag(title)

    if not image_dir.strip():
        image_dir = os.path.join("comics", tag, "pages")

    output_dir = os.path.join("comics", tag, "assembled")
    profile = None if layout_profile == "from_script" else layout_profile

    try:
        pages = assembler.assemble_from_script_data(
            script=script,
            image_dirs=[image_dir],
            output_dir=output_dir,
            page_width=int(page_width),
            layout_profile=profile,
        )
    except Exception as e:
        return f"Assembly error: {e}", []

    return f"Assembled {len(pages)} pages to {output_dir}", pages


# ═══════════════════════════════════════════════════════════════════════════
# BUILD PAGE HELPER
# ═══════════════════════════════════════════════════════════════════════════

def _add_page_to_script(json_str: str, layout: str, *panel_args) -> tuple:
    """Append a new page to the active comic script JSON.

    `panel_args` is the flattened per-panel form data, PANEL_FIELD_COUNT values
    per panel in PANEL_FIELD_ORDER. Returns (updated_json_str, status_message).
    """
    count = LAYOUT_PANEL_COUNTS.get(layout, 1)

    # Parse or start fresh
    if json_str and json_str.strip():
        try:
            script = json.loads(json_str)
        except json.JSONDecodeError as e:
            return json_str, f"JSON parse error: {e}"
    else:
        script = {
            "title": "Untitled",
            "character": {"lora": "", "activation": "", "weight": 0.8},
            "generation": {},
            "pages": [],
        }

    if "pages" not in script:
        script["pages"] = []

    page_num = len(script["pages"]) + 1

    # chunk the flat args back into one dict per panel
    raw_panels = []
    for i in range(0, len(panel_args), PANEL_FIELD_COUNT):
        chunk = panel_args[i:i + PANEL_FIELD_COUNT]
        raw_panels.append(dict(zip(PANEL_FIELD_ORDER, chunk)))

    panels = []
    for i in range(count):
        p = raw_panels[i]
        scene = p.get("scene")
        panel: dict = {
            "id": f"p{page_num:02d}{i + 1:02d}",
            "scene": scene.strip() if scene and scene.strip()
                     else f"PANEL {i + 1} — [describe what the camera sees]",
            "shot": p.get("shot") or "medium",
        }
        if p.get("no_char"):
            panel["no_character"] = True
        elif p.get("char_key") and p["char_key"].strip():
            panel["character"] = p["char_key"].strip()

        dialogue = p.get("dialogue")
        if dialogue and dialogue.strip():
            panel["dialogue"] = dialogue.strip()
            # only record styling that departs from the default look
            if p.get("dialogue_style") and p["dialogue_style"] != text_styles.DIALOGUE_DEFAULT:
                panel["dialogue_style"] = p["dialogue_style"]
            if p.get("dialogue_anchor"):
                panel["dialogue_anchor"] = p["dialogue_anchor"]

        caption = p.get("caption")
        if caption and caption.strip():
            panel["caption"] = caption.strip()
            if p.get("caption_style") and p["caption_style"] != text_styles.CAPTION_DEFAULT:
                panel["caption_style"] = p["caption_style"]
            if p.get("caption_anchor"):
                panel["caption_anchor"] = p["caption_anchor"]

        pos_extra = p.get("pos")
        if pos_extra and pos_extra.strip():
            panel["positive_extra"] = pos_extra.strip()
        neg_extra = p.get("neg")
        if neg_extra and neg_extra.strip():
            panel["negative_extra"] = neg_extra.strip()
        panels.append(panel)

    script["pages"].append({"layout": layout, "panels": panels})

    updated = json.dumps(script, indent=2, ensure_ascii=False)
    return updated, f"Added page {page_num} ({layout}, {count} panel{'s' if count > 1 else ''})"


# ---------------------------------------------------------------------------
# LETTERING EDITOR HELPERS
# ---------------------------------------------------------------------------

LETTER_CONTROL_FIELDS = [
    "text", "style", "font", "anchor", "x", "y", "width", "font_size",
    "rotation", "color", "outline_color",
]


def _letter_values(*values):
    return dict(zip(LETTER_CONTROL_FIELDS, values))


def _letter_refresh_panels(json_str):
    try:
        script = lettering.parse_script(json_str)
        # Gradio 3.41 expects plain strings and requires value in choices.
        choices = [f"{ref} | {label}" for label, ref in lettering.panel_choices(script)]
        if not choices:
            return gr.update(choices=[], value=None), "No panels found in the script"
        return (
            gr.update(choices=choices, value=choices[0]),
            f"Loaded {len(choices)} panel{'s' if len(choices) != 1 else ''}",
        )
    except ValueError as exc:
        return gr.update(choices=[], value=None), str(exc)


def _letter_refresh_layers(json_str, panel_ref):
    try:
        script = lettering.parse_script(json_str)
        _, panel, _, _ = lettering.get_panel(script, panel_ref)
        choices = lettering.layer_choices(panel)
        value = choices[0][1] if choices else None
        return gr.update(choices=[ref for _, ref in choices], value=value), "Select a layer, then click Load Layer"
    except ValueError as exc:
        return gr.update(choices=[], value=None), str(exc)


def _letter_load_layer(json_str, panel_ref, layer_ref):
    try:
        script = lettering.parse_script(json_str)
        _, panel, _, _ = lettering.get_panel(script, panel_ref)
        values = lettering.layer_values(panel, layer_ref)
        return tuple(values[field] for field in LETTER_CONTROL_FIELDS) + ("Layer loaded",)
    except ValueError as exc:
        return tuple(gr.update() for _ in LETTER_CONTROL_FIELDS) + (str(exc),)


def _letter_preset_defaults(style_name):
    values = lettering.style_defaults(style_name)
    return (
        values["font"], values["anchor"], values["width"],
        values["font_size"], values["rotation"], values["color"],
        values["outline_color"],
    )


def _letter_source_image(source_image):
    if source_image is None:
        return None
    if isinstance(source_image, Image.Image):
        return source_image.convert("RGBA")
    if isinstance(source_image, str) and os.path.isfile(source_image):
        with Image.open(source_image) as image:
            return image.convert("RGBA")
    try:
        return Image.fromarray(source_image).convert("RGBA")
    except Exception:
        return None


def _render_lettering_preview(json_str, panel_ref, image_dir, source_image):
    script = lettering.parse_script(json_str)
    page, panel, _, panel_index = lettering.get_panel(script, panel_ref)
    panels = page.get("panels", [])
    slots, _ = assembler.compute_layout(
        page.get("layout", "two_row"), 1160, 10, len(panels)
    )
    if panel_index < len(slots):
        _, _, slot_w, slot_h = slots[panel_index]
        ratio = slot_h / max(1, slot_w)
    else:
        ratio = 1.25
    preview_w = 1000
    preview_h = max(300, min(1800, int(preview_w * ratio)))

    image = _letter_source_image(source_image)
    source_note = "uploaded image"
    if image is None:
        title_tag = comic_engine.make_title_tag(script.get("title", "untitled"))
        directory = str(image_dir or "").strip()
        if not directory:
            directory = os.path.join("comics", title_tag, "pages")
        image_path = assembler.find_script_panel_image(panel, [directory], title_tag)
        if image_path:
            with Image.open(image_path) as found:
                image = found.convert("RGBA")
            source_note = os.path.basename(image_path)
        else:
            image = Image.new("RGBA", (preview_w, preview_h), (54, 57, 68, 255))
            grid = ImageDraw.Draw(image)
            for x in range(0, preview_w, 100):
                grid.line((x, 0, x, preview_h), fill=(70, 74, 88, 255), width=2)
            for y in range(0, preview_h, 100):
                grid.line((0, y, preview_w, y), fill=(70, 74, 88, 255), width=2)
            grid.text((24, 24), "Panel image not found - placement preview", fill=(210, 214, 225, 255))
            source_note = "placement grid (panel image not found)"

    image = assembler.fit_image_to_slot(image, preview_w, preview_h)
    assembler.render_panel_lettering(image, panel)
    return image.convert("RGB"), source_note


def _letter_preview(json_str, panel_ref, layer_ref, image_dir, source_image, *controls):
    try:
        candidate, _ = lettering.update_json(
            json_str, panel_ref, layer_ref, _letter_values(*controls)
        )
        image, note = _render_lettering_preview(
            candidate, panel_ref, image_dir, source_image
        )
        return image, f"Previewing on {note}; script has not been changed"
    except (ValueError, OSError) as exc:
        return None, str(exc)


def _updated_layer_choices(json_str, panel_ref, selected):
    script = lettering.parse_script(json_str)
    _, panel, _, _ = lettering.get_panel(script, panel_ref)
    choices = lettering.layer_choices(panel)
    values = [value for _, value in choices]
    if selected not in values:
        selected = values[0] if values else None
    return gr.update(choices=values, value=selected)


def _letter_apply(json_str, panel_ref, layer_ref, image_dir, source_image, *controls):
    try:
        updated, selected = lettering.update_json(
            json_str, panel_ref, layer_ref, _letter_values(*controls)
        )
        image, note = _render_lettering_preview(
            updated, panel_ref, image_dir, source_image
        )
        return (
            updated, _updated_layer_choices(updated, panel_ref, selected),
            f"Lettering saved to the script; preview source: {note}", image,
        )
    except (ValueError, OSError) as exc:
        return json_str, gr.update(), str(exc), None


def _letter_add(json_str, panel_ref, layer_ref, image_dir, source_image, *controls):
    try:
        updated, selected = lettering.update_json(
            json_str, panel_ref, layer_ref, _letter_values(*controls), add_new=True
        )
        image, note = _render_lettering_preview(
            updated, panel_ref, image_dir, source_image
        )
        return (
            updated, _updated_layer_choices(updated, panel_ref, selected),
            f"Added a new lettering layer; preview source: {note}", image,
        )
    except (ValueError, OSError) as exc:
        return json_str, gr.update(), str(exc), None


def _letter_remove(json_str, panel_ref, layer_ref, image_dir, source_image):
    try:
        updated = lettering.remove_from_json(json_str, panel_ref, layer_ref)
        selected = layer_ref if layer_ref in lettering.CORE_LAYERS else "dialogue"
        image, note = _render_lettering_preview(
            updated, panel_ref, image_dir, source_image
        )
        return (
            updated, _updated_layer_choices(updated, panel_ref, selected),
            f"Layer removed; preview source: {note}", image,
        )
    except (ValueError, OSError) as exc:
        return json_str, gr.update(), str(exc), None

# ═══════════════════════════════════════════════════════════════════════════
# ASSEMBLY SUB-TAB
# ═══════════════════════════════════════════════════════════════════════════

def _assemble_standalone(script_path, image_dir, output_dir, page_width,
                         layout_profile="from_script"):
    if not script_path or not os.path.isfile(script_path):
        return "Script file not found", []

    if not image_dir.strip():
        image_dir = os.path.dirname(script_path)
    if not output_dir.strip():
        output_dir = os.path.join(os.path.dirname(script_path), "assembled")
    profile = None if layout_profile == "from_script" else layout_profile

    try:
        pages = assembler.assemble_from_script(
            script_path=script_path,
            image_dirs=[image_dir],
            output_dir=output_dir,
            page_width=int(page_width),
            layout_profile=profile,
        )
    except Exception as e:
        return f"Assembly error: {e}", []

    return f"Assembled {len(pages)} pages to {output_dir}", pages


def _export_pdf(page_gallery):
    if not page_gallery:
        return "No pages to export"
    paths = [p if isinstance(p, str) else p["name"] for p in page_gallery]
    if not paths:
        return "No page images found"
    output_dir = os.path.dirname(paths[0])
    result = assembler.export_pdf(paths, output_dir, "comic_export")
    return f"PDF exported: {result}" if result else "Export failed"


def _export_cbz(page_gallery):
    if not page_gallery:
        return "No pages to export"
    paths = [p if isinstance(p, str) else p["name"] for p in page_gallery]
    if not paths:
        return "No page images found"
    output_dir = os.path.dirname(paths[0])
    result = assembler.export_cbz(paths, output_dir, "comic_export")
    return f"CBZ exported: {result}" if result else "Export failed"


def build_adetailer_block():
    """Build the ADetailer accordion; returns the components in _ad_inputs order."""
    with gr.Accordion("ADetailer", open=False):
        ad_enabled = gr.Checkbox(
            label="Enable ADetailer",
            value=True,
            info="Runs ADetailer face/person inpainting after generation. Disable to skip entirely.",
        )
        ad_model = gr.Dropdown(
            label="Detector model",
            choices=_list_ad_models(),
            value="face_yolov8n.pt",
            interactive=True,
        )
        ad_refresh_models_btn = gr.Button("Refresh models", size="sm")
        ad_prompt = gr.Textbox(
            label="ADetailer prompt",
            placeholder="Leave blank to use the main prompt",
            lines=2,
        )
        ad_negative_prompt = gr.Textbox(
            label="ADetailer negative prompt",
            placeholder="Leave blank to use the main negative prompt",
            lines=2,
        )
        with gr.Row():
            ad_confidence = gr.Slider(
                label="Detection confidence",
                minimum=0.0, maximum=1.0, step=0.01, value=0.3,
            )
            ad_denoising_strength = gr.Slider(
                label="Inpaint denoising strength",
                minimum=0.0, maximum=1.0, step=0.01, value=0.4,
            )
        with gr.Row():
            ad_mask_blur = gr.Slider(
                label="Mask blur",
                minimum=0, maximum=64, step=1, value=4,
            )
            ad_dilate_erode = gr.Slider(
                label="Mask erosion(-) / dilation(+)",
                minimum=-128, maximum=128, step=4, value=4,
            )
        with gr.Row():
            ad_inpaint_only_masked = gr.Checkbox(
                label="Inpaint only masked", value=True,
            )
            ad_inpaint_only_masked_padding = gr.Slider(
                label="Masked padding (px)",
                minimum=0, maximum=256, step=4, value=32,
            )

        ad_refresh_models_btn.click(
            fn=lambda: gr.update(choices=_list_ad_models()),
            outputs=[ad_model],
        )

    return [
        ad_enabled, ad_model, ad_prompt, ad_negative_prompt,
        ad_confidence, ad_denoising_strength,
        ad_mask_blur, ad_dilate_erode,
        ad_inpaint_only_masked, ad_inpaint_only_masked_padding,
    ]


# ═══════════════════════════════════════════════════════════════════════════
# MAIN TAB BUILDER
# ═══════════════════════════════════════════════════════════════════════════

def create_comic_tab():
    """Create the Comic Generator tab with Comic, Movie, and utility sub-tabs."""

    with gr.Blocks(analytics_enabled=False) as tab:
        gr.HTML(
            """<style>
            #comic_panel_gallery .preview .icon-button,
            #comic_page_gallery .preview .icon-button,
            #asm_gallery .preview .icon-button,
            #comic_panel_gallery button[aria-label='Previous'],
            #comic_panel_gallery button[aria-label='Next'],
            #comic_page_gallery button[aria-label='Previous'],
            #comic_page_gallery button[aria-label='Next'],
            #asm_gallery button[aria-label='Previous'],
            #asm_gallery button[aria-label='Next'] {
                pointer-events: auto !important;
                z-index: 50 !important;
                opacity: 1 !important;
            }
            </style>"""
        )
        gr.Markdown("## Comic Generator")

        with gr.Tabs():
            from . import photo_story
            with gr.Tab("Photo Story 1.3"):
                wire_story = photo_story.build(LAYOUT_PANEL_COUNTS, SHOT_TYPES)
            # ── Comic sub-tab ─────────────────────────────────────────────
            with gr.Tab("Comic"):
                with gr.Row():

                    # ── Left column: Script Wizard + Editor ───────────────
                    with gr.Column(scale=2):

                        # ── Integrated Script Wizard ──────────────────────
                        with gr.Accordion("Script Wizard", open=False):
                            gr.Markdown(
                                "Select characters and a format to instantly generate a blank template "
                                "in the editor below. Then edit freely, or paste the JSON into any LLM "
                                "and ask it to fill in the scene, dialogue, and caption fields."
                            )
                            gr.Markdown(
                                "Characters are read from A1111's LoRA card JSONs in `models/Lora/`. "
                                "Edit a card in the WebUI's **LoRA tab → Edit card → Training tags** and save, "
                                "then hit **Refresh Characters**."
                            )
                            with gr.Row():
                                wiz_refresh_btn = gr.Button("Refresh Characters", size="sm")
                                wiz_num_chars = gr.Slider(
                                    label="Number of characters", minimum=1, maximum=4,
                                    step=1, value=1,
                                )
                            wiz_char1 = gr.Dropdown(
                                label="Character 1",
                                choices=_list_characters(),
                                interactive=True,
                            )
                            with gr.Column(visible=False) as wiz_char2_col:
                                wiz_char2 = gr.Dropdown(
                                    label="Character 2",
                                    choices=_list_characters(),
                                    interactive=True,
                                )
                            with gr.Column(visible=False) as wiz_char3_col:
                                wiz_char3 = gr.Dropdown(
                                    label="Character 3",
                                    choices=_list_characters(),
                                    interactive=True,
                                )
                            with gr.Column(visible=False) as wiz_char4_col:
                                wiz_char4 = gr.Dropdown(
                                    label="Character 4",
                                    choices=_list_characters(),
                                    interactive=True,
                                )

                            wiz_format = gr.Radio(
                                label="Script length",
                                choices=[v["label"] for v in FORMATS.values()],
                                value=list(FORMATS.values())[0]["label"],
                            )
                            wiz_apply_btn = gr.Button("Apply Template", variant="secondary", size="sm")

                        # ── Script Editor ─────────────────────────────────
                        with gr.Accordion("Script Editor / JSON", open=False):
                            gr.Markdown("### Script Editor")
                            script_dd = gr.Dropdown(
                                label="Load script file",
                                choices=_list_script_files(),
                                value=list(_BUILT_IN_EXAMPLES.keys())[0],
                                interactive=True,
                            )
                            refresh_scripts_btn = gr.Button("Refresh file list", size="sm")
                            script_editor = gr.Code(
                                label="Comic Script JSON",
                                language="json",
                                lines=25,
                            )
                            with gr.Row():
                                validate_btn = gr.Button("Validate & Preview")
                                load_file_btn = gr.Button("Load Selected")
                            from .cast_editor import build as build_cast_editor
                            build_cast_editor(script_editor)
                            with gr.Row():
                                save_dir_box = gr.Textbox(
                                    label="Save directory",
                                    placeholder=str(COMICS_DIR),
                                    scale=3,
                                )
                            with gr.Row():
                                save_filename = gr.Textbox(
                                    label="Filename",
                                    placeholder="my_comic.json",
                                    scale=3,
                                )
                                save_script_btn = gr.Button("Save Script", size="sm", scale=1)
                            save_status = gr.Markdown(value="")
                            preview_md = gr.Markdown(label="Preview", value="")

                    # ── Right column: Build Page + Generation Settings ─────
                    with gr.Column(scale=1):

                        # ── Build Page ────────────────────────────────────
                        gr.Markdown("### Build Page")
                        gr.Markdown(
                            "Select a layout, fill in panel details, then click **Add Page** "
                            "to append it to the script JSON on the left."
                        )
                        layout_dd = gr.Dropdown(
                            label="Layout",
                            choices=LAYOUTS,
                            value="three_row",
                            interactive=True,
                        )

                        # Panel groups — shown/hidden based on layout
                        with gr.Accordion("Panel 1", open=True, visible=True) as pg1:
                            p1_no_char = gr.Checkbox(label="No character", value=False)
                            p1_char_key = gr.Textbox(label="Character key", placeholder='e.g. char1 — must match a key in top-level "characters"')
                            p1_scene = gr.Textbox(
                                label="Scene", lines=3,
                                placeholder="Describe what the camera sees — setting, action, lighting",
                            )
                            p1_shot = gr.Dropdown(label="Shot type", choices=SHOT_TYPES, value="medium")
                            p1_dialogue = gr.Textbox(label="Dialogue", placeholder='Speech bubble text (leave blank for none)')
                            p1_caption = gr.Textbox(label="Caption", placeholder='Narrator box text (leave blank for none)')
                            with gr.Accordion("Bubble style & position", open=False):
                                with gr.Row():
                                    p1_dlg_style = gr.Dropdown(label="Dialogue style", choices=DIALOGUE_STYLE_CHOICES, value=text_styles.DIALOGUE_DEFAULT)
                                    p1_dlg_anchor = gr.Dropdown(label="Dialogue position", choices=ANCHOR_CHOICES, value="")
                                with gr.Row():
                                    p1_cap_style = gr.Dropdown(label="Caption style", choices=CAPTION_STYLE_CHOICES, value=text_styles.CAPTION_DEFAULT)
                                    p1_cap_anchor = gr.Dropdown(label="Caption position", choices=ANCHOR_CHOICES, value="")
                            with gr.Row():
                                p1_pos = gr.Textbox(label="Positive extra", placeholder="extra prompt tokens")
                                p1_neg = gr.Textbox(label="Negative extra", placeholder="extra negative tokens")

                        with gr.Accordion("Panel 2", open=True, visible=True) as pg2:
                            p2_no_char = gr.Checkbox(label="No character", value=False)
                            p2_char_key = gr.Textbox(label="Character key", placeholder='e.g. char2 — must match a key in top-level "characters"')
                            p2_scene = gr.Textbox(label="Scene", lines=3, placeholder="Describe the scene")
                            p2_shot = gr.Dropdown(label="Shot type", choices=SHOT_TYPES, value="medium")
                            p2_dialogue = gr.Textbox(label="Dialogue", placeholder="")
                            p2_caption = gr.Textbox(label="Caption", placeholder="")
                            with gr.Accordion("Bubble style & position", open=False):
                                with gr.Row():
                                    p2_dlg_style = gr.Dropdown(label="Dialogue style", choices=DIALOGUE_STYLE_CHOICES, value=text_styles.DIALOGUE_DEFAULT)
                                    p2_dlg_anchor = gr.Dropdown(label="Dialogue position", choices=ANCHOR_CHOICES, value="")
                                with gr.Row():
                                    p2_cap_style = gr.Dropdown(label="Caption style", choices=CAPTION_STYLE_CHOICES, value=text_styles.CAPTION_DEFAULT)
                                    p2_cap_anchor = gr.Dropdown(label="Caption position", choices=ANCHOR_CHOICES, value="")
                            with gr.Row():
                                p2_pos = gr.Textbox(label="Positive extra", placeholder="")
                                p2_neg = gr.Textbox(label="Negative extra", placeholder="")

                        with gr.Accordion("Panel 3", open=True, visible=True) as pg3:
                            p3_no_char = gr.Checkbox(label="No character", value=False)
                            p3_char_key = gr.Textbox(label="Character key", placeholder='e.g. char1 — must match a key in top-level "characters"')
                            p3_scene = gr.Textbox(label="Scene", lines=3, placeholder="Describe the scene")
                            p3_shot = gr.Dropdown(label="Shot type", choices=SHOT_TYPES, value="medium")
                            p3_dialogue = gr.Textbox(label="Dialogue", placeholder="")
                            p3_caption = gr.Textbox(label="Caption", placeholder="")
                            with gr.Accordion("Bubble style & position", open=False):
                                with gr.Row():
                                    p3_dlg_style = gr.Dropdown(label="Dialogue style", choices=DIALOGUE_STYLE_CHOICES, value=text_styles.DIALOGUE_DEFAULT)
                                    p3_dlg_anchor = gr.Dropdown(label="Dialogue position", choices=ANCHOR_CHOICES, value="")
                                with gr.Row():
                                    p3_cap_style = gr.Dropdown(label="Caption style", choices=CAPTION_STYLE_CHOICES, value=text_styles.CAPTION_DEFAULT)
                                    p3_cap_anchor = gr.Dropdown(label="Caption position", choices=ANCHOR_CHOICES, value="")
                            with gr.Row():
                                p3_pos = gr.Textbox(label="Positive extra", placeholder="")
                                p3_neg = gr.Textbox(label="Negative extra", placeholder="")

                        with gr.Accordion("Panel 4", open=True, visible=False) as pg4:
                            p4_no_char = gr.Checkbox(label="No character", value=False)
                            p4_char_key = gr.Textbox(label="Character key", placeholder='e.g. char2 — must match a key in top-level "characters"')
                            p4_scene = gr.Textbox(label="Scene", lines=3, placeholder="Describe the scene")
                            p4_shot = gr.Dropdown(label="Shot type", choices=SHOT_TYPES, value="medium")
                            p4_dialogue = gr.Textbox(label="Dialogue", placeholder="")
                            p4_caption = gr.Textbox(label="Caption", placeholder="")
                            with gr.Accordion("Bubble style & position", open=False):
                                with gr.Row():
                                    p4_dlg_style = gr.Dropdown(label="Dialogue style", choices=DIALOGUE_STYLE_CHOICES, value=text_styles.DIALOGUE_DEFAULT)
                                    p4_dlg_anchor = gr.Dropdown(label="Dialogue position", choices=ANCHOR_CHOICES, value="")
                                with gr.Row():
                                    p4_cap_style = gr.Dropdown(label="Caption style", choices=CAPTION_STYLE_CHOICES, value=text_styles.CAPTION_DEFAULT)
                                    p4_cap_anchor = gr.Dropdown(label="Caption position", choices=ANCHOR_CHOICES, value="")
                            with gr.Row():
                                p4_pos = gr.Textbox(label="Positive extra", placeholder="")
                                p4_neg = gr.Textbox(label="Negative extra", placeholder="")

                        add_page_btn = gr.Button("Add Page", variant="primary")
                        build_status = gr.Markdown(value="")

                        # ── Generation Settings ───────────────────────────
                        with gr.Accordion("Generation Settings", open=False):
                            comic_output_dir = gr.Textbox(
                                label="Output directory",
                                placeholder="Auto from title if empty",
                            )
                            comic_candidates = gr.Slider(
                                label="Candidates per panel", minimum=1, maximum=5,
                                step=1, value=1,
                            )
                            comic_cooldown = gr.Slider(
                                label="Cooldown (sec)", minimum=0, maximum=10,
                                step=0.5, value=2.0,
                            )
                            comic_skip = gr.Checkbox(label="Skip existing panels", value=True)
                            comic_composite = gr.Checkbox(
                                label="Composite disabled (local build)",
                                value=False, interactive=False, visible=False,
                            )
                            comic_only = gr.Textbox(
                                label="Only panels (space-separated IDs)",
                                placeholder="e.g. p0101 p0102 p0103",
                            )
                            comic_page_width = gr.Slider(
                                label="Page width (px)", minimum=1200, maximum=4800,
                                step=100, value=2400,
                            )
                            comic_layout_profile = gr.Dropdown(
                                label="Assembly profile",
                                choices=ASSEMBLY_PROFILE_CHOICES,
                                value="from_script",
                                info="Cinematic landscape uses full-bleed and inset compositions optimized for square, 4:3, and wide art.",
                            )

                        _ad_inputs = build_adetailer_block()

                        with gr.Row():
                            gen_panels_btn = gr.Button("Generate Panels", variant="primary")
                            assemble_btn = gr.Button("Assemble Pages")
                            stop_comic_btn = gr.Button("Stop", variant="stop")

                comic_log = gr.Textbox(label="Log", lines=10, interactive=False)
                with gr.Row():
                    comic_panel_gallery = gr.Gallery(
                        label="Generated Panels", columns=4, height=400,
                        preview=True, allow_preview=True, object_fit="contain",
                        elem_id="comic_panel_gallery",
                    )
                    comic_page_gallery = gr.Gallery(
                        label="Assembled Pages", columns=2, height=400,
                        preview=True, allow_preview=True, object_fit="contain",
                        elem_id="comic_page_gallery",
                    )

                # ── Wiring: Script Wizard (integrated) ────────────────────

                def _refresh_wiz_chars():
                    choices = _list_characters()
                    return (
                        gr.update(choices=choices),
                        gr.update(choices=choices),
                        gr.update(choices=choices),
                        gr.update(choices=choices),
                    )

                wiz_refresh_btn.click(
                    fn=_refresh_wiz_chars,
                    outputs=[wiz_char1, wiz_char2, wiz_char3, wiz_char4],
                )

                def _on_wiz_num_chars(n):
                    return (
                        gr.update(visible=n >= 2),
                        gr.update(visible=n >= 3),
                        gr.update(visible=n >= 4),
                    )

                wiz_num_chars.change(
                    fn=_on_wiz_num_chars,
                    inputs=[wiz_num_chars],
                    outputs=[wiz_char2_col, wiz_char3_col, wiz_char4_col],
                )

                def _quick_template(c1, c2, c3, c4, fmt):
                    chars = [c for c in [c1, c2, c3, c4] if c]
                    d = DEFAULT_CONFIG.get("defaults", {})
                    return _build_template(
                        chars, fmt,
                        d.get("steps", 27), d.get("cfg_scale", 6.0),
                        d.get("width", 1024), d.get("height", 1280),
                        d.get("sampler", "Euler a"), "", "",
                    )

                _wiz_inputs = [wiz_char1, wiz_char2, wiz_char3, wiz_char4, wiz_format]

                # Auto-populate on format change
                wiz_format.change(
                    fn=_quick_template,
                    inputs=_wiz_inputs,
                    outputs=[script_editor],
                )
                # Also auto-populate when char selections change
                for _wiz_char_dd in [wiz_char1, wiz_char2, wiz_char3, wiz_char4]:
                    _wiz_char_dd.change(
                        fn=_quick_template,
                        inputs=_wiz_inputs,
                        outputs=[script_editor],
                    )
                # Explicit apply button
                wiz_apply_btn.click(
                    fn=_quick_template,
                    inputs=_wiz_inputs,
                    outputs=[script_editor],
                )

                # ── Wiring: Script Editor ─────────────────────────────────

                refresh_scripts_btn.click(
                    fn=lambda: gr.update(choices=_list_script_files()),
                    outputs=[script_dd],
                )
                load_file_btn.click(
                    fn=_load_script_file,
                    inputs=[script_dd],
                    outputs=[script_editor],
                )
                script_dd.change(
                    fn=_load_script_file,
                    inputs=[script_dd],
                    outputs=[script_editor],
                )
                validate_btn.click(
                    fn=_validate_script,
                    inputs=[script_editor],
                    outputs=[preview_md],
                )

                def _save_and_refresh(json_str, filename, save_dir):
                    msg = _save_script_file(json_str, filename, save_dir)
                    new_choices = _list_script_files()
                    return msg, gr.update(choices=new_choices)

                save_script_btn.click(
                    fn=_save_and_refresh,
                    inputs=[script_editor, save_filename, save_dir_box],
                    outputs=[save_status, script_dd],
                )

                # ── Wiring: Build Page ────────────────────────────────────

                def _on_layout_change(layout):
                    count = LAYOUT_PANEL_COUNTS.get(layout, 1)
                    return [gr.update(visible=i < count) for i in range(4)]

                layout_dd.change(
                    fn=_on_layout_change,
                    inputs=[layout_dd],
                    outputs=[pg1, pg2, pg3, pg4],
                )

                # order must match PANEL_FIELD_ORDER
                _all_panel_fields = [
                    p1_scene, p1_shot, p1_dialogue, p1_caption, p1_pos, p1_neg, p1_no_char, p1_char_key,
                    p1_dlg_style, p1_dlg_anchor, p1_cap_style, p1_cap_anchor,
                    p2_scene, p2_shot, p2_dialogue, p2_caption, p2_pos, p2_neg, p2_no_char, p2_char_key,
                    p2_dlg_style, p2_dlg_anchor, p2_cap_style, p2_cap_anchor,
                    p3_scene, p3_shot, p3_dialogue, p3_caption, p3_pos, p3_neg, p3_no_char, p3_char_key,
                    p3_dlg_style, p3_dlg_anchor, p3_cap_style, p3_cap_anchor,
                    p4_scene, p4_shot, p4_dialogue, p4_caption, p4_pos, p4_neg, p4_no_char, p4_char_key,
                    p4_dlg_style, p4_dlg_anchor, p4_cap_style, p4_cap_anchor,
                ]

                add_page_btn.click(
                    fn=_add_page_to_script,
                    inputs=[script_editor, layout_dd] + _all_panel_fields,
                    outputs=[script_editor, build_status],
                )

                # ── Wiring: Generation ────────────────────────────────────

                gen_panels_btn.click(
                    fn=_generate_comic_panels,
                    inputs=[
                        script_editor, comic_output_dir, comic_candidates,
                        comic_cooldown, comic_skip, comic_composite, comic_only,
                        *_ad_inputs,
                    ],
                    outputs=[comic_log, comic_panel_gallery],
                )
                assemble_btn.click(
                    fn=_assemble_comic_pages,
                    inputs=[
                        script_editor, comic_output_dir, comic_page_width,
                        comic_layout_profile,
                    ],
                    outputs=[comic_log, comic_page_gallery],
                )
                stop_comic_btn.click(fn=_stop, outputs=[comic_log])

            wire_story(script_editor, _assemble_comic_pages, _stop)
            # -- Movie sub-tab ---------------------------------------------
            # Keep this import local so the Comic UI can still load when an
            # optional movie dependency is unavailable.
            with gr.Tab("Movie"):
                try:
                    from comic.ui_movie import create_movie_tab_content
                except ImportError as exc:
                    gr.Markdown(
                        "### Movie preview unavailable\n"
                        f"The optional movie planner could not be loaded: `{exc}`"
                    )
                else:
                    create_movie_tab_content(script_editor)

            # -- Lettering sub-tab -----------------------------------------
            with gr.Tab("Font Editor"):
                gr.Markdown(
                    "### Font, Bubble & Sound-Effect Editor\n"
                    "Select a script panel, edit its dialogue/caption, or add as many "
                    "independent bubbles and boxless effects as needed. Preview is "
                    "non-destructive; **Apply to Script** writes the current layer."
                )
                with gr.Row():
                    with gr.Column(scale=1):
                        with gr.Row():
                            letter_refresh_panels = gr.Button("Refresh Panels", variant="primary")
                            letter_refresh_layers = gr.Button("Refresh Layers")
                        letter_panel = gr.Dropdown(
                            label="Panel", choices=[], value=None, interactive=True,
                            info="Reads panels from the JSON editor on the Comic tab.",
                        )
                        with gr.Row():
                            letter_layer = gr.Dropdown(
                                label="Layer",
                                choices=["dialogue", "caption"],
                                value="dialogue",
                            )
                            letter_load = gr.Button("Load Layer")

                        letter_text = gr.Textbox(
                            label="Lettering text", lines=3,
                            placeholder="POW! / dialogue / narration",
                        )
                        letter_style = gr.Dropdown(
                            label="Preset", choices=[v for _, v in ALL_STYLE_CHOICES],
                            value=text_styles.EFFECT_DEFAULT,
                            info="Includes speech, thought, exclamation, narration, and boxless SFX presets.",
                        )
                        with gr.Row():
                            letter_font = gr.Dropdown(
                                label="Font family", choices=[v for _, v in FONT_CHOICES], value="impact",
                                info="Add TTF/OTF files under sd-comic-ext/fonts for custom choices.",
                            )
                            letter_anchor = gr.Dropdown(
                                label="9-grid position", choices=[v for _, v in LETTER_ANCHOR_CHOICES],
                                value="center",
                            )
                        with gr.Row():
                            letter_x = gr.Slider(
                                label="Horizontal nudge (%)", minimum=-50, maximum=50,
                                step=1, value=0,
                            )
                            letter_y = gr.Slider(
                                label="Vertical nudge (%)", minimum=-50, maximum=50,
                                step=1, value=0,
                            )
                        with gr.Row():
                            letter_width = gr.Slider(
                                label="Layer width (%)", minimum=15, maximum=100,
                                step=1, value=90,
                            )
                            letter_size = gr.Slider(
                                label="Font size", minimum=12, maximum=140,
                                step=1, value=52,
                            )
                            letter_rotation = gr.Slider(
                                label="Rotation (degrees)", minimum=-45, maximum=45,
                                step=1, value=-7,
                            )
                        with gr.Row():
                            letter_color = gr.Textbox(
                                label="Text color", value="#ffe85a",
                                placeholder="#RRGGBB",
                            )
                            letter_outline = gr.Textbox(
                                label="Outline color", value="#141414",
                                placeholder="#RRGGBB",
                            )

                        with gr.Accordion("Preview image source", open=False):
                            letter_image_dir = gr.Textbox(
                                label="Generated panel directory",
                                placeholder="Auto: comics/{title}/pages",
                                info="Used when no image is uploaded below.",
                            )
                            letter_source = gr.Image(
                                label="Optional panel image override", type="pil",
                                height=360, interactive=True,
                            )

                        with gr.Row():
                            letter_preview_btn = gr.Button("Preview")
                            letter_apply_btn = gr.Button("Apply to Script", variant="primary")
                        with gr.Row():
                            letter_add_btn = gr.Button("Add as New Layer")
                            letter_remove_btn = gr.Button("Remove Layer", variant="stop")

                    with gr.Column(scale=1):
                        letter_preview = gr.Image(
                            label="Lettering preview", type="pil", height=760,
                            interactive=False,
                        )
                        letter_status = gr.Markdown(
                            "Open or create a script on the Comic tab, then click **Refresh Panels**."
                        )
                        gr.Markdown(
                            "**Tip:** Dialogue and caption are the two built-in layers. "
                            "Use **Add as New Layer** for a second bubble or any number of "
                            "sound effects. Positive X moves right; positive Y moves down."
                        )

                letter_controls = [
                    letter_text, letter_style, letter_font, letter_anchor,
                    letter_x, letter_y, letter_width, letter_size,
                    letter_rotation, letter_color, letter_outline,
                ]
                letter_action_inputs = [
                    script_editor, letter_panel, letter_layer,
                    letter_image_dir, letter_source, *letter_controls,
                ]

                letter_refresh_panels.click(
                    fn=_letter_refresh_panels, inputs=[script_editor],
                    outputs=[letter_panel, letter_status],
                )
                letter_refresh_layers.click(
                    fn=_letter_refresh_layers,
                    inputs=[script_editor, letter_panel],
                    outputs=[letter_layer, letter_status],
                )
                letter_panel.change(
                    fn=_letter_refresh_layers,
                    inputs=[script_editor, letter_panel],
                    outputs=[letter_layer, letter_status],
                )
                letter_load.click(
                    fn=_letter_load_layer,
                    inputs=[script_editor, letter_panel, letter_layer],
                    outputs=[*letter_controls, letter_status],
                )
                letter_style.change(
                    fn=_letter_preset_defaults, inputs=[letter_style],
                    outputs=[
                        letter_font, letter_anchor, letter_width, letter_size,
                        letter_rotation, letter_color, letter_outline,
                    ],
                )
                letter_preview_btn.click(
                    fn=_letter_preview, inputs=letter_action_inputs,
                    outputs=[letter_preview, letter_status],
                )
                letter_apply_btn.click(
                    fn=_letter_apply, inputs=letter_action_inputs,
                    outputs=[script_editor, letter_layer, letter_status, letter_preview],
                )
                letter_add_btn.click(
                    fn=_letter_add, inputs=letter_action_inputs,
                    outputs=[script_editor, letter_layer, letter_status, letter_preview],
                )
                letter_remove_btn.click(
                    fn=_letter_remove,
                    inputs=[
                        script_editor, letter_panel, letter_layer,
                        letter_image_dir, letter_source,
                    ],
                    outputs=[script_editor, letter_layer, letter_status, letter_preview],
                )

            # ── Touchup sub-tab ───────────────────────────────────────────
            with gr.Tab("Touchup"):
                from comic.ui_touchup import build_touchup_tab
                build_touchup_tab(build_adetailer_block)

            # ── Assembly sub-tab ──────────────────────────────────────────
            with gr.Tab("Assembly"):
                with gr.Row():
                    with gr.Column():
                        gr.Markdown("### Standalone Assembly")
                        gr.Markdown("Re-assemble pages from existing script + images without regenerating.")
                        asm_script = gr.Textbox(
                            label="Script JSON path",
                            placeholder="path/to/script.json",
                        )
                        asm_images = gr.Textbox(
                            label="Image directory",
                            placeholder="Auto from script dir if empty",
                        )
                        asm_output = gr.Textbox(
                            label="Output directory",
                            placeholder="Auto: {script_dir}/assembled/",
                        )
                        asm_width = gr.Slider(
                            label="Page width (px)", minimum=1200, maximum=4800,
                            step=100, value=2400,
                        )
                        asm_layout_profile = gr.Dropdown(
                            label="Assembly profile",
                            choices=ASSEMBLY_PROFILE_CHOICES,
                            value="from_script",
                        )
                        with gr.Row():
                            asm_btn = gr.Button("Assemble", variant="primary")
                            pdf_btn = gr.Button("Export PDF")
                            cbz_btn = gr.Button("Export CBZ")

                    with gr.Column():
                        asm_log = gr.Textbox(label="Status", lines=4, interactive=False)
                        asm_gallery = gr.Gallery(
                            label="Assembled Pages", columns=2, height=500,
                            preview=True, allow_preview=True, object_fit="contain",
                            elem_id="asm_gallery",
                        )

                asm_btn.click(
                    fn=_assemble_standalone,
                    inputs=[
                        asm_script, asm_images, asm_output, asm_width,
                        asm_layout_profile,
                    ],
                    outputs=[asm_log, asm_gallery],
                )
                pdf_btn.click(fn=_export_pdf, inputs=[asm_gallery], outputs=[asm_log])
                cbz_btn.click(fn=_export_cbz, inputs=[asm_gallery], outputs=[asm_log])

    return (tab, "Comic Generator", "comic_generator")
