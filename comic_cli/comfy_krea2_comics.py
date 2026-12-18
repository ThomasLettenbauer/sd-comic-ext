"""Generate and assemble comic scripts with Krea 2 through ComfyUI's API.

This is a compatibility bridge for sd-comic-ext when Automatic1111/Forge is
not running.  It deliberately reuses the extension's prompt vocabulary,
layout engine, lettering, and PDF/CBZ exporters while replacing only the
image-generation backend.

The runner is resumable: completed panel images are left in place and skipped
on the next invocation.  A JSON status file is updated before and after every
panel so a long batch can be monitored without touching ComfyUI's UI.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from comic import assembler  # noqa: E402
from comic.generation_settings import (  # noqa: E402
    LatentHiresSettings,
    parse_latent_hires,
    resolve_latent_hires,
)
from comic.prompt_builder import get_shot_token, infer_shot_type  # noqa: E402


KREA_MODELS = (
    "Krea 2 Medium Turbo",
    "Krea 2 Medium",
    "Krea 2 Large",
)
KREA_RATES = {
    "Krea 2 Medium Turbo": 0.015,
    "Krea 2 Medium": 0.03,
    "Krea 2 Large": 0.06,
}
ASPECT_RATIOS = {
    "1:1": 1.0,
    "4:3": 4 / 3,
    "3:2": 3 / 2,
    "16:9": 16 / 9,
    "2.35:1": 2.35,
    "4:5": 4 / 5,
    "2:3": 2 / 3,
    "9:16": 9 / 16,
}
VALID_CREATIVITY = ("raw", "low", "medium", "high")
LOCAL_MODEL_DEFAULT = "krea2_turbo_fp8_scaled.safetensors"
LOCAL_TEXT_ENCODER_DEFAULT = "qwen3vl_4b_fp8_scaled.safetensors"
LOCAL_VAE_DEFAULT = "qwen_image_vae.safetensors"
LOCAL_STEPS_DEFAULT = 8
LOCAL_CFG_DEFAULT = 1.0
LOCAL_SAMPLER_DEFAULT = "euler"
LOCAL_SCHEDULER_DEFAULT = "simple"
LOCAL_DIMENSIONS = {
    "1:1": (1024, 1024),
    "4:3": (1152, 896),
    "3:2": (1216, 832),
    "16:9": (1344, 768),
    "2.35:1": (1536, 640),
    "4:5": (896, 1152),
    "2:3": (832, 1216),
    "9:16": (768, 1344),
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def slug(text: str, limit: int | None = None) -> str:
    value = re.sub(r"[^\w]+", "_", text, flags=re.UNICODE).strip("_")
    return value[:limit] if limit else value


def script_tag(script: dict[str, Any]) -> str:
    # Must match comic.assembler.assemble_from_script_data.
    return re.sub(r"[^\w]", "_", script.get("title", "Untitled"))[:20]


def stable_seed(script: dict[str, Any], panel: dict[str, Any], page_index: int) -> int:
    """Resolve a still-generation seed.

    ``scene_tag`` owns continuity: panels that share a tag receive the same
    deterministic seed even when they also carry distinct explicit seeds.
    An explicit panel seed is used only when no scene tag is present.
    """
    scene_tag = panel.get("scene_tag")
    if isinstance(scene_tag, str):
        scene_tag = scene_tag.strip()
    if scene_tag:
        scope = scene_tag
    else:
        explicit = panel.get("seed", -1)
        if isinstance(explicit, int) and explicit >= 0:
            return explicit % 2_147_483_648
        scope = f"page:{page_index}"
    digest = hashlib.sha256(f"{script.get('title', 'Untitled')}:{scope}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") % 2_147_483_648


def resolve_character(script: dict[str, Any], panel: dict[str, Any]) -> dict[str, Any] | None:
    if panel.get("no_character"):
        return None
    characters = script.get("characters")
    if isinstance(characters, dict):
        key = panel.get("character")
        value = characters.get(key)
        return value if isinstance(value, dict) else None
    value = script.get("character")
    return value if isinstance(value, dict) else None


def _sentence(text: Any) -> str:
    value = re.sub(r"\s+", " ", str(text or "")).strip(" ,.;")
    if not value:
        return ""
    return value[0].upper() + value[1:] + ("" if value.endswith((".", "!", "?")) else ".")


# Close-ups of hands/objects should not restate a full-body character, which
# Krea 2 often draws as a second posed figure beside the actual shot.
_IDENTITY_AS_TRAITS_SHOTS = frozenset({
    "close_up", "medium_close", "medium", "full_body", "wide",
    "low_angle", "high_angle", "from_behind", "side_profile",
})


def compile_krea_prompt(
    script: dict[str, Any],
    panel: dict[str, Any],
    page_index: int,
) -> str:
    """Turn an extension panel into a neutral Krea 2 shot brief.

    Lead with camera, the pictured action, then materials/light. Identity is a
    trait list after the action so it does not spawn a second subject. The
    script's ``base_positive`` owns the art direction; the runner must not add
    its own outline, shading, or rendering treatment.
    """
    generation = script.get("generation", {})
    shot = panel.get("shot") or infer_shot_type(
        panel.get("scene", ""),
        panel.get("positive_extra", ""),
        bool(panel.get("no_character")),
    )
    shot_phrase = get_shot_token(shot, 0)
    character = resolve_character(script, panel)

    paragraphs: list[str] = []
    base = _sentence(generation.get("base_positive"))
    if base:
        paragraphs.append(base)

    paragraphs.append(_sentence(f"Camera: {shot_phrase}"))

    scene = _sentence(panel.get("scene"))
    if scene:
        paragraphs.append(scene)

    extra = _sentence(panel.get("positive_extra"))
    if extra:
        paragraphs.append(extra)

    if character is None:
        paragraphs.append("No people are in this picture.")
    elif shot in _IDENTITY_AS_TRAITS_SHOTS:
        activation = str(character.get("activation") or "").strip()
        if activation:
            paragraphs.append(_sentence(f"Visual traits: {activation}"))

    paragraphs.append(
        "No speech balloons, captions, sound effects, panel borders, "
        "comic-page gutters, readable text, logos, or watermarks."
    )
    return "\n\n".join(p for p in paragraphs if p)


def _parse_only_panel_ids(only_panel: str | None, only_panels: str | None) -> set[str] | None:
    """Return the requested panel-id set, or None to generate every panel."""
    if only_panel and only_panels:
        raise ValueError("use either --only-panel or --only-panels, not both")
    raw = only_panel or only_panels
    if not raw:
        return None
    ids = [part for part in raw.replace(",", " ").split() if part]
    if not ids:
        return None
    return set(ids)


def closest_aspect_ratio(width: int, height: int) -> str:
    target = width / max(height, 1)
    return min(ASPECT_RATIOS, key=lambda name: abs(math.log(target / ASPECT_RATIOS[name])))


def resolve_aspect_ratio(panel: dict[str, Any], slot_w: int, slot_h: int) -> str:
    """Honor a supported ``panel.aspect_ratio``; otherwise use the page slot."""
    authored = panel.get("aspect_ratio")
    if authored is None:
        return closest_aspect_ratio(slot_w, slot_h)
    if not isinstance(authored, str):
        raise ValueError(
            f"panel {panel.get('id', '?')}: aspect_ratio must be a supported label "
            f"({', '.join(ASPECT_RATIOS)}), not {authored!r}"
        )
    name = authored.strip()
    if not name:
        return closest_aspect_ratio(slot_w, slot_h)
    if name not in ASPECT_RATIOS:
        raise ValueError(
            f"panel {panel.get('id', '?')}: unsupported aspect_ratio {authored!r}; "
            f"supported values are {', '.join(ASPECT_RATIOS)}"
        )
    return name


def iter_panel_specs(script: dict[str, Any]) -> Iterable[tuple[int, int, dict[str, Any], str]]:
    usable_w = assembler.SCRIPT_PAGE_WIDTH - assembler.SCRIPT_PAGE_MARGIN * 2
    for page_index, page in enumerate(script.get("pages", [])):
        panels = page.get("panels", [])
        slots, _ = assembler.compute_layout(
            page.get("layout", "two_row"),
            usable_w,
            assembler.SCRIPT_PANEL_GAP,
            len(panels),
        )
        for panel_index, panel in enumerate(panels):
            if panel_index >= len(slots):
                raise ValueError(
                    f"page {page_index + 1} layout {page.get('layout')!r} has no slot "
                    f"for panel {panel.get('id', panel_index + 1)!r}"
                )
            _, _, slot_w, slot_h = slots[panel_index]
            yield page_index, panel_index, panel, resolve_aspect_ratio(panel, slot_w, slot_h)


def validate_script(script: dict[str, Any], path: Path) -> list[str]:
    errors: list[str] = []
    if not script.get("title"):
        errors.append("missing title")
    if not isinstance(script.get("pages"), list) or not script.get("pages"):
        errors.append("missing pages")
        return errors

    try:
        resolve_latent_hires(script.get("generation", {}))
    except (TypeError, ValueError) as exc:
        errors.append(f"generation.latent_hires: {exc}")

    seen: set[str] = set()
    try:
        specs = list(iter_panel_specs(script))
    except (KeyError, TypeError, ValueError) as exc:
        errors.append(str(exc))
        specs = []

    for page_index, _, panel, _ in specs:
        panel_id = str(panel.get("id", "")).strip()
        if not panel_id:
            errors.append(f"page {page_index + 1}: panel missing id")
        elif panel_id in seen:
            errors.append(f"duplicate panel id {panel_id!r}")
        if not str(panel.get("scene", "")).strip():
            errors.append(f"panel {panel_id or '?'}: missing scene description")
        if not panel.get("no_character") and resolve_character(script, panel) is None:
            errors.append(f"panel {panel_id or '?'}: character cannot be resolved")
        init_from = str(panel.get("init_from", "")).strip()
        if init_from and init_from not in seen:
            errors.append(
                f"panel {panel_id or '?'}: init_from {init_from!r} must reference an earlier panel"
            )
        if init_from:
            try:
                denoise = float(panel.get("init_denoise", 0.6))
            except (TypeError, ValueError):
                errors.append(f"panel {panel_id or '?'}: init_denoise must be numeric")
            else:
                if not 0.0 < denoise <= 1.0:
                    errors.append(f"panel {panel_id or '?'}: init_denoise must be in (0, 1]")
        seen.add(panel_id)
    return errors


@dataclass
class ComfyClient:
    base_url: str
    timeout: float = 60.0

    def __post_init__(self) -> None:
        self.base_url = self.base_url.rstrip("/")
        self.client_id = str(uuid.uuid4())

    def _request(self, path: str, payload: dict[str, Any] | None = None) -> Any:
        url = f"{self.base_url}{path}"
        data = None
        headers: dict[str, str] = {}
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        request = urllib.request.Request(url, data=data, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                content = response.read()
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"ComfyUI HTTP {exc.code} for {path}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Cannot reach ComfyUI at {self.base_url}: {exc.reason}") from exc
        return json.loads(content) if content else None

    def check_krea(self) -> None:
        stats = self._request("/system_stats")
        info = self._request("/object_info/Krea2ImageNode")
        if not stats or "Krea2ImageNode" not in (info or {}):
            raise RuntimeError("ComfyUI is running but Krea2ImageNode is unavailable")

    def check_local_krea(
        self,
        model: str,
        text_encoder: str,
        vae: str,
        require_latent_hires: bool = False,
    ) -> None:
        self._request("/system_stats")
        required_nodes = [
            "UNETLoader", "CLIPLoader", "VAELoader", "CLIPTextEncode",
            "ConditioningZeroOut", "EmptyLatentImage", "LoadImage", "ImageScale",
            "VAEEncode", "KSampler", "VAEDecode", "SaveImage",
        ]
        if require_latent_hires:
            required_nodes.append("LatentUpscaleBy")
        for node in required_nodes:
            info = self._request(f"/object_info/{node}") or {}
            if node not in info:
                raise RuntimeError(f"Required local ComfyUI node {node} is unavailable")
        inventories = {
            "diffusion_models": model,
            "text_encoders": text_encoder,
            "vae": vae,
        }
        for kind, filename in inventories.items():
            available = self._request(f"/models/{kind}") or []
            if filename not in available:
                raise RuntimeError(f"Required local model {filename!r} is missing from {kind}")

    def queue(self, workflow: dict[str, Any]) -> str:
        response = self._request(
            "/prompt",
            {"prompt": workflow, "client_id": self.client_id},
        )
        prompt_id = (response or {}).get("prompt_id")
        if not prompt_id:
            raise RuntimeError(f"ComfyUI did not return a prompt_id: {response!r}")
        return str(prompt_id)

    def history(self, prompt_id: str) -> dict[str, Any] | None:
        response = self._request(f"/history/{urllib.parse.quote(prompt_id)}") or {}
        value = response.get(prompt_id)
        return value if isinstance(value, dict) else None

    def wait_for_image(self, prompt_id: str, poll_seconds: float) -> dict[str, str]:
        while True:
            item = self.history(prompt_id)
            if item:
                status = item.get("status", {})
                if status.get("status_str") == "error":
                    messages = status.get("messages") or []
                    raise RuntimeError(f"ComfyUI job {prompt_id} failed: {messages!r}")
                outputs = item.get("outputs", {})
                for output in outputs.values():
                    images = output.get("images", []) if isinstance(output, dict) else []
                    if images:
                        image = images[0]
                        return {
                            "filename": str(image["filename"]),
                            "subfolder": str(image.get("subfolder", "")),
                            "type": str(image.get("type", "output")),
                        }
                if status.get("completed"):
                    raise RuntimeError(f"ComfyUI job {prompt_id} completed without an image")
            time.sleep(poll_seconds)

    def download_image(self, image: dict[str, str], destination: Path) -> None:
        query = urllib.parse.urlencode(image)
        request = urllib.request.Request(f"{self.base_url}/view?{query}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            content = response.read()
        temporary = destination.with_suffix(destination.suffix + ".part")
        temporary.write_bytes(content)
        temporary.replace(destination)

    def upload_image(self, source: Path, subfolder: str) -> str:
        """Upload an init image to ComfyUI and return its LoadImage key."""
        boundary = f"----sdcomicext{uuid.uuid4().hex}"
        body = bytearray()

        def field(name: str, value: str) -> None:
            body.extend(f"--{boundary}\r\n".encode())
            body.extend(f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode())
            body.extend(value.encode())
            body.extend(b"\r\n")

        body.extend(f"--{boundary}\r\n".encode())
        disposition = (
            f'Content-Disposition: form-data; name="image"; '
            f'filename="{source.name}"\r\n'
        )
        body.extend(disposition.encode())
        body.extend(b"Content-Type: image/png\r\n\r\n")
        body.extend(source.read_bytes())
        body.extend(b"\r\n")
        field("type", "input")
        field("subfolder", subfolder)
        field("overwrite", "true")
        body.extend(f"--{boundary}--\r\n".encode())

        request = urllib.request.Request(
            f"{self.base_url}/upload/image",
            data=bytes(body),
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                result = json.loads(response.read())
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"ComfyUI init upload failed: {detail}") from exc
        name = str(result.get("name", "")).strip()
        if not name:
            raise RuntimeError(f"ComfyUI init upload returned no filename: {result!r}")
        """
        returned_subfolder = str(result.get("subfolder", "")).strip("/\")
        """
        returned_subfolder = str(result.get("subfolder", "")).strip("/").strip(chr(92))
        return f"{returned_subfolder}/{name}" if returned_subfolder else name


def workflow_for(
    prompt: str,
    model: str,
    aspect_ratio: str,
    creativity: str,
    seed: int,
    filename_prefix: str,
) -> dict[str, Any]:
    return {
        "1": {
            "class_type": "Krea2ImageNode",
            "inputs": {
                "prompt": prompt,
                # ComfyUI v3 dynamic-combo inputs are flat in API prompt
                # JSON. The execution wrapper reconstructs this as the
                # nested model dict received by Krea2ImageNode.execute.
                "model": model,
                "model.aspect_ratio": aspect_ratio,
                "model.resolution": "1K",
                "model.creativity": creativity,
                "seed": seed,
            },
        },
        "2": {
            "class_type": "SaveImage",
            "inputs": {
                "filename_prefix": filename_prefix,
                "images": ["1", 0],
            },
        },
    }


def local_workflow_for(
    prompt: str,
    aspect_ratio: str,
    seed: int,
    filename_prefix: str,
    model: str = LOCAL_MODEL_DEFAULT,
    text_encoder: str = LOCAL_TEXT_ENCODER_DEFAULT,
    vae: str = LOCAL_VAE_DEFAULT,
    init_image: str | None = None,
    denoise: float = 1.0,
    latent_hires: LatentHiresSettings | dict[str, Any] | bool | float | None = None,
    *,
    steps: int = LOCAL_STEPS_DEFAULT,
    cfg: float = LOCAL_CFG_DEFAULT,
    sampler_name: str = LOCAL_SAMPLER_DEFAULT,
    scheduler: str = LOCAL_SCHEDULER_DEFAULT,
    weight_dtype: str = "default",
    clip_device: str = "default",
) -> dict[str, Any]:
    """Native Krea 2 Turbo graph matching Comfy's official 8-step recipe."""
    if isinstance(steps, bool) or not isinstance(steps, int) or steps <= 0:
        raise ValueError("steps must be a positive integer")
    if (
        isinstance(cfg, bool)
        or not isinstance(cfg, (int, float))
        or not math.isfinite(float(cfg))
        or cfg < 0
    ):
        raise ValueError("cfg must be a finite nonnegative number")
    if not isinstance(sampler_name, str) or not sampler_name.strip():
        raise ValueError("sampler_name must be nonempty text")
    if not isinstance(scheduler, str) or not scheduler.strip():
        raise ValueError("scheduler must be nonempty text")
    if weight_dtype not in {
        "default", "fp8_e4m3fn", "fp8_e4m3fn_fast", "fp8_e5m2"
    }:
        raise ValueError("unsupported weight_dtype")
    if clip_device not in {"default", "cpu"}:
        raise ValueError("clip_device must be 'default' or 'cpu'")
    width, height = LOCAL_DIMENSIONS[aspect_ratio]
    hires = (
        LatentHiresSettings()
        if latent_hires is None
        else parse_latent_hires(latent_hires)
    )
    workflow: dict[str, Any] = {
        "1": {
            "class_type": "UNETLoader",
            "inputs": {"unet_name": model, "weight_dtype": weight_dtype},
        },
        "2": {
            "class_type": "CLIPLoader",
            "inputs": {
                "clip_name": text_encoder,
                "type": "krea2",
                "device": clip_device,
            },
        },
        "3": {
            "class_type": "VAELoader",
            "inputs": {"vae_name": vae},
        },
        "4": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": prompt, "clip": ["2", 0]},
        },
        "5": {
            "class_type": "ConditioningZeroOut",
            "inputs": {"conditioning": ["4", 0]},
        },
        "7": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["1", 0],
                "positive": ["4", 0],
                "negative": ["5", 0],
                "latent_image": ["6", 0],
                "seed": seed,
                "steps": steps,
                "cfg": cfg,
                "sampler_name": sampler_name,
                "scheduler": scheduler,
                "denoise": denoise,
            },
        },
        "8": {
            "class_type": "VAEDecode",
            "inputs": {"samples": ["7", 0], "vae": ["3", 0]},
        },
        "9": {
            "class_type": "SaveImage",
            "inputs": {"filename_prefix": filename_prefix, "images": ["8", 0]},
        },
    }
    if init_image:
        workflow["6"] = {
            "class_type": "LoadImage",
            "inputs": {"image": init_image},
        }
        workflow["10"] = {
            "class_type": "ImageScale",
            "inputs": {
                "image": ["6", 0],
                "upscale_method": "lanczos",
                "width": width,
                "height": height,
                "crop": "center",
            },
        }
        workflow["11"] = {
            "class_type": "VAEEncode",
            "inputs": {"pixels": ["10", 0], "vae": ["3", 0]},
        }
        workflow["7"]["inputs"]["latent_image"] = ["11", 0]
    else:
        workflow["6"] = {
            "class_type": "EmptyLatentImage",
            "inputs": {"width": width, "height": height, "batch_size": 1},
        }
    output_samples = ["7", 0]
    if hires.enabled:
        workflow["12"] = {
            "class_type": "LatentUpscaleBy",
            "inputs": {
                "samples": ["7", 0],
                "upscale_method": "bislerp",
                "scale_by": hires.scale,
            },
        }
        workflow["13"] = {
            "class_type": "KSampler",
            "inputs": {
                "model": ["1", 0],
                "positive": ["4", 0],
                "negative": ["5", 0],
                "latent_image": ["12", 0],
                "seed": seed,
                "steps": steps,
                "cfg": cfg,
                "sampler_name": sampler_name,
                "scheduler": scheduler,
                "denoise": hires.denoise,
            },
        }
        output_samples = ["13", 0]
    workflow["8"]["inputs"]["samples"] = output_samples
    return workflow


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8-sig") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return value


def update_status(path: Path, **updates: Any) -> None:
    current: dict[str, Any] = {}
    if path.is_file():
        try:
            current = load_json(path)
        except (OSError, ValueError, json.JSONDecodeError):
            current = {}
    current.update(updates)
    current["updated_at"] = utc_now()
    write_json(path, current)


def assemble(script: dict[str, Any], panel_dir: Path, comic_dir: Path) -> list[str]:
    pages = assembler.assemble_from_script_data(
        script,
        [str(panel_dir)],
        str(comic_dir),
    )
    if len(pages) != len(script.get("pages", [])):
        raise RuntimeError(
            f"assembly produced {len(pages)} pages; expected {len(script.get('pages', []))}"
        )
    return pages


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--script-dir",
        type=Path,
        default=ROOT / "_local" / "comic_scripts_literal",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=ROOT / "_local" / "assembled" / "krea2",
    )
    parser.add_argument("--comfy-url", default="http://127.0.0.1:8188")
    parser.add_argument(
        "--backend", choices=("local", "cloud"), default="local",
        help="Use installed model weights (default) or the authenticated Comfy partner API",
    )
    parser.add_argument("--model", choices=KREA_MODELS, default="Krea 2 Medium Turbo")
    parser.add_argument("--creativity", choices=VALID_CREATIVITY, default="low")
    parser.add_argument("--local-model", default=LOCAL_MODEL_DEFAULT)
    parser.add_argument("--local-text-encoder", default=LOCAL_TEXT_ENCODER_DEFAULT)
    parser.add_argument("--local-vae", default=LOCAL_VAE_DEFAULT)
    parser.add_argument("--local-steps", type=int, default=LOCAL_STEPS_DEFAULT)
    parser.add_argument("--local-cfg", type=float, default=LOCAL_CFG_DEFAULT)
    parser.add_argument("--local-sampler", default=LOCAL_SAMPLER_DEFAULT)
    parser.add_argument("--local-scheduler", default=LOCAL_SCHEDULER_DEFAULT)
    parser.add_argument(
        "--local-weight-dtype",
        choices=("default", "fp8_e4m3fn", "fp8_e4m3fn_fast", "fp8_e5m2"),
        default="default",
    )
    parser.add_argument("--local-clip-device", choices=("default", "cpu"), default="default")
    parser.add_argument("--only-script", help="Generate only this JSON filename or stem")
    parser.add_argument("--only-panel", help="Generate only this panel id (testing/debugging)")
    parser.add_argument(
        "--only-panels",
        help="Comma or space-separated panel ids to generate; other panels are skipped",
    )
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--poll-seconds", type=float, default=3.0)
    parser.add_argument(
        "--pause-seconds",
        type=float,
        default=0.0,
        help="Wait this many seconds after each successful generation for thermal cooldown",
    )
    parser.add_argument("--dry-run", action="store_true", help="Validate and write prompts without billing")
    parser.add_argument("--force", action="store_true", help="Regenerate existing panel images")
    args = parser.parse_args()
    if args.pause_seconds < 0:
        parser.error("--pause-seconds must be >= 0")
    return args


def select_scripts(script_dir: Path, only_script: str | None) -> list[Path]:
    # Intentionally restricted to JSON.  Notes such as REJECTED.md/.txt are
    # neither opened nor interpreted by this runner.
    paths = sorted(path for path in script_dir.glob("*.json") if path.is_file())
    if only_script:
        wanted = only_script.casefold()
        paths = [p for p in paths if p.name.casefold() == wanted or p.stem.casefold() == wanted]
    if not paths:
        raise RuntimeError(f"No matching JSON comic scripts found in {script_dir}")
    return paths


def main() -> int:
    args = parse_args()
    script_paths = select_scripts(args.script_dir.resolve(), args.only_script)
    output_root = args.output_root.resolve()
    status_path = output_root / "status.json"

    loaded: list[tuple[Path, dict[str, Any], list[tuple[int, int, dict[str, Any], str]]]] = []
    validation_errors: list[str] = []
    for path in script_paths:
        script = load_json(path)
        errors = validate_script(script, path)
        validation_errors.extend(f"{path.name}: {error}" for error in errors)
        loaded.append((path, script, list(iter_panel_specs(script))))
    if validation_errors:
        raise RuntimeError("Script validation failed:\n" + "\n".join(validation_errors))

    latent_hires_by_script = {
        path: resolve_latent_hires(script.get("generation", {}))
        for path, script, _ in loaded
    }
    if args.backend == "cloud" and any(
        setting.enabled for setting in latent_hires_by_script.values()
    ):
        raise RuntimeError(
            "generation.latent_hires is supported by the local ComfyUI Krea2 backend only"
        )

    all_specs = [spec for _, _, specs in loaded for spec in specs]
    selected_ids = _parse_only_panel_ids(args.only_panel, args.only_panels)
    if selected_ids is not None:
        all_specs = [spec for spec in all_specs if spec[2].get("id") in selected_ids]
        if not all_specs:
            raise RuntimeError(
                f"None of the requested panel ids exist in the selected scripts: "
                f"{', '.join(sorted(selected_ids))}"
            )
    estimated_cost = len(all_specs) * KREA_RATES[args.model] if args.backend == "cloud" else 0.0
    selected_model = args.model if args.backend == "cloud" else args.local_model
    print(
        f"Validated {len(loaded)} scripts, {len(all_specs)} selected panels; "
        f"backend={args.backend}, model={selected_model}, estimated charge ${estimated_cost:.2f}.",
        flush=True,
    )

    client = ComfyClient(args.comfy_url)
    if not args.dry_run:
        if args.backend == "cloud":
            client.check_krea()
        else:
            client.check_local_krea(
                args.local_model,
                args.local_text_encoder,
                args.local_vae,
                require_latent_hires=any(
                    setting.enabled for setting in latent_hires_by_script.values()
                ),
            )

    update_status(
        status_path,
        state="validating" if args.dry_run else "running",
        backend=args.backend,
        model=selected_model,
        creativity=args.creativity,
        local_sampling={
            "steps": args.local_steps,
            "cfg": args.local_cfg,
            "sampler_name": args.local_sampler,
            "scheduler": args.local_scheduler,
            "weight_dtype": args.local_weight_dtype,
            "clip_device": args.local_clip_device,
        },
        latent_hires={
            path.name: setting.as_dict()
            for path, setting in latent_hires_by_script.items()
        },
        total_scripts=len(loaded),
        total_panels=len(all_specs),
        estimated_cost_usd=round(estimated_cost, 4),
        started_at=utc_now(),
    )

    completed_total = 0
    failed: list[str] = []
    for script_number, (path, script, specs) in enumerate(loaded, start=1):
        selected_specs = [
            spec for spec in specs
            if selected_ids is None or spec[2].get("id") in selected_ids
        ]
        if not selected_specs:
            continue
        stem = path.stem
        panel_dir = output_root / "panels" / stem
        comic_dir = output_root / "comics" / stem
        latent_hires = latent_hires_by_script[path]
        prompt_records: list[dict[str, Any]] = []
        tag = script_tag(script)
        destination_by_id = {
            str(item[2]["id"]): panel_dir / f"{tag}_{item[2]['id']}.png"
            for item in specs
        }
        upload_cache: dict[Path, str] = {}

        for panel_number, (page_index, panel_index, panel, aspect_ratio) in enumerate(
            selected_specs, start=1
        ):
            panel_id = str(panel["id"])
            prompt = compile_krea_prompt(script, panel, page_index)
            seed = stable_seed(script, panel, page_index)
            destination = panel_dir / f"{tag}_{panel_id}.png"
            # Versions before the exact assembler-tag compatibility fix
            # collapsed punctuation runs. Migrate those files in place so a
            # resumed batch never pays to regenerate an already-finished panel.
            legacy_tag = slug(script.get("title", "Untitled"), 20)
            legacy_destination = panel_dir / f"{legacy_tag}_{panel_id}.png"
            if (
                legacy_destination != destination
                and legacy_destination.is_file()
                and not destination.exists()
            ):
                legacy_destination.replace(destination)
            record = {
                "script": path.name,
                "page": page_index + 1,
                "panel_index": panel_index + 1,
                "panel_id": panel_id,
                "aspect_ratio": aspect_ratio,
                "seed": seed,
                "prompt": prompt,
                "output": str(destination),
                "latent_hires": latent_hires.as_dict(),
            }
            init_from = str(panel.get("init_from", "")).strip()
            if init_from:
                record["init_from"] = init_from
                record["init_denoise"] = float(panel.get("init_denoise", 0.6))
            prompt_records.append(record)
            write_json(panel_dir / "prompts.json", prompt_records)

            update_status(
                status_path,
                state="dry_run" if args.dry_run else "running",
                current_script=path.name,
                current_script_number=script_number,
                current_panel=panel_id,
                current_panel_number=panel_number,
                current_script_panels=len(selected_specs),
                completed_panels=completed_total,
            )

            if args.dry_run:
                print(f"DRY {path.name} {panel_id} {aspect_ratio} seed={seed}", flush=True)
                completed_total += 1
                continue
            if destination.is_file() and destination.stat().st_size > 0 and not args.force:
                print(f"SKIP {path.name} {panel_id}: already exists", flush=True)
                completed_total += 1
                continue

            last_error: Exception | None = None
            for attempt in range(1, max(1, args.retries) + 1):
                try:
                    hires_label = (
                        "off"
                        if not latent_hires.enabled
                        else f"{latent_hires.scale:g}x/{latent_hires.denoise:g}"
                    )
                    print(
                        f"GEN  {path.name} {panel_id} ({panel_number}/{len(selected_specs)}) "
                        f"aspect={aspect_ratio} seed={seed} hires={hires_label} "
                        f"attempt={attempt}",
                        flush=True,
                    )
                    prefix = f"krea2_comics/{stem}/{tag}_{panel_id}"
                    if args.backend == "cloud":
                        if init_from:
                            raise RuntimeError(
                                "init_from is supported by the local ComfyUI Krea2 backend only"
                            )
                        workflow = workflow_for(
                            prompt=prompt,
                            model=args.model,
                            aspect_ratio=aspect_ratio,
                            creativity=args.creativity,
                            seed=seed,
                            filename_prefix=prefix,
                        )
                    else:
                        init_image = None
                        denoise = 1.0
                        if init_from:
                            init_source = destination_by_id[init_from]
                            if not init_source.is_file() or init_source.stat().st_size == 0:
                                raise RuntimeError(
                                    f"init_from source {init_from!r} is missing at {init_source}"
                                )
                            cache_key = init_source.resolve()
                            init_image = upload_cache.get(cache_key)
                            if init_image is None:
                                init_image = client.upload_image(
                                    init_source,
                                    f"sd_comic_ext/{stem}",
                                )
                                upload_cache[cache_key] = init_image
                            denoise = float(panel.get("init_denoise", 0.6))
                        workflow = local_workflow_for(
                            prompt=prompt,
                            aspect_ratio=aspect_ratio,
                            seed=seed,
                            filename_prefix=prefix,
                            model=args.local_model,
                            text_encoder=args.local_text_encoder,
                            vae=args.local_vae,
                            init_image=init_image,
                            denoise=denoise,
                            latent_hires=latent_hires,
                            steps=args.local_steps,
                            cfg=args.local_cfg,
                            sampler_name=args.local_sampler,
                            scheduler=args.local_scheduler,
                            weight_dtype=args.local_weight_dtype,
                            clip_device=args.local_clip_device,
                        )
                    prompt_id = client.queue(workflow)
                    image = client.wait_for_image(prompt_id, args.poll_seconds)
                    client.download_image(image, destination)
                    record["prompt_id"] = prompt_id
                    record["comfy_output"] = image
                    record["completed_at"] = utc_now()
                    write_json(panel_dir / "prompts.json", prompt_records)
                    completed_total += 1
                    print(f"OK   {destination}", flush=True)
                    last_error = None
                    if args.pause_seconds > 0:
                        print(f"PAUSE {args.pause_seconds:g}s for thermals", flush=True)
                        time.sleep(args.pause_seconds)
                    break
                except (OSError, RuntimeError, ValueError) as exc:
                    last_error = exc
                    print(f"WARN {path.name} {panel_id}: {exc}", file=sys.stderr, flush=True)
                    if attempt < max(1, args.retries):
                        time.sleep(min(30, 5 * attempt))
            if last_error is not None:
                failed.append(f"{path.name}:{panel_id}: {last_error}")
                update_status(status_path, state="error", errors=failed)
                raise RuntimeError(failed[-1])

            update_status(status_path, completed_panels=completed_total)

        have_all_panels = all(
            dest.is_file() and dest.stat().st_size > 0
            for dest in destination_by_id.values()
        )
        if not args.dry_run and have_all_panels:
            print(f"ASSEMBLE {path.name}", flush=True)
            pages = assemble(script, panel_dir, comic_dir)
            print(f"ASSEMBLED {len(pages)} pages in {comic_dir}", flush=True)

    final_state = "dry_run_complete" if args.dry_run else "complete"
    update_status(
        status_path,
        state=final_state,
        completed_panels=completed_total,
        completed_at=utc_now(),
        errors=failed,
    )
    print(f"DONE state={final_state} panels={completed_total}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Interrupted; rerun the same command to resume.", file=sys.stderr)
        raise SystemExit(130)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
