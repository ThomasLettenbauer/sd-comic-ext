from __future__ import annotations

import math
import os
from typing import Any, Mapping

from .comfy_krea import (
    LOCAL_DIMENSIONS,
    LOCAL_MODEL_DEFAULT,
    LOCAL_TEXT_ENCODER_DEFAULT,
    LOCAL_VAE_DEFAULT,
    ComfyKreaAdapter,
    _local_sampling,
)


KREA2EDIT_LORA_DEFAULT = "Krea2/krea2_identity_edit_v1_2_r64.safetensors"
KREA2EDIT_REF_BOOST_DEFAULT = 4.0
KREA2EDIT_REF_BOOST_A_DEFAULT = 1.0
KREA2EDIT_GROUNDING_PX_DEFAULT = 768
KREA2EDIT_FIT_MODES = ("fit", "crop (legacy)")


def _finite_nonnegative(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field} must be a finite nonnegative number")
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{field} must be a finite nonnegative number")
    return number


def _edit_workflow(
    *,
    prompt: str,
    aspect_ratio: str,
    seed: int,
    filename_prefix: str,
    model: str,
    text_encoder: str,
    vae: str,
    init_image: str,
    init_image_b: str | None,
    denoise: float,
    sampling: Mapping[str, Any],
    lora_name: str,
    lora_strength: float,
    ref_boost: float,
    ref_boost_a: float,
    grounding_px: int,
    fit_mode: str,
) -> dict[str, Any]:
    if aspect_ratio not in LOCAL_DIMENSIONS:
        raise ValueError(f"unsupported aspect ratio {aspect_ratio!r}")
    if not init_image:
        raise ValueError("Krea2Edit requires init_image_key")
    if not lora_name.strip():
        raise ValueError("lora_name must be nonempty text")
    lora_name = lora_name.replace("/", os.sep)
    if fit_mode not in KREA2EDIT_FIT_MODES:
        raise ValueError(f"unsupported fit_mode {fit_mode!r}")
    if isinstance(grounding_px, bool) or not isinstance(grounding_px, int) or grounding_px < 0:
        raise ValueError("grounding_px must be a nonnegative integer")
    width, height = LOCAL_DIMENSIONS[aspect_ratio]
    workflow: dict[str, Any] = {
        "1": {"class_type": "UNETLoader", "inputs": {
            "unet_name": model, "weight_dtype": sampling["weight_dtype"],
        }},
        "2": {"class_type": "CLIPLoader", "inputs": {
            "clip_name": text_encoder, "type": "krea2", "device": sampling["clip_device"],
        }},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": vae}},
        "4": {"class_type": "LoraLoaderModelOnly", "inputs": {
            "model": ["1", 0], "lora_name": lora_name, "strength_model": lora_strength,
        }},
        "5": {"class_type": "LoadImage", "inputs": {"image": init_image}},
        "6": {"class_type": "VAEEncode", "inputs": {"pixels": ["5", 0], "vae": ["3", 0]}},
        "7": {"class_type": "EmptySD3LatentImage", "inputs": {
            "width": width, "height": height, "batch_size": 1,
        }},
        "8": {"class_type": "Krea2EditModelPatch", "inputs": {
            "model": ["4", 0], "source_latent": ["6", 0],
            "ref_boost": ref_boost, "ref_boost_a": ref_boost_a, "fit_mode": fit_mode,
            "vae": ["3", 0], "source_image": ["5", 0], "target_latent": ["7", 0],
        }},
        "9": {"class_type": "Krea2EditGroundedEncode", "inputs": {
            "clip": ["2", 0], "prompt": prompt, "image": ["5", 0],
            "grounding_px": grounding_px, "system_prompt": "",
        }},
        "10": {"class_type": "Krea2EditGroundedEncode", "inputs": {
            "clip": ["2", 0], "prompt": "", "image": ["5", 0],
            "grounding_px": grounding_px, "system_prompt": "",
        }},
        "11": {"class_type": "KSampler", "inputs": {
            "model": ["8", 0], "positive": ["9", 0], "negative": ["10", 0],
            "latent_image": ["7", 0], "seed": seed,
            "steps": sampling["steps"], "cfg": sampling["cfg"],
            "sampler_name": sampling["sampler_name"],
            "scheduler": sampling["scheduler"], "denoise": denoise,
        }},
        "12": {"class_type": "VAEDecode", "inputs": {"samples": ["11", 0], "vae": ["3", 0]}},
        "13": {"class_type": "SaveImage", "inputs": {
            "filename_prefix": filename_prefix, "images": ["12", 0],
        }},
    }
    if init_image_b:
        workflow["14"] = {"class_type": "LoadImage", "inputs": {"image": init_image_b}}
        workflow["15"] = {"class_type": "VAEEncode", "inputs": {
            "pixels": ["14", 0], "vae": ["3", 0],
        }}
        workflow["8"]["inputs"]["source_latent_b"] = ["15", 0]
        workflow["8"]["inputs"]["source_image_b"] = ["14", 0]
        workflow["9"]["inputs"]["image_b"] = ["14", 0]
        workflow["10"]["inputs"]["image_b"] = ["14", 0]
    return workflow


class ComfyKrea2EditAdapter(ComfyKreaAdapter):
    name = "comfy_krea2edit"
    version = "1"
    requires_source_image = True

    def capabilities(self) -> set[str]:
        return {
            "generate_panel", "generate_variant", "regenerate_panel",
            "img2img", "identity_edit",
        }

    def compile_workflow(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        mode = str(payload.get("mode", "local"))
        if mode != "local":
            raise ValueError("Krea2Edit is local-only; cloud Krea remains on adapter comfy_krea")
        prompt = str(payload.get("compiled_prompt", "")).strip()
        if not prompt:
            raise ValueError("compiled_prompt is required")
        init_image = str(payload.get("init_image_key") or "").strip()
        if not init_image:
            raise ValueError("Krea2Edit requires a source image (init_image_key)")
        sampling = _local_sampling(payload)
        return _edit_workflow(
            prompt=prompt,
            aspect_ratio=str(payload.get("aspect_ratio", "1:1")),
            seed=int(payload.get("seed", 0)) % 2_147_483_648,
            filename_prefix=str(payload.get("filename_prefix", f"comic_agent/{payload.get('job_id', 'panel')}")),
            model=str(payload.get("model", LOCAL_MODEL_DEFAULT)),
            text_encoder=str(payload.get("text_encoder", LOCAL_TEXT_ENCODER_DEFAULT)),
            vae=str(payload.get("vae", LOCAL_VAE_DEFAULT)),
            init_image=init_image,
            init_image_b=str(payload.get("init_image_b_key") or "").strip() or None,
            denoise=float(payload.get("denoise", 1.0)),
            sampling=sampling,
            lora_name=str(payload.get("lora_name", KREA2EDIT_LORA_DEFAULT)),
            lora_strength=_finite_nonnegative(payload.get("lora_strength", 1.0), "lora_strength"),
            ref_boost=_finite_nonnegative(payload.get("ref_boost", KREA2EDIT_REF_BOOST_DEFAULT), "ref_boost"),
            ref_boost_a=_finite_nonnegative(
                payload.get("ref_boost_a", KREA2EDIT_REF_BOOST_A_DEFAULT), "ref_boost_a"
            ),
            grounding_px=int(payload.get("grounding_px", KREA2EDIT_GROUNDING_PX_DEFAULT)),
            fit_mode=str(payload.get("fit_mode", "fit")),
        )
