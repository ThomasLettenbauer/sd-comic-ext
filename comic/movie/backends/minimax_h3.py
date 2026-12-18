"""Pure ComfyUI workflow generation for MiniMax H3 image-to-video.

The silent graph mirrors the graph proven by
``scripts/comfy_minimax_h3_ambient_loops.py``.  Native audio is an opt-in
extension of that graph matching ``scripts/comfy_minimax_h3_native_audio_pilot.py``.
A second opt-in branch splits the sampled AV latent, runs the installed 3D
neural latent upscaler, and decodes the enlarged video — there is no second
sample/refine pass, which is the slow part.  This module only constructs
dictionaries: it does not upload files, contact ComfyUI, read paths, or
choose panel/story-specific prompts.
"""

from __future__ import annotations

from collections.abc import Mapping
import math
from typing import Any

from ..seeds import MAX_VIDEO_SEED


DEFAULT_MODEL_CONFIG: dict[str, str] = {
    "unet_name": "minimax_h3_fl2va_pruned_int8_convrot.safetensors",
    "clip_name": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
    "video_vae_name": "minimax_h3_video_vae_fp16.safetensors",
    "audio_vae_name": "minimax_h3_audio_vae_fp32.safetensors",
}
"""Default model filenames used by the validated MiniMax H3 prototypes."""

DEFAULT_SAMPLING_CONFIG: dict[str, Any] = {
    "steps": 12,
    "sampler_name": "res_multistep",
    "scheduler": "simple",
    "weight_dtype": "default",
    "clip_device": "default",
    "lora_name": None,
    "lora_strength": 1.0,
}
"""Stable sampling defaults for the native, non-distilled H3 workflow.

Four- and eight-step accelerators are intentionally opt-in. A Turbo LoRA can
be selected with ``lora_name``; PDD adapters are not ordinary LoRAs and require
their dedicated loader/scheduler nodes, so they are not accepted here.
"""

DEFAULT_UPSCALE_CONFIG: dict[str, Any] = {
    "enabled": False,
    "model_name": "minimax_h3_latent_upscaler_3d_fp16.safetensors",
    "scale": 2.0,
    "align": 32,
    "enable_temporal_chunking": True,
    "force_unload": True,
    "device": "cuda",
    "precision": "fp16",
}
"""Decode-only 2x latent upscale using the installed H3 3D neural upscaler.

Sampling stays at the working canvas.  The upscaler enlarges the video half
of the nested AV latent; audio is left at its native temporal size.  A second
diffusion pass is deliberately not part of this recipe.
"""

UPSCALE_SCALE_MIN = 1.0
UPSCALE_SCALE_MAX = 4.0
_UPSCALE_DEVICES = frozenset({"cuda", "rocm", "cpu"})
_UPSCALE_PRECISIONS = frozenset({"fp32", "fp16", "bf16"})

FRAMES = 124
FPS = 24.0
DEFAULT_DURATION_S = 5.0
# MiniMax H3's temporal latent grid is 17k + 5: 5, 22, 39, ..., 124, ... .
# The proven prototype requests 124 frames for a nominal five-second clip at
# 24 fps (120 requested frames), so duration-derived lengths must snap upward
# to this grid rather than truncate or round to an arbitrary frame count.
FRAME_ALIGNMENT = 17
FRAME_OFFSET = 5
MIN_FRAME_COUNT = 5
MAX_FRAME_COUNT = 3600
STEPS = int(DEFAULT_SAMPLING_CONFIG["steps"])
SAMPLER_NAME = str(DEFAULT_SAMPLING_CONFIG["sampler_name"])
SCHEDULER = str(DEFAULT_SAMPLING_CONFIG["scheduler"])
AUDIO_SHIFT_VIDEO = 12.0
AUDIO_SHIFT_AUDIO = 3.0

_MODEL_ALIASES: dict[str, tuple[str, ...]] = {
    "unet_name": ("unet_name", "unet", "model"),
    "clip_name": ("clip_name", "text_encoder", "clip"),
    "video_vae_name": (
        "video_vae_name",
        "video_vae",
        "vae_name",
        "vae",
    ),
    "audio_vae_name": ("audio_vae_name", "audio_vae"),
}


def _require_nonempty_text(value: Any, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    if not value.strip():
        raise ValueError(f"{name} must not be empty or whitespace")
    return value


def _require_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a boolean")
    return value


def _require_dimension(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be a positive integer")
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _require_seed(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError("seed must be an integer")
    if not 0 <= value <= MAX_VIDEO_SEED:
        raise ValueError(f"seed must be between 0 and {MAX_VIDEO_SEED} (inclusive)")
    return value


def _require_fps(value: Any) -> int | float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("fps must be a finite positive number")
    try:
        fps = float(value)
    except OverflowError as exc:
        raise ValueError("fps must be finite") from exc
    if not math.isfinite(fps):
        raise ValueError("fps must be finite")
    if fps < 1:
        raise ValueError("fps must be at least 1")
    return value


def _require_duration(value: Any) -> int | float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("duration_s must be a finite positive number")
    try:
        duration = float(value)
    except OverflowError as exc:
        raise ValueError("duration_s must be finite") from exc
    if not math.isfinite(duration):
        raise ValueError("duration_s must be finite")
    if duration <= 0:
        raise ValueError("duration_s must be greater than 0")
    return value


def frame_count_for_duration(
    duration_s: int | float,
    fps: int | float = FPS,
) -> int:
    """Return the deterministic MiniMax H3 frame count for a timed clip.

    The requested number of frames is rounded upward from ``duration_s * fps``
    so the generated clip is never shorter than requested, then snapped
    upward to MiniMax H3's ``17k + 5`` temporal grid.  Thus the default
    five-second, 24-fps request (120 frames) remains the proven 124-frame
    workflow.  ComfyUI exposes lengths from 5 through 3600 on this grid.
    """

    duration_s = _require_duration(duration_s)
    fps = _require_fps(fps)
    requested = float(duration_s) * float(fps)
    if not math.isfinite(requested):
        raise ValueError("duration_s * fps must be finite")

    requested_frames = max(MIN_FRAME_COUNT, math.ceil(requested))
    remainder = requested_frames % FRAME_ALIGNMENT
    aligned = requested_frames + (FRAME_OFFSET - remainder) % FRAME_ALIGNMENT
    if aligned < MIN_FRAME_COUNT:
        aligned += FRAME_ALIGNMENT
    if aligned > MAX_FRAME_COUNT:
        raise ValueError(
            "duration_s * fps produces an aligned frame count of "
            f"{aligned}, outside the supported range {MIN_FRAME_COUNT}.."
            f"{MAX_FRAME_COUNT}"
        )
    return aligned


# Descriptive alias for callers that name this operation as computation.
compute_frame_count = frame_count_for_duration


def _resolve_models(model_config: Mapping[str, Any] | None) -> dict[str, str]:
    """Resolve model filenames without mutating the caller's configuration."""

    if model_config is None:
        supplied: Mapping[str, Any] = {}
    elif isinstance(model_config, Mapping):
        supplied = model_config
    else:
        raise TypeError("model_config must be a mapping or None")

    resolved: dict[str, str] = {}
    for canonical_name, aliases in _MODEL_ALIASES.items():
        selected = [key for key in aliases if key in supplied and supplied[key] is not None]
        if not selected:
            value: Any = DEFAULT_MODEL_CONFIG[canonical_name]
        else:
            value = supplied[selected[0]]
            # Multiple spellings are accepted for convenience, but conflicting
            # values are almost certainly a configuration mistake.
            if any(supplied[key] != value for key in selected[1:]):
                names = ", ".join(selected)
                raise ValueError(f"model_config has conflicting values for {names}")
        resolved[canonical_name] = _require_nonempty_text(value, f"model_config[{canonical_name!r}]")
    return resolved


def resolve_sampling_config(
    sampling_config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return validated H3 sampling settings without mutating the caller.

    This config is runtime-only and is included in renderer fingerprints. It
    supports standard ComfyUI ``LoraLoaderModelOnly`` accelerators; dedicated
    PDD/SLA/custom-sampler integrations must use their own workflow builder.
    """

    if sampling_config is None:
        supplied: Mapping[str, Any] = {}
    elif isinstance(sampling_config, Mapping):
        supplied = sampling_config
    else:
        raise TypeError("sampling_config must be a mapping or None")

    unknown = sorted(set(supplied) - set(DEFAULT_SAMPLING_CONFIG))
    if unknown:
        rendered = ", ".join(repr(name) for name in unknown)
        raise ValueError(f"sampling_config contains unsupported field(s): {rendered}")

    resolved = {**DEFAULT_SAMPLING_CONFIG, **dict(supplied)}
    steps = resolved["steps"]
    if isinstance(steps, bool) or not isinstance(steps, int):
        raise TypeError("sampling_config['steps'] must be a positive integer")
    if steps <= 0:
        raise ValueError("sampling_config['steps'] must be a positive integer")

    for field in ("sampler_name", "scheduler"):
        resolved[field] = _require_nonempty_text(
            resolved[field], f"sampling_config[{field!r}]"
        )

    weight_dtype = _require_nonempty_text(
        resolved["weight_dtype"], "sampling_config['weight_dtype']"
    )
    if weight_dtype not in {
        "default", "fp8_e4m3fn", "fp8_e4m3fn_fast", "fp8_e5m2"
    }:
        raise ValueError("sampling_config['weight_dtype'] is not supported by UNETLoader")
    resolved["weight_dtype"] = weight_dtype

    clip_device = _require_nonempty_text(
        resolved["clip_device"], "sampling_config['clip_device']"
    )
    if clip_device not in {"default", "cpu"}:
        raise ValueError("sampling_config['clip_device'] must be 'default' or 'cpu'")
    resolved["clip_device"] = clip_device

    lora_name = resolved["lora_name"]
    if lora_name is not None:
        lora_name = _require_nonempty_text(lora_name, "sampling_config['lora_name']")
        if "pdd" in lora_name.casefold():
            raise ValueError(
                "PDD adapters require a dedicated PDD loader/scheduler and cannot "
                "be loaded through sampling_config['lora_name']"
            )
    resolved["lora_name"] = lora_name

    strength = resolved["lora_strength"]
    if isinstance(strength, bool) or not isinstance(strength, (int, float)):
        raise TypeError("sampling_config['lora_strength'] must be a finite number")
    if not math.isfinite(float(strength)):
        raise ValueError("sampling_config['lora_strength'] must be finite")
    resolved["lora_strength"] = strength
    return resolved


def resolve_upscale_config(
    upscale_config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return validated 2x latent-upscale settings without mutating the caller.

    This config is runtime-only and is included in renderer fingerprints. It
    drives the installed ``MinimaxH3LatentUpscaler3D`` node after
    ``LTXVSeparateAVLatent`` splits H3's nested AV latent.  Naive interpolation
    and a second sample/refine pass are not accepted here.
    """

    if upscale_config is None:
        supplied: Mapping[str, Any] = {}
    elif isinstance(upscale_config, Mapping):
        supplied = upscale_config
    else:
        raise TypeError("upscale_config must be a mapping or None")

    unknown = sorted(set(supplied) - set(DEFAULT_UPSCALE_CONFIG))
    if unknown:
        rendered = ", ".join(repr(name) for name in unknown)
        raise ValueError(f"upscale_config contains unsupported field(s): {rendered}")

    resolved = {**DEFAULT_UPSCALE_CONFIG, **dict(supplied)}
    resolved["enabled"] = _require_bool(resolved["enabled"], "upscale_config['enabled']")
    resolved["model_name"] = _require_nonempty_text(
        resolved["model_name"], "upscale_config['model_name']"
    )

    scale = resolved["scale"]
    if isinstance(scale, bool) or not isinstance(scale, (int, float)):
        raise TypeError("upscale_config['scale'] must be a finite number")
    if not math.isfinite(float(scale)):
        raise ValueError("upscale_config['scale'] must be finite")
    if not UPSCALE_SCALE_MIN <= float(scale) <= UPSCALE_SCALE_MAX:
        raise ValueError(
            "upscale_config['scale'] must be between "
            f"{UPSCALE_SCALE_MIN} and {UPSCALE_SCALE_MAX} inclusive"
        )
    resolved["scale"] = float(scale)
    if resolved["enabled"] and resolved["scale"] <= UPSCALE_SCALE_MIN:
        raise ValueError(
            "upscale_config['scale'] must be greater than 1.0 when upscale is enabled"
        )

    align = resolved["align"]
    if isinstance(align, bool) or not isinstance(align, int):
        raise TypeError("upscale_config['align'] must be a positive integer")
    if align <= 0:
        raise ValueError("upscale_config['align'] must be a positive integer")
    resolved["align"] = align

    resolved["enable_temporal_chunking"] = _require_bool(
        resolved["enable_temporal_chunking"],
        "upscale_config['enable_temporal_chunking']",
    )
    resolved["force_unload"] = _require_bool(
        resolved["force_unload"], "upscale_config['force_unload']"
    )

    device = _require_nonempty_text(resolved["device"], "upscale_config['device']")
    if device not in _UPSCALE_DEVICES:
        raise ValueError("upscale_config['device'] must be 'cuda', 'rocm', or 'cpu'")
    resolved["device"] = device

    precision = _require_nonempty_text(
        resolved["precision"], "upscale_config['precision']"
    )
    if precision not in _UPSCALE_PRECISIONS:
        raise ValueError("upscale_config['precision'] must be 'fp32', 'fp16', or 'bf16'")
    resolved["precision"] = precision
    return resolved


def _apply_latent_upscale(
    graph: dict[str, dict[str, Any]],
    upscale: Mapping[str, Any],
    native_audio: bool,
) -> None:
    """Split the sampled AV latent, 2x-upscale the video half, and rewire decode.

    H3's sampled latent is a NestedTensor of video+audio.  The 3D upscaler
    only accepts the 24-channel video half, so the graph always splits first.
    Audio is not spatially upscaled; when native audio is on, its decoder
    reads the separated audio half.
    """

    graph["19"] = {
        "class_type": "LTXVSeparateAVLatent",
        "inputs": {"av_latent": ["11", 0]},
    }
    graph["20"] = _latent_upscale_node(["19", 0], upscale)
    graph["12"]["inputs"]["samples"] = ["20", 0]
    if native_audio:
        graph["17"]["inputs"]["samples"] = ["19", 1]


def _latent_upscale_node(
    source: list[Any], upscale: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "class_type": "MinimaxH3LatentUpscaler3D",
        "inputs": {
            "latent": source,
            "model_name": upscale["model_name"],
            "mode": "scale by multiplier",
            "mode.scale": upscale["scale"],
            "align": upscale["align"],
            "enable_temporal_chunking": upscale["enable_temporal_chunking"],
            "force_unload": upscale["force_unload"],
            "device": upscale["device"],
            "precision": upscale["precision"],
        },
    }


def build_workflow(
    image_key: str,
    compiled_prompt: str,
    width: int,
    height: int,
    seed: int,
    output_prefix: str,
    model_config: Mapping[str, Any] | None = None,
    native_audio: bool = False,
    *,
    duration_s: int | float = DEFAULT_DURATION_S,
    fps: int | float = FPS,
    sampling_config: Mapping[str, Any] | None = None,
    upscale_config: Mapping[str, Any] | None = None,
    latent_output_prefix: str | None = None,
    save_audio_latent: bool = False,
    decode: bool = True,
) -> dict[str, dict[str, Any]]:
    """Build an API-format MiniMax H3 ComfyUI workflow graph.

    The first six nodes load and resize the uploaded image, then ask
    ``MiniMaxH3ImageToVideo`` for a latent sequence whose first frame is the
    resized image.  Nodes 7–14 perform the proven sampler/decode/video-save
    path.  ``duration_s`` and ``fps`` determine the ``17k + 5`` aligned frame
    count and the output ``CreateVideo`` frame rate.  When ``native_audio`` is
    true, nodes 15–17 load the audio VAE, insert ``MiniMaxH3SigmaShift`` before
    the guider and scheduler, decode the sampled audio latent, and connect it
    to ``CreateVideo``.  No audio nodes or audio inputs are emitted for the
    default silent branch.

    When ``upscale_config['enabled']`` is true, nodes 19–20 split the sampled
    AV latent and run ``MinimaxH3LatentUpscaler3D`` at the configured scale
    (2.0 by default) before decode.  That is a neural 2x of the video half,
    not a second diffusion pass.

    ``model_config`` may use canonical keys (``unet_name``, ``clip_name``,
    ``video_vae_name``, and ``audio_vae_name``) or the shorter aliases
    ``unet``, ``model``, ``text_encoder``, ``video_vae``, and ``audio_vae``.
    Values omitted from the mapping use :data:`DEFAULT_MODEL_CONFIG`.

    Set ``latent_output_prefix`` to save the separated, pre-upscale video
    tensor with ``SaveLatent``; ``save_audio_latent`` also saves audio and
    requires ``native_audio=True``. Set ``decode=False`` to end at those
    files without any decode/video-save/upscale nodes. Upscaling must then
    remain disabled; use :func:`build_latent_decode_workflow` in a later job.
    """

    image_key = _require_nonempty_text(image_key, "image_key")
    compiled_prompt = _require_nonempty_text(compiled_prompt, "compiled_prompt")
    output_prefix = _require_nonempty_text(output_prefix, "output_prefix")
    width = _require_dimension(width, "width")
    height = _require_dimension(height, "height")
    seed = _require_seed(seed)
    if not isinstance(native_audio, bool):
        raise TypeError("native_audio must be a boolean")
    frame_count = frame_count_for_duration(duration_s, fps)
    models = _resolve_models(model_config)
    sampling = resolve_sampling_config(sampling_config)
    upscale = resolve_upscale_config(upscale_config)
    decode = _require_bool(decode, "decode")
    save_audio_latent = _require_bool(save_audio_latent, "save_audio_latent")
    if latent_output_prefix is not None:
        latent_output_prefix = _require_nonempty_text(
            latent_output_prefix, "latent_output_prefix"
        )
    if not decode and latent_output_prefix is None:
        raise ValueError("decode=False requires latent_output_prefix")
    if not decode and upscale["enabled"]:
        raise ValueError("decode=False requires upscale to be disabled; upscale in a later job")
    if save_audio_latent and (latent_output_prefix is None or not native_audio):
        raise ValueError("save_audio_latent requires latent_output_prefix and native_audio=True")

    graph: dict[str, dict[str, Any]] = {
        "1": {
            "class_type": "UNETLoader",
            "inputs": {
                "unet_name": models["unet_name"],
                "weight_dtype": sampling["weight_dtype"],
            },
        },
        "2": {
            "class_type": "CLIPLoader",
            "inputs": {
                "clip_name": models["clip_name"],
                "type": "minimax",
                "device": sampling["clip_device"],
            },
        },
        "3": {
            "class_type": "VAELoader",
            "inputs": {"vae_name": models["video_vae_name"]},
        },
        "4": {"class_type": "LoadImage", "inputs": {"image": image_key}},
        "5": {
            "class_type": "ImageScale",
            "inputs": {
                "image": ["4", 0],
                "upscale_method": "lanczos",
                "width": width,
                "height": height,
                "crop": "center",
            },
        },
        "6": {
            "class_type": "MiniMaxH3ImageToVideo",
            "inputs": {
                "clip": ["2", 0],
                "vae": ["3", 0],
                "prompt": compiled_prompt,
                "width": width,
                "height": height,
                "length": frame_count,
                "first_frame": ["5", 0],
            },
        },
        "7": {
            "class_type": "BasicGuider",
            "inputs": {"model": ["1", 0], "conditioning": ["6", 0]},
        },
        "8": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
        "9": {
            "class_type": "KSamplerSelect",
            "inputs": {"sampler_name": sampling["sampler_name"]},
        },
        "10": {
            "class_type": "BasicScheduler",
            "inputs": {
                "model": ["1", 0],
                "scheduler": sampling["scheduler"],
                "steps": sampling["steps"],
                "denoise": 1.0,
            },
        },
        "11": {
            "class_type": "SamplerCustomAdvanced",
            "inputs": {
                "noise": ["8", 0],
                "guider": ["7", 0],
                "sampler": ["9", 0],
                "sigmas": ["10", 0],
                "latent_image": ["6", 1],
            },
        },
        "12": {
            "class_type": "VAEDecode",
            "inputs": {"samples": ["11", 0], "vae": ["3", 0]},
        },
        "13": {
            "class_type": "CreateVideo",
            "inputs": {"images": ["12", 0], "fps": fps},
        },
        "14": {
            "class_type": "SaveVideo",
            "inputs": {
                "video": ["13", 0],
                "filename_prefix": output_prefix,
                "format": "mp4",
                "codec": "h264",
            },
        },
    }

    active_model: list[Any] = ["1", 0]
    if sampling["lora_name"] is not None:
        graph["18"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {
                "model": ["1", 0],
                "lora_name": sampling["lora_name"],
                "strength_model": sampling["lora_strength"],
            },
        }
        active_model = ["18", 0]
        graph["7"]["inputs"]["model"] = active_model
        graph["10"]["inputs"]["model"] = active_model

    if native_audio:
        graph["15"] = {
            "class_type": "VAELoader",
            "inputs": {"vae_name": models["audio_vae_name"]},
        }
        graph["16"] = {
            "class_type": "MiniMaxH3SigmaShift",
            "inputs": {
                "model": active_model,
                "shift_video": AUDIO_SHIFT_VIDEO,
                "shift_audio": AUDIO_SHIFT_AUDIO,
            },
        }
        graph["7"]["inputs"]["model"] = ["16", 0]
        graph["10"]["inputs"]["model"] = ["16", 0]
        graph["17"] = {
            "class_type": "VAEDecodeAudio",
            "inputs": {"samples": ["11", 0], "vae": ["15", 0]},
        }
        graph["13"]["inputs"]["audio"] = ["17", 0]
        graph["13"]["inputs"]["bit_depth"] = 8

    if upscale["enabled"]:
        _apply_latent_upscale(graph, upscale, native_audio)

    if latent_output_prefix is not None:
        graph["19"] = {
            "class_type": "LTXVSeparateAVLatent",
            "inputs": {"av_latent": ["11", 0]},
        }
        graph["21"] = {
            "class_type": "SaveLatent",
            "inputs": {
                "samples": ["19", 0],
                "filename_prefix": f"{latent_output_prefix}_video",
            },
        }
        if save_audio_latent:
            graph["22"] = {
                "class_type": "SaveLatent",
                "inputs": {
                    "samples": ["19", 1],
                    "filename_prefix": f"{latent_output_prefix}_audio",
                },
            }
        if decode:
            # Current ComfyUI SaveLatent passes LATENT through: make video
            # saving a dependency so it survives a later upscale/decode OOM.
            if upscale["enabled"]:
                graph["20"]["inputs"]["latent"] = ["21", 0]
            else:
                graph["12"]["inputs"]["samples"] = ["21", 0]
            if native_audio:
                graph["17"]["inputs"]["samples"] = (
                    ["22", 0] if save_audio_latent else ["19", 1]
                )

    if not decode:
        for node_id in ("12", "13", "14", "15", "17"):
            graph.pop(node_id, None)

    return graph


def build_latent_decode_workflow(
    video_latent_key: str,
    output_prefix: str,
    *,
    audio_latent_key: str | None = None,
    fps: int | float = FPS,
    model_config: Mapping[str, Any] | None = None,
    upscale_config: Mapping[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """Load saved tensors, upscale video, decode and save without sampling.

    Keys are ComfyUI LoadLatent selections, including annotated output paths
    such as ``latents/shot_video_00001_.latent [output]``. The caller supplies
    the actual filenames reported by SaveLatent, and the original FPS;
    filenames are not predicted and latent files do not carry playback FPS.
    Upscaling defaults to enabled, but may explicitly be disabled for a
    native-resolution decode. This builder performs no I/O.
    """
    video_latent_key = _require_nonempty_text(video_latent_key, "video_latent_key")
    output_prefix = _require_nonempty_text(output_prefix, "output_prefix")
    if audio_latent_key is not None:
        audio_latent_key = _require_nonempty_text(audio_latent_key, "audio_latent_key")
    fps = _require_fps(fps)
    models = _resolve_models(model_config)
    if upscale_config is not None and not isinstance(upscale_config, Mapping):
        raise TypeError("upscale_config must be a mapping or None")
    upscale = resolve_upscale_config({"enabled": True, **dict(upscale_config or {})})
    graph: dict[str, dict[str, Any]] = {
        "1": {"class_type": "LoadLatent", "inputs": {"latent": video_latent_key}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": models["video_vae_name"]}},
        "12": {"class_type": "VAEDecode", "inputs": {"samples": ["1", 0], "vae": ["3", 0]}},
        "13": {"class_type": "CreateVideo", "inputs": {"images": ["12", 0], "fps": fps}},
        "14": {
            "class_type": "SaveVideo",
            "inputs": {"video": ["13", 0], "filename_prefix": output_prefix,
                       "format": "mp4", "codec": "h264"},
        },
    }
    if upscale["enabled"]:
        graph["20"] = _latent_upscale_node(["1", 0], upscale)
        graph["12"]["inputs"]["samples"] = ["20", 0]
    if audio_latent_key is not None:
        graph["2"] = {"class_type": "LoadLatent", "inputs": {"latent": audio_latent_key}}
        graph["15"] = {"class_type": "VAELoader", "inputs": {"vae_name": models["audio_vae_name"]}}
        graph["17"] = {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["2", 0], "vae": ["15", 0]}}
        graph["13"]["inputs"].update(audio=["17", 0], bit_depth=8)
    return graph


def workflow(
    image_key: str,
    prompt: str,
    width: int,
    height: int,
    seed: int,
    output_prefix: str | None = None,
    model_config: Mapping[str, Any] | None = None,
    native_audio: bool = False,
    *,
    filename_prefix: str | None = None,
    duration_s: int | float = DEFAULT_DURATION_S,
    fps: int | float = FPS,
    sampling_config: Mapping[str, Any] | None = None,
    upscale_config: Mapping[str, Any] | None = None,
    latent_output_prefix: str | None = None,
    save_audio_latent: bool = False,
    decode: bool = True,
) -> dict[str, dict[str, Any]]:
    """Compatibility wrapper using the prototype's ``prompt`` terminology."""

    if output_prefix is not None and filename_prefix is not None:
        raise ValueError("pass only one of output_prefix or filename_prefix")
    selected_prefix = output_prefix if output_prefix is not None else filename_prefix
    if selected_prefix is None:
        raise TypeError("output_prefix is required")
    return build_workflow(
        image_key,
        prompt,
        width,
        height,
        seed,
        selected_prefix,
        model_config,
        native_audio,
        duration_s=duration_s,
        fps=fps,
        sampling_config=sampling_config,
        upscale_config=upscale_config,
        latent_output_prefix=latent_output_prefix,
        save_audio_latent=save_audio_latent,
        decode=decode,
    )


# Descriptive aliases make the pure builder discoverable without duplicating
# implementation or creating a second graph shape.
workflow_for = workflow
minimax_h3_workflow = build_workflow


__all__ = [
    "AUDIO_SHIFT_AUDIO",
    "AUDIO_SHIFT_VIDEO",
    "DEFAULT_MODEL_CONFIG",
    "DEFAULT_SAMPLING_CONFIG",
    "DEFAULT_UPSCALE_CONFIG",
    "DEFAULT_DURATION_S",
    "FRAME_ALIGNMENT",
    "FRAME_OFFSET",
    "FPS",
    "FRAMES",
    "MAX_FRAME_COUNT",
    "MAX_VIDEO_SEED",
    "MIN_FRAME_COUNT",
    "SAMPLER_NAME",
    "SCHEDULER",
    "STEPS",
    "build_workflow",
    "build_latent_decode_workflow",
    "compute_frame_count",
    "frame_count_for_duration",
    "minimax_h3_workflow",
    "resolve_sampling_config",
    "resolve_upscale_config",
    "workflow",
    "workflow_for",
]
