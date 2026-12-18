"""ComfyUI workflow builders for supported movie backends."""

from .minimax_h3 import (
    DEFAULT_MODEL_CONFIG,
    DEFAULT_UPSCALE_CONFIG,
    MAX_VIDEO_SEED,
    build_workflow,
    build_latent_decode_workflow,
    minimax_h3_workflow,
    resolve_upscale_config,
    workflow,
    workflow_for,
)

__all__ = [
    "DEFAULT_MODEL_CONFIG",
    "DEFAULT_UPSCALE_CONFIG",
    "MAX_VIDEO_SEED",
    "build_workflow",
    "build_latent_decode_workflow",
    "minimax_h3_workflow",
    "resolve_upscale_config",
    "workflow",
    "workflow_for",
]
