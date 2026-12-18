"""Download the minimal MiniMax H3 FL2VA model set for local ComfyUI I2V."""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import hf_hub_download


REPO_ID = "Comfy-Org/MiniMax-H3"
FILES = (
    "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors",
    "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
    "vae/minimax_h3_video_vae_fp16.safetensors",
    "vae/minimax_h3_audio_vae_fp32.safetensors",
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--models-dir",
        type=Path,
        required=True,
        help="ComfyUI models directory",
    )
    args = parser.parse_args()
    models_dir = args.models_dir.resolve()
    models_dir.mkdir(parents=True, exist_ok=True)

    for index, filename in enumerate(FILES, start=1):
        print(f"[{index}/{len(FILES)}] {filename}", flush=True)
        path = hf_hub_download(
            repo_id=REPO_ID,
            filename=filename,
            local_dir=models_dir,
        )
        print(f"ready: {path}", flush=True)


if __name__ == "__main__":
    main()
