"""Download the minimal SeedVR2 3B Q8 model set used by ComfyUI."""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import hf_hub_download


FILES = (
    ("AInVFX/SeedVR2_comfyUI", "seedvr2_ema_3b-Q8_0.gguf"),
    ("numz/SeedVR2_comfyUI", "ema_vae_fp16.safetensors"),
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models-dir", type=Path, required=True)
    args = parser.parse_args()
    models_dir = args.models_dir.resolve()
    models_dir.mkdir(parents=True, exist_ok=True)

    for index, (repo_id, filename) in enumerate(FILES, start=1):
        print(f"[{index}/{len(FILES)}] {repo_id}/{filename}", flush=True)
        path = hf_hub_download(repo_id=repo_id, filename=filename, local_dir=models_dir)
        print(f"ready: {path}", flush=True)


if __name__ == "__main__":
    main()
