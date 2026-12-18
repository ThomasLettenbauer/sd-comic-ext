# MiniMax H3 latent handoff

The reusable backend supports two separate ComfyUI jobs:

1. H3 sampling -> `LTXVSeparateAVLatent` -> `SaveLatent` for video and optionally audio.
2. `LoadLatent` -> `MinimaxH3LatentUpscaler3D` -> `VAEDecode` -> `CreateVideo` -> `SaveVideo`.

The second graph contains no sampler, diffusion model, text encoder, source-image
loader, or AV splitter. Its input is an already separated video tensor. Optional
audio is loaded and decoded separately, without spatial upscaling.

## Source and scope

- `comic/movie/backends/minimax_h3.py`: pure workflow builders.
- `comic/movie/backends/__init__.py`: public builder exports.
- `scripts/build_minimax_h3_workflow.py`: offline API graph exporter.
- `tests/test_minimax_h3_backend.py`: existing graph compatibility.
- `tests/test_minimax_h3_latent_workflow.py`: handoff, graph edges, validation and CLI.
- `tests/test_movie_renderer.py`: existing renderer regression coverage.

The exporter accepts explicit JSON configuration and output paths. It never
contacts ComfyUI, uploads inputs, queues work, retries, or writes production
state. Existing output files are preserved. The existing movie renderer/UI
continues to produce videos through its existing interface; latent-only jobs
are accessed through these builders or exported API graphs.

## First job: sample and save

Save this example as `sample-config.json`. `image_key` must select an image
already available to ComfyUI. Prefixes are relative to ComfyUI's output folder.
All model filenames and sampling settings can be overridden with the existing
`model_config` and `sampling_config` mappings.

```json
{
  "image_key": "anchor.png",
  "compiled_prompt": "Snow drifts through the frame.",
  "width": 832,
  "height": 480,
  "seed": 123,
  "output_prefix": "clips/shot",
  "duration_s": 5,
  "fps": 24,
  "native_audio": true,
  "latent_output_prefix": "latents/shot",
  "save_audio_latent": true,
  "decode": false
}
```

From the repository root:

```powershell
python scripts/build_minimax_h3_workflow.py sample --config sample-config.json --output sample-workflow.json
```

The output is the API prompt dictionary, suitable for the `prompt` field of a
ComfyUI `/prompt` request through an existing submitter. It is not a UI layout
JSON. Exporting it does not execute it.

`decode: false` requires `latent_output_prefix` and disabled immediate upscaling.
It removes video/audio decode, video creation/save, and audio VAE loader nodes.
The video VAE stays because image conditioning needs it. Native-audio sigma
shifting stays part of sampling. For video-only sampling set `native_audio`
and `save_audio_latent` to false. Native-audio sampling may also save only video.

To save latents and finish the video in the same job, set `decode: true` and
optionally `upscale_config: {"enabled": true}`. Saved tensors are always captured
before upscaling. This branch requires ComfyUI's `SaveLatent` to return a `LATENT`
output: decode/upscale depends on that output so the video tensor is saved first.
Older ComfyUI versions with output-less `SaveLatent` need updating for this branch.

## Handoff filenames

ComfyUI appends counters to the `_video` and `_audio` prefixes. Read the actual
file descriptors from job history:

- `outputs["21"]["latents"]`: video.
- `outputs["22"]["latents"]`: optional audio.

For a descriptor with `type: "output"`, join its `subfolder` and `filename` with
`/` and append ` [output]`. Do not predict counters or assume audio and video
have the same counter. Keep the files and source graph/config together; FPS,
model selection, prompt, seed, and provenance must remain available to the
caller. `SaveLatent` stores tensor data, not a full sampler checkpoint, mask
state, or an automatically restored playback configuration.

The installed `LoadLatent` validates annotated output paths, so files on the
same server can remain under ComfyUI output. Across servers, copy the selected
files into the destination ComfyUI input directory and use their input keys.
The builder does not copy files or check server-side existence.

## Second job: load, upscale, decode

Save this as `decode-config.json`, replacing the example latent filenames with
the actual saved filenames. Keep the original FPS and matching VAE filenames.
Omit `audio_latent_key` for a silent video.

```json
{
  "video_latent_key": "latents/shot_video_00001_.latent [output]",
  "audio_latent_key": "latents/shot_audio_00001_.latent [output]",
  "output_prefix": "clips/shot_upscaled",
  "fps": 24,
  "upscale_config": {
    "enabled": true,
    "scale": 2.0,
    "enable_temporal_chunking": true,
    "force_unload": true,
    "device": "cuda",
    "precision": "fp16"
  }
}
```

```powershell
python scripts/build_minimax_h3_workflow.py decode --config decode-config.json --output decode-workflow.json
```

The decode builder defaults to 2x upscaling. Explicitly setting
`upscale_config.enabled` to false decodes at native resolution. Changing the
upscaler or decode options only requires another second-stage graph; sampling
is not part of that graph.

Python callers can use `build_workflow(..., latent_output_prefix=...,
decode=False)` and `build_latent_decode_workflow(video_latent_key,
output_prefix, audio_latent_key=..., fps=..., upscale_config=...)` directly.

## Acceptance

```powershell
python -m pytest -q tests/test_minimax_h3_backend.py tests/test_minimax_h3_latent_workflow.py tests/test_movie_renderer.py
python -m compileall -q comic/movie/backends scripts/build_minimax_h3_workflow.py tests/test_minimax_h3_latent_workflow.py
```

Tests exercise both exact CLI invocations against temporary fixtures, block
socket creation during in-process export, verify all graph references, preserve
existing graph defaults, and ensure latent-only jobs cannot accidentally decode
or upscale. No live generation is required for these checks.

A separate CPU acceptance check against the locally installed `SaveLatent` and
`LoadLatent` class methods preserved synthetic video/audio tensor shapes and
values through temporary files and annotated output keys. This does not validate
GPU model execution or rendered media quality.

Live acceptance, when separately authorized, should use an explicitly selected
production still and an isolated output prefix: complete sampling, verify both
requested latent descriptors/files, then submit the exported decode graph using
those exact files. Confirm the second job runs no sampler and delivers the
expected dimensions, FPS and optional audio. Preserve latent files if decode
fails; reconcile existing queue/history before retrying submissions through the
chosen runner's existing state model. No private production inputs, model files,
or generated media belong in this reusable source change.
