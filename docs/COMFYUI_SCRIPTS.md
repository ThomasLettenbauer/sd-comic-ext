# Standalone ComfyUI scripts

Run these commands from an editable `sd-comic-ext` checkout using the standalone Python environment described in the [documentation index](README.md). Supply your own script/output directories and a reachable ComfyUI URL. Model files, custom nodes and production inputs are not bundled.

## Krea comic bridge

`scripts/comfy_krea2_comics.py` uses the comic prompt compiler, layout, lettering and exporters while submitting images to ComfyUI. The default backend uses local Krea weights. `--backend cloud` uses authenticated partner nodes and may incur provider charges.

```powershell
python scripts/comfy_krea2_comics.py --script-dir ../my-scripts --output-root ../my-output --comfy-url http://127.0.0.1:8188 --only-script example --dry-run
python scripts/comfy_krea2_comics.py --script-dir ../my-scripts --output-root ../my-output --comfy-url http://127.0.0.1:8188 --only-script example --only-panel p0101
```

The first command writes compiled prompts and status without generating images. Inspect those files, then use the second command for a single panel. Remove `--only-panel` to generate the selected script after review. `--only-panels` accepts comma/space-separated IDs.

Use `--local-model`, `--local-text-encoder` and `--local-vae` to match your server's filenames. Sampling overrides include `--local-steps`, `--local-cfg`, `--local-sampler` and `--local-scheduler`; `--local-clip-device cpu` can move text encoding off GPU where supported.

Outputs are grouped as:

```text
output-root/
  status.json
  panels/<script-stem>/     # ordered PNGs and prompts.json
  comics/<script-stem>/     # assembled pages and exports
```

When all expected panels exist, this bridge assembles pages automatically. A partial panel selection normally leaves assembly incomplete until full coverage exists.

Rerun the same command to skip existing nonempty panel files. This simple bridge uses file existence for resume: it does not invalidate an existing image when you edit a prompt or change a model. Use a new output root or an intentional selected-panel `--force` regeneration for changed inputs. `--force` replaces selected existing images.

After an interruption or timeout, inspect the ComfyUI queue/history before retrying. A stopped wrapper can leave server work running, and this bridge's retries may submit again after an ambiguous failure. Use the versioned agent runtime when you need durable prompt IDs, reconciliation and immutable candidate provenance.

## Concept variants

Despite its historical filename, `run_valyria_concepts.py` accepts an explicit authored script without any private story-module dependency:

```powershell
python scripts/run_valyria_concepts.py --script ../my-scripts/example.json --output-root ../concepts --shots 1-3
python scripts/run_valyria_concepts.py --script ../my-scripts/example.json --output-root ../concepts --shots 1 --render
```

Without `--render` it validates and writes a plan. Changed prompts/settings receive new variant filenames. `--retry-failed` retries verified remote execution errors. Use `--help` for hires presets and local model overrides.

## Reshoot and review

```powershell
python scripts/reshoot_comics.py init --help
python scripts/reshoot_comics.py run --help
python scripts/review_reshoots.py --config ../review/reshoot.json
```

Initialize a source snapshot with explicit paths using the arguments shown by `init --help`. The [reshoot guide](RESHOOT_REVIEW.md) describes confinement and source checks. `run` generates selected reviewed panels into an isolated round; it does not promote them into originals automatically. The review server binds to loopback; choose `--port` if needed.

## H3 graph export and runtime audit

The [latent handoff guide](MINIMAX_H3_LATENT_HANDOFF.md) supplies complete configuration examples for separate sampling and upscale/decode jobs:

```powershell
python scripts/build_minimax_h3_workflow.py --help
python scripts/audit_comfy_runtime.py --profile ../runtime/profile.json --comfy-url http://127.0.0.1:8188 --json
```

Copy `configs/runtime-audit.example.json` to your private runtime directory and set the server root, required model/node names and minimum RAM/VRAM byte counts. Model-file checks read that local server root; use them on the server machine or a correctly mounted model directory. Zero hardware minima in the template only disable those capacity thresholds.

Graph export writes API JSON; it never queues a render. Runtime audit inspects a live server against your hardware profile. Neither establishes that a resulting video is visually correct. The Movie tab's compile command also makes no render request; generation and assembly are explicit UI actions.

## Local narration and finishing

On Windows, `scripts/synthesize_vertical_voice.ps1` uses an installed SAPI voice. Invoke it through Windows PowerShell with an array of beats containing `narration` strings:

```powershell
powershell -NoProfile -File scripts/synthesize_vertical_voice.ps1 -Beats ../edit/beats.json -Output ../edit/voice -Voice "Microsoft Zira Desktop"
```

It writes numbered WAV files and JSON speech timing marks. Choose a voice installed on your machine and review pronunciation/timing. See [vertical postproduction](VERTICAL_POSTPRODUCTION.md) for the manifest, templates, FFmpeg commands and export checks.

## Optional model-download helpers

`download_minimax_h3_models.py` and `download_seedvr2_models.py` download their fixed model lists from Hugging Face. Install `huggingface_hub` in the environment before using them. Both require `--models-dir`; H3 preserves diffusion-model/text-encoder/VAE subdirectories, while SeedVR2 writes its two files directly into the directory you supply. Select the destination required by your installed nodes. These helpers do not install custom nodes, check hardware capacity or start ComfyUI. Review their file lists and upstream model requirements before downloading; downloading this older preset does not ensure it matches another workflow's model defaults.
