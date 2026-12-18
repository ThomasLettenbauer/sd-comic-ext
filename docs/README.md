# Operating guides

Install the A1111 extension using the root README, or clone the repository and install the standalone runtime in a separate Python 3.10+ environment:

```powershell
python -m venv .venv-agent
.venv-agent/Scripts/python -m pip install -r requirements-agent.lock
.venv-agent/Scripts/python -m pip install -e .
```

On Linux/macOS use `.venv-agent/bin/python`. Activate that environment, or use its full executable path for subsequent commands. Use an editable checkout: the compatibility assembly path and scripts use source modules from this repository.

| Task | Guide |
| --- | --- |
| Generate Krea stills, resume batches, run reshoots, export H3 graphs | [ComfyUI scripts](COMFYUI_SCRIPTS.md) |
| Author animation, camera, duration, seeds and audio settings | [Movie script contract](MOVIE_SCRIPT.md) |
| Layout and cinematic page assembly | [Cinematic layout](CINEMATIC_LAYOUT.md) |
| Bubbles, captions, fonts and SFX | [Font Editor](FONT_EDITOR.md) |
| Preserve originals during panel revisions | [Reshoot review](RESHOOT_REVIEW.md) |
| Split H3 sampling from latent upscale/decode | [Latent handoff](MINIMAX_H3_LATENT_HANDOFF.md) |
| Initialize/import/export a versioned project and run workers | [Agent runtime](agent-native/README.md) |
| Configure QA, revision and comparison commands and budgets | [Harnesses](agent-native/HARNESSES.md) |
| Modular scripts, engines, overview and event feed | [Production](agent-native/PRODUCTION.md) |
| Scripted procedural music and cue sheets | [Music](agent-native/MUSIC.md) |
| Inspect, verify, gather evidence and recover | [Verification](agent-native/VERIFICATION.md) |
| Narrated vertical edits, captions, ducking and export checks | [Postproduction](VERTICAL_POSTPRODUCTION.md) |

## A small offline starting point

```powershell
python -m comic_agent production plan --script configs/production-example/script.json
control-comic script validate configs/production-example/script.json --json
control-comic features --json
```

The modular example demonstrates planning and configuration. Its plugin names and model settings must be replaced with implementations available in your runtime before those stages can execute.

Use a separate directory for story scripts, source media, project databases, outputs and review evidence. The repository contains reusable code and examples. Runtime reports are useful locally but are not publication inputs.

## Verification and generation limits

Run `python -m pip install -e ".[dev]"` and `python -m pytest -q` for offline regression tests. The opt-in live test is documented in the agent guide. Offline passes validate contracts and recovery behavior; they do not establish live provider compatibility, image quality, motion continuity or listening approval. Inspect actual media at each handoff.

ComfyUI must already be running with the node classes and model filenames required by your selected graph. FFmpeg/ffprobe are required for movie assembly and media checks. The A1111 extension uses A1111's own environment; keep the standalone agent dependencies separate.
