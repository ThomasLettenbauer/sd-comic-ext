# Script music engine

Music now has a built-in, offline procedural renderer. Import a script containing
`music.cues`, then run `run_production_engine` with `{"engine":"music"}` using
the normal CLI or agent operation interface. No runtime plugin is needed.
See [PRODUCTION.md](PRODUCTION.md) for import, operation, and review commands.
A complete small script is in `configs/music-example.json`.

```json
{
  "music": {
    "cues": [
      {
        "id": "opening",
        "panel_id": "shot01",
        "prompt": "Quiet, uneasy opening theme",
        "notes": [48, 55, 60, 63],
        "instrument": "piano",
        "bpm": 80,
        "gain": 0.3
      }
    ]
  },
  "production": {
    "engines": {"music": {"sample_rate": 24000}}
  }
}
```

Add these sections to a script with pages and panels. Both music and its engine
config support the existing external JSON `$ref`, snapshot, hash, and modular
export flow. Absent or disabled music still skips configuration and rendering.

## Timing and sound

- `panel_id` anchors a cue at the named panel's start in page/panel order.
  `offset_s` adds a nonnegative offset. Alternatively use absolute `start_s`.
- Panel playback length is `animation.duration_s * animation.duration_scale`.
  Missing durations inherit `movie.default_duration_s`, defaulting to 5 seconds.
  Still panels also occupy that default duration in this linear score timeline.
- `duration_s` sets cue length. Without it, a panel cue spans its panel; an
  unanchored cue spans the script's linear timeline. Cues may overlap.
- `notes` is a repeating sequence of MIDI pitches (21 through 108), one per beat.
  Default: `[48,55,60,63]`. `bpm` defaults to 80. Supported synthesized timbres:
  `piano`, `pad`, `sine`. These are simple oscillator sounds, not sampled instruments.
- `gain` ranges from 0 to 1. `fade_in_s` and `fade_out_s` default to 0.05 and
  0.25 seconds. Engine config provides defaults for notes, tempo, instrument,
  gain, and fades; individual cues override them.
- `sample_rate` in engine config supports 8000, 16000, 24000, 44100, or 48000.
  Output is mono 16-bit PCM WAV. The mix is attenuated if necessary to avoid
  clipping. Maximum timeline: 600 seconds, 128 cues, 1800 total cue seconds.

The renderer does not interpret text prompts or generate vocals. Prompts remain
in the cue sheet as creative direction. Timing follows a linear panel timeline;
custom movie edits, transitions, and overlapping shots require explicit cue
times matching the edited timeline.

## Outputs and review

Each run stores immutable per-cue WAV files, `score.wav` with cue placement and
silence, and `cue-sheet.json` with resolved timings, sound settings, filenames,
and the input fingerprint. The cue sheet includes audio SHA-256 hashes; consumers match these to the
operation artifact list to resolve immutable storage paths. Filenames describe
the original staging files. These are inputs for postproduction, not an automatic
video mux. The existing review operation requires a human; script or asset
changes mark the result stale. Reusing an operation ID reuses its result.

To replace synthesis with a production provider, configure
`production_plugins.music` in the runtime JSON as described in PRODUCTION.md.
That plugin overrides the built-in engine and receives the full resolved script,
config, and fingerprints. `comic_agent.music.compile_score(script, config)` is
available for plugins that want the same validated cue timing contract.
