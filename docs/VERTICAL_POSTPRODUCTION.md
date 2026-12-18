# Vertical post-production

Four executable templates now finish existing clips into a narrated 1080x1920 MP4. This is a local FFmpeg production plugin, plus a standalone CLI. It does not generate new animation or silently choose story beats.

| Template | Use | Picture treatment |
|---|---|---|
| `full-bleed` | Default for portrait material | Edge-to-edge video; compact title badge, opening hook, captions over picture |
| `stacked-reveal` | Wide sources and cause/reaction pairs | Two large panels, 8 px gutter; one moving panel, one silent frozen frame; focus changes per beat |
| `cinematic` | More prominent chapter headings | Full-frame crop with title, captions and progress treatment |
| `motion-comic` | Preserve the entire source composition | One contained panel with blurred fill, heading and caption area |

The packaged style definitions are in `comic_agent/postproduction_templates`. Export is fixed at 1080x1920. The four templates support the configured frame rate, CRF, ink-dip transition duration, music gain and source-audio gain. Layout geometry belongs to the renderer.

## Standalone rendering

From the repository root:

```powershell
python -m comic_agent.postproduction --manifest C:/projects/example/manifest.json --output C:/projects/example/new-export --template full-bleed
```

Add `--dry-run` to probe media, verify provided hashes, and resolve timing without rendering. Use a new output directory for each revision: an existing master is never overwritten. Failed exports remain available for diagnosis but must not be distributed without a passing `qc.json`.

The manifest separates story/edit decisions from runtime files:

```json
{
  "edit": {
    "schema_version": 1,
    "template": "full-bleed",
    "title": "Episode title",
    "beats": [{
      "id": "opening",
      "duration_s": 5,
      "in_s": 0.25,
      "focal_x": 0.5,
      "focal_y": 0.5,
      "heading": "A SHORT OPENING HOOK",
      "narration": "The spoken line.",
      "voice_delay_s": 0.2,
      "captions": [{"text": "The spoken line.", "start_s": 0.2, "end_s": 3.8}]
    }]
  },
  "assets": {
    "opening": {"video": "clips/opening.mp4", "voice": "voice/opening.wav"}
  },
  "music": "score.wav",
  "voice_provider": "Describe the voice source",
  "caption_timing": "Describe timing provenance"
}
```

Paths resolve relative to the manifest, or may be absolute runtime paths. No file is sent to an external service. Beat IDs are logical identifiers and never become output paths. `in_s` selects the source start. Short source clips hold their final frame; native audio ends with the source and is padded with silence. Narration that exceeds its beat is rejected, never clipped. Beat duration rounds to a complete output frame. Edits over 180 seconds must be split.

For `stacked-reveal`, every asset entry also needs `context_video`. Set beat `context_in_s` to the frozen frame time, `active_panel` to `top` or `bottom`, and optional `context_focal_x` / `context_focal_y`. Crop positions range from 0 (left/top) to 1 (right/bottom); 0.5 centers. The upper panel is 1080x740 and the lower 1080x1172. Only the active clip enters the source-audio stem. Held contexts are decoded as single PNG frames and dimmed slightly. A warm outline marks the active panel.

## Voice, captions and music

The renderer accepts recorded or synthesized narration files. A reusable offline Windows helper produces scratch speech and word-start timestamps from a JSON array containing `narration` fields:

```powershell
./scripts/synthesize_vertical_voice.ps1 -Beats ./beats.json -Output ./voice -Voice 'Microsoft Zira Desktop'
```

The helper explicitly uses 16 kHz speech output so SAPI event timings and WAV time agree. It writes numbered WAVs and JSON word marks. Each mark contains `start_s`, `character`, and `length`. Group words into phrases and add the beat's voice delay when authoring captions. The local desktop voices are draft performances; voice replacement is the main creative finishing step before release. Rerun timing validation after any replacement.

Music is optional and supplied as an audio file; the existing `comic_agent.music` engine can generate a score with cues aligned to the new beat durations. Music is trimmed or padded, not looped automatically. Effects are deterministic synthesized air swells, low furnace pulses, and ceramic tones. Native clip sound is retained quietly during its beat. Narration ducks both native sound and music. Audio is mixed from separate voice, music, native and effects stems, then normalized toward -16 LUFS with a -1.5 dBTP processing target. The encoded master is measured again and residual level error corrected. This is a house target, not a platform requirement.

Caption text is constrained to two lines, kept away from the right-side controls, and exported as both burned-in text and SRT. Platform overlays vary; inspect the actual destination preview for final placement. Supplied ASS override syntax is treated as literal text.

## Native production integration

Put the portable edit in the story's top-level `postproduction` object (or a `$ref` to it). Register this plugin using the existing runtime harness mechanism:

```json
{
  "production_plugins": {
    "postproduction": {
      "factory": "comic_agent.postproduction:create",
      "settings": {
        "asset_manifest": "C:/path/to/manifest.json",
        "manifest_sha256": "THE_SHA256_OF_THAT_MANIFEST"
      }
    }
  }
}
```

In production mode the manifest pin is required, as are `video_sha256`, `voice_sha256`, `context_video_sha256`, and `music_sha256` for every supplied file of that type. Use `Get-FileHash -Algorithm SHA256` or `comic_agent.postproduction.sha256` to calculate them. The delivered `vertical-mockups/shell/runtime.json` and `vertical-mockups/cargo/runtime.json` already contain working local paths and pins. Production uses the project's `script.postproduction` edit, not the runtime manifest's `edit` field.

Submit the usual `run_production_engine` operation with `params.engine = "postproduction"` through `comic_agent op --project-dir ... --runtime-config ...`. The plugin returns the MP4, SRT, resolved edit, QC, narration text and five WAV stems to the normal artifact store. Existing human production review is preserved. Rendering is automatic; a successful technical export is not an editorial approval or a publication action.

Treat pinned runtime media as immutable. If media changes, update the hashes and runtime manifest pin, and submit a new operation ID. Existing operation IDs retain the pipeline's idempotent result. Runtime media is not part of the project's still-image change detection; do not mutate pinned files behind an already-reviewed operation.

## Validation and limits

QC checks complete decoding during loudness analysis, output size, constant average frame rate, H.264/yuv420p video, AAC at 48 kHz, duration, narration fit, final integrated loudness and true peak. Captions, hashes, input spans and focal positions are validated before encoding. Regression tests include mixed source frame rates, silent sources with audible held contexts, voice overflow, invalid captions, immutable assets, and the production review handoff.

Tests: `python -m pytest tests/agent/test_postproduction.py tests/agent/test_production.py tests/agent/test_music.py -q`.

This automates finishing from an authored edit. It does not yet perform semantic shot selection, face tracking, character consistency repair, expressive voice direction, automatic platform preview inspection, or publication. These are distinct from successful rendering. Review source animation, name pronunciation, crop choices and dramatic pacing before calling an episode production ready.
