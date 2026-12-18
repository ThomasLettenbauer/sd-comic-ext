# Movie script contract

This document defines the additive movie/animation contract for comic script JSON.
It does not replace the existing comic script format. A script that has no `movie`
object and no panel `animation` object is still a valid legacy script and keeps its
current image-generation and lettering behavior.

## Where the movie fields live

The root script may contain one optional `movie` object. Each panel in the existing
`pages[*].panels` array may contain one optional `animation` object. All existing
root, page, and panel fields may remain alongside these objects.

```text
script
├── movie                         optional
└── pages[*].panels[*]
    └── animation                 optional
```

The movie fields describe a video render of a generated panel; they do not change
how the still comic panel is generated. In particular, `scene`, `shot`,
`positive_extra`, and `negative_extra` retain their legacy image-generation
meaning. Animation instructions belong under `animation`.

## Top-level `movie`

`movie` is an object. Every property is optional when the object is present; an
omitted property uses the contract default below.

| Property | JSON type | Default | Meaning and validation |
| --- | --- | --- | --- |
| `backend` | string | `"minimax_h3"` | Movie backend identifier. `"minimax_h3"` is the supported value for this contract; reject other values rather than silently selecting a different backend. |
| `fps` | integer | `24` | Output video frame rate. It must be a positive JSON integer; do not accept a fractional value or silently coerce a string. |
| `default_duration_s` | number | `5` | Duration, in seconds, inherited by an animated panel that omits `animation.duration_s`. It must be finite and greater than zero. |
| `seed_strategy` | string | `"derive_from_image"` | Seed behavior when a panel does not provide `animation.seed`. `"derive_from_image"` is the supported value: derive a deterministic seed from the panel image rather than storing a machine-specific seed source. |
| `native_audio` | boolean | `false` | Whether the backend should produce native audio. The default is silent video. An `audio_prompt` is only effective when this resolves to `true`; it must not implicitly turn audio on. |
| `max_segment_duration_s` | number, optional | `8` | Maximum duration of one provider animation request. Longer continuous shots are split into image-to-video segments and restarted from each extracted last frame. Must be finite and greater than zero. |
| `chain_overlap_s` | number, optional | `0` | Optional overlap used by the post-processing orchestration timeline. It must be nonnegative and shorter than the chain segment duration. |
| `timeline` | object, optional | no manifest options | Optional final-render metadata (`enabled`, `transition_s`, `width`, `height`, `fps`, `format`). The runtime writes a `.timeline.json` manifest when a chain is rendered. |

The defaults apply even when `movie` is omitted. Thus an animated panel can use
the contract defaults without a `movie` block, although including `movie` makes
the intended settings explicit.

## Per-panel `animation`

`animation` is an object attached directly to one panel. Its presence opts that
panel into movie rendering; its absence means that panel has no requested movie
clip. It may coexist with any legacy panel fields.

| Property | JSON type | Default / inheritance | Meaning and validation |
| --- | --- | --- | --- |
| `prompt` | string | required for an enabled animation block | Animation instruction applied to the panel image. It must be nonempty, describe the intended temporal change, and preserve the pictured subjects and composition. |
| `negative_prompt` | string | empty / backend default | Animation-specific negative instruction. The spelling is exactly `negative_prompt`; there is no `avoid` field or alias. If `avoid` is present, validation must fail rather than reinterpret it. |
| `camera_motion` | string | no camera-motion instruction | Supported human-readable camera directions include `"locked off"`, `"slow lateral track left"`, `"slow lateral track right"`, `"gentle push in"`, `"slow push in"`, `"gentle pull out"`, `"slow pull out"`, `"pan left"`, `"pan right"`, `"tilt up"`, `"tilt down"`, `"zoom in"`, and `"zoom out"`. An omitted value requests no additional camera direction. |
| `duration_s` | number | `movie.default_duration_s` (or `5`) | Per-panel duration in seconds. It must be finite and greater than zero. |
| `duration_scale` | number | `1` | Assembly-time playback/timeline multiplier. Final shot duration is `duration_s * duration_scale`; for example, `5` turns a 6-second generation into a 30-second shot, while `0.2` turns it into a 1.2-second action beat. It must be finite and greater than zero. Changing it does not rerender MiniMax output. |
| `interpolation_factor` | integer | `1` | Assembly-time frame interpolation multiplier from `1` through `4`. Values above `1` synthesize intermediate frames before retiming, while the final movie remains at `movie.fps`. A value of `2` is useful for substantially slowed ambient shots. Changing it does not rerender MiniMax output. |
| `seed` | integer, optional | derived from the panel image | Explicit deterministic seed for this panel. It must be a JSON integer, not a fractional number, numeric string, or boolean. When absent, apply `seed_strategy`. Backend-specific range checks may be reported as validation errors. |
| `audio_prompt` | string | no audio instruction | Sound or ambience instruction for the clip. It is ignored (or reported as inactive) when effective `movie.native_audio` is `false`; the field never enables audio by itself. |
| `chain` | object, optional | no chain | Per-panel still/animation/still stages and long-shot segmentation controls. See the chain section below. `stages`/`segments` and the scalar shorthand fields may be placed directly under `animation` as aliases. |

## Continuous shot chains

The optional `animation.chain` block extends one panel into an ordered
post-processing chain. It is useful when a provider's safe request length is
shorter than the intended shot. `max_segment_duration_s` defaults to `8`, so a
20-second continuous animation is planned as `8 + 8 + 4` seconds. Each
animation segment starts from the extracted last frame of the previous stage;
the first stage starts from the clean panel still.

```json
{
  "movie": {
    "max_segment_duration_s": 8,
    "chain_overlap_s": 0
  },
  "animation": {
    "prompt": "Ash moves continuously without changing the room.",
    "duration_s": 18,
    "chain": {
      "mode": "continuous",
      "segment_duration_s": 8,
      "start_still_s": 1,
      "end_still_s": 1,
      "stages": [
        {"type": "still_image", "duration_s": 1},
        {"type": "animation", "duration_s": 8, "prompt": "Ash crosses the windows."},
        {"type": "animation", "duration_s": 8, "prompt": "The same ash continues its path."},
        {"type": "still_image", "duration_s": 1}
      ]
    }
  }
}
```

`type` accepts `still_image` (also `still`, `image`, or `hold`) and
`animation` (also `img2video` or `video`). `stages` and `segments` are aliases;
the top-level animation shorthand `continuous`, `segment_duration_s`,
`start_still_s`, and `end_still_s` is also accepted. A stage's `source` may be
`panel`/`reference`, `last_frame`/`previous`, or a runtime path supplied by the
caller. Runtime paths are not portable script data and should normally be
left to the chain runner.

The chain planner emits a timeline manifest beside the final movie. It records
each stage's absolute start/end window, parent panel, source clip, audio flag,
and overlap metadata. The `comic.movie.audio.remux_audio` helper can then
replace the assembled video's audio with a separately designed ambience or
dialogue track while stream-copying the video.

The contract keeps `prompt`, `negative_prompt`, and `audio_prompt` as free-form
strings. `camera_motion` uses the supported values listed above so that
renderers can apply the same camera semantics consistently without changing
the script shape.

## Effective values and inheritance

Resolve settings in this order:

1. Start with the movie defaults (`minimax_h3`, 24 fps, 5 seconds,
   `derive_from_image`, and silent output).
2. Overlay properties present in the optional root `movie` object.
3. For a panel with `animation`, use its `duration_s` when present; otherwise
   inherit the resolved `movie.default_duration_s`.
4. Generate `duration_s` seconds in the movie backend. During assembly, compute
   the shot's timeline duration as `duration_s * duration_scale`.
5. When `interpolation_factor` is greater than `1`, synthesize intermediate
   frames at `movie.fps * interpolation_factor` before retiming, then deliver
   the assembled movie at the normal `movie.fps`.
6. For a panel with `animation.seed`, use that integer; otherwise derive the
   seed from the source panel image using the resolved `seed_strategy`.
7. Use `audio_prompt` only if the resolved `native_audio` is `true`.

`interpolation_factor` improves temporal smoothness but does not invent new
story action. For example, a 7-second, 24 fps generation with factor `2` has
roughly 14 seconds' worth of distinct original/interpolated frames at 24 fps;
if `duration_scale` makes the final shot longer than that, the remaining
extension is still slow motion. Use longer native generation when the scene
needs genuinely new motion rather than a longer atmospheric hold.

There is no inheritance from one panel's animation object to another. A panel's
`animation` instructions apply only to that panel. A panel without `animation`
is not animated, even when another panel has animation settings.

The source image, output directory, model files, ComfyUI endpoint, and any other
machine-specific runtime configuration are supplied by the runner/environment.
They are not script fields. Do not put absolute or home-relative local paths, nor
ComfyUI HTTP/WebSocket endpoint URLs, in a committed script or fixture. This keeps
scripts portable across machines and backends.

## Validation expectations

A validator should:

- Parse a JSON object and run the existing legacy script validation unchanged.
- Treat absent `movie` and absent panel `animation` as valid legacy behavior.
- Require `movie`, when present, to be an object; reject unknown movie keys
  (apart from the repository's existing `_comment` convention).
- Require `animation`, when present, to be an object; reject unknown animation
  keys, including `avoid`.
- Enforce the types and value constraints in the tables. In particular, require
  a nonempty `animation.prompt` for an enabled block; reject `fps` and `seed`
  booleans/fractions, unsupported `camera_motion` values, non-positive
  durations or duration scales, interpolation factors outside `1..4`, and
  non-string prompt fields; do not silently coerce malformed values.
- Reject a `backend` or `seed_strategy` value that is not supported by this
  contract.
- Check script strings and fields for machine-specific paths and ComfyUI URLs;
  runtime paths and endpoints belong in command-line/configuration inputs.
- Warn when a nonempty `audio_prompt` is present while effective
  `native_audio` is false, because it will not produce audio under the default
  settings.

Legacy fields remain authoritative for still-panel generation. For example,
legacy `negative_extra` is not an alias for animation `negative_prompt`, and an
unknown legacy field outside these new objects should be handled according to
the existing parser's compatibility rules.

## Complete example

This is a complete, portable script containing legacy comic fields plus two
animated panels. The second panel demonstrates inheritance of the five-second
default duration and image-derived seed; panels without `animation` remain valid
legacy still-only panels.

```json
{
  "title": "The Cold Geometry - Movie Sample",
  "characters": {
    "scout": {
      "lora": "",
      "activation": "young scout in a black winter cloak",
      "weight": 0.8
    }
  },
  "generation": {
    "steps": 30,
    "cfg": 6.5,
    "width": 1024,
    "height": 1280,
    "sampler": "DPM++ 2M Karras"
  },
  "movie": {
    "backend": "minimax_h3",
    "fps": 24,
    "default_duration_s": 5,
    "seed_strategy": "derive_from_image",
    "native_audio": false
  },
  "pages": [
    {
      "layout": "two_row",
      "panels": [
        {
          "id": "p0101",
          "character": "scout",
          "scene": "A lone scout crosses a snow-covered pine clearing at blue dusk.",
          "shot": "wide",
          "caption": "The road behind him disappeared.",
          "animation": {
            "prompt": "Snow moves steadily across the clearing while the scout's cloak reacts subtly to the wind; preserve his identity, pose, and the illustrated composition.",
            "negative_prompt": "camera cuts, subject morphing, extra people, extra limbs, repeated motion, text, watermark",
            "camera_motion": "locked off",
            "duration_s": 4.5,
            "duration_scale": 2,
            "interpolation_factor": 2,
            "seed": 310101,
            "audio_prompt": "Low winter wind and soft snow hiss; no voices or music."
          }
        },
        {
          "id": "p0102",
          "no_character": true,
          "scene": "An empty trail of boot prints fades beneath fresh windblown snow between black pine trunks.",
          "shot": "insert",
          "negative_extra": "people, animals, vehicles",
          "animation": {
            "prompt": "Loose powder drifts diagonally through the frame and gradually softens the nearest boot prints; keep the trees, trail, lighting, and composition stable.",
            "negative_prompt": "new footprints, moving trees, camera shake, zoom, reversal, people, text, watermark",
            "camera_motion": "slow push in",
            "duration_scale": 0.75,
            "interpolation_factor": 1,
            "audio_prompt": "Sparse wind over packed snow with no speech."
          }
        }
      ]
    }
  ]
}
```
