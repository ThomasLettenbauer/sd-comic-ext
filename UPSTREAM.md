# sd-comic-ext

Script-driven comic and movie tools: an A1111 WebUI extension, standalone ComfyUI bridge scripts, and a versioned local agent runtime for generation, review and recovery.

## Choose an entry point

| Entry point | What you use it for | Start here |
| --- | --- | --- |
| A1111 Comic Generator tab | Panels, lettering, page layout, PDF/CBZ and movie UI | Installation below |
| Standalone ComfyUI scripts | Krea stills, reshoots and offline H3 graph export | [Bridge scripts](docs/COMFYUI_SCRIPTS.md) |
| `comic-agent` | Versioned projects, workers, bounded review/revision loops | [Agent runtime](docs/agent-native/README.md) |
| `control-comic` / `comic` | JSON inspection, verification, evidence and recovery | [Verification guide](docs/agent-native/VERIFICATION.md) |

See the [documentation index](docs/README.md) for all operating guides. Generation backends, models, agent harnesses and FFmpeg are configured separately; installing this repository does not install or start them.

## What it does

- **Script-driven generation** — characters, layouts, scenes, camera angles, and dialogue in a single JSON file
- **12 page layouts** — splash, wide focus, two/three row, tall split, L-shapes, staircase, 2×2 grid, T-top/bottom, strip
- **Multi-candidate scoring** — generate N candidates per panel, auto-pick the best on sharpness, aesthetics, and CLIP content match
- **Scene-based seeding** — panels sharing a scene tag get consistent lighting and palette via deterministic seeds
- **img2img chaining** — reference earlier panels as init images for pose-to-pose continuity
- **Composite mode** — generate background and character separately, then rembg-mask the character onto the background
- **Camera vocabulary** — 11 shot types with diction variants, auto-inferred from scene text
- **Page assembly** — PIL-based layout engine with styleable caption boxes and speech/thought/shout/whisper bubbles, positioned per panel on a 9-grid
- **Visual lettering editor** — layer multiple bubbles, captions, exclamations, and boxless SFX with font, color, size, rotation, and placement controls
- **Export** — PDF and CBZ

## Requirements

- [A1111 WebUI](https://github.com/AUTOMATIC1111/stable-diffusion-webui) for the UI path; the extension calls `modules.processing` directly, so no API flag is needed. Compatibility depends on the installed WebUI and optional extensions.
- Python 3.10+
- Character LoRAs with activation text when requested by your script; environment-only scripts can omit them
- [ADetailer](https://github.com/Bing-su/adetailer) (optional, recommended for face quality)

## Installation

Clone into your A1111 extensions folder:

```
cd stable-diffusion-webui/extensions
git clone https://github.com/Graceus777/sd-comic-ext.git
```

Restart the WebUI. `rembg` and `Pillow` install automatically on first launch via `install.py`. A **Comic Generator** tab appears with five sub-tabs: **Comic**, **Movie**, **Font Editor**, **Touchup**, and **Assembly**.

## Authoring a script

You have three ways to build a script, and you can mix them freely.

### 1. Script Wizard (scaffold a template)

An accordion at the top of the Comic tab. Pick up to 4 characters (read from `models/Lora/` card JSONs), choose a format (Strip / Short Story / Chapter), click **Apply Template**. The editor below fills with a valid JSON scaffold — panels with empty scene/shot/dialogue/caption fields ready to be filled in by you or an LLM.

### 2. Build Page (form-driven page authoring)

The Build Page form on the right side of the Comic tab is the quickest way to author a page without remembering JSON field names. Pick a layout, fill in the per-panel fields (character key, scene, shot type, dialogue, caption, extra prompt tokens), hit **Add Page**, and a properly-formed page block appends to the script editor on the left. Chain pages by changing the layout and repeating.

### 3. Write JSON directly

If you want full control, edit JSON in the Script Editor. The format is described below.

### Validate & Preview

Before you commit to a long generation run, click **Validate & Preview**. It parses the JSON, surfaces syntax errors with exact locations, confirms required fields are present, and — critically — flags layout/panel-count mismatches (e.g. `l_right` with only 2 panels). On success you get a panel-by-panel breakdown of what will be generated.

## Script format

```json
{
  "title": "My Comic",
  "characters": {
    "character_name": {
      "lora": "LoraFilename",
      "activation": "trigger words here",
      "weight": 0.85
    }
  },
  "generation": {
    "steps": 30,
    "cfg": 7.0,
    "width": 1024,
    "height": 1280,
    "sampler": "Euler a"
  },
  "pages": [
    {
      "layout": "splash",
      "panels": [
        {
          "id": "p0101",
          "character": "character_name",
          "scene": "description of what the camera sees",
          "shot": "medium",
          "scene_tag": "kitchen_night",
          "dialogue": "optional speech bubble text",
          "caption": "optional narrator caption"
        }
      ]
    }
  ]
}
```

Useful panel fields beyond the basics:

- `no_character: true` — environment-only panel; LoRA excluded, person tags stripped, "no people, scenery" appended
- `scene_tag` — groups panels on a deterministic seed so they share lighting and palette
- `init_from` + `init_denoise` — chain img2img from an earlier panel for pose continuity
- `reuse` — skip generation and reuse an existing image on disk
- `_comment` fields are ignored by the parser

### Movie rendering

Movie support is additive: author animation instructions in the optional
`movie` and panel `animation` blocks, generate the still comic panels as usual,
then render only the panels with animation blocks into ordered MiniMax H3 clips.
Use per-panel `animation.duration_scale` to control timeline pacing without
rerendering MiniMax (`5` turns 6 generated seconds into 30 timeline seconds;
`0.2` turns them into 1.2 seconds). For heavily slowed ambient shots,
`animation.interpolation_factor` may be set from `2` through `4` to synthesize
more transitional frames before retiming; the delivered movie still uses the
configured `movie.fps`.
The shared contract, defaults, inheritance rules, and complete portable example
are documented in the [Movie script contract](docs/MOVIE_SCRIPT.md). Scripts
must not contain local filesystem paths or ComfyUI URLs; supply those at run
time.

The **Movie** sub-tab compiles a plan from the script and a directory of clean
panel images. It prints the resolved shot, prompt, duration, seeds, dimensions,
and output clip for every animated panel. **Compile / Dry Run** makes no
ComfyUI request and generates no clips. The same tab can test the ComfyUI
connection, generate selected panels, resume matching work, retry failures,
stop cooperatively, review completed clips, and assemble the final movie.

Movie rendering requires a reachable [ComfyUI](https://github.com/comfyanonymous/ComfyUI)
instance with the MiniMax H3 nodes and model files used by the movie backend.
These are optional requirements for the comic-only workflow. **Resume All**
reuses a clip only when its source image, compiled prompt, seeds, backend/model
settings, dimensions, duration, and versions still match. **Assemble Movie**
creates the final MP4 in script order and burns subtitles generated from panel
captions/dialogue. Assembly requires `ffmpeg` and `ffprobe` on `PATH`, or their
paths supplied in the Movie tab.

Scripts without a `movie` object and without panel `animation` blocks remain
valid legacy comic scripts. They continue through the existing still-panel,
lettering, page-assembly, and export workflow without requiring ComfyUI,
MiniMax H3, or FFmpeg.

### Lettering editor, fonts, bubbles, and effects

The **Font Editor** sub-tab is a visual lettering editor for text placement. Click **Refresh Panels**, choose a panel and layer, then edit and preview its preset, font family, 9-grid position, X/Y nudge, width, size, rotation, text color, and outline color. **Apply to Script** updates the selected dialogue/caption layer; **Add as New Layer** adds another independent bubble or effect. A panel can have any number of extra layers.

See the [Font Editor guide](docs/FONT_EDITOR.md) for the complete workflow, preset reference, JSON schema, and troubleshooting.

Built-in presets include:

- Bubbles: `speech`, `thought`, `shout` (exclamation burst), `whisper`, and `radio`
- Captions: `narration`, `caption_box`, `yellow_box`, and `parchment`
- Boxless effects: `sfx`, `sfx_speed`, `sfx_horror`, `sfx_electric`, and `sfx_subtle`
- Font families: comic, handwritten, impact/display, sans, serif, and monospace

Drop `.ttf`, `.otf`, or `.ttc` files into `sd-comic-ext/fonts/` and restart/reload the extension to expose them as **Custom** font choices. Scripts store a logical font name rather than a machine-specific system path.

The **Build Page** form also exposes preset and 9-grid position dropdowns. Scripts can use the full set of legacy dialogue/caption overrides:

- `dialogue_style` / `caption_style`
- `dialogue_anchor` / `caption_anchor`: `top-left`, `top-center`, `top-right`, `center-left`, `center`, `center-right`, `bottom-left`, `bottom-center`, or `bottom-right`
- `dialogue_offset` / `caption_offset`: `[x, y]` nudge as percentages of panel size
- `dialogue_width` / `caption_width`: layer width as a panel percentage
- `dialogue_font_size` / `caption_font_size`: base pixels at a 1200px panel width
- `dialogue_font` / `caption_font`, `*_rotation`, `*_color`, and `*_outline_color`

Independent layers are stored under `lettering` and render after caption/dialogue:

```json
{
  "id": "p0101",
  "scene": "hero braces against the blast",
  "dialogue": "Not today!",
  "dialogue_style": "shout",
  "dialogue_anchor": "top-center",
  "lettering": [
    {
      "id": "fx1",
      "text": "KRA-KOOM!",
      "style": "sfx_electric",
      "font": "impact",
      "anchor": "center-right",
      "offset": [-4, 3],
      "width": 58,
      "font_size": 68,
      "rotation": 8,
      "color": "#ffffff",
      "outline_color": "#2355e6"
    }
  ]
}
```

## Assembly and export

The **Assembly** sub-tab lets you re-assemble pages from an existing script + image directory without regenerating panels — useful when iterating on layouts or captions. Export the finished comic as PDF or CBZ.

## License

MIT

### Vertical finishing templates

Four reusable post-production templates turn existing animated clips into narrated phone-format edits with captions, music ducking, effects, isolated audio stems and automated export QC. See the [vertical post-production guide](docs/VERTICAL_POSTPRODUCTION.md).
