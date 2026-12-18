# Modular production and the main orchestrator

The main orchestrator uses two read interfaces over one project:

- **Overview:** all seven engines, applicable/skipped stages, dependencies,
  configuration, current scene/shot versions, jobs, QA, workflow state, and latest
  engine operations. Edited shot specs mark old images/approvals as stale.
- **Continuous view:** a durable live event feed with monotonically increasing
  cursors, operation requests/results, actor attribution, and existing job/QA
  events. This is the orchestrator's production feed, also available to humans.

The seven engine interfaces are reference, script, image, QA, animation, music,
and postproduction. Every interface has human and agent access. Existing native
operations remain available; `run_production_engine` is the common plugin call
for additional implementations. There is no separate human state store.

## Script and external configuration

See `configs/production-example/script.json` for an executable planning example.
It points to separate story, character, orchestrator, and engine JSON files:

```json
{
  "title": "My production",
  "pages": {"$ref": "story/pages.json"},
  "characters": {"$ref": "story/characters.json"},
  "production": {
    "schema_version": 1,
    "orchestrator": {"$ref": "engines/orchestrator.json"},
    "engines": {
      "image": {"$ref": "engines/image.json"},
      "qa": {"$ref": "engines/qa.json"}
    }
  }
}
```

References resolve relative to the containing JSON file and must stay inside the
root script directory. Nested references are supported; cycles, missing active
files, unknown engines, and incorrect optional `sha256` pins fail validation.
Keep `production` and its `engines` map inline so stage selection is available
before loading individual engine files. Ordinary media-path strings retain the
legacy convention of being relative to the root script directory.

An absent `music` section skips the music engine completely. Its config is not
read, its plugin is not imported, and no music staging directory or job is
created. Supplying a music engine configuration alone does not request music.
Add a root `music` object (which can itself use `$ref`) to request it. Animation
is requested by a root `movie` object or a panel `animation` block. `false`,
`null`, or `{"enabled": false}` disables an optional story section. Individual
engine configs can also specify `enabled: false`. Disabled stages are omitted
from downstream dependency lists.

Import stores the resolved script, exact loaded JSON files, and a SHA-256 lock
as immutable project artifacts. Editing source configs afterwards does not
silently change an imported production. Import a new project for a changed
source configuration; use the existing rewrite operations for live shot edits.

Export keeps the legacy `comic.json` and additionally writes `production.json`,
modular JSON files under `production/`, and `production.lock.json`. Exported
references pin the saved bytes. To edit a module intentionally, update or remove
its corresponding pin before importing the new revision. Exports refuse to
overwrite edited modules. These locks reproduce JSON inputs; actual render
reproducibility also depends on pinned models, seeds, provider versions, and
available media. Existing image artifacts retain their own content hashes.

## Main orchestrator commands

```powershell
comic-agent production plan --script configs/production-example/script.json
comic-agent project import --project-dir C:/projects/example --script configs/production-example/script.json
comic-agent production overview --project-dir C:/projects/example
comic-agent production feed --project-dir C:/projects/example --after 0 --follow
```

Overview captures its snapshot and cursor together. An agent can take that cursor
and call `production feed --after <cursor>` repeatedly for bounded pages, without
`--follow`. Humans can use `--follow` for JSONL output in a terminal. Idle follow
mode stays quiet. Save the last cursor and resume after it following a disconnect.

The `production.orchestrator` object describes the main host harness; it does
not launch another agent implicitly. The host reads these interfaces and uses
`comic-agent op` to act. Human callers use that same interface with
`requested_by.kind: human`. Actor fields are local audit attribution, not an
authentication system.

Image engine configuration supplies defaults to the existing visual-QA workflow
for supported generation parameters. QA configuration may contain `budget`.
Explicit operation parameters/CLI arguments override these defaults. Other
engine configuration is passed to its production plugin. Native reference/script
editing continues through `register_context`, `rewrite_shot`, and `rewrite_prompt`.

## Plug in engine implementations

Use an explicitly selected runtime configuration:

```json
{
  "production_plugins": {
    "music": {"factory": "my_music_engine:create", "settings": {"model": "pinned-model-version"}},
    "animation": {"factory": "my_animation_engine:create", "settings": {}}
  }
}
```

Factories are loaded only when that enabled engine is run. Supply the file via
`comic-agent op --runtime-config runtime.json --project-dir ...`. A plugin
implements `execute(request, *, staging_dir)` and returns `AdapterResult` or its
JSON-compatible dictionary. The request includes the engine, operation/actor,
resolved live script, engine config, current image/reference artifact paths,
script/input fingerprints, and runtime fingerprint.
Write outputs inside the supplied staging directory and return their paths;
the runtime stores them immutably. Include model/version/seed details in result
provenance. Plugin outputs do not silently rewrite the canonical shot graph:
the orchestrator applies native editing operations when adopting those changes.

```json
{
  "op": "run_production_engine",
  "target": {"project_id": "prj_example"},
  "params": {"engine": "music", "action": "run"},
  "requested_by": {"kind": "agent", "id": "main-orchestrator"}
}
```

Music includes a built-in procedural WAV renderer; see [MUSIC.md](MUSIC.md).
An unconfigured active engine without a built-in implementation returns
`engine_unavailable` with its native operations. Existing Comfy/movie backends
still require their live runtime or a connecting plugin.

Animation requires current approved stills. Successful animation/music/
postproduction plugin output returns `needs_human` with immutable artifacts.
A human reviews it through the same engine interface:

```json
{
  "op": "run_production_engine",
  "target": {"project_id": "prj_example"},
  "params": {"engine": "music", "action": "review", "result_operation_id": "<run UUID>", "verdict": "approve"},
  "requested_by": {"kind": "human", "id": "editor"}
}
```

`revise` is also a valid verdict. Review checks artifact integrity, matching
scope, and the current script/input fingerprint. Changes to images or registered
direction invalidate pending outputs conservatively across the project. Old outputs remain available.
Repeating an operation ID reuses its result; failures or uncertain calls are not
automatically repeated. Use a new operation after inspecting unresolved work.
The plugin interface is synchronous and plugins own timeout/cancellation and
remote reconciliation. The overview's dependencies guide the main orchestrator;
it does not automatically schedule all engines. Keep one main orchestrator
while using the existing leased workers for parallel image generation.
