# Reshoot review backend

`comic/reshoot.py` stores the review state for one comic in one JSON document.
It is intentionally independent of generation and assembly. Initialization,
review saves, validation, and review export are the only operations in this
phase. No function in the backend submits a ComfyUI job, edits a source PNG,
rewrites `prompts.json`, or writes inside the fixed assembled comic directory.

## Config location and initialization

Use one config below the selected comic's reshoot directory:

```text
<repo>/_local/reshoots/<comic_id>/reshoot.json
```

Nested verification configs are supported, for example
`_local/reshoots/example_comic/verification/backend_smoke.json`.
The write path is checked against the repository and script stem before a
directory, lock, or temporary file is created. Existing configs are never
overwritten by `initialize_config`.

```python
from comic.reshoot import initialize_config

config = initialize_config(
    repo_root,
    script_path,
    panel_dir,
    fixed_comic_dir,
    config_path,
)
```

Initialization cross-checks script IDs, manifest IDs, page/index fields,
output filenames, and the complete set of panel PNGs. It rejects duplicate,
missing, extra, symlinked, or out-of-directory images. It snapshots the
parsed script, complete prompt manifest, every image's SHA-256 and dimensions,
the original manifest record, and any embedded ComfyUI workflow. Embedded
CLIP prompts are retained separately from the submitted manifest prompt; a
discrepancy is indexed in `source.prompt_discrepancies` rather than silently
resolved.

The immutable root records include absolute paths for local UI use and
repository-relative aliases for portability:

```text
source.script_path / script_sha256 / script_snapshot
source.prompt_manifest_path / prompt_manifest_sha256 / prompt_manifest_snapshot
source.panel_root
assembly.protected_fixed_export_root / profile / page_width / recipe_status
assembly.source_to_fixed
```

`assembly.source_to_fixed` has an entry for every panel. Unknown fixed
positions use explicit null fields and `verified: false`; a source page number
is never treated as a fixed page by position. The parallel aliases
`source_to_fixed_mapping`, `source_to_fixed_panel_mapping`, and `mapping` are
provided for UI clients. Fixed pages are read and hashed only. A recipe
verification file can be attached to an in-memory config with
`attach_assembly_verification(config, evidence_path)`; the helper verifies its
script digest, fixed-root containment, page dimensions, and page files before
recording it. Aenar 1's verified classic/3600 evidence can therefore be
attached without hardcoding that mapping for another comic.

## Panel record

`panels` is keyed by stable source panel ID and preserves all records on every
save. Each record has these sections:

```text
source:
  image_path, image_sha256, image_size
  original_prompt, embedded_prompt(s), workflow, settings
  manifest_record, png_metadata
intention:
  scene, shot, character, characters, character_traits
  caption, dialogue, first_frame_action
  source_page, source_panel_index, required_objects, relationships
review:
  status, issues, qa_notes, user_notes, llm_notes
  priority, selected_for_reshoot
prompt_override:
  text, revision, reviewed_revision, reviewed_by
generation_override: null or an explicit future settings object
candidates: []
selected_candidate: null
revision: 0
```

`effective_prompt(panel)` returns `prompt_override.text` byte-for-byte when it
is not null. It does not compile, strip, append scene text, or substitute
`positive_extra`; otherwise it returns the immutable original prompt. Prompt
revision changes invalidate old candidate eligibility. Changing notes, issues,
status, or reshoot selection clears `reviewed_revision`; old candidate
records remain available.

The flat save API accepts only the following fields: `user_notes`, `qa_notes`,
`issues`, `priority`, `selected_for_reshoot`, `status`, `prompt_text`,
`llm_notes`, and `mark_prompt_reviewed`. Issues may be a structured list of
objects, as used by QA, or a text value from the review helper. Status values
are `unreviewed`, `keep`, `reshoot`, and `needs_detail`. Review priorities are
`low`, `medium`, `high`, `critical`, or `urgent`; an empty UI priority is saved
as null. Unknown IDs and immutable fields are rejected. An empty effective
prompt can never be marked reviewed, and only `actor="llm"` may set
`mark_prompt_reviewed=true`.

```python
from comic.reshoot import save_panel_updates

saved = save_panel_updates(
    config_path,
    {"p0403": {
        "issues": [{"category": "objects", "observation": "five sockets unclear"}],
        "selected_for_reshoot": True,
        "status": "reshoot",
    }},
    {"p0403": 0},
    actor="qa",
)
```

Saves take an advisory per-config operation lock, compare only the touched
panel revisions, and write a complete replacement JSON through a same-directory
temporary file and `os.replace`. Thus a stale editor on panel A does not
clobber a concurrent edit on panel B, while a stale edit to panel A raises
`RevisionConflictError`. The root `revision` increments once per nonempty
save and each touched panel revision increments once.

`validate_config(config, check_sources=False)` checks the JSON shape and the
cross-consistency of script, manifest, embedded prompt, workflow, intention,
and panel snapshots. With `check_sources=True` it additionally checks current
file hashes, dimensions, embedded workflows, and recorded verified fixed pages.
It returns human-readable errors and does not mutate the config. `load_config`
also returns a deep copy, so callers cannot accidentally alter loaded state.

## CLI

The one-comic launcher is `scripts/reshoot_comics.py`:

```text
python scripts/reshoot_comics.py init \
  --repo-root <repo> --script <script.json> --panel-dir <panels> \
  --fixed-comic-dir <fixed-export> --config <reshoot.json>
python scripts/reshoot_comics.py validate --config <reshoot.json> --check-sources
python scripts/reshoot_comics.py status --config <reshoot.json>
python scripts/reshoot_comics.py run --config <reshoot.json> \
  --round <stable-round-id> --dry-run
python scripts/reshoot_comics.py run --config <reshoot.json> \
  --round <stable-round-id> --comfy-url http://127.0.0.1:8188 --fail-fast
python scripts/reshoot_comics.py export-review --config <reshoot.json> \
  --output review.json
```

Review exports are read-only summaries and may only be created as new files
inside the config directory. Existing files, the live config, and reserved
source/evidence names are never overwritten.

`run --dry-run` validates current source hashes, selected/reviewed prompts, and
all stored workflow graphs without writing a round or contacting ComfyUI. A
real `run` writes each attempt under `rounds/<round>/candidates/<panel>/`, saves
the exact effective prompt and graph, writes durable request/job ledgers before
queueing, and resumes known jobs without submitting duplicates. Completed PNGs
must decode at the immutable source dimensions. Candidate records begin as
ineligible and QA-unreviewed; generation never replaces a canonical panel.
`--retry-failed` is explicit and creates a new immutable attempt.

`apply`, `rollback`, and `assemble` remain absent until their transaction and
reassembly implementations are reviewed.

## Verification and limitations

`tests/test_reshoot_config.py` exercises disposable initialization, exact
multiline prompt persistence, untouched-panel isolation, disjoint/stale
revision behavior, review invalidation, empty certification rejection, bad
IDs/paths, source-drift reporting, source-byte preservation, exact prompt
delivery, no-write preflight, isolated idempotent candidates, and interrupted
known-job resume without requeue. The backend does not implement canonical
replacement, rollback, or assembly rendering. A config with no assembly evidence
records fixed page metadata as `recipe_status: "unresolved"` and keeps every
fixed position explicitly unresolved.
