# Verification and evidence for comic agents

`control-comic` is the harness-independent control surface for the comic
pipeline. It turns the existing project graph, content-addressed artifacts,
review packets, and production operations into a stable loop that any agent can
drive:

```text
AGENT → DO → OBSERVE → PROVE → (semantic review) → RECOVER → DO
```

The CLI is the source of truth. Codex, Goose, Grok, Cline, and other harnesses
may wrap it, but they must not own production state or encode private paths in
prompts.

## Start with JSON

Use the installed `control-comic` command (or its `comic` alias) and keep stdout
machine-readable:

```powershell
control-comic features --json
control-comic script validate .\script.json --json
control-comic inspect --project-dir C:\projects\witch-agent --json
```

Each invocation emits exactly one JSON object. Logs and progress go to stderr.
The object includes a versioned command name, status, checks, inspected or
produced artifacts, evidence references, and recovery suggestions. Stable exit
codes are:

| Code | Meaning |
| ---: | --- |
| 0 | The command completed and deterministic requirements passed. |
| 1 | Invocation or operational failure; inspect `errors` and `recovery`. |
| 2 | Deterministic proof failed. |
| 3 | Technical evidence is available, but semantic evaluation is required. |

An action returning code 0 is not proof that the resulting media is correct.
Always run the corresponding observe/prove command.

## The four-part contract

### DO

Perform one bounded action against an explicit project and target. Friendly
commands translate to the existing operation engine rather than bypassing its
idempotence, leases, optimistic revisions, and content-addressed artifacts.

```text
control-comic generate SHOT_ID --project-dir PROJECT --dry-run --json
```

Dry-run must not create a database row, queue job, artifact, provider request,
or filesystem output. Destructive commands such as cleanup require an explicit
`--apply`.

### OBSERVE

Read the artifact produced by the real pipeline. Prefer exact native/legacy IDs,
artifact IDs, version IDs, and hashes over filenames. Useful observations
include current working/approved pointers, spec freshness, adjacent-panel
ordering, and provider provenance. Use `verify panel` and `probe` for image or
media dimensions and decode status.

```text
control-comic inspect SHOT_ID --project-dir PROJECT --json
control-comic evidence SHOT_ID --project-dir PROJECT --json
control-comic contact-sheet FIRST:LAST --project-dir PROJECT \
  --out EVIDENCE_PATH --json
```

An observation names what was inspected; it does not silently select a fuzzy
match or repair an inconsistent project.

### PROVE

Separate deterministic facts from semantic judgment.

Deterministic checks can establish:

- script schema, `$ref` resolution, IDs, cycles, and path confinement;
- artifact existence, content hash, decode, dimensions, and expected aspect;
- working/approved pointer and shot-spec/version identity;
- seed, prompt, input, workflow, and adapter provenance;
- duplicate/reuse policy, expected panel coverage, and contact-sheet order;
- video/audio decode, codec, pixel format, frame rate, duration, streams, and
  assembly coverage when media probing is requested.

Semantic review decides whether the image satisfies composition, identity,
continuity, prompt fidelity, and visible artifact criteria. Panel verification
does not ingest semantic reviews in this slice: it reports
`semantic_status: not_run`, a top-level `pass` or `warn`, and exit code `0`.
Continuity verification does produce the external evaluator handoff; without an
ingested review it reports `needs_human` and exit code `3`.

```text
control-comic verify panel SHOT_ID --project-dir PROJECT --json
control-comic verify continuity FIRST SECOND --project-dir PROJECT --json
```

The standard evidence packet contains authored description/spec, generated
panel, adjacent panels, identity/reference images, exact artifact IDs and
hashes, deterministic check results, and verifier/tool provenance. Persistent
manifests path-redact local roots; raw local evidence and source paths remain
private and must not be published or sent to a remote evaluator unchanged. Use
the fixed external semantic handoff in
[`agent/verification/comic.md`](../../agent/verification/comic.md).

### RECOVER

Return a bounded next action instead of guessing or mutating state in the
harness. Typical recovery choices are:

- reconcile an uncertain external job;
- regenerate into a new immutable candidate;
- rewrite a prompt or select a working version through the operation API;
- rerun evidence after a stale packet;
- run `doctor` and quarantine an individually enumerated staging file.

```text
control-comic doctor --project-dir PROJECT --runtime-config RUNTIME \
  --ffmpeg FFMPEG --ffprobe FFPROBE --json
control-comic cleanup --project-dir PROJECT --json       # dry-run
control-comic cleanup --project-dir PROJECT --apply --json
```

Doctor is read-only by default. It checks schema/database integrity, registered
artifact and pointer integrity, QA links, active jobs, staging, runtime
configuration, and configured tool availability. Cleanup is a dry-run by
default, confined to individually validated files below the explicit project
directory, refuses reparse-point traversal, protects active operations, and
never removes source/version/evidence artifacts.

## Panel example

An offline panel loop over an imported legacy project looks like this:

```text
# 1. Validate authored input without mutation.
control-comic script validate .\witchs_night.json --json

# 2. Import through the existing project operation boundary.
comic-agent project init --project-dir C:\projects\witch-agent --title "Witch's Night"
comic-agent project import --project-dir C:\projects\witch-agent \
  --script .\witchs_night.json --image-dir .\legacy-panels

# 3. Observe and prove one exact panel.
control-comic inspect wn002 --project-dir C:\projects\witch-agent --json
control-comic verify panel wn002 --project-dir C:\projects\witch-agent --json

# 4. Freeze the packet for a semantic evaluator.
control-comic evidence wn002 --project-dir C:\projects\witch-agent --json

# 5. If the evaluator asks for a revision, use the returned operation through
#    the control API, then repeat inspect → verify → evidence.
control-comic doctor --project-dir C:\projects\witch-agent --json
```

Evidence runs are immutable. A changed spec, version, project revision, or
artifact hash receives a new run ID. The packet's hashes are the
reproducibility boundary, while raw local display paths remain private; the
persistent manifest uses path-redacted references. Semantic review ingestion,
reuse, and stale-review rejection are deferred from this slice. The evaluator
returns its fixed schema as an external result for a future control-plane
handoff.

## Harness behavior

An adapter should do only four things:

1. discover the feature map;
2. invoke a command with explicit paths and `--json`;
3. pass the JSON result and named evidence paths to an evaluator;
4. preserve the fixed review result as an external evaluator result; review
   ingestion/reuse through the control CLI/API is deferred in this slice.

It should not parse private workspace conventions, edit SQLite, promote files,
or clean directories directly. When a command fails, preserve the JSON error
and recovery fields for the next agent turn. When continuity returns
`needs_human`, stop automated promotion and route the packet to the external
semantic evaluator.

## Media and future stages

Panel verification is the first complete vertical slice. Movie and postproduction
commands should reuse the same contract:

```text
animate --project-dir PROJECT → probe clip → verify deterministic media → semantic review
assemble --project-dir PROJECT --preview → verify assembly --ffprobe FFPROBE → promote only after proof
mix/mux → probe streams → verify loudness/duration → retain QC evidence
```

Never infer codec, duration, frame rate, audio presence, or successful mux from
the action log. Probe the output file and retain its report in the evidence run.

## Boundaries and rollback

Reusable source and schemas remain in `sd-comic-ext`. Private scripts,
generated media, model files, production databases, compatibility junctions,
and historical migration inventories remain in the private comics workspace.
The `_local`, `output`, `staging`, and `tmp` paths in the repository are local
compatibility links, not publication inputs. This verification layer is
additive: rolling it back removes the new CLI/adapters/docs/tests without
changing `comic-agent`, existing project databases, production assets, or
legacy paths.
