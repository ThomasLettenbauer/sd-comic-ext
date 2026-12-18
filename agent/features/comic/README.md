# Comic control feature map

This is the harness-facing map for the ordinary `control-comic` CLI.  It is
deliberately small: an agent discovers capabilities here, then asks the CLI
for the authoritative JSON result.  The harness must not reimplement project
state, artifact hashing, media inspection, or cleanup policy.

The loop for every feature is:

```text
DO → OBSERVE → PROVE → RECOVER (when needed)
```

Run commands from the source repository or from an installed environment. Use
`control-comic` as the stable name; `comic` is a convenience alias when it is
available. `comic-agent` remains the compatibility interface for low-level
operation envelopes.

## Contract

Every command writes exactly one JSON object to stdout. Human-readable
progress and diagnostics belong on stderr. Keep the stdout object, its
`schema_version`, `command`, `status`, `checks`, `artifacts`, `evidence`, and
`recovery` fields together when handing results to another agent.

Exit codes are stable:

| Code | Meaning | Agent action |
| ---: | --- | --- |
| 0 | Command completed and its deterministic requirements passed | Continue to the next step. |
| 1 | Invocation or operational error | Read `errors` and `recovery`; correct the request or environment. |
| 2 | Deterministic proof failed | Do not claim success; follow the suggested recovery. |
| 3 | Continuity evidence is ready but semantic review is required | Open the evidence packet and route the fixed review schema to the external evaluator. |

Do not infer a pass from a zero exit code on an action alone. Follow an action
with its observation and proof command. A semantic result is never allowed to
hide a failed deterministic check.

## Feature entries

### Script validation — native

```text
DO:       control-comic script validate SCRIPT.json [--json]
OBSERVE:  result.summary, result.observations, result.errors
PROVE:    checks for schema, references, IDs, paths, and cycle/escape rules
RECOVER:  fix the authored script or inspect the listed diagnostic paths
```

Validation is read-only. It must not create a project, write a staging file,
call a provider, or modify the input script. A valid script is only a valid
plan; it is not evidence that media exists.

### Panel inspection — native

```text
DO:       (none; select a project or shot)
OBSERVE:  control-comic inspect SHOT_ID --project-dir PROJECT [--json]
PROVE:    pointer/spec identity, artifact resolution, and provenance are
          observed; use `verify panel` for hash, decode, and dimensions
RECOVER:  use the returned version/job IDs with the project operation API
```

Use exact native or legacy shot IDs. Ambiguous selectors are errors. Preserve
artifact IDs and hashes; display paths are convenience fields and are not
stable identifiers.

### Panel verification — native

```text
DO:       (none)
OBSERVE:  control-comic verify panel SHOT_ID --project-dir PROJECT --json
PROVE:    deterministic panel checks; `semantic_status` is `not_run` and the
          top-level result is `pass` or `warn` with exit code `0`
RECOVER:  regenerate, select a known version, or route the packet to the
          external semantic evaluator; review ingestion/reuse is deferred
```

The verifier establishes technical facts such as current spec/version binding,
content-addressed bytes, image decoding, expected dimensions, and provenance.
It does not decide whether composition, identity, or continuity is aesthetically
correct.

### Evidence packet — native

```text
DO:       control-comic evidence SHOT_ID --project-dir PROJECT \
            [--out EVIDENCE_DIR] --json
OBSERVE:  packet manifest, ordered display paths, artifact IDs, hashes,
          authored spec, adjacent context, and deterministic checks
PROVE:    immutable manifest and derivative hashes; reruns are reproducible
RECOVER:  inspect the packet, then route it to the external semantic evaluator
          or start a new operation when the source version has changed
```

An evidence packet is a frozen observation of one project revision. Never edit
an existing packet in place. A changed source, spec, or version requires a new
run and a new packet ID. Persistent manifests are path-redacted; raw local
evidence and source paths are private and must not be published unchanged.

### Continuity/contact sheet — bridge

```text
DO:       control-comic contact-sheet FIRST:LAST --project-dir PROJECT \
            --out EVIDENCE_PATH --json
OBSERVE:  ordered panels, boundary context, references, and labels
PROVE:    IDs, order, hashes, and technical integrity
RECOVER:  return `needs_human` with exit code `3` when semantic evaluation is
          needed; route the packet to the external evaluator
```

Contact sheets are evidence, not verdicts. Adjacent panels and boundary shots
must remain read-only context for the selected target.

### Doctor — native, read-only

```text
DO:       control-comic doctor --project-dir PROJECT --runtime-config RUNTIME \
          --ffmpeg FFMPEG --ffprobe FFPROBE --json
OBSERVE:  database, pointers, artifact store, edges, QA links, active jobs,
          staging, runtime configuration, and configured tool checks
PROVE:    integrity checks with remediation for each failure
RECOVER:  follow a listed repair/reconcile/quarantine action; do not improvise
          filesystem deletion
```

Doctor must not mutate a project by default. Run it before and after a batch or
when an agent receives an unexpected result.

### Cleanup — native, guarded

```text
DO:       control-comic cleanup --project-dir PROJECT --json
OBSERVE:  eligible abandoned staging candidates and the planned removals
PROVE:    root confinement, minimum age, active-operation protection,
          reparse-point safety, and out-of-root rejection
RECOVER:  inspect the dry-run report; add `--apply` only for the enumerated
          files after confirming the report
```

Cleanup is a dry-run unless `--apply` is explicit. It must not traverse a
reparse point, remove source/version/evidence artifacts, or target a workspace
root. Treat an apply result as a filesystem mutation and retain its JSON report.

### Production engines and media probe — bridge

```text
DO:       control-comic animate [TARGET] --project-dir PROJECT --dry-run --json
          control-comic assemble [TARGET] --project-dir PROJECT --preview --json
OBSERVE:  operation result, plugin status, produced artifact, and probe report
PROVE:    control-comic probe PATH --ffprobe FFPROBE --json
          control-comic verify assembly PATH --ffprobe FFPROBE --json
RECOVER:  run `doctor`, configure the required production plugin, or remux and
          probe the media again
```

`--preview` and `--dry-run` are planning boundaries; neither is proof that a
provider or renderer produced usable media. Probe the actual output and retain
the deterministic report in the private evidence run.

## Agent handoff rule

The harness should pass the exact JSON result to the next step and open only
the paths named by the packet. For semantic review, use
[`agent/verification/comic.md`](../../verification/comic.md). For implementation
details and migration status, use
[`docs/agent-native/VERIFICATION.md`](../../../docs/agent-native/VERIFICATION.md).
