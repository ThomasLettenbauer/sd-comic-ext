# Comic semantic verification handoff

This document is the evaluator contract for a harness that reviews a
`control-comic` evidence packet. The harness is a decision provider, not a
filesystem operator. It must inspect the supplied packet and return one JSON
review object; it must not regenerate, promote, delete, or rewrite project
files directly.

## Input packet

The packet is produced by a control command and is authoritative for the
review context. It contains, when available:

- the project, scene, shot, operation, packet, and feature-map IDs;
- authored description and compiled shot specification;
- generated panel and any reference/identity images;
- previous and next panels or boundary context in display order;
- deterministic checks and their evidence references;
- artifact IDs, path-redacted display references, SHA-256 hashes, and version IDs;
- verifier/tool versions and the project revision.

Open the exact packet references. Do not search a directory for a replacement
image, trust a filename over an artifact ID, or use an image that is absent
from the packet. Raw local paths and evidence bundles are private. If a
required image cannot be opened, return a structured failed review with a
reason rather than guessing.

## Fixed review schema

Return exactly one JSON object with this shape (additional `findings` and
`suggested_operations` are allowed when supported by the caller):

```json
{
  "schema_version": "control-comic/semantic/v1",
  "packet_id": "ev_...",
  "shot_id": "shot_...",
  "status": "pass",
  "composition": {"status": "pass", "reason": "..."},
  "identity": {"status": "pass", "reason": "..."},
  "continuity": {"status": "pass", "reason": "..."},
  "prompt_fidelity": {"status": "pass", "reason": "..."},
  "artifact": {"status": "pass", "reason": "..."},
  "pass": true,
  "reason": "..."
}
```

Each axis `status` is one of `pass`, `fail`, or `not_applicable`. The top-level
`status` is `pass` only when every applicable axis passes and all deterministic
checks in the packet passed. The control layer currently reports panel
`semantic_status: not_run` with a top-level `pass` or `warn` and exit code `0`;
it reports continuity `needs_human` with exit code `3` when this external
review is still needed. Do not encode missing evidence as a semantic pass.

Keep reasons concrete and tied to visible evidence. A failed axis should name
the smallest useful recovery suggestion, for example `rewrite_prompt`,
`regenerate_panel`, or `select_working_version`. Do not prescribe a destructive
filesystem operation.

## Review procedure

1. Confirm packet identity, hashes, and deterministic checks before judging
   aesthetics. If bytes, version IDs, dimensions, or required inputs are
   stale, report the technical failure and stop.
2. Inspect the generated panel at the supplied resolution.
3. Compare it with the authored description, reference/identity images, and
   adjacent panels in that order.
4. Judge each fixed axis independently; avoid allowing a beautiful image to
   compensate for identity, continuity, or artifact failures.
5. Return one schema-valid JSON object on stdout. Put explanation or logging on
   stderr when the harness supports it.

### Axis guidance

- `composition`: requested shot, subject placement, camera/framing, focal
  action, negative space, and legibility of the visual beat.
- `identity`: character/object identity, silhouette, face, clothing, props,
  and any identity reference supplied by the packet.
- `continuity`: location, lighting, palette, screen direction, pose/action,
  object state, and transitions relative to adjacent context.
- `prompt_fidelity`: authored scene, action, setting, and explicit constraints;
  do not penalize details that the script did not request.
- `artifact`: visible corruption, duplicate/ghosted limbs, broken geometry,
  text/watermarks, seams, unsafe crops, or other generation defects. Technical
  decode/hash/dimension failures remain deterministic failures even if the
  image looks acceptable.

## Stale or disputed packets

The evaluator must reject a packet whose packet ID, context hash, project
revision, version IDs, or artifact hashes do not match the supplied bytes. In
this slice the control layer does not ingest or reuse semantic reviews, so a
stale evaluator result cannot promote the project; route the packet back to a
fresh external review instead. Never approve the current project from an old
packet.

When multiple reviewers disagree, preserve each review and let the orchestrator
route the result to human review. Do not average axis values silently.

## Recovery handoff

The evaluator may suggest bounded operations only. The control CLI owns all
state changes:

```text
control-comic verify panel SHOT_ID --project-dir PROJECT --json
control-comic evidence SHOT_ID --project-dir PROJECT --json
comic-agent op --project-dir PROJECT       # only with a returned operation envelope
control-comic doctor --project-dir PROJECT --runtime-config RUNTIME \
  --ffmpeg FFMPEG --ffprobe FFPROBE --json
```

A semantic reviewer should therefore return the verdict, reasons, and optional
operation suggestions—not execute them. The agent then follows the
`DO → OBSERVE → PROVE → RECOVER` loop and creates a new evidence packet after
each changed candidate. Review ingestion and reuse through the control CLI/API
are deferred; the evaluator output remains an external handoff in this slice.
