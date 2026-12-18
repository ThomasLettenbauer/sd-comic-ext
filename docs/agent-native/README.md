# Comic agent foundation

`comic_agent` turns legacy comic inputs into a local, versioned project graph
and runs a bounded still-generation and visual-QA loop. The compatibility UI
continues to use its existing A1111 path.

## Runtime and project layout

Use Python 3.10 or newer in an environment separate from A1111:

```powershell
python -m venv .venv-agent
.venv-agent\Scripts\python -m pip install -r requirements-agent.lock
.venv-agent\Scripts\python -m pip install -e .
```

Every command requires an explicit project directory. Initializing one creates:

```text
project-dir/
  project.sqlite3
  artifacts/sha256/
  context/
  reviews/
  exports/
  staging/
```

Artifacts are addressed by SHA-256 and never overwritten. Each shot has
monotonic logical versions and independent working and approved pointers. A new
candidate can replace the working pointer without changing the last approved
version; selecting an older version is a rollback, not a destructive restore.

## Basic operator flow

Initialize and import a legacy script:

```powershell
comic-agent project init --project-dir C:\comics\witch-agent --title "Witch's Night"
comic-agent project import `
  --project-dir C:\comics\witch-agent `
  --script C:\legacy\witch.json `
  --image-dir C:\legacy\pages `
  --prompt-manifest C:\legacy\prompts.json `
  --reshoot C:\legacy\review.json
comic-agent project inspect --project-dir C:\comics\witch-agent
```

Import preserves raw inputs as source artifacts. Unknown panel fields remain
under `legacy_extra` with warnings. Reviewed reshoot prompt overrides become
new immutable shot-spec versions. Candidate images become artifact versions,
and a selected legacy candidate becomes the working pointer.

Agent operations are strict JSON read from stdin. Standard output contains one
JSON result; progress goes only to standard error:

```powershell
Get-Content .\generate.json -Raw | comic-agent op `
  --project-dir C:\comics\witch-agent
```

Example operation:

```json
{
  "schema_version": 1,
  "operation_id": "7ce37b75-ee9d-4c41-bb36-b660b36a1524",
  "op": "generate_panel",
  "target": {
    "project_id": "prj_example",
    "scene_id": "scene_0001_gate",
    "shot_id": "shot_0001_p0101"
  },
  "params": {"adapter": "comfy_krea", "mode": "local"},
  "context_refs": [],
  "constraints": {
    "expected_project_revision": 12,
    "expected_working_version": null,
    "allow_billable": false,
    "adapter": "comfy_krea",
    "max_attempts": 3
  },
  "inputs": [],
  "expected_outputs": ["panel_image"],
  "dry_run": false,
  "requested_by": {"kind": "agent", "id": "operator-agent"}
}
```

The CLI registers two local Comfy adapters. `comfy_krea` is the text-to-image
and generic img2img path. `comfy_krea2edit` compiles the installed Krea 2
identity-edit graph (r64 LoRA, grounded Qwen encode, pixel-path `target_latent`,
default `ref_boost=4`) and requires a working source image. Use it for
variants and regenerations that must keep character identity:

```powershell
comic-agent workflow `
  --project-dir C:\comics\witch-agent `
  --scene-id scene_0001_gate `
  --adapter comfy_krea2edit
```

Set `dry_run` to `true` to validate state, compile context, and calculate the
deterministic job ID without database, artifact, ComfyUI, or API writes.

Run a local worker once or continuously:

```powershell
comic-agent worker --project-dir C:\comics\witch-agent --once
comic-agent worker --project-dir C:\comics\witch-agent
```

The SQLite queue uses transactional leases. The default Comfy adapter is
exclusive, so project workers execute one Comfy job at a time. An expired lease
enters `reconciling`; it is not automatically resubmitted.

## Visual-QA workflow

Visual QA is performed by a Codex agent or subagent in the host harness. The
package has no OpenAI client, API-key setting, model setting, or network QA
provider. Start or resume a scene workflow with:

```powershell
comic-agent workflow `
  --project-dir C:\comics\witch-agent `
  --scene-id scene_0001_gate
```

When QA is needed, the command returns `needs_human` with code
`agent_review_required`. `outputs[0]` contains the immutable QA run ID, contact
sheet path, original image paths in display order, shot specs, context,
preflight metrics, the strict `BatchReview` schema, and the exact
`resume_operation` envelope.

The host agent opens the contact sheet and original images using its local
visual tools. It may delegate a bounded scene batch to a subagent. The agent
then sends a `submit_visual_review` operation through `comic-agent op`:

```json
{
  "schema_version": 1,
  "op": "submit_visual_review",
  "target": {"project_id": "prj_example", "scene_id": "scene_0001_gate"},
  "params": {
    "qa_run_id": "qa_example",
    "review": {
      "batch_id": "scene_0001_gate-b001-p01",
      "verdict": "PASS",
      "shot_reviews": [
        {
          "shot_id": "shot_0001_p0101",
          "version_ids": ["ver_shot_0001_p0101_panel_image_0001"],
          "verdict": "PASS"
        }
      ],
      "batch_findings": [],
      "summary": "Reviewed visually in the Codex host harness."
    }
  },
  "requested_by": {"kind": "agent", "id": "codex-reviewer"}
}
```

Every required shot must use the exact version IDs from the packet. The
runtime validates the verdict, findings, suggested operations, current
evidence, and QA-run state before storing it. It records the harness agent
identity and `api_calls=false`. Pipe `outputs[0].resume_operation` back to
`comic-agent workflow` after submission. The workflow may yield another review
packet for candidate comparison or the next continuity pass; repeat until it
returns `succeeded` or a genuine human blocker.

Scene shots are partitioned into ordered batches of at most 12. Adjacent
working shots are read-only boundary evidence for long scenes. Review packages
contain deterministic preflight metrics, a labeled contact sheet, original
image derivatives, scoped context, version IDs, and the rubric.

Default scene-run limits are:

- two regeneration rounds;
- two variants per failed shot per round;
- 24 generated variants per scene;
- three logical continuity passes;
- comparison groups of at most four failed shots.

Critical and major findings trigger revision. Minor findings are retained but
do not block approval. The orchestrator validates suggested operations against
current versions, the allowlist, adapter capabilities, and the budget. It can
then create a new shot-spec version, generate candidates, ask for a structured
comparison, change only the working pointer, and rerun continuity QA. A scene
is approved only when every shot and the batch-level continuity decision pass.

Missing evidence, stale or invalid agent output, an uncertain generation
submission, repeated unresolved findings, or budget exhaustion pauses as
`needs_human`.

## Recovery and reconciliation

- A known Comfy prompt ID is inspected and downloaded without queueing again.
- A network failure during submission is `submission_uncertain`; the adapter
  searches queue/history for its unique output prefix.
- Zero or multiple reconciliation matches require human review.
- A crash after artifact materialization resumes by `created_by_job_id` and
  cannot create a duplicate logical version.
- A verified remote failure is recorded as failed. A missing or unresolved
  download preserves the remote ID for reconciliation.
- A pending harness review is persisted as `awaiting_agent`; rerunning the same
  workflow does not duplicate it. Stale or malformed submissions are rejected.

## Legacy export

Approved state exports to a revisioned directory by default:

```powershell
comic-agent project export --project-dir C:\comics\witch-agent
```

The result contains `comic.json`, `panels/`, and `manifest.json`. Panel names
match the existing assembler lookup contract. Existing differing export files
are never overwritten. `--use-working` is available for an explicit operator
preview; approved versions remain the default.

## Tests and live acceptance

Run all offline tests with the same interpreter that owns the environment:

```powershell
python -m pytest -q
```

The five-shot “Witch’s Night” fixture performs initial failure, targeted
rewrites, four immutable variants, comparison selection, second continuity QA,
approval, legacy export, and assembly. The 12-shot “Pilot Study 01 — The Cold
Geometry” test is opt-in:

```powershell
$env:COMIC_AGENT_RUN_LIVE = "1"
$env:COMIC_AGENT_COMFY_URL = "http://127.0.0.1:8188"
python -m pytest -q tests/agent/test_live_acceptance.py
```

The live project directory can be retained across runs with
`COMIC_AGENT_LIVE_PROJECT_DIR`, allowing exact job and workflow reconciliation.
The live test stops at the persisted harness-review handoff; a Codex agent then
reviews and submits the decision through the normal operation contract.

## Runtime boundaries

The bounded still-review workflow ends at an explicit animation handoff. Movie,
music and postproduction tools have their own entry points and runtime
requirements; see the [operating guides](../README.md). An engine interface or
configured plugin name does not guarantee an installed implementation.

## Pluggable stage harnesses

See [Pluggable pre-animation workflow](HARNESSES.md) for independent QA,
revision, and comparison command pools, generation adapter plugins, per-stage
budgets, resumable external workers, and the human/orchestrator animation handoff.

## Main orchestrator and modular engines

[Modular production](PRODUCTION.md) documents external script/config references,
reproducible exports, the seven engine interfaces, overview and live-feed commands,
and shared human/agent output review. A runnable plan is included at
`configs/production-example/script.json`.
