# Pluggable pre-animation workflow

The production loop is: script -> images -> QA ->
script revision -> variants -> comparison -> QA. Approved stills hand off to
human/orchestrator animation editing. The workflow never starts motion,
assembly, post-processing, or final mixing automatically.

## Run with the current host harness

Existing commands continue to work without configuration. The default QA
handoff writes visual evidence and returns `agent_review_required` with a
`submit_visual_review` contract and the exact `resume_operation`. Submit the
review, then replay that operation. This now works through candidate comparison
as well as the initial review, including after closing and reopening the process.
Older checkpoints that already entered regeneration lack candidate slots and
pause for review; inspect their saved candidates before starting a new operation.

Use one orchestrator per operation. Multiple generation workers may share the
project's existing leased queue. Concurrent orchestration of the same operation
is not supported.

## Attach harnesses to individual stages

Pass `--runtime-config C:/runtime/comic-harnesses.json` to `workflow`, `op`, and
`worker`. Configuration lives outside the portable story script. It explicitly
executes trusted local commands and imports configured Python factories.

Example configuration (replace the example commands with your harness wrappers):

```json
{
  "stages": {
    "qa": {
      "max_workers": 2,
      "harnesses": [
        {"name": "identity-review-v1", "argv": ["python", "identity_review.py"], "timeout_seconds": 300},
        {"name": "continuity-review-v1", "argv": ["python", "continuity_review.py"], "timeout_seconds": 600}
      ]
    },
    "revision": {
      "max_workers": 1,
      "harnesses": [
        {"name": "script-editor-v1", "argv": ["python", "script_editor.py"], "timeout_seconds": 300}
      ]
    },
    "comparison": {
      "max_workers": 1,
      "harnesses": [
        {"name": "candidate-selector-v1", "argv": ["python", "candidate_selector.py"], "timeout_seconds": 300}
      ]
    }
  },
  "generation_plugins": []
}
```

`max_workers` controls simultaneous harness commands within a stage's review
pool. Every listed harness reviews the packet. Stage pools may differ in size,
commands, and timeouts. An omitted QA/comparison stage uses the existing decision
provider or host handoff. An omitted revision stage uses QA's suggested rewrites.

Commands run with the configuration directory as their working directory, with
no shell and no visible console window. Each receives one UTF-8 JSON object on
stdin:

```json
{
  "schema_version": 1,
  "stage": "qa",
  "harness": "identity-review-v1",
  "review_packet": {"...": "full ReviewPacket with contact sheet and original image paths"},
  "review_schema": {"...": "full BatchReview JSON Schema"},
  "instructions": "Inspect the supplied visual evidence. Return one BatchReview JSON object. Logs go to stderr."
}
```

Return exactly one `BatchReview` JSON object on stdout, with exact batch, shot,
and candidate version IDs. Logs belong on stderr. The wrapper must actually
open the supplied visual evidence through its harness. This protocol does not
assume a particular agent vendor or call a model API itself. Configure any
external service use and spending limits in your wrapper.

The optional revision harness receives the same evidence plus `qa_findings` in
packet context. It returns suggested `rewrite_prompt` / `rewrite_shot` operations
for failed shots using the same BatchReview schema. Passing shots cannot be
rewritten by this stage. A revision response does not override a failed QA
verdict: regenerated candidates still require comparison and another QA pass.

Results from all reviewers are retained as artifact evidence. Major/critical
findings remain blocking. Conflicting selections or rewrites request human
review. Invalid output, stale IDs, command failure, or timeout pauses the run;
uncertain harness requests are not automatically retried. Command stdout is
limited to 4 MiB. The timeout terminates the direct command; wrappers are
responsible for cancelling any children or remote work they launch.

Pool settings participate in review cache identity. Version the harness name
when changing wrapper behavior so old reviews are not reused under a new policy.
Completed reviews remain immutable. To change resources for a stopped run,
inspect its evidence and start a new operation ID with new limits/configuration.

## Generation plugins and additional workers

A plugin is an installed Python callable returning the existing
`GenerationAdapter` protocol (`name`, `version`, `capabilities`, `execute`,
`reconcile`). Register it with:

```json
{
  "generation_plugins": [
    {"factory": "my_comic_workers:make_adapter", "settings": {"endpoint": "http://worker-host:9000"}}
  ]
}
```

Its unique adapter name becomes available to `--adapter` on both workflow and
worker commands. Existing Comfy adapters remain available. A plugin may implement
`compile_workflow` for deterministic provider workflow fingerprinting.

Use `workflow --queue-only` to dispatch all missing images, or all affordable
variants in the current round, before handing back `worker_required`. Start
multiple `comic-agent worker` processes with different `--owner` values and the
same project, configuration, and adapter. The existing queue leases assign
work; Comfy exclusivity constraints still apply. Replay `resume_operation` after
workers finish. Fixed candidate slots and durable reservations prevent polling,
restarts, or out-of-order completion from generating extra variants.

## Allocate stage budgets

Pass these fields in the operation's `params.budget`, or as JSON to `--budget`:

```json
{
  "max_regeneration_rounds": 2,
  "variants_per_failed_shot": 3,
  "max_generated_variants": 24,
  "max_batch_passes": 3,
  "comparison_chunk_size": 4,
  "stages": {
    "generation": {"max_tasks": 40, "max_seconds": 3600},
    "qa": {"max_tasks": 12, "max_seconds": 1800},
    "revision": {"max_tasks": 24, "max_seconds": 600},
    "comparison": {"max_tasks": 12, "max_seconds": 900}
  }
}
```

Limits apply per scene/run and persist across resume. A task is a unique
image-generation operation, review-pool invocation, or revision operation;
revision harness calls also count toward the revision stage. A pool invocation
may contain several reviewers. Replaying the same task does not reserve another
slot. The original operation's limits are retained when resuming.

Stage time is cumulative active orchestrator time, checked before admitting a
new task. It excludes time waiting for the human or separately running workers.
It is an admission budget, not a hard cancellation deadline: an in-flight task
may finish after the limit. Command harnesses also have hard per-command
timeouts. External generation adapters own provider timeouts and resource limits.
Usage is saved in `workflow_runs.state_json` and returned as `stage_usage` on
success. Exhaustion pauses with `stage_budget_exhausted` before new work starts.

The success result includes approved version IDs and a handoff with
`stage: animation`, `mode: human_orchestrator`, `requires_human_review: true`,
and `automatic_execution: false`. Export approved stills through the existing
project exporter for the movie tools. This is an explicit editing boundary;
it does not yet unify movie state with the agent project database.
