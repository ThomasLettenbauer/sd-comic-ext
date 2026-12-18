from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Sequence

from .adapters import ComfyKreaAdapter, ComfyKrea2EditAdapter
from .core.engine import Engine
from .schemas import Constraints, OperationEnvelope, RequestedBy, Target


def _json(value: Any) -> None:
    if hasattr(value, "model_dump"):
        value = value.model_dump(mode="json")
    sys.stdout.write(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")))
    sys.stdout.write("\n")
    sys.stdout.flush()


def _read_stdin_object(*, required: bool = True) -> dict[str, Any] | None:
    payload = sys.stdin.read()
    if not payload.strip():
        if required:
            raise ValueError("expected one JSON object on stdin")
        return None
    value = json.loads(payload)
    if not isinstance(value, dict):
        raise ValueError("stdin must contain one JSON object")
    return value


def _engine(args: argparse.Namespace) -> Engine:
    adapters = [
        ComfyKreaAdapter(base_url=args.comfy_url),
        ComfyKrea2EditAdapter(base_url=args.comfy_url),
    ]
    engine = Engine.open(args.project_dir, generation_adapters=adapters)
    try:
        if getattr(args, "runtime_config", None):
            from .harnesses import configure_engine
            configure_engine(engine, args.runtime_config)
        return engine
    except Exception:
        engine.database.close()
        raise


def _project(args: argparse.Namespace) -> int:
    if args.project_command == "init":
        with Engine.open(
            args.project_dir, title=args.title, project_id=args.project_id
        ) as engine:
            _json({
                "status": "succeeded",
                "project_dir": str(engine.database.project_dir),
                "project": dict(engine.database.project()),
                "schema_version": int(engine.database.execute("PRAGMA user_version").fetchone()[0]),
            })
        return 0
    if args.project_command == "inspect":
        with Engine.open(args.project_dir) as engine:
            _json(engine.inspect())
        return 0
    if args.project_command == "import":
        with Engine.open(args.project_dir) as engine:
            operation = OperationEnvelope(
                op="import_legacy_project",
                target=Target(project_id=engine.project_id),
                params={
                    "script_path": args.script,
                    "image_dirs": args.image_dir,
                    "prompt_manifest_path": args.prompt_manifest,
                    "reshoot_path": args.reshoot,
                    "direction_paths": args.direction,
                },
                dry_run=args.dry_run,
                requested_by=RequestedBy(kind="human", id=args.actor),
            )
            result = engine.apply(operation)
            _json(result)
        return 0 if result.status not in {"failed", "conflict"} else 1
    if args.project_command == "export":
        with Engine.open(args.project_dir) as engine:
            result = engine.exporter.export(
                project_id=engine.project_id,
                output_dir=args.output_dir,
                use_working=args.use_working,
            )
            _json({"status": "succeeded", **result})
        return 0
    if args.project_command == "schemas":
        from .schemas import BatchReview, OperationResult, ReviewPacket

        values = {
            "operation-envelope.schema.json": OperationEnvelope.model_json_schema(),
            "operation-result.schema.json": OperationResult.model_json_schema(),
            "review-packet.schema.json": ReviewPacket.model_json_schema(),
            "batch-review.schema.json": BatchReview.model_json_schema(),
        }
        output = Path(args.output_dir).expanduser().resolve()
        output.mkdir(parents=True, exist_ok=True)
        paths = []
        for name, value in values.items():
            path = output / name
            temporary = path.with_suffix(path.suffix + ".part")
            temporary.write_text(
                json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            os.replace(temporary, path)
            paths.append(str(path))
        _json({"status": "succeeded", "schemas": paths})
        return 0
    raise ValueError(f"unknown project command {args.project_command}")


def _op(args: argparse.Namespace) -> int:
    value = _read_stdin_object()
    with _engine(args) as engine:
        result = engine.apply(value or {})
        _json(result)
        return 0 if result.status not in {"failed", "conflict"} else 1


def _workflow(args: argparse.Namespace) -> int:
    with _engine(args) as engine:
        value = _read_stdin_object(required=False)
        if value:
            operation = OperationEnvelope.model_validate(value)
            if operation.op != "run_visual_qa_workflow":
                raise ValueError("workflow stdin operation must be run_visual_qa_workflow")
        else:
            params: dict[str, Any] = {
                "execute_jobs": not args.queue_only,
            }
            if args.adapter is not None:
                params["adapter"] = args.adapter
            if args.mode is not None:
                params["mode"] = args.mode
            if args.budget:
                params["budget"] = json.loads(args.budget)
            operation = OperationEnvelope(
                op="run_visual_qa_workflow",
                target=Target(project_id=engine.project_id, scene_id=args.scene_id),
                params=params,
                constraints=Constraints(
                    allow_billable=args.allow_billable,
                    adapter=args.adapter,
                ),
                expected_outputs=["approved_panel_versions"],
                requested_by=RequestedBy(kind="human", id=args.actor),
            )
        result = engine.apply(operation)
        _json(result)
        return 0 if result.status in {"succeeded", "needs_human", "queued"} else 1


def _worker(args: argparse.Namespace) -> int:
    with _engine(args) as engine:
        processed = 0
        while True:
            expired = engine.jobs.reap_expired()
            for job_id in expired:
                print(f"lease expired; reconciliation required: {job_id}", file=sys.stderr, flush=True)
            result = engine.run_worker_once(
                owner=args.owner,
                adapters=[args.adapter],
                lease_seconds=args.lease_seconds,
            )
            if result:
                processed += 1
                print(f"job {result['id']} -> {result['status']}", file=sys.stderr, flush=True)
            if args.once:
                _json({"status": "succeeded", "processed": processed, "job": result})
                return 0
            if not result:
                time.sleep(args.poll_seconds)


def _production(args: argparse.Namespace) -> int:
    from .production import feed, load_script, overview, plan
    if args.production_command == "plan":
        bundle = load_script(args.script)
        _json({**plan(bundle.script), "lock": bundle.lock()})
        return 0
    with _engine(args) as engine:
        if args.production_command == "overview":
            _json(overview(engine))
            return 0
        cursor = args.after
        first = True
        while True:
            page = feed(engine, cursor, args.limit)
            if page["events"] or not args.follow or first:
                _json(page)
            first = False
            cursor = page["cursor"]
            if not args.follow:
                return 0
            if len(page["events"]) < args.limit:
                time.sleep(args.poll_seconds)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="comic-agent")
    commands = parser.add_subparsers(dest="command", required=True)

    production = commands.add_parser("production")
    production_commands = production.add_subparsers(dest="production_command", required=True)
    plan = production_commands.add_parser("plan")
    plan.add_argument("--script", required=True)
    overview = production_commands.add_parser("overview")
    feed = production_commands.add_parser("feed")
    for command in (overview, feed):
        command.add_argument("--project-dir", required=True)
        command.add_argument("--runtime-config")
        command.add_argument("--comfy-url", default="http://127.0.0.1:8188")
    feed.add_argument("--after", type=int, default=0)
    feed.add_argument("--limit", type=int, default=100)
    feed.add_argument("--follow", action="store_true")
    feed.add_argument("--poll-seconds", type=float, default=1.0)

    project = commands.add_parser("project")
    project_commands = project.add_subparsers(dest="project_command", required=True)
    init = project_commands.add_parser("init")
    init.add_argument("--project-dir", required=True)
    init.add_argument("--title", default="Untitled")
    init.add_argument("--project-id")
    inspect = project_commands.add_parser("inspect")
    inspect.add_argument("--project-dir", required=True)
    import_command = project_commands.add_parser("import")
    import_command.add_argument("--project-dir", required=True)
    import_command.add_argument("--script", required=True)
    import_command.add_argument("--image-dir", action="append", default=[])
    import_command.add_argument("--prompt-manifest")
    import_command.add_argument("--reshoot")
    import_command.add_argument("--direction", action="append", default=[])
    import_command.add_argument("--dry-run", action="store_true")
    import_command.add_argument("--actor", default="cli")
    export = project_commands.add_parser("export")
    export.add_argument("--project-dir", required=True)
    export.add_argument("--output-dir")
    export.add_argument("--use-working", action="store_true")
    schemas = project_commands.add_parser("schemas")
    schemas.add_argument("--project-dir", required=False, help=argparse.SUPPRESS)
    schemas.add_argument("--output-dir", required=True)

    op = commands.add_parser("op")
    op.add_argument("--project-dir", required=True)
    op.add_argument("--comfy-url", default="http://127.0.0.1:8188")

    workflow = commands.add_parser("workflow")
    workflow.add_argument("--project-dir", required=True)
    workflow.add_argument("--scene-id")
    workflow.add_argument("--comfy-url", default="http://127.0.0.1:8188")
    workflow.add_argument(
        "--adapter", default=None,
    )
    workflow.add_argument("--mode", choices=("local", "cloud"), default=None)
    workflow.add_argument(
        "--allow-billable", action="store_true",
        help="allow billable cloud generation; unrelated to visual QA",
    )
    workflow.add_argument("--queue-only", action="store_true")
    workflow.add_argument("--budget", help="JSON object overriding bounded workflow limits")
    workflow.add_argument("--actor", default="cli")

    worker = commands.add_parser("worker")
    worker.add_argument("--project-dir", required=True)
    worker.add_argument("--comfy-url", default="http://127.0.0.1:8188")
    worker.add_argument(
        "--adapter", default="comfy_krea",
    )
    worker.add_argument("--owner", default="comic-agent-worker")
    worker.add_argument("--lease-seconds", type=float, default=120.0)
    worker.add_argument("--poll-seconds", type=float, default=2.0)
    worker.add_argument("--once", action="store_true")
    for command in (op, workflow, worker):
        command.add_argument("--runtime-config", help="Local JSON harness pools and generation plugins")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "production":
            if getattr(args, "poll_seconds", 1) <= 0:
                raise ValueError("poll-seconds must be positive")
            return _production(args)
        if args.command == "project":
            return _project(args)
        if args.command == "op":
            return _op(args)
        if args.command == "workflow":
            return _workflow(args)
        if args.command == "worker":
            return _worker(args)
        raise ValueError(f"unknown command {args.command}")
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130
    except Exception as exc:
        _json({
            "status": "failed",
            "errors": [{"code": "cli_error", "message": f"{type(exc).__name__}: {exc}"}],
        })
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
