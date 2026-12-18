#!/usr/bin/env python3
"""CLI for the source-preserving reshoot configuration backend.

Only initialization, validation, status, and review export are provided in
this phase.  Generation, canonical replacement, and assembly are deliberately
separate operations and are not implicit side effects of this CLI.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path


if __package__ in (None, ""):
    # Running ``python scripts/reshoot_comics.py`` from a checkout should work
    # without installing the project as a package.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from comic.reshoot import (  # noqa: E402
    CandidateGenerationError,
    ConfigValidationError,
    ReshootConfigError,
    effective_prompt,
    initialize_config,
    load_config,
    run_candidate_generation,
    validate_config,
)


def _json_print(value: object) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2))


def _init(args: argparse.Namespace) -> int:
    config = initialize_config(
        args.repo_root,
        args.script,
        args.panel_dir,
        args.fixed_comic_dir,
        args.config,
    )
    _json_print(
        {
            "config": str(Path(args.config).resolve()),
            "comic_id": config["comic_id"],
            "panel_count": len(config["panels"]),
            "revision": config["revision"],
            "assembly_recipe_status": config["assembly"]["recipe_status"],
        }
    )
    return 0


def _validate(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    errors = validate_config(config, check_sources=args.check_sources)
    if errors:
        _json_print({"valid": False, "errors": errors})
        return 1
    _json_print({"valid": True, "comic_id": config.get("comic_id"), "revision": config.get("revision")})
    return 0


def _status(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    panels = config.get("panels", {})
    counts = Counter()
    selected = 0
    prompt_reviewed = 0
    candidate_ready = 0
    if isinstance(panels, dict):
        for panel in panels.values():
            if not isinstance(panel, dict):
                continue
            review = panel.get("review", {})
            if isinstance(review, dict):
                counts[review.get("status", "invalid")] += 1
                selected += int(review.get("selected_for_reshoot") is True)
            override = panel.get("prompt_override", {})
            if isinstance(override, dict):
                reviewed = override.get("reviewed_revision")
                revision = override.get("revision")
                if isinstance(reviewed, int) and reviewed == revision:
                    prompt_reviewed += 1
            candidates = panel.get("candidates", [])
            chosen = panel.get("selected_candidate")
            if isinstance(candidates, list) and chosen:
                for candidate in candidates:
                    if isinstance(candidate, dict) and candidate.get("id") == chosen and candidate.get("eligible") is True:
                        candidate_ready += 1
                        break
    _json_print(
        {
            "comic_id": config.get("comic_id"),
            "title": config.get("title"),
            "revision": config.get("revision"),
            "panel_count": len(panels) if isinstance(panels, dict) else 0,
            "status_counts": dict(sorted(counts.items())),
            "selected_for_reshoot": selected,
            "prompt_reviewed": prompt_reviewed,
            "candidate_ready": candidate_ready,
            "assembly_recipe_status": (config.get("assembly") or {}).get("recipe_status"),
        }
    )
    return 0


def _review_export(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    errors = validate_config(config, check_sources=args.check_sources)
    if errors:
        _json_print({"valid": False, "errors": errors})
        return 1
    panels = config.get("panels", {})
    mapping = (config.get("assembly") or {}).get("source_to_fixed", {})
    exported: dict[str, object] = {
        "schema_version": config.get("schema_version"),
        "comic_id": config.get("comic_id"),
        "title": config.get("title"),
        "revision": config.get("revision"),
        "assembly_recipe_status": (config.get("assembly") or {}).get("recipe_status"),
        "panels": {},
    }
    rows: dict[str, object] = exported["panels"]  # type: ignore[assignment]
    if isinstance(panels, dict):
        for panel_id in config.get("panel_order", panels.keys()):
            panel = panels.get(panel_id)
            if not isinstance(panel, dict):
                continue
            source = panel.get("source", {})
            review = panel.get("review", {})
            override = panel.get("prompt_override", {})
            intention = panel.get("intention", {})
            rows[panel_id] = {
                "revision": panel.get("revision"),
                "source_image": source.get("image_path") if isinstance(source, dict) else None,
                "fixed_context": mapping.get(panel_id),
                "intention": intention,
                "review": review,
                "original_prompt": source.get("original_prompt") if isinstance(source, dict) else None,
                "effective_prompt": effective_prompt(panel),
                "prompt_revision": override.get("revision") if isinstance(override, dict) else None,
                "prompt_reviewed_revision": override.get("reviewed_revision") if isinstance(override, dict) else None,
                "candidates": panel.get("candidates", []),
                "selected_candidate": panel.get("selected_candidate"),
            }
    if args.output:
        config_path = Path(args.config).resolve()
        output = Path(args.output)
        if not output.is_absolute():
            output = config_path.parent / output
        output = output.resolve()
        if output == config_path:
            raise ReshootConfigError("review export cannot overwrite the live config")
        if output != config_path.parent and config_path.parent not in output.parents:
            raise ReshootConfigError("review export output must stay inside the config directory")
        if output.name.lower() in {
            config_path.name.lower(),
            "source.json",
            "manifest.json",
            "prompts.json",
            "workflow.json",
            "snapshot.json",
            "evidence.json",
        }:
            raise ReshootConfigError("review export refuses a reserved source/evidence filename")
        if output.exists():
            raise ReshootConfigError(f"review export refuses to overwrite existing file: {output}")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(exported, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(str(output))
    else:
        _json_print(exported)
    return 0



def _run(args: argparse.Namespace) -> int:
    panel_ids = args.panel_id or None
    summary = run_candidate_generation(
        args.config,
        round_id=args.round,
        panel_ids=panel_ids,
        comfy_url=args.comfy_url,
        poll_seconds=args.poll_seconds,
        job_timeout=args.job_timeout,
        retry_failed=args.retry_failed,
        check_sources=args.check_sources,
        fail_fast=args.fail_fast,
        dry_run=args.dry_run,
    )
    _json_print(summary)
    return 1 if summary.get("failed") else 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    init = sub.add_parser("init", help="snapshot one comic into a new config")
    init.add_argument("--repo-root", required=True)
    init.add_argument("--script", required=True)
    init.add_argument("--panel-dir", required=True)
    init.add_argument("--fixed-comic-dir", required=True)
    init.add_argument("--config", required=True)
    init.set_defaults(handler=_init)

    run = sub.add_parser("run", help="generate selected reviewed panels into an isolated round")
    run.add_argument("--config", required=True)
    run.add_argument("--round", default="round-001", help="stable resumable round ID")
    run.add_argument("--panel-id", action="append", help="optional selected panel ID (repeatable)")
    run.add_argument("--comfy-url", default="http://127.0.0.1:8188")
    run.add_argument("--poll-seconds", type=float, default=3.0)
    run.add_argument("--job-timeout", type=float, default=3600.0)
    run.add_argument("--retry-failed", action="store_true")
    run.add_argument("--check-sources", action="store_true", default=True)
    run.add_argument("--fail-fast", action="store_true")
    run.add_argument("--dry-run", action="store_true", help="preflight only; do not queue or write")
    run.set_defaults(handler=_run)

    validate = sub.add_parser("validate", help="validate config shape and optionally source hashes")
    validate.add_argument("--config", required=True)
    validate.add_argument("--check-sources", action="store_true")
    validate.set_defaults(handler=_validate)

    status = sub.add_parser("status", help="show review and recipe status")
    status.add_argument("--config", required=True)
    status.set_defaults(handler=_status)

    export_review = sub.add_parser("export-review", help="export review-safe JSON for one comic")
    export_review.add_argument("--config", required=True)
    export_review.add_argument("--output", help="optional path inside the config directory")
    export_review.add_argument("--check-sources", action="store_true")
    export_review.set_defaults(handler=_review_export)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        return args.handler(args)
    except (ReshootConfigError, ConfigValidationError, FileExistsError, OSError) as exc:
        print(f"reshoot_comics: error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
