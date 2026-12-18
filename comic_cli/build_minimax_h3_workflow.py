"""Export a MiniMax H3 API workflow without contacting ComfyUI.

The JSON config contains keyword arguments for the selected pure builder.
This command never uploads, submits, polls, or changes production state.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from comic.movie.backends.minimax_h3 import (  # noqa: E402
    build_latent_decode_workflow,
    build_workflow,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("sample", "decode"))
    parser.add_argument("--config", type=Path, required=True,
                        help="JSON object of builder keyword arguments")
    parser.add_argument("--output", type=Path, required=True,
                        help="New API-format workflow JSON; existing files are preserved")
    args = parser.parse_args(argv)
    try:
        config = json.loads(args.config.read_text(encoding="utf-8-sig"))
        if not isinstance(config, dict):
            raise ValueError("config must be a JSON object")
        builder = build_workflow if args.stage == "sample" else build_latent_decode_workflow
        graph = builder(**config)
        # Exclusive creation prevents overwriting either inputs or earlier plans.
        with args.output.open("x", encoding="utf-8") as handle:
            handle.write(json.dumps(graph, indent=2) + "\n")
    except (OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
