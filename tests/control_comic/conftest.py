from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
from typing import Any, Iterable

import pytest

from comic_agent.core.engine import Engine
from control_comic.cli import main
from tests.agent.helpers import FakeGenerationAdapter, import_witch


@pytest.fixture
def witch_project(tmp_path: Path):
    """Return an imported, image-backed Witch fixture and close its DB after use."""

    project_dir = tmp_path / "witch-project"
    engine = Engine.open(project_dir, generation_adapters=[FakeGenerationAdapter()])
    import_witch(engine, project_dir, with_images=True)
    try:
        yield project_dir, engine
    finally:
        engine.close()


def invoke_cli(arguments: Iterable[str]) -> tuple[int, dict[str, Any], str, str]:
    """Run the ordinary CLI and parse its one-object stdout contract."""

    stdout = io.StringIO()
    stderr = io.StringIO()
    with redirect_stdout(stdout), redirect_stderr(stderr):
        exit_code = main(list(arguments))
    raw = stdout.getvalue()
    lines = raw.splitlines()
    assert len(lines) == 1, raw
    payload = json.loads(lines[0])
    assert isinstance(payload, dict)
    return exit_code, payload, raw, stderr.getvalue()
