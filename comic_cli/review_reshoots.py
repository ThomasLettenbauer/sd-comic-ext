"""Launch the standalone local Gradio reshoot review helper.

Usage::

    C:/Python314/python.exe scripts/review_reshoots.py --config \
        _local/reshoots/aenar_01/reshoot.json --port 8766

The launcher binds to loopback and disables Gradio sharing.  It never starts a
generation job or applies a candidate as a side effect.
"""
from __future__ import annotations

import sys
from pathlib import Path

# Running ``python scripts/review_reshoots.py`` puts ``scripts`` ahead of the
# repository root on sys.path.  Add the root only when needed; this keeps the
# script useful without installing the extension package.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from comic.ui_reshoot import main  # noqa: E402


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
