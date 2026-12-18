"""Audit a live ComfyUI instance against a hardware runtime profile."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any
import urllib.error
import urllib.request


ROOT = Path(__file__).resolve().parents[1]


def _load_json_url(url: str) -> Any:
    request = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.loads(response.read())


def _expanded_path(value: str) -> Path:
    return Path(os.path.expandvars(value)).expanduser().resolve()


def audit(
    profile_path: Path,
    *,
    comfy_url: str | None = None,
    comfy_root: Path | None = None,
) -> dict[str, Any]:
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    configured = profile["comfyui"]
    endpoint = (comfy_url or configured["endpoint"]).rstrip("/")
    root = (comfy_root or _expanded_path(configured["root"])).resolve()

    try:
        stats = _load_json_url(f"{endpoint}/system_stats")
        object_info = _load_json_url(f"{endpoint}/object_info")
    except (OSError, urllib.error.URLError, json.JSONDecodeError) as exc:
        return {
            "ok": False,
            "profile": profile["profile_id"],
            "endpoint": endpoint,
            "error": f"cannot query ComfyUI: {exc}",
        }

    system = stats.get("system", {})
    devices = stats.get("devices", [])
    gpu = devices[0] if devices else {}
    node_names = set(object_info)
    required_nodes = profile["audit"]["required_nodes"]
    required_models = profile["audit"]["required_models"]
    missing_nodes = [name for name in required_nodes if name not in node_names]
    missing_models = [
        name for name in required_models
        if not (root / "models" / Path(name)).is_file()
    ]

    reuse: dict[str, Any] = {}
    for tier, records in profile["reuse_tools"].items():
        reuse[tier] = []
        for record in records:
            item = dict(record)
            node_options = item.get("nodes_any_of", [])
            if node_options:
                item["nodes_ready"] = [name for name in node_options if name in node_names]
                item["node_ready"] = bool(item["nodes_ready"])
            model = item.get("model")
            if model:
                item["model_ready"] = (root / "models" / Path(model)).is_file()
            item["ready"] = bool(
                item.get("node_ready", True) and item.get("model_ready", True)
            )
            reuse[tier].append(item)

    expected_vram = int(profile["hardware"]["vram_bytes_min"])
    expected_ram = int(profile["hardware"]["system_ram_bytes_min"])
    actual_vram = int(gpu.get("vram_total", 0))
    actual_ram = int(system.get("ram_total", 0))
    return {
        "ok": (
            not missing_nodes
            and not missing_models
            and actual_vram >= expected_vram
            and actual_ram >= expected_ram
        ),
        "profile": profile["profile_id"],
        "reviewed_at": profile["reviewed_at"],
        "endpoint": endpoint,
        "comfy_root": str(root),
        "runtime": {
            "comfyui_version": system.get("comfyui_version"),
            "pytorch_version": system.get("pytorch_version"),
            "python_version": system.get("python_version"),
            "argv": system.get("argv", []),
            "gpu": gpu.get("name"),
            "vram_total": actual_vram,
            "vram_free": int(gpu.get("vram_free", 0)),
            "ram_total": actual_ram,
            "ram_free": int(system.get("ram_free", 0)),
        },
        "required": {
            "missing_nodes": missing_nodes,
            "missing_models": missing_models,
            "hardware_ok": actual_vram >= expected_vram and actual_ram >= expected_ram,
        },
        "reuse_tools": reuse,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--comfy-url")
    parser.add_argument("--comfy-root", type=Path)
    parser.add_argument("--json", action="store_true", help="print the complete JSON report")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    result = audit(
        args.profile.resolve(),
        comfy_url=args.comfy_url,
        comfy_root=args.comfy_root,
    )
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        print(f"profile={result.get('profile')} ok={result.get('ok')}")
        if "error" in result:
            print(result["error"])
        else:
            runtime = result["runtime"]
            print(
                f"ComfyUI={runtime['comfyui_version']} "
                f"torch={runtime['pytorch_version']} GPU={runtime['gpu']}"
            )
            required = result["required"]
            print(
                f"missing_nodes={len(required['missing_nodes'])} "
                f"missing_models={len(required['missing_models'])}"
            )
            for tier, records in result["reuse_tools"].items():
                ready = ", ".join(item["id"] for item in records if item["ready"]) or "none"
                print(f"{tier}: {ready}")
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
