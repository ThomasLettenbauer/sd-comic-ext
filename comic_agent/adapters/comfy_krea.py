from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Callable, Mapping
import urllib.error
import urllib.parse
import urllib.request
from uuid import uuid4

from ..schemas import AdapterResult, OperationError
from .base import PreSubmitFailure, SubmissionUncertain


KREA_MODELS = ("Krea 2 Medium Turbo", "Krea 2 Medium", "Krea 2 Large")
VALID_CREATIVITY = ("raw", "low", "medium", "high")
ASPECT_RATIOS = {
    "1:1": 1.0, "4:3": 4 / 3, "3:2": 3 / 2, "16:9": 16 / 9,
    "2.35:1": 2.35, "4:5": 4 / 5, "2:3": 2 / 3, "9:16": 9 / 16,
}
LOCAL_DIMENSIONS = {
    "1:1": (1024, 1024), "4:3": (1152, 896), "3:2": (1216, 832),
    "16:9": (1344, 768), "2.35:1": (1536, 640), "4:5": (896, 1152),
    "2:3": (832, 1216), "9:16": (768, 1344),
}
LOCAL_MODEL_DEFAULT = "krea2_turbo_fp8_scaled.safetensors"
LOCAL_TEXT_ENCODER_DEFAULT = "qwen3vl_4b_fp8_scaled.safetensors"
LOCAL_VAE_DEFAULT = "qwen_image_vae.safetensors"
LOCAL_SAMPLING_DEFAULTS = {
    "steps": 8,
    "cfg": 1.0,
    "sampler_name": "euler",
    "scheduler": "simple",
    "weight_dtype": "default",
    "clip_device": "default",
}


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def workflow_fingerprint(workflow: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_json(workflow).encode("utf-8")).hexdigest()


def closest_aspect_ratio(width: int, height: int) -> str:
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive")
    target = width / height
    return min(ASPECT_RATIOS, key=lambda label: abs(math.log(target / ASPECT_RATIOS[label])))


def _local_sampling(payload: Mapping[str, Any]) -> dict[str, Any]:
    sampling = {
        key: payload.get(key, default)
        for key, default in LOCAL_SAMPLING_DEFAULTS.items()
    }
    if isinstance(sampling["steps"], bool) or not isinstance(sampling["steps"], int):
        raise TypeError("steps must be a positive integer")
    if sampling["steps"] <= 0:
        raise ValueError("steps must be a positive integer")
    cfg = sampling["cfg"]
    if isinstance(cfg, bool) or not isinstance(cfg, (int, float)):
        raise TypeError("cfg must be a finite nonnegative number")
    if not math.isfinite(float(cfg)) or cfg < 0:
        raise ValueError("cfg must be a finite nonnegative number")
    for field in ("sampler_name", "scheduler"):
        if not isinstance(sampling[field], str) or not sampling[field].strip():
            raise ValueError(f"{field} must be nonempty text")
    if sampling["weight_dtype"] not in {
        "default", "fp8_e4m3fn", "fp8_e4m3fn_fast", "fp8_e5m2"
    }:
        raise ValueError("unsupported weight_dtype")
    if sampling["clip_device"] not in {"default", "cpu"}:
        raise ValueError("clip_device must be 'default' or 'cpu'")
    return sampling


def _local_workflow(
    *,
    prompt: str,
    aspect_ratio: str,
    seed: int,
    filename_prefix: str,
    model: str,
    text_encoder: str,
    vae: str,
    init_image: str | None,
    denoise: float,
    latent_hires: Mapping[str, Any],
    sampling: Mapping[str, Any],
) -> dict[str, Any]:
    if aspect_ratio not in LOCAL_DIMENSIONS:
        raise ValueError(f"unsupported aspect ratio {aspect_ratio!r}")
    width, height = LOCAL_DIMENSIONS[aspect_ratio]
    workflow: dict[str, Any] = {
        "1": {"class_type": "UNETLoader", "inputs": {
            "unet_name": model, "weight_dtype": sampling["weight_dtype"],
        }},
        "2": {"class_type": "CLIPLoader", "inputs": {
            "clip_name": text_encoder, "type": "krea2", "device": sampling["clip_device"],
        }},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": vae}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["2", 0]}},
        "5": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["4", 0]}},
        "7": {"class_type": "KSampler", "inputs": {
            "model": ["1", 0], "positive": ["4", 0], "negative": ["5", 0],
            "latent_image": ["6", 0], "seed": seed,
            "steps": sampling["steps"], "cfg": sampling["cfg"],
            "sampler_name": sampling["sampler_name"],
            "scheduler": sampling["scheduler"], "denoise": denoise,
        }},
        "8": {"class_type": "VAEDecode", "inputs": {"samples": ["7", 0], "vae": ["3", 0]}},
        "9": {"class_type": "SaveImage", "inputs": {"filename_prefix": filename_prefix, "images": ["8", 0]}},
    }
    if init_image:
        workflow["6"] = {"class_type": "LoadImage", "inputs": {"image": init_image}}
        workflow["10"] = {"class_type": "ImageScale", "inputs": {
            "image": ["6", 0], "upscale_method": "lanczos", "width": width,
            "height": height, "crop": "center",
        }}
        workflow["11"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["10", 0], "vae": ["3", 0]}}
        workflow["7"]["inputs"]["latent_image"] = ["11", 0]
    else:
        workflow["6"] = {"class_type": "EmptyLatentImage", "inputs": {
            "width": width, "height": height, "batch_size": 1,
        }}

    if bool(latent_hires.get("enabled", False)):
        scale = float(latent_hires.get("scale", 1.25))
        hires_denoise = float(latent_hires.get("denoise", 0.34))
        if not 1.0 < scale <= 2.0 or not 0 < hires_denoise <= 1.0:
            raise ValueError("invalid latent-hires scale or denoise")
        workflow["12"] = {"class_type": "LatentUpscaleBy", "inputs": {
            "samples": ["7", 0], "upscale_method": "bislerp", "scale_by": scale,
        }}
        workflow["13"] = {"class_type": "KSampler", "inputs": {
            "model": ["1", 0], "positive": ["4", 0], "negative": ["5", 0],
            "latent_image": ["12", 0], "seed": seed,
            "steps": sampling["steps"], "cfg": sampling["cfg"],
            "sampler_name": sampling["sampler_name"],
            "scheduler": sampling["scheduler"], "denoise": hires_denoise,
        }}
        workflow["8"]["inputs"]["samples"] = ["13", 0]
    return workflow


def _cloud_workflow(
    *, prompt: str, model: str, aspect_ratio: str, creativity: str,
    seed: int, filename_prefix: str,
) -> dict[str, Any]:
    if model not in KREA_MODELS:
        raise ValueError(f"unsupported cloud Krea model {model!r}")
    if aspect_ratio not in ASPECT_RATIOS:
        raise ValueError(f"unsupported aspect ratio {aspect_ratio!r}")
    if creativity not in VALID_CREATIVITY:
        raise ValueError(f"unsupported creativity {creativity!r}")
    return {
        "1": {"class_type": "Krea2ImageNode", "inputs": {
            "prompt": prompt, "model": model, "model.aspect_ratio": aspect_ratio,
            "model.resolution": "1K", "model.creativity": creativity, "seed": seed,
        }},
        "2": {"class_type": "SaveImage", "inputs": {"filename_prefix": filename_prefix, "images": ["1", 0]}},
    }


@dataclass
class ComfyClient:
    base_url: str
    timeout: float = 60.0

    def __post_init__(self) -> None:
        self.base_url = self.base_url.rstrip("/")
        self.client_id = f"comic-agent-{uuid4()}"

    def request(self, path: str, payload: Mapping[str, Any] | None = None) -> Any:
        data = canonical_json(payload).encode("utf-8") if payload is not None else None
        headers = {"Content-Type": "application/json"} if data is not None else {}
        request = urllib.request.Request(f"{self.base_url}{path}", data=data, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                content = response.read()
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"ComfyUI HTTP {exc.code} for {path}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Cannot reach ComfyUI at {self.base_url}: {exc.reason}") from exc
        return json.loads(content) if content else None

    def queue(self, workflow: Mapping[str, Any]) -> str:
        response = self.request("/prompt", {"prompt": workflow, "client_id": self.client_id})
        remote_id = (response or {}).get("prompt_id")
        if not remote_id:
            raise RuntimeError(f"ComfyUI returned no prompt_id: {response!r}")
        return str(remote_id)

    def history(self, remote_id: str) -> dict[str, Any] | None:
        response = self.request(f"/history/{urllib.parse.quote(remote_id)}") or {}
        item = response.get(remote_id)
        return item if isinstance(item, dict) else None

    def all_history(self) -> dict[str, Any]:
        response = self.request("/history") or {}
        return response if isinstance(response, dict) else {}

    def queue_state(self) -> dict[str, Any]:
        response = self.request("/queue") or {}
        return response if isinstance(response, dict) else {}

    def download(self, image: Mapping[str, str], destination: Path) -> None:
        query = urllib.parse.urlencode({
            "filename": image["filename"], "subfolder": image.get("subfolder", ""),
            "type": image.get("type", "output"),
        })
        request = urllib.request.Request(f"{self.base_url}/view?{query}")
        part = destination.with_suffix(destination.suffix + ".part")
        destination.parent.mkdir(parents=True, exist_ok=True)
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response, part.open("wb") as handle:
                while chunk := response.read(1024 * 1024):
                    handle.write(chunk)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(part, destination)
        finally:
            part.unlink(missing_ok=True)

    def upload(self, source: Path, subfolder: str) -> str:
        boundary = f"----comicagent{uuid4().hex}"
        body = bytearray()
        def field(name: str, value: str) -> None:
            body.extend(f"--{boundary}\r\n".encode())
            body.extend(f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode())
            body.extend(value.encode())
            body.extend(b"\r\n")
        body.extend(f"--{boundary}\r\n".encode())
        body.extend(
            f'Content-Disposition: form-data; name="image"; filename="{source.name}"\r\n'.encode()
        )
        body.extend(b"Content-Type: image/png\r\n\r\n")
        body.extend(source.read_bytes())
        body.extend(b"\r\n")
        field("type", "input")
        field("subfolder", subfolder)
        field("overwrite", "true")
        body.extend(f"--{boundary}--\r\n".encode())
        request = urllib.request.Request(
            f"{self.base_url}/upload/image", data=bytes(body),
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                result = json.loads(response.read())
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"ComfyUI init upload failed: {detail}") from exc
        name = str(result.get("name", "")).strip()
        if not name:
            raise RuntimeError(f"ComfyUI init upload returned no filename: {result!r}")
        returned_subfolder = str(result.get("subfolder", "")).strip("/").strip(chr(92))
        return f"{returned_subfolder}/{name}" if returned_subfolder else name


COMFY_EXCLUSIVE_ADAPTERS = ("comfy_krea", "comfy_krea2edit")


class ComfyKreaAdapter:
    name = "comfy_krea"
    version = "1"
    requires_source_image = False

    def __init__(
        self,
        *,
        base_url: str = "http://127.0.0.1:8188",
        client: ComfyClient | None = None,
        poll_seconds: float = 2.0,
        timeout_seconds: float = 3600.0,
    ):
        self.client = client or ComfyClient(base_url)
        self.poll_seconds = poll_seconds
        self.timeout_seconds = timeout_seconds

    def capabilities(self) -> set[str]:
        return {"generate_panel", "generate_variant", "regenerate_panel", "img2img", "latent_hires"}

    def compile_workflow(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        mode = str(payload.get("mode", "local"))
        prompt = str(payload.get("compiled_prompt", "")).strip()
        if not prompt:
            raise ValueError("compiled_prompt is required")
        ratio = str(payload.get("aspect_ratio", "1:1"))
        seed = int(payload.get("seed", 0)) % 2_147_483_648
        prefix = str(payload.get("filename_prefix", f"comic_agent/{payload.get('job_id', 'panel')}"))
        if mode == "cloud":
            if not payload.get("allow_billable", False):
                raise PermissionError("cloud Krea requires constraints.allow_billable=true")
            return _cloud_workflow(
                prompt=prompt, model=str(payload.get("model", KREA_MODELS[0])),
                aspect_ratio=ratio, creativity=str(payload.get("creativity", "medium")),
                seed=seed, filename_prefix=prefix,
            )
        if mode != "local":
            raise ValueError(f"unknown Krea mode {mode!r}")
        sampling = _local_sampling(payload)
        return _local_workflow(
            prompt=prompt, aspect_ratio=ratio, seed=seed, filename_prefix=prefix,
            model=str(payload.get("model", LOCAL_MODEL_DEFAULT)),
            text_encoder=str(payload.get("text_encoder", LOCAL_TEXT_ENCODER_DEFAULT)),
            vae=str(payload.get("vae", LOCAL_VAE_DEFAULT)),
            init_image=payload.get("init_image_key"), denoise=float(payload.get("denoise", 1.0)),
            latent_hires=dict(payload.get("latent_hires") or {}),
            sampling=sampling,
        )

    def execute(
        self,
        payload: Mapping[str, Any],
        *,
        staging_dir: Path,
        remote_id: str | None = None,
        on_remote_id: Callable[[str], None] | None = None,
    ) -> AdapterResult:
        workflow = self.compile_workflow(payload)
        fingerprint = workflow_fingerprint(workflow)
        expected = payload.get("workflow_fingerprint")
        if expected and expected != fingerprint:
            return AdapterResult(
                status="failed",
                error=OperationError(code="workflow_fingerprint_mismatch", message="compiled workflow changed"),
                provenance={"expected": expected, "actual": fingerprint},
            )
        if remote_id is None:
            init_path = payload.get("init_image_path")
            if init_path:
                source = Path(str(init_path))
                try:
                    actual_hash = hashlib.sha256(source.read_bytes()).hexdigest()
                    if actual_hash != payload.get("init_image_sha256"):
                        raise RuntimeError("init image drifted from its planned SHA-256")
                    returned_key = self.client.upload(
                        source, str(payload.get("init_image_subfolder", "comic_agent/inputs"))
                    )
                    if returned_key != payload.get("init_image_key"):
                        raise RuntimeError(
                            f"ComfyUI returned init key {returned_key!r}, expected {payload.get('init_image_key')!r}"
                        )
                except Exception as exc:
                    raise PreSubmitFailure(f"ComfyUI init-image preparation failed: {exc}") from exc
            try:
                remote_id = self.client.queue(workflow)
            except Exception as exc:
                detail = str(exc)
                if "HTTP 400" in detail or "HTTP 404" in detail:
                    raise PreSubmitFailure(f"ComfyUI rejected the prompt: {exc}") from exc
                raise SubmissionUncertain(
                    f"ComfyUI submission outcome is uncertain: {exc}"
                ) from exc
            if on_remote_id:
                on_remote_id(remote_id)
        return self._wait_and_download(
            payload, staging_dir=staging_dir, remote_id=remote_id, fingerprint=fingerprint
        )

    def reconcile(
        self,
        payload: Mapping[str, Any],
        *,
        staging_dir: Path,
        remote_id: str | None = None,
    ) -> AdapterResult:
        workflow = self.compile_workflow(payload)
        fingerprint = workflow_fingerprint(workflow)
        if not remote_id:
            matches = self._find_remote_ids(str(payload.get("filename_prefix", "")))
            if len(matches) != 1:
                return AdapterResult(
                    status="needs_human",
                    error=OperationError(
                        code="submission_unresolved",
                        message="could not prove whether the uncertain ComfyUI submission exists",
                        details={"candidate_remote_ids": sorted(matches)},
                    ),
                    provenance={"workflow_fingerprint": fingerprint},
                )
            remote_id = next(iter(matches))
        return self._wait_and_download(
            payload, staging_dir=staging_dir, remote_id=remote_id,
            fingerprint=fingerprint, wait=False,
        )

    def _wait_and_download(
        self,
        payload: Mapping[str, Any],
        *,
        staging_dir: Path,
        remote_id: str,
        fingerprint: str,
        wait: bool = True,
    ) -> AdapterResult:
        deadline = time.monotonic() + self.timeout_seconds
        while True:
            item = self.client.history(remote_id)
            if item:
                status = item.get("status", {})
                if status.get("status_str") == "error":
                    return AdapterResult(
                        status="failed", remote_id=remote_id,
                        error=OperationError(
                            code="remote_failed", message="ComfyUI reported a verified failure",
                            details={"messages": status.get("messages", [])},
                        ),
                        provenance={"workflow_fingerprint": fingerprint},
                    )
                image = self._first_image(item)
                if image:
                    destination = staging_dir / f"{payload.get('job_id', remote_id)}.png"
                    try:
                        self.client.download(image, destination)
                    except Exception as exc:
                        raise SubmissionUncertain(
                            f"ComfyUI completed but image download remains unresolved: {exc}",
                            remote_id=remote_id,
                        ) from exc
                    if not destination.is_file() or destination.stat().st_size == 0:
                        raise SubmissionUncertain("ComfyUI download produced no file", remote_id=remote_id)
                    return AdapterResult(
                        status="succeeded", remote_id=remote_id,
                        artifacts=[{"path": str(destination), "kind": "panel_image", "media_type": "image/png"}],
                        provenance={
                            "adapter": self.name, "adapter_version": self.version,
                            "workflow_fingerprint": fingerprint, "remote_image": image,
                        },
                    )
                if status.get("completed"):
                    return AdapterResult(
                        status="failed", remote_id=remote_id,
                        error=OperationError(code="missing_remote_image", message="ComfyUI completed without an image"),
                        provenance={"workflow_fingerprint": fingerprint},
                    )
            if not wait:
                return AdapterResult(
                    status="uncertain", remote_id=remote_id,
                    error=OperationError(code="remote_still_running", message="ComfyUI job is not yet resolved"),
                    provenance={"workflow_fingerprint": fingerprint},
                )
            if time.monotonic() >= deadline:
                raise SubmissionUncertain("ComfyUI job exceeded wait timeout", remote_id=remote_id)
            time.sleep(max(0.05, self.poll_seconds))

    @staticmethod
    def _first_image(item: Mapping[str, Any]) -> dict[str, str] | None:
        for output in (item.get("outputs") or {}).values():
            if not isinstance(output, Mapping):
                continue
            images = output.get("images") or []
            if images:
                image = images[0]
                return {
                    "filename": str(image["filename"]), "subfolder": str(image.get("subfolder", "")),
                    "type": str(image.get("type", "output")),
                }
        return None

    def _find_remote_ids(self, prefix: str) -> set[str]:
        if not prefix:
            return set()
        found: set[str] = set()

        def matches(workflow: Any) -> bool:
            if not isinstance(workflow, Mapping):
                return False
            return any(
                isinstance(node, Mapping)
                and node.get("class_type") == "SaveImage"
                and (node.get("inputs") or {}).get("filename_prefix") == prefix
                for node in workflow.values()
            )

        queue = self.client.queue_state()
        for group in ("queue_running", "queue_pending"):
            for item in queue.get(group, []) or []:
                if isinstance(item, list) and len(item) > 2 and matches(item[2]):
                    found.add(str(item[1]))
        for remote_id, item in self.client.all_history().items():
            prompt = item.get("prompt", []) if isinstance(item, Mapping) else []
            if isinstance(prompt, list) and len(prompt) > 2 and matches(prompt[2]):
                found.add(str(remote_id))
        return found
