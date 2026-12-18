import hashlib
import json
from dataclasses import replace
from pathlib import Path
import struct
import tempfile
import unittest

from comic.movie.render_plan import compile_render_plan
from comic.movie.renderer import MovieRenderError, render_job_fingerprint, render_panel


def write_png_header(path: Path, width: int, height: int) -> None:
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + b"\x00\x00\x00\x0dIHDR"
        + struct.pack(">II", width, height)
    )


class FakeComfyClient:
    def __init__(self, *, fail_at: str | None = None, video_bytes: bytes = b"video bytes"):
        self.fail_at = fail_at
        self.video_bytes = video_bytes
        self.calls = []

    def upload_image(self, source, subfolder):
        self.calls.append(("upload", Path(source), subfolder))
        if self.fail_at == "upload":
            raise RuntimeError("upload failed")
        return "movie-input/p1.png"

    def queue_workflow(self, workflow):
        self.calls.append(("queue", workflow))
        if self.fail_at == "queue":
            raise RuntimeError("queue failed")
        return "prompt/123"

    def wait_for_video(self, prompt_id, **kwargs):
        self.calls.append(("wait", prompt_id, kwargs))
        if self.fail_at == "wait":
            raise RuntimeError("wait failed")
        return {"filename": "remote.mp4", "subfolder": "movie", "type": "output"}

    def download_video(self, media, destination):
        self.calls.append(("download", media, Path(destination)))
        if self.fail_at == "download":
            raise RuntimeError("download failed")
        Path(destination).write_bytes(self.video_bytes)
        return Path(destination)


class MovieRendererTests(unittest.TestCase):
    def setUp(self):
        self.script = {
            "title": "Renderer Test",
            "generation": {"base_positive": "painterly comic"},
            "movie": {
                "backend": "minimax_h3",
                "fps": 24,
                "default_duration_s": 3,
                "seed_strategy": "derive_from_image",
                "native_audio": False,
            },
            "pages": [
                {
                    "panels": [
                        {
                            "id": "p1",
                            "scene": "A scout stands in a snowy clearing.",
                            "shot": "wide",
                            "seed": 42,
                            "animation": {
                                "prompt": "Snow drifts while the scout remains stable.",
                                "duration_s": 2,
                                "seed": 7,
                            },
                        }
                    ]
                }
            ],
        }

    def _plan(self, root: Path):
        panel_dir = root / "panels"
        output_dir = root / "clips"
        panel_dir.mkdir()
        write_png_header(panel_dir / "p1.png", 1600, 900)
        return compile_render_plan(self.script, panel_dir, output_dir)

    def test_render_uploads_builds_queues_downloads_and_writes_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            job = self._plan(root)[0]
            final_path = job.output_path
            final_path.parent.mkdir(parents=True)
            final_path.write_bytes(b"old accepted clip")
            report_path = root / "reports" / "p1.json"
            client = FakeComfyClient()

            report = render_panel(
                job,
                client,
                model_config={"model": "custom-unet.safetensors"},
                report_path=report_path,
                timeout=17,
                poll_interval=0,
            )

            self.assertEqual([call[0] for call in client.calls], ["upload", "queue", "wait", "download"])
            upload = client.calls[0]
            self.assertEqual(upload[1], job.source_image)
            self.assertEqual(upload[2], "sd_comic_ext/movie")
            workflow = client.calls[1][1]
            self.assertEqual(workflow["4"]["inputs"]["image"], "movie-input/p1.png")
            self.assertEqual(workflow["6"]["inputs"]["prompt"], job.compiled_prompt)
            self.assertEqual(workflow["6"]["inputs"]["length"], 56)
            self.assertEqual(workflow["5"]["inputs"]["width"], job.target_width)
            self.assertEqual(workflow["13"]["inputs"]["fps"], job.fps)
            self.assertEqual(workflow["8"]["inputs"]["noise_seed"], job.video_seed)
            self.assertIn("p1_attempt0", workflow["14"]["inputs"]["filename_prefix"])
            self.assertEqual(client.calls[2][1], "prompt/123")
            self.assertEqual(client.calls[2][2], {"timeout": 17, "poll_interval": 0})
            self.assertEqual(client.calls[3][1]["filename"], "remote.mp4")
            self.assertNotEqual(client.calls[3][2], final_path)
            self.assertTrue(client.calls[3][2].name.endswith("download.mp4"))

            self.assertEqual(final_path.read_bytes(), b"video bytes")
            self.assertFalse(any(path.name.startswith(".p1.attempt0.") for path in final_path.parent.iterdir()))
            self.assertEqual(report["panel_id"], "p1")
            self.assertEqual(report["source_image_sha256"], hashlib.sha256(job.source_image.read_bytes()).hexdigest())
            self.assertEqual(report["compiled_prompt"], job.compiled_prompt)
            self.assertEqual(report["image_seed"], 42)
            self.assertEqual(report["video_seed"], 7)
            self.assertEqual(report["attempt"], 0)
            self.assertEqual(report["backend"], "minimax_h3")
            self.assertEqual(report["model_settings"]["unet_name"], "custom-unet.safetensors")
            self.assertEqual(report["duration_s"], job.duration_s)
            self.assertEqual(report["fps"], job.fps)
            self.assertEqual(report["frame_count"], 56)
            self.assertEqual(
                report["timing"],
                {"duration_s": job.duration_s, "fps": job.fps, "frame_count": 56},
            )
            self.assertEqual(report["backend_settings"]["duration_s"], job.duration_s)
            self.assertEqual(report["backend_settings"]["fps"], job.fps)
            self.assertEqual(report["backend_settings"]["frame_count"], 56)
            self.assertEqual(report["comfy_prompt_id"], "prompt/123")
            self.assertEqual(report["output_path"], str(final_path))
            self.assertTrue(report["completed_at"].endswith("Z"))
            self.assertEqual(json.loads(report_path.read_text(encoding="utf-8")), report)

    def test_fingerprint_includes_effective_timing(self):
        with tempfile.TemporaryDirectory() as tmp:
            job = self._plan(Path(tmp))[0]
            baseline = render_job_fingerprint(job)
            self.assertNotEqual(baseline, render_job_fingerprint(replace(job, fps=30)))
            self.assertNotEqual(baseline, render_job_fingerprint(replace(job, duration_s=3)))

    def test_sampling_settings_are_fingerprinted_and_reach_workflow(self):
        with tempfile.TemporaryDirectory() as tmp:
            job = self._plan(Path(tmp))[0]
            baseline = render_job_fingerprint(job)
            tuned = {"steps": 8, "sampler_name": "euler"}
            self.assertNotEqual(
                baseline,
                render_job_fingerprint(job, sampling_config=tuned),
            )

            client = FakeComfyClient()
            report = render_panel(job, client, sampling_config=tuned)
            workflow = client.calls[1][1]
            self.assertEqual(workflow["9"]["inputs"]["sampler_name"], "euler")
            self.assertEqual(workflow["10"]["inputs"]["steps"], 8)
            self.assertEqual(report["sampling_settings"]["steps"], 8)

    def test_upscale_settings_are_fingerprinted_and_reach_workflow(self):
        with tempfile.TemporaryDirectory() as tmp:
            job = self._plan(Path(tmp))[0]
            baseline = render_job_fingerprint(job)
            enabled = {"enabled": True}
            self.assertNotEqual(
                baseline,
                render_job_fingerprint(job, upscale_config=enabled),
            )

            client = FakeComfyClient()
            report = render_panel(job, client, upscale_config=enabled)
            workflow = client.calls[1][1]
            self.assertEqual(workflow["20"]["class_type"], "MinimaxH3LatentUpscaler3D")
            self.assertEqual(workflow["20"]["inputs"]["mode.scale"], 2.0)
            self.assertEqual(workflow["12"]["inputs"]["samples"], ["20", 0])
            self.assertTrue(report["upscale_settings"]["enabled"])
            self.assertEqual(report["upscale_settings"]["scale"], 2.0)

    def test_invalid_timing_is_rejected_before_client_work(self):
        with tempfile.TemporaryDirectory() as tmp:
            job = self._plan(Path(tmp))[0]
            client = FakeComfyClient()

            with self.assertRaisesRegex(ValueError, "duration_s must be finite"):
                render_panel(replace(job, duration_s=float("nan")), client)

            self.assertEqual(client.calls, [])

    def test_failure_does_not_replace_existing_clip_or_leave_staging_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            job = self._plan(root)[0]
            final_path = job.output_path
            final_path.parent.mkdir(parents=True)
            final_path.write_bytes(b"keep this clip")
            report_path = root / "reports" / "p1.json"
            client = FakeComfyClient(fail_at="download")

            with self.assertRaisesRegex(MovieRenderError, "p1"):
                render_panel(job, client, report_path=report_path)

            self.assertEqual(final_path.read_bytes(), b"keep this clip")
            self.assertFalse(report_path.exists())
            self.assertEqual(
                [path.name for path in final_path.parent.iterdir() if path.name.startswith(".p1.attempt0.")],
                [],
            )

    def test_empty_download_does_not_replace_existing_clip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            job = self._plan(root)[0]
            final_path = job.output_path
            final_path.parent.mkdir(parents=True)
            final_path.write_bytes(b"keep this clip")
            client = FakeComfyClient(video_bytes=b"")

            with self.assertRaisesRegex(MovieRenderError, "empty"):
                render_panel(job, client)
            self.assertEqual(final_path.read_bytes(), b"keep this clip")


if __name__ == "__main__":
    unittest.main()
