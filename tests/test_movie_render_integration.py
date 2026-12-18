import json
from dataclasses import replace
from pathlib import Path
import struct
import tempfile
import unittest
from urllib.parse import parse_qs, urlsplit

from comic.movie.comfy_client import ComfyClient
from comic.movie.render_plan import compile_render_plan
from comic.movie.renderer import render_job_fingerprint, render_panel


class FakeHTTPResponse:
    def __init__(self, body):
        if isinstance(body, bytes):
            self._body = body
        else:
            self._body = json.dumps(body).encode("utf-8")
        self.closed = False

    def read(self):
        return self._body

    def close(self):
        self.closed = True


class RenderWorkflowOpener:
    """Deterministic urllib transport for the real ComfyClient."""

    def __init__(self):
        self.requests = []
        self.responses = []

    def __call__(self, request, timeout=None):
        self.requests.append((request, timeout))
        path = urlsplit(request.full_url).path
        if path == "/upload/image":
            response = FakeHTTPResponse({"name": "uploaded.png", "subfolder": "movie/input"})
        elif path == "/prompt":
            response = FakeHTTPResponse({"prompt_id": "job-integration"})
        elif path == "/history/job-integration":
            response = FakeHTTPResponse(
                {
                    "job-integration": {
                        "status": {"status_str": "success", "completed": True},
                        "outputs": {
                            "14": {
                                "gifs": [
                                    {
                                        "filename": "clip.mp4",
                                        "subfolder": "movie",
                                        "type": "output",
                                    }
                                ]
                            }
                        },
                    }
                }
            )
        elif path == "/view":
            response = FakeHTTPResponse(b"encoded integration video")
        else:
            raise AssertionError(f"unexpected ComfyUI request path: {path}")
        self.responses.append(response)
        return response


def write_png_header(path: Path, width: int, height: int) -> None:
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + b"\x00\x00\x00\x0dIHDR"
        + struct.pack(">II", width, height)
    )


class MovieRenderIntegrationTests(unittest.TestCase):
    def test_render_job_uses_real_client_and_minimax_workflow_end_to_end(self):
        script = {
            "title": "Integration Movie",
            "generation": {"base_positive": "painterly comic"},
            "movie": {
                "backend": "minimax_h3",
                "fps": 30,
                "default_duration_s": 4,
                "seed_strategy": "derive_from_image",
                "native_audio": False,
            },
            "pages": [
                {
                    "panels": [
                        {
                            "id": "p1",
                            "scene": "A scout crosses a snowy clearing.",
                            "shot": "wide",
                            "seed": 19,
                            "animation": {
                                "prompt": "Snow drifts while the scout keeps moving.",
                                "duration_s": 2.25,
                                "seed": 77,
                            },
                        }
                    ]
                }
            ],
        }

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            panel_dir = root / "panels"
            panel_dir.mkdir()
            source = panel_dir / "story_p1.png"
            write_png_header(source, 1600, 900)
            output_dir = root / "clips"
            job = compile_render_plan(script, panel_dir, output_dir)[0]
            model_config = {"unet_name": "custom-unet.safetensors"}
            opener = RenderWorkflowOpener()
            client = ComfyClient(
                "http://comfy.test",
                client_id="integration-client",
                timeout=5,
                poll_interval=0,
                opener=opener,
                sleeper=lambda _: None,
            )

            report = render_panel(job, client, model_config=model_config)

            requests = [request for request, _timeout in opener.requests]
            self.assertEqual(
                [urlsplit(request.full_url).path for request in requests],
                ["/upload/image", "/prompt", "/history/job-integration", "/view"],
            )
            self.assertEqual(
                [request.get_method() for request in requests],
                ["POST", "POST", "GET", "GET"],
            )

            upload_body = requests[0].data
            self.assertIn(b'filename="story_p1.png"', upload_body)
            self.assertIn(b"name=\"subfolder\"\r\n\r\nsd_comic_ext/movie", upload_body)
            self.assertIn(source.read_bytes(), upload_body)

            queue_payload = json.loads(requests[1].data.decode("utf-8"))
            self.assertEqual(queue_payload["client_id"], "integration-client")
            graph = queue_payload["prompt"]
            self.assertEqual(graph["4"]["inputs"]["image"], "movie/input/uploaded.png")
            self.assertEqual(graph["1"]["inputs"]["unet_name"], "custom-unet.safetensors")
            self.assertEqual(graph["6"]["inputs"]["prompt"], job.compiled_prompt)
            self.assertEqual(graph["6"]["inputs"]["first_frame"], ["5", 0])
            self.assertEqual(graph["6"]["inputs"]["width"], job.target_width)
            self.assertEqual(graph["6"]["inputs"]["height"], job.target_height)
            self.assertEqual(graph["6"]["inputs"]["length"], 73)
            self.assertEqual(graph["8"]["inputs"]["noise_seed"], job.video_seed)
            self.assertEqual(graph["13"]["inputs"]["fps"], job.fps)
            self.assertIn("p1_attempt0", graph["14"]["inputs"]["filename_prefix"])

            view_query = parse_qs(urlsplit(requests[3].full_url).query)
            self.assertEqual(view_query["filename"], ["clip.mp4"])
            self.assertEqual(view_query["subfolder"], ["movie"])
            self.assertEqual(view_query["type"], ["output"])

            final_path = job.output_path
            self.assertEqual(final_path.read_bytes(), b"encoded integration video")
            self.assertFalse(any(path.name.startswith(".p1.attempt0.") for path in output_dir.iterdir()))
            report_path = final_path.with_suffix(".json")
            self.assertTrue(report_path.is_file())
            self.assertEqual(json.loads(report_path.read_text(encoding="utf-8")), report)
            self.assertEqual(report["source_image"], str(source))
            self.assertEqual(report["output_path"], str(final_path))
            self.assertEqual(report["comfy_prompt_id"], "job-integration")
            self.assertEqual(report["duration_s"], 2.25)
            self.assertEqual(report["fps"], 30)
            self.assertEqual(report["frame_count"], 73)
            self.assertEqual(
                report["timing"],
                {"duration_s": 2.25, "fps": 30, "frame_count": 73},
            )
            self.assertEqual(report["backend_settings"]["duration_s"], 2.25)
            self.assertEqual(report["backend_settings"]["fps"], 30)
            self.assertEqual(report["backend_settings"]["frame_count"], 73)
            self.assertEqual(
                report["fingerprint"],
                render_job_fingerprint(job, model_config=model_config),
            )
            self.assertNotEqual(
                report["fingerprint"],
                render_job_fingerprint(replace(job, fps=24), model_config=model_config),
            )


if __name__ == "__main__":
    unittest.main()
