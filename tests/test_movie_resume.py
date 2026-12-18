import json
from pathlib import Path
import struct
import tempfile
import unittest

from comic.movie.batch import BatchResult, render_batch, retry_job
from comic.movie.render_plan import compile_render_plan
from comic.movie.renderer import render_job_fingerprint
from comic.movie.seeds import derive_video_seed


def write_png_header(path: Path, width: int = 1600, height: int = 900) -> None:
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + b"\x00\x00\x00\x0dIHDR"
        + struct.pack(">II", width, height)
    )


class FakeComfyClient:
    def __init__(self, *, fail_downloads: int = 0):
        self.fail_downloads = fail_downloads
        self.calls = []
        self.queue_count = 0
        self.workflow_seeds = []

    def upload_image(self, source, subfolder):
        self.calls.append(("upload", Path(source), subfolder))
        return f"uploaded/{Path(source).name}"

    def queue_workflow(self, workflow):
        self.calls.append(("queue", workflow))
        self.workflow_seeds.append(workflow["8"]["inputs"]["noise_seed"])
        self.queue_count += 1
        return f"prompt-{self.queue_count}"

    def wait_for_video(self, prompt_id, **kwargs):
        self.calls.append(("wait", prompt_id, kwargs))
        return {"filename": f"{prompt_id}.mp4", "type": "output"}

    def download_video(self, media, destination):
        self.calls.append(("download", media, Path(destination)))
        if self.fail_downloads:
            self.fail_downloads -= 1
            raise RuntimeError("temporary download failure")
        Path(destination).write_bytes(f"video-{self.queue_count}".encode("ascii"))
        return Path(destination)


class MovieResumeTests(unittest.TestCase):
    def setUp(self):
        self.script = {
            "title": "Resume Test",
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
                            "animation": {"prompt": "Snow drifts steadily."},
                        },
                        {
                            "id": "p2",
                            "scene": "A lantern glows by the gate.",
                            "shot": "insert",
                            "seed": 43,
                            "animation": {"prompt": "The flame flickers softly."},
                        },
                    ]
                }
            ],
        }

    def _plan(self, root: Path, script=None):
        script = self.script if script is None else script
        panel_dir = root / "panels"
        output_dir = root / "clips"
        panel_dir.mkdir(parents=True)
        write_png_header(panel_dir / "p1.png")
        write_png_header(panel_dir / "p2.png", 900, 1600)
        return compile_render_plan(script, panel_dir, output_dir)

    def test_unchanged_nonempty_final_and_matching_manifest_are_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = self._plan(root)
            client = FakeComfyClient()

            first = render_batch(plan, client)
            self.assertIsInstance(first, BatchResult)
            self.assertEqual([item.status for item in first], ["generated", "generated"])
            calls_after_first = len(client.calls)
            second = render_batch(plan, client)

            self.assertEqual([item.status for item in second], ["skipped", "skipped"])
            self.assertEqual(len(client.calls), calls_after_first)
            self.assertTrue(all(item.fingerprint for item in second))
            self.assertEqual(second["p1"].status, "skipped")

    def test_final_or_manifest_missing_never_resumes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = self._plan(root)
            client = FakeComfyClient()
            render_batch(plan[:1], client)
            job = plan[0]
            job.output_path.unlink()
            rerender = render_batch((job,), client)
            self.assertEqual(rerender[0].status, "generated")

            job.output_path.with_suffix(".json").unlink()
            rerender_again = render_batch((job,), client)
            self.assertEqual(rerender_again[0].status, "generated")

    def test_material_source_prompt_and_model_changes_regenerate_and_preserve_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = self._plan(root)
            client = FakeComfyClient()
            render_batch(plan[:1], client)
            report_path = plan[0].output_path.with_suffix(".json")
            first_report = json.loads(report_path.read_text(encoding="utf-8"))

            # Same dimensions, different bytes: the fingerprint must change.
            plan[0].source_image.write_bytes(plan[0].source_image.read_bytes() + b"changed")
            changed_source = render_batch(plan[:1], client)
            self.assertEqual(changed_source[0].status, "generated")
            second_report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(second_report["history"][0]["fingerprint"], first_report["fingerprint"])

            changed_script = json.loads(json.dumps(self.script))
            changed_script["pages"][0]["panels"][0]["animation"]["prompt"] = "A different motion."
            changed_plan = self._plan(root / "changed", changed_script)
            # Point the changed job at the existing output to isolate the
            # prompt/model material-input change from output naming.
            from dataclasses import replace

            changed_job = replace(changed_plan[0], output_path=plan[0].output_path)
            prompt_change = render_batch((changed_job,), client)
            self.assertEqual(prompt_change[0].status, "generated")

            model_change = render_batch(
                (changed_job,),
                client,
                model_config={"model": "different-unet.safetensors"},
            )
            self.assertEqual(model_change[0].status, "generated")

    def test_force_bypasses_matching_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = self._plan(root)
            client = FakeComfyClient()
            render_batch(plan[:1], client)
            calls_before = len(client.calls)
            forced = render_batch(plan[:1], client, force=True)
            self.assertEqual(forced[0].status, "generated")
            self.assertGreater(len(client.calls), calls_before)
            self.assertTrue(forced[0].report["history"])

    def test_retry_increments_attempt_derives_seed_and_preserves_old_clip_on_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = self._plan(root)
            client = FakeComfyClient(fail_downloads=1)
            old_path = plan[0].output_path
            old_path.parent.mkdir(parents=True)
            old_path.write_bytes(b"accepted old clip")

            result = render_batch(plan[:1], client, max_attempts=2)

            self.assertEqual(result[0].status, "generated")
            self.assertEqual(result[0].attempts, 2)
            self.assertEqual(result[0].attempt, 1)
            self.assertEqual(client.workflow_seeds[0], plan[0].video_seed)
            self.assertEqual(
                client.workflow_seeds[1],
                derive_video_seed(plan[0].image_seed, "p1", "minimax_h3", 1),
            )
            self.assertEqual(old_path.read_bytes(), b"video-2")
            report = json.loads(old_path.with_suffix(".json").read_text(encoding="utf-8"))
            self.assertEqual(report["attempt"], 1)
            self.assertEqual(report["history"][0]["attempt"], 0)
            self.assertIn("temporary download failure", report["history"][0]["error"])

            retry = retry_job(plan[0])
            self.assertEqual(retry.attempt, 1)
            self.assertEqual(retry.video_seed, client.workflow_seeds[1])

            calls_after_success = len(client.calls)
            resumed = render_batch(plan[:1], client, max_attempts=2)
            self.assertEqual(resumed[0].status, "skipped")
            self.assertEqual(resumed[0].attempt, 1)
            self.assertEqual(len(client.calls), calls_after_success)

    def test_explicit_seed_is_stable_and_later_retry_recompiles_prompt_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            script = json.loads(json.dumps(self.script))
            script["pages"][0]["panels"][0]["animation"]["seed"] = 777
            plan = self._plan(root, script)
            self.assertEqual(plan[0].explicit_video_seed, 777)
            self.assertIsNotNone(plan[0].prompt_inputs)

            client = FakeComfyClient(fail_downloads=2)
            result = render_batch(plan[:1], client, max_attempts=3)

            self.assertEqual(result[0].status, "generated")
            self.assertEqual(result[0].attempt, 2)
            self.assertEqual(client.workflow_seeds, [777, 777, 777])
            prompts = [
                call[1]["6"]["inputs"]["prompt"]
                for call in client.calls
                if call[0] == "queue"
            ]
            self.assertEqual(len(prompts), 3)
            self.assertNotIn("Retry attempt", prompts[0])
            self.assertNotIn("Retry attempt", prompts[1])
            self.assertEqual(prompts[2].count("Retry attempt 2"), 1)

            retry = retry_job(plan[0], 2)
            self.assertEqual(retry.video_seed, 777)
            self.assertEqual(retry.compiled_prompt, prompts[2])
            self.assertEqual(retry.compiled_prompt.count("Retry attempt 2"), 1)

    def test_batch_order_and_cooperative_stop_are_recorded(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = self._plan(root)
            client = FakeComfyClient()
            stop_calls = 0

            def should_stop():
                nonlocal stop_calls
                stop_calls += 1
                return stop_calls > 1

            result = render_batch(plan, client, should_stop=should_stop)
            self.assertEqual([item.panel_id for item in result], ["p1", "p2"])
            self.assertEqual([item.status for item in result], ["generated", "stopped"])
            self.assertTrue(result.stopped)
            self.assertEqual(result.statuses["p2"], "stopped")
            self.assertEqual(len([call for call in client.calls if call[0] == "queue"]), 1)

    def test_fingerprint_helper_matches_manifest_fingerprint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = self._plan(root)
            client = FakeComfyClient()
            render_batch(plan[:1], client)
            report = json.loads(plan[0].output_path.with_suffix(".json").read_text(encoding="utf-8"))
            self.assertEqual(report["fingerprint"], render_job_fingerprint(plan[0]))


if __name__ == "__main__":
    unittest.main()
