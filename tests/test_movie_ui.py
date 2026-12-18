import json
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from comic import ui_movie


def fake_job(panel_id, prompt):
    return SimpleNamespace(
        panel_id=panel_id,
        source_image=Path("panels") / f"{panel_id}.png",
        resolved_shot="wide",
        duration_s=2.5,
        duration_scale=2,
        interpolation_factor=2,
        timeline_duration_s=5,
        source_width=1600,
        source_height=900,
        target_width=832,
        target_height=480,
        aspect_ratio_label="16:9",
        image_seed=123,
        video_seed=456,
        output_path=Path("movie") / f"{panel_id}.mp4",
        compiled_prompt=prompt,
    )


def fake_result(panel_id, output_path, status="generated", error=None, attempt=0):
    return SimpleNamespace(
        panel_id=panel_id,
        status=status,
        output_path=Path(output_path),
        error=error,
        attempt=attempt,
    )


class MovieUiTests(unittest.TestCase):
    def test_blank_selection_means_all_and_nonblank_selection_keeps_order(self):
        self.assertIsNone(ui_movie.normalize_selected_panel_ids("  ,  "))
        self.assertEqual(
            ui_movie.normalize_selected_panel_ids("p2, p1 p2"),
            ("p2", "p1", "p2"),
        )
        self.assertEqual(
            ui_movie.normalize_selected_panel_ids([" p2 ", "p1"]),
            ("p2", "p1"),
        )

    def test_formatter_reports_ordered_jobs_and_full_compiled_prompts(self):
        first = fake_job("p2", "first prompt line\nsecond prompt line")
        second = fake_job("p1", "second panel prompt")

        report = ui_movie.format_movie_plan(
            [first, second],
            comfy_url="http://127.0.0.1:8188",
            panel_dir="panels",
            output_dir="movie",
            selected_panel_ids=("p2", "p1"),
            attempt=3,
        )

        self.assertIn("No network calls made; no clips generated.", report)
        self.assertIn(
            "ComfyUI URL (runtime-only; not written to script): http://127.0.0.1:8188",
            report,
        )
        self.assertIn("Selected panel IDs: p2, p1", report)
        self.assertIn("Attempt: 3", report)
        self.assertLess(report.index("Panel p2"), report.index("Panel p1"))
        for value in (
            "Source image: panels\\p2.png",
            "Resolved shot: wide",
            "Generated duration: 2.5 s",
            "Duration scale: 2x",
            "Timeline duration: 5 s",
            "Interpolation factor: 2x",
            "Image seed: 123",
            "Video seed: 456",
            "Dimensions: source 1600 x 900; target 832 x 480 (16:9)",
            "first prompt line",
            "second prompt line",
            "second panel prompt",
        ):
            self.assertIn(value, report)

    def test_compile_preview_uses_shared_script_and_runtime_arguments_only(self):
        script = {"title": "Dry run", "pages": []}
        jobs = [fake_job("p2", "compiled p2"), fake_job("p1", "compiled p1")]

        with patch(
            "comic.movie.render_plan.compile_render_plan", return_value=jobs
        ) as compiler:
            report = ui_movie.compile_movie_preview(
                json.dumps(script),
                "http://comfy.example:8188",
                "panel-dir",
                "output-dir",
                "p2,p1",
                2,
            )

        compiler.assert_called_once_with(
            script,
            panel_dir="panel-dir",
            output_dir="output-dir",
            selected_panel_ids=("p2", "p1"),
            attempt=2,
        )
        self.assertIn("http://comfy.example:8188", report)
        self.assertIn("compiled p2", report)
        self.assertNotIn("comfy_url=", str(compiler.call_args))

    def test_invalid_script_is_reported_without_compiling(self):
        with patch("comic.movie.render_plan.compile_render_plan") as compiler:
            report = ui_movie.compile_movie_preview("{not json", "", "panels")

        compiler.assert_not_called()
        self.assertIn("Validation errors:", report)
        self.assertIn("invalid script JSON", report)
        self.assertIn("No render plan generated.", report)

    def test_planner_validation_errors_are_visible_and_aggregated(self):
        error = ValueError(
            "Unable to resolve clean panel images\n"
            "- panel 'p1': missing clean panel image\n"
            "- panel 'p2': ambiguous clean panel images"
        )
        with patch(
            "comic.movie.render_plan.compile_render_plan", side_effect=error
        ):
            report = ui_movie.compile_movie_preview(
                {"pages": []},
                "http://127.0.0.1:8188",
                "panels",
            )

        self.assertIn("Validation errors:", report)
        self.assertIn("missing clean panel image", report)
        self.assertIn("ambiguous clean panel images", report)
        self.assertIn("No render plan generated.", report)

    def test_malformed_selection_is_reported_without_a_second_handler_error(self):
        report = ui_movie.compile_movie_preview(
            {"pages": []},
            selected_panel_ids=42,
        )

        self.assertIn("Validation errors:", report)
        self.assertIn("selected panel IDs", report)
        self.assertIn("Selected panel IDs: 42", report)

    def test_connection_check_uses_runtime_url_and_client_health(self):
        client = SimpleNamespace(health_check=lambda: {"system": {"os": "test"}})
        with patch("comic.movie.comfy_client.ComfyClient", return_value=client) as constructor:
            report = ui_movie.test_comfy_connection("http://comfy.test:8188")

        constructor.assert_called_once_with("http://comfy.test:8188")
        self.assertIn("ComfyUI connection OK", report)
        self.assertIn('"os": "test"', report)

    def test_generate_selected_streams_statuses_and_honors_force(self):
        jobs = [fake_job("p2", "prompt 2"), fake_job("p1", "prompt 1")]
        calls = []
        client = object()

        def fake_batch(batch_jobs, injected_client, **kwargs):
            job = tuple(batch_jobs)[0]
            calls.append((job.panel_id, injected_client, kwargs))
            return [fake_result(job.panel_id, job.output_path, attempt=2)]

        with patch(
            "comic.movie.render_plan.compile_render_plan", return_value=jobs
        ) as compiler, patch(
            "comic.movie.comfy_client.ComfyClient", return_value=client
        ) as constructor, patch(
            "comic.movie.batch.render_batch", side_effect=fake_batch
        ):
            updates = list(
                ui_movie.generate_selected_movie(
                    {"pages": []},
                    "http://comfy.test:8188",
                    "panels",
                    "movie",
                    "p2,p1",
                    3,
                    True,
                    2,
                    [],
                    "selected-run",
                )
            )

        compiler.assert_called_once_with(
            {"pages": []},
            panel_dir="panels",
            output_dir="movie",
            selected_panel_ids=("p2", "p1"),
            attempt=3,
        )
        constructor.assert_called_once_with("http://comfy.test:8188")
        self.assertEqual([call[0] for call in calls], ["p2", "p1"])
        self.assertTrue(all(call[2]["force"] for call in calls))
        self.assertTrue(all(call[2]["max_attempts"] == 2 for call in calls))
        self.assertTrue(all(call[2]["upscale_config"]["enabled"] for call in calls))
        final_log, gallery, failed, token = updates[-1]
        self.assertIn("GENERATED panel p2", final_log)
        self.assertIn("GENERATED panel p1", final_log)
        self.assertIn("COMPLETE 2 panel clip(s)", final_log)
        self.assertEqual(gallery, [str(jobs[0].output_path), str(jobs[1].output_path)])
        self.assertEqual(failed, [])
        self.assertEqual(token, "selected-run")

    def test_resume_all_and_retry_failed_select_the_expected_jobs(self):
        jobs = [fake_job("p1", "prompt 1")]
        compiler_calls = []
        batch_calls = []

        def fake_compiler(script, **kwargs):
            compiler_calls.append(kwargs)
            return jobs

        def fake_batch(batch_jobs, injected_client, **kwargs):
            job = tuple(batch_jobs)[0]
            batch_calls.append((job.panel_id, kwargs["force"]))
            return [fake_result(job.panel_id, job.output_path, status="skipped")]

        with patch(
            "comic.movie.render_plan.compile_render_plan", side_effect=fake_compiler
        ), patch(
            "comic.movie.comfy_client.ComfyClient", return_value=object()
        ), patch(
            "comic.movie.batch.render_batch", side_effect=fake_batch
        ):
            list(
                ui_movie.resume_all_movie(
                    {"pages": []}, "http://comfy.test", "panels", "movie", "p9", 0, True, 3
                )
            )
            list(
                ui_movie.retry_failed_movie(
                    {"pages": []}, "http://comfy.test", "panels", "movie", "", 1, False, 2,
                    ["p1"], "retry-run",
                )
            )

        self.assertEqual(compiler_calls[0]["selected_panel_ids"], None)
        self.assertEqual(compiler_calls[1]["selected_panel_ids"], ("p1",))
        self.assertEqual(batch_calls, [("p1", False), ("p1", True)])

    def test_stop_is_cooperative_and_preserves_completed_panel_status(self):
        jobs = [fake_job("p1", "prompt 1"), fake_job("p2", "prompt 2")]
        batch_calls = []

        def fake_batch(batch_jobs, injected_client, **kwargs):
            job = tuple(batch_jobs)[0]
            batch_calls.append(job.panel_id)
            if job.panel_id == "p1":
                ui_movie.request_movie_stop("stop-run")
            return [fake_result(job.panel_id, job.output_path)]

        with patch(
            "comic.movie.render_plan.compile_render_plan", return_value=jobs
        ), patch(
            "comic.movie.comfy_client.ComfyClient", return_value=object()
        ), patch(
            "comic.movie.batch.render_batch", side_effect=fake_batch
        ):
            updates = list(
                ui_movie.render_movie_stream(
                    {"pages": []}, "http://comfy.test", "panels", "movie", "", run_token="stop-run"
                )
            )

        self.assertEqual(batch_calls, ["p1"])
        final_log, gallery, failed, _ = updates[-1]
        self.assertIn("GENERATED panel p1", final_log)
        self.assertIn("STOPPED before panel p2", final_log)
        self.assertEqual(gallery, [str(jobs[0].output_path)])
        self.assertEqual(failed, [])

    def test_failed_panel_is_reported_separately_and_retry_state_is_returned(self):
        jobs = [fake_job("p1", "prompt 1"), fake_job("p2", "prompt 2")]

        def fake_batch(batch_jobs, injected_client, **kwargs):
            job = tuple(batch_jobs)[0]
            if job.panel_id == "p2":
                raise RuntimeError("queue rejected")
            return [fake_result(job.panel_id, job.output_path)]

        with patch(
            "comic.movie.render_plan.compile_render_plan", return_value=jobs
        ), patch(
            "comic.movie.comfy_client.ComfyClient", return_value=object()
        ), patch(
            "comic.movie.batch.render_batch", side_effect=fake_batch
        ):
            updates = list(
                ui_movie.render_movie_stream(
                    {"pages": []}, "http://comfy.test", "panels", "movie", ""
                )
            )

        final_log, gallery, failed, _ = updates[-1]
        self.assertIn("FAILED panel p2: queue rejected", final_log)
        self.assertIn("Completed with 1 failed panel(s).", final_log)
        self.assertEqual(failed, ["p2"])
        self.assertEqual(gallery, [str(jobs[0].output_path)])

    def test_assembly_writes_ordered_subtitles_and_calls_existing_assembler(self):
        jobs = [fake_job("p1", "prompt 1"), fake_job("p2", "prompt 2")]
        script = {
            "pages": [
                {"panels": [
                    {"id": "p1", "caption": "Scene one", "dialogue": "Hello"},
                    {"id": "p2", "caption": "Scene two"},
                ]}
            ]
        }
        with TemporaryDirectory() as directory:
            output_dir = Path(directory)
            assembled = output_dir / "movie.mp4"
            assembly_result = SimpleNamespace(output_path=assembled)
            with patch(
                "comic.movie.render_plan.compile_render_plan", return_value=jobs
            ), patch(
                "comic.movie.subtitles.write_ass", return_value=output_dir / "movie.ass"
            ) as write_ass, patch(
                "comic.movie.assembler.assemble_movie", return_value=assembly_result
            ) as assemble:
                updates = list(
                    ui_movie.assemble_movie_stream(
                        script, "panels", output_dir, "", 0, "ffmpeg", "ffprobe"
                    )
                )

        write_args = write_ass.call_args.args
        self.assertEqual([panel["id"] for panel in write_args[0]], ["p1", "p2"])
        self.assertEqual(write_args[1], {"p1": (0.0, 5.0), "p2": (5.0, 10.0)})
        self.assertEqual(write_args[2], output_dir / "movie.ass")
        assemble_args, assemble_kwargs = assemble.call_args
        self.assertEqual([clip.panel_id for clip in assemble_args[0]], ["p1", "p2"])
        self.assertTrue(all(clip.duration_scale == 2 for clip in assemble_args[0]))
        self.assertTrue(all(clip.interpolation_factor == 2 for clip in assemble_args[0]))
        self.assertEqual(assemble_args[1], output_dir / "movie.mp4")
        self.assertEqual(assemble_kwargs["subtitle_path"], output_dir / "movie.ass")
        self.assertEqual(assemble_kwargs["ffmpeg_path"], "ffmpeg")
        self.assertEqual(assemble_kwargs["ffprobe_path"], "ffprobe")
        self.assertIn("ASSEMBLED movie", updates[-1][0])
        self.assertEqual(updates[-1][1], str(assembled))


if __name__ == "__main__":
    unittest.main()
