import json
from copy import deepcopy
from dataclasses import FrozenInstanceError
from pathlib import Path
import struct
import tempfile
import unittest

from comic.movie.render_plan import (
    PanelImageError,
    RenderJob,
    compile_render_plan,
    write_render_plan,
)
from comic.movie.seeds import derive_video_seed


def write_png_header(path: Path, width: int, height: int) -> None:
    """Write enough of a PNG header for the pure dimension reader."""

    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + b"\x00\x00\x00\x0dIHDR"
        + struct.pack(">II", width, height)
    )


class MovieRenderPlanTests(unittest.TestCase):
    def setUp(self):
        self.script = {
            "title": "Portable Movie",
            "generation": {"base_positive": "painterly comic illustration"},
            "movie": {
                "backend": "minimax_h3",
                "fps": 24,
                "default_duration_s": 5,
                "seed_strategy": "derive_from_image",
                "native_audio": False,
            },
            "pages": [
                {
                    "panels": [
                        {
                            "id": "p2",
                            "scene": "A still legacy panel.",
                        },
                        {
                            "id": "p1",
                            "scene": "A scout crosses a broad snowy clearing.",
                            "shot": "wide",
                            "seed": 123,
                            "animation": {
                                "prompt": "Snow drifts steadily while the scout remains stable.",
                                "camera_motion": "locked off",
                                "duration_s": 2.5,
                                "duration_scale": 4,
                                "interpolation_factor": 2,
                                "seed": 11,
                            },
                        },
                        {
                            "id": "p3",
                            "no_character": True,
                            "scene": "An empty trail recedes between pine trees.",
                            "animation": {
                                "prompt": "Loose snow moves diagonally through the frame.",
                                "camera_motion": "slow push in",
                            },
                        },
                    ]
                }
            ],
        }

    def test_ordered_jobs_resolve_shot_duration_seeds_and_dimensions(self):
        with tempfile.TemporaryDirectory() as tmp:
            panel_dir = Path(tmp) / "panels"
            output_dir = Path(tmp) / "planned"
            panel_dir.mkdir()
            write_png_header(panel_dir / "story_p1.png", 1600, 900)
            write_png_header(panel_dir / "story_p3.png", 900, 1600)

            plan = compile_render_plan(self.script, panel_dir, output_dir)

            self.assertIsInstance(plan, tuple)
            self.assertEqual([job.panel_id for job in plan], ["p1", "p3"])
            first, second = plan
            self.assertIsInstance(first, RenderJob)
            self.assertEqual(first.resolved_shot, "wide")
            self.assertEqual(first.duration_s, 2.5)
            self.assertEqual(first.duration_scale, 4)
            self.assertEqual(first.interpolation_factor, 2)
            self.assertEqual(first.timeline_duration_s, 10)
            self.assertEqual(first.target_dimensions, (832, 480))
            self.assertEqual(first.aspect_ratio_label, "16:9")
            self.assertEqual(first.image_seed, 123)
            self.assertEqual(first.video_seed, 11)
            self.assertEqual(first.output_path, output_dir / "p1.mp4")
            self.assertEqual(first.backend_settings["fps"], 24)
            self.assertEqual(first.backend, "minimax_h3")
            self.assertEqual(first.attempt, 0)
            self.assertEqual(second.resolved_shot, "wide")
            self.assertEqual(second.duration_s, 5)
            self.assertEqual(second.duration_scale, 1)
            self.assertEqual(second.interpolation_factor, 1)
            self.assertEqual(second.timeline_duration_s, 5)
            self.assertEqual(second.target_dimensions, (480, 832))
            self.assertEqual(
                second.video_seed,
                derive_video_seed(\
                     -1, "p3", "minimax_h3", 0
                ),
            )
            self.assertFalse(output_dir.exists(), "planning must not create output directories")

            with self.assertRaises(FrozenInstanceError):
                first.panel_id = "changed"

    def test_selection_keeps_script_order_and_ignores_unselected_images(self):
        with tempfile.TemporaryDirectory() as tmp:
            panel_dir = Path(tmp)
            write_png_header(panel_dir / "p1.png", 1000, 1000)
            # p3 is intentionally absent: it is selected below, so this test
            # also confirms that still-only p2 and unselected animated panels
            # do not accidentally become jobs.
            plan = compile_render_plan(
                self.script,
                panel_dir,
                selected_panel_ids={"p2", "p1"},
            )
            self.assertEqual([job.panel_id for job in plan], ["p1"])

    def test_legacy_reuse_path_resolves_before_panel_id_discovery(self):
        script = deepcopy(self.script)
        script["pages"][0]["panels"] = [
            {
                "id": "p1",
                "scene": "A reused snowy panel.",
                "reuse": "legacy/reused.png",
                "animation": {"prompt": "Snow drifts softly."},
            }
        ]

        with tempfile.TemporaryDirectory() as tmp:
            panel_dir = Path(tmp) / "panels"
            reused = panel_dir / "legacy" / "reused.png"
            reused.parent.mkdir(parents=True)
            write_png_header(reused, 1600, 900)

            plan = compile_render_plan(script, panel_dir)

            self.assertEqual(len(plan), 1)
            self.assertEqual(plan[0].source_image, reused)

    def test_absolute_reuse_path_is_allowed_but_invalid_reuse_never_falls_back(self):
        script = deepcopy(self.script)
        script["pages"][0]["panels"] = [
            {
                "id": "p1",
                "scene": "An absolute reused panel.",
                "reuse": "PLACEHOLDER",
                "animation": {"prompt": "Snow drifts softly."},
            }
        ]

        with tempfile.TemporaryDirectory() as tmp:
            panel_dir = Path(tmp) / "panels"
            panel_dir.mkdir()
            reused = Path(tmp) / "outside" / "reused.jpg"
            reused.parent.mkdir()
            write_png_header(reused, 900, 1600)
            script["pages"][0]["panels"][0]["reuse"] = str(reused)
            # An ID-matching image must not win if the explicit reuse path is
            # later made invalid.
            write_png_header(panel_dir / "p1.png", 100, 100)

            plan = compile_render_plan(script, panel_dir)
            self.assertEqual(plan[0].source_image, reused)

            script["pages"][0]["panels"][0]["reuse"] = "missing.png"
            with self.assertRaises(PanelImageError) as caught:
                compile_render_plan(script, panel_dir)
            message = str(caught.exception)
            self.assertIn("p1", message)
            self.assertIn("reuse image", message)
            self.assertIn("does not exist", message)

    def test_invalid_reuse_paths_are_aggregated_with_panel_ids(self):
        script = deepcopy(self.script)
        script["pages"][0]["panels"] = [
            {
                "id": "p1",
                "scene": "A missing reused panel.",
                "reuse": "missing.png",
                "animation": {"prompt": "Snow drifts softly."},
            },
            {
                "id": "p3",
                "scene": "An unsupported reused panel.",
                "reuse": "legacy.txt",
                "animation": {"prompt": "Snow drifts softly."},
            },
        ]

        with tempfile.TemporaryDirectory() as tmp:
            panel_dir = Path(tmp)
            (panel_dir / "legacy.txt").write_text("not an image", encoding="utf-8")
            with self.assertRaises(PanelImageError) as caught:
                compile_render_plan(script, panel_dir)

            message = str(caught.exception)
            self.assertIn("p1", message)
            self.assertIn("p3", message)
            self.assertIn("does not exist", message)
            self.assertIn("supported image suffix", message)

    def test_relative_reuse_path_cannot_escape_panel_directory(self):
        script = deepcopy(self.script)
        script["pages"][0]["panels"] = [
            {
                "id": "p1",
                "scene": "A safely bounded reused panel.",
                "reuse": "../outside.png",
                "animation": {"prompt": "Snow drifts softly."},
            }
        ]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            panel_dir = root / "panels"
            panel_dir.mkdir()
            write_png_header(root / "outside.png", 100, 100)
            write_png_header(panel_dir / "p1.png", 100, 100)

            with self.assertRaisesRegex(PanelImageError, "remain under panel_dir"):
                compile_render_plan(script, panel_dir)

    def test_clean_variants_are_ignored_but_missing_and_ambiguous_are_aggregated(self):
        with tempfile.TemporaryDirectory() as tmp:
            panel_dir = Path(tmp)
            # The background layer is not a clean panel candidate.
            write_png_header(panel_dir / "story_p1_bg.png", 100, 100)
            # p3 has two clean candidates and p1 has none.
            write_png_header(panel_dir / "first_p3.png", 100, 100)
            write_png_header(panel_dir / "second-p3.jpg", 100, 100)

            with self.assertRaises(PanelImageError) as caught:
                compile_render_plan(self.script, panel_dir)
            message = str(caught.exception)
            self.assertIn("p1", message)
            self.assertIn("p3", message)
            self.assertIn("missing clean panel image", message)
            self.assertIn("ambiguous clean panel images", message)

    def test_legacy_script_is_empty_without_touching_panel_directory(self):
        legacy = {
            "title": "Legacy",
            "character": {"activation": "a person"},
            "pages": [{"panels": [{"id": "p1", "scene": "Still."}]}],
        }
        with tempfile.TemporaryDirectory() as tmp:
            missing_dir = Path(tmp) / "does-not-exist"
            self.assertEqual(compile_render_plan(legacy, missing_dir), ())
            self.assertFalse(missing_dir.exists())

    def test_explicit_writer_is_the_only_file_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            panel_dir = Path(tmp) / "panels"
            panel_dir.mkdir()
            write_png_header(panel_dir / "p1.png", 100, 100)
            write_png_header(panel_dir / "p3.png", 100, 100)
            plan = compile_render_plan(self.script, panel_dir)
            destination = Path(tmp) / "plans" / "movie.json"
            self.assertEqual(write_render_plan(plan, destination), destination)
            payload = json.loads(destination.read_text(encoding="utf-8"))
            self.assertEqual([job["panel_id"] for job in payload["jobs"]], ["p1", "p3"])


if __name__ == "__main__":
    unittest.main()
