import json
from pathlib import Path
import struct
import tempfile
import unittest

from comic.movie.audio import build_audio_remux_command, remux_audio
from comic.movie.chain import (
    ANIMATION_STAGE,
    STILL_STAGE,
    build_chain_plan,
    build_extract_last_frame_command,
    build_still_clip_command,
    expand_chain_stages,
    render_chain,
)
from comic.movie.render_plan import compile_chain_render_plan, compile_render_plan
from comic.movie.schema import normalize_movie_config
from comic.movie.timeline import (
    build_orchestration_timeline,
    write_orchestration_timeline,
)


def write_png_header(path: Path, width: int, height: int) -> None:
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + b"\x00\x00\x00\x0dIHDR"
        + struct.pack(">II", width, height)
    )


class MovieChainTests(unittest.TestCase):
    def test_long_duration_is_segmented_at_eight_seconds(self):
        stages = expand_chain_stages(
            {
                "prompt": "Ash moves continuously.",
                "duration_s": 20,
                "chain": {
                    "mode": "continuous",
                    "segment_duration_s": 8,
                    "start_still_s": 1,
                    "end_still_s": 1,
                },
            }
        )
        self.assertEqual(
            [(stage.kind, stage.duration_s) for stage in stages],
            [(STILL_STAGE, 1), (ANIMATION_STAGE, 8.0), (ANIMATION_STAGE, 8.0),
             (ANIMATION_STAGE, 4.0), (STILL_STAGE, 1)],
        )

    def test_explicit_still_animation_still_stages_are_preserved(self):
        stages = expand_chain_stages(
            {
                "prompt": "The cup warms.",
                "duration_s": 8,
                "chain": {
                    "stages": [
                        {"type": "still_image", "duration_s": 1},
                        {"type": "img2video", "prompt": "Heat shimmer crosses the cup.", "duration_s": 6},
                        {"type": "still", "duration_s": 2},
                    ]
                },
            }
        )
        self.assertEqual([stage.kind for stage in stages], [STILL_STAGE, ANIMATION_STAGE, STILL_STAGE])
        self.assertEqual(stages[1].prompt, "Heat shimmer crosses the cup.")

    def test_top_level_continuous_shorthand_and_zero_holds_are_valid(self):
        stages = expand_chain_stages(
            {
                "prompt": "A lantern flickers.",
                "duration_s": 9,
                "continuous": True,
                "segment_duration_s": 8,
                "start_still_s": 0,
                "end_still_s": 0,
            }
        )
        self.assertEqual([stage.duration_s for stage in stages], [8.0, 1.0])

    def test_chain_plan_uses_last_frame_placeholders_and_unique_seeds(self):
        script = {
            "title": "Chain",
            "generation": {"base_positive": "painterly comic"},
            "movie": {"max_segment_duration_s": 8},
            "pages": [{"panels": [{
                "id": "p1",
                "scene": "A warm glass stands on basalt.",
                "shot": "insert",
                "seed": 31,
                "animation": {
                    "prompt": "Heat moves across the glass.",
                    "duration_s": 17,
                    "chain": {"start_still_s": 1, "end_still_s": 1},
                },
            }]}],
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            panel_dir = root / "panels"
            panel_dir.mkdir()
            write_png_header(panel_dir / "p1.png", 1600, 900)
            base_job = compile_render_plan(script, panel_dir, root / "clips")[0]
            plan = build_chain_plan(base_job)

        self.assertEqual([segment.kind for segment in plan.segments], [STILL_STAGE, ANIMATION_STAGE, ANIMATION_STAGE, ANIMATION_STAGE, STILL_STAGE])
        self.assertEqual(plan.segments[1].source_mode, "last_frame")
        self.assertEqual(plan.segments[1].source_image.name, "p1__s01__last.png")
        self.assertNotEqual(plan.segments[1].video_seed, plan.segments[2].video_seed)
        self.assertIn("Heat moves across the glass", plan.segments[1].render_job.compiled_prompt)

    def test_render_plan_bridge_compiles_chain_without_backend_work(self):
        script = {
            "title": "Compiler bridge",
            "pages": [{"panels": [{
                "id": "p1",
                "scene": "A lantern flickers.",
                "animation": {
                    "prompt": "The lantern flickers continuously.",
                    "duration_s": 9,
                    "continuous": True,
                    "segment_duration_s": 8,
                },
            }]}],
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            panel_dir = root / "panels"
            panel_dir.mkdir()
            write_png_header(panel_dir / "p1.png", 640, 640)
            plans = compile_chain_render_plan(script, panel_dir, root / "clips")
        self.assertEqual(len(plans), 1)
        self.assertEqual(plans[0].segment_count, 2)
        self.assertEqual(plans[0]["panel_id"], "p1")

    def test_command_builders_encode_still_and_last_frame_steps(self):
        still = build_still_clip_command("panel.png", "still.mp4", duration_s=1.5, fps=24)
        self.assertIn("-loop", still)
        self.assertIn("anullsrc=r=48000:cl=stereo", still)
        self.assertEqual(still[-1], "still.mp4")
        last = build_extract_last_frame_command("clip.mp4", "last.png")
        self.assertIn("-sseof", last)
        self.assertEqual(last[-1], "last.png")

    def test_runtime_chain_renders_holds_extracts_frames_and_writes_timeline(self):
        script = {
            "title": "Runtime chain",
            "pages": [{"panels": [{
                "id": "p1",
                "scene": "A lantern flickers.",
                "animation": {
                    "prompt": "The lantern flickers while the room remains fixed.",
                    "duration_s": 2,
                    "chain": {"stages": [
                        {"type": "still_image", "duration_s": 1},
                        {"type": "animation", "duration_s": 2},
                        {"type": "still_image", "duration_s": 1},
                    ]},
                },
            }]}],
        }

        class Runner:
            def __call__(self, command, **kwargs):
                Path(command[-1]).write_bytes(b"generated")
                return type("Result", (), {"returncode": 0, "stderr": ""})()

        def fake_renderer(job, client, **kwargs):
            job.output_path.parent.mkdir(parents=True, exist_ok=True)
            job.output_path.write_bytes(b"animated")
            return {"state": "generated", "output_path": str(job.output_path)}

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            panel_dir = root / "panels"
            panel_dir.mkdir()
            write_png_header(panel_dir / "p1.png", 640, 640)
            base_job = compile_render_plan(script, panel_dir, root / "clips")[0]
            plan = build_chain_plan(base_job)
            result = render_chain(
                plan,
                object(),
                renderer=fake_renderer,
                runner=Runner(),
                assemble=False,
            )
            payload = json.loads(result.timeline_path.read_text(encoding="utf-8"))

        self.assertEqual(len(result.stage_paths), 3)
        self.assertEqual(len(result.stage_reports), 3)
        self.assertEqual(
            [event["clip_path"] for event in payload["events"]],
            [str(segment.output_path) for segment in plan.segments],
        )


class MovieTimelineAndAudioTests(unittest.TestCase):
    def test_timeline_records_overlap_and_parent_panel_windows(self):
        timeline = build_orchestration_timeline(
            [
                {"segment_id": "p1__s01", "panel_id": "p1", "clip_path": "one.mp4", "duration_s": 8},
                {"segment_id": "p1__s02", "panel_id": "p1", "clip_path": "two.mp4", "duration_s": 8},
                {"panel_id": "p2", "clip_path": "three.mp4", "duration_s": 2},
            ],
            overlap_s=0.5,
        )
        self.assertEqual(timeline.shot_windows["p1__s01"], (0.0, 8.0))
        self.assertEqual(timeline.shot_windows["p1__s02"], (7.5, 15.5))
        self.assertEqual(timeline.panel_windows["p1"], (0.0, 15.5))
        self.assertEqual(timeline.total_duration_s, 17.0)
        with tempfile.TemporaryDirectory() as temp_dir:
            path = write_orchestration_timeline(timeline, Path(temp_dir) / "movie.timeline.json")
            payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["version"], "movie-orchestration-v1")
        self.assertEqual(len(payload["events"]), 3)

    def test_audio_remux_command_can_loop_and_trim_external_track(self):
        command = build_audio_remux_command(
            "video.mp4", "sound.wav", "final.mp4", duration_s=17.5,
            loop_audio=True, audio_offset_s=-0.25,
        )
        self.assertIn("-stream_loop", command)
        self.assertIn("-itsoffset", command)
        self.assertGreater(command.index("-itsoffset"), command.index("video.mp4"))
        self.assertIn("apad", command[command.index("-af") + 1])
        self.assertIn("-t", command)
        self.assertEqual(command[-1], "final.mp4")

    def test_audio_remux_commits_staged_output(self):
        class Runner:
            def __call__(self, command, **kwargs):
                Path(command[-1]).write_bytes(b"muxed")
                return type("Result", (), {"returncode": 0, "stderr": ""})()

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            video = root / "video.mp4"
            audio = root / "audio.wav"
            output = root / "final.mp4"
            video.write_bytes(b"video")
            audio.write_bytes(b"audio")
            result = remux_audio(video, audio, output, runner=Runner(), duration_s=3)
            self.assertEqual(output.read_bytes(), b"muxed")
            self.assertEqual(result.output_path, output)


class MovieSchemaChainFieldTests(unittest.TestCase):
    def test_chain_root_fields_are_additive(self):
        normalized = normalize_movie_config(
            {"max_segment_duration_s": 8, "chain_overlap_s": 0.25,
             "timeline": {"enabled": True, "transition_s": 0.1}}
        )
        self.assertEqual(normalized["max_segment_duration_s"], 8)
        self.assertEqual(normalized["chain_overlap_s"], 0.25)
        self.assertTrue(normalized["timeline"]["enabled"])


if __name__ == "__main__":
    unittest.main()
