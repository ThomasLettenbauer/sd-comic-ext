import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from comic.movie.assembler import (
    FIT_MODE,
    MissingClipsError,
    MovieAssembler,
    ToolNotFoundError,
    assemble_movie,
    build_concat_command,
    build_normalize_command,
    discover_tools,
)


class FakeCompleted:
    def __init__(self, stdout=""):
        self.stdout = stdout
        self.stderr = ""
        self.returncode = 0


class FakeRunner:
    def __init__(self, durations):
        self.durations = dict(durations)
        self.calls = []

    def __call__(self, command, **kwargs):
        self.calls.append((list(command), kwargs))
        if Path(command[0]).name.startswith("ffprobe"):
            duration = self.durations[str(Path(command[-1]))]
            return FakeCompleted(json.dumps({"format": {"duration": str(duration)}}))
        return FakeCompleted()


class MovieAssemblerTests(unittest.TestCase):
    def test_tools_use_explicit_paths_or_path_lookup(self):
        self.assertEqual(
            discover_tools("custom/ffmpeg", "custom/ffprobe").ffmpeg,
            "custom/ffmpeg",
        )
        with patch("comic.movie.assembler.shutil.which", side_effect=["/bin/ffmpeg", "/bin/ffprobe"]) as which:
            tools = discover_tools()
        self.assertEqual(tools.ffmpeg, "/bin/ffmpeg")
        self.assertEqual(tools.ffprobe, "/bin/ffprobe")
        self.assertEqual(which.call_args_list[0].args, ("ffmpeg",))
        self.assertEqual(which.call_args_list[1].args, ("ffprobe",))

        with patch("comic.movie.assembler.shutil.which", return_value=None):
            with self.assertRaises(ToolNotFoundError):
                discover_tools()

    def test_normalize_command_uses_blurred_portrait_safe_fit_and_common_codecs(self):
        command = build_normalize_command(
            "portrait.mp4",
            "normalized.mp4",
            ffmpeg_path="ffmpeg-test",
            width=1280,
            height=720,
            fps=30,
        )
        filter_graph = command[command.index("-filter_complex") + 1]

        self.assertEqual(command[0], "ffmpeg-test")
        self.assertIn("force_original_aspect_ratio=increase", filter_graph)
        self.assertIn("gblur", filter_graph)
        self.assertIn("force_original_aspect_ratio=decrease", filter_graph)
        self.assertIn("scale=1280:720", filter_graph)
        self.assertIn("fps=30", filter_graph)
        self.assertIn("yuv420p", command)
        self.assertIn("aac", command)
        self.assertIn("+faststart", command)
        self.assertEqual(FIT_MODE, "blurred_background")

    def test_normalize_command_interpolates_then_retimes_to_exact_duration(self):
        command = build_normalize_command(
            "ambient.mp4",
            "normalized.mp4",
            ffmpeg_path="ffmpeg-test",
            width=1280,
            height=720,
            fps=24,
            duration_scale=5,
            interpolation_factor=2,
            target_duration_s=30,
        )
        filter_graph = command[command.index("-filter_complex") + 1]
        audio_filter = command[command.index("-af") + 1]

        self.assertIn("minterpolate=fps=48", filter_graph)
        self.assertIn("setpts=5*PTS", filter_graph)
        self.assertIn("trim=duration=30", filter_graph)
        self.assertIn("fps=24", filter_graph)
        self.assertNotIn("atempo=", audio_filter)
        self.assertIn("aloop=loop=-1", audio_filter)
        self.assertIn("afade=t=out:st=29.75:d=0.25", audio_filter)
        self.assertIn("atrim=duration=30", audio_filter)

    def test_concat_command_preserves_final_mp4_and_optional_ass_subtitles(self):
        command = build_concat_command(
            "concat.txt",
            "movie.mp4",
            ffmpeg_path="ffmpeg-test",
            subtitle_path="titles.ass",
        )
        self.assertEqual(command[0], "ffmpeg-test")
        self.assertEqual(command[command.index("-f") + 1], "concat")
        self.assertIn("subtitles=filename=", command[command.index("-vf") + 1])
        self.assertIn("libx264", command)
        self.assertIn("aac", command)
        self.assertIn("yuv420p", command)
        self.assertIn("+faststart", command)
        self.assertEqual(command[-1], "movie.mp4")

    def test_assembly_checks_all_missing_clips_before_running_tools(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            missing_a = root / "a.mp4"
            missing_b = root / "b.mp4"
            runner = FakeRunner({})
            with self.assertRaises(MissingClipsError) as raised:
                assemble_movie(
                    [("p1", missing_a), ("p2", missing_b)],
                    root / "movie.mp4",
                    ffmpeg_path="ffmpeg-test",
                    ffprobe_path="ffprobe-test",
                    runner=runner,
                )
        self.assertEqual(raised.exception.missing, (missing_a, missing_b))
        self.assertIn(str(missing_a), str(raised.exception))
        self.assertIn(str(missing_b), str(raised.exception))
        self.assertEqual(runner.calls, [])

    def test_assembly_follows_order_and_returns_shot_windows(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            first = root / "first.mp4"
            second = root / "second.mp4"
            first.write_bytes(b"first")
            second.write_bytes(b"second")
            runner = FakeRunner({str(first): 1.5, str(second): 2.25})
            result = assemble_movie(
                [
                    {"panel_id": "panel-2", "clip_path": second},
                    {"panel_id": "panel-1", "clip_path": first},
                ],
                root / "out" / "movie.mp4",
                ffmpeg_path="ffmpeg-test",
                ffprobe_path="ffprobe-test",
                work_dir=root / "parts",
                runner=runner,
            )

            self.assertEqual(result.output_path, root / "out" / "movie.mp4")
            self.assertEqual(result.panel_ids, ("panel-2", "panel-1"))
            self.assertEqual(result.shot_windows, {
                "panel-2": (0.0, 2.25),
                "panel-1": (2.25, 3.75),
            })
            self.assertEqual(result.duration_seconds, 3.75)
            self.assertEqual(result["output_path"], result.output_path)

            manifest_lines = result.concat_manifest.read_text(encoding="utf-8").splitlines()
            self.assertEqual(
                [line.split("'", 2)[1] for line in manifest_lines],
                [str(result.normalized_clips[0]).replace("\\", "/"), str(result.normalized_clips[1]).replace("\\", "/")],
            )
            normalize_commands = [
                call[0] for call in runner.calls
                if call[0][0] == "ffmpeg-test" and "-filter_complex" in call[0]
            ]
            self.assertEqual([command[command.index("-i") + 1] for command in normalize_commands], [str(second), str(first)])
            final_command = [
                call[0] for call in runner.calls
                if call[0][0] == "ffmpeg-test" and "-f" in call[0]
            ][0]
            self.assertEqual(final_command[final_command.index("-i") + 1], str(result.concat_manifest))
            self.assertEqual(final_command[-1], str(result.output_path))

    def test_ass_subtitle_path_is_passed_to_final_filter(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            clip = root / "clip.mp4"
            clip.write_bytes(b"clip")
            subtitles = root / "titles.ass"
            subtitles.write_text("[Script Info]\n", encoding="utf-8")
            runner = FakeRunner({str(clip): 1})
            assemble_movie(
                [{"id": "p1", "clip": clip, "duration_seconds": 1}],
                root / "movie.mp4",
                ffmpeg_path="ffmpeg-test",
                ffprobe_path="ffprobe-test",
                subtitle_path=subtitles,
                work_dir=root / "parts",
                runner=runner,
            )
            final_command = [
                call[0] for call in runner.calls
                if call[0][0] == "ffmpeg-test" and "-f" in call[0]
            ][0]
            subtitle_filter = final_command[final_command.index("-vf") + 1]
            self.assertIn("subtitles=filename=", subtitle_filter)
            self.assertIn("titles.ass", subtitle_filter)

    def test_duration_scale_controls_windows_and_normalization(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            clip = root / "ambient.mp4"
            clip.write_bytes(b"clip")
            runner = FakeRunner({str(clip): 6})
            result = assemble_movie(
                [{
                    "panel_id": "ambient",
                    "clip_path": clip,
                    "duration_seconds": 6,
                    "duration_scale": 5,
                    "interpolation_factor": 2,
                }],
                root / "movie.mp4",
                ffmpeg_path="ffmpeg-test",
                ffprobe_path="ffprobe-test",
                work_dir=root / "parts",
                runner=runner,
            )

        self.assertEqual(result.shot_windows, {"ambient": (0.0, 30.0)})
        self.assertEqual(result.duration_seconds, 30.0)
        normalize = [
            call[0] for call in runner.calls
            if call[0][0] == "ffmpeg-test" and "-filter_complex" in call[0]
        ][0]
        graph = normalize[normalize.index("-filter_complex") + 1]
        self.assertIn("minterpolate=fps=48", graph)
        self.assertIn("trim=duration=30", graph)


if __name__ == "__main__":
    unittest.main()
