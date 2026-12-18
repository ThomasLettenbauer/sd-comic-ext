import codecs
from pathlib import Path
import tempfile
import unittest

from comic.movie.subtitles import ass_escape, ass_time, build_ass_text, write_ass


class MovieSubtitleTests(unittest.TestCase):
    def test_ass_time_and_escape_handle_portable_text(self):
        self.assertEqual(ass_time(1.234), "0:00:01.23")
        self.assertEqual(
            ass_escape("Line {one}\r\nLine two", width=80),
            r"Line \{one\}\NLine two",
        )
        self.assertEqual(ass_escape(["first", "", 2], width=80), "first 2")

    def test_events_follow_panel_order_and_keep_caption_before_dialogue(self):
        panels = [
            {"id": "p2", "caption": "second caption", "dialogue": "second voice"},
            {"id": "p1", "caption": "first caption", "dialogue": "first voice"},
        ]
        text = build_ass_text(panels, {"p2": (5, 10), "p1": (0, 5)})
        events = [line for line in text.splitlines() if line.startswith("Dialogue: 0,")]

        self.assertEqual(len(events), 4)
        self.assertIn(",Caption,,", events[0])
        self.assertIn("second caption", events[0])
        self.assertIn(",Dialogue,,", events[1])
        self.assertIn("second voice", events[1])
        self.assertIn("first caption", events[2])
        self.assertIn("first voice", events[3])
        self.assertLess(text.index("second caption"), text.index("first caption"))

    def test_timing_is_inset_inside_each_clip(self):
        text = build_ass_text(
            [{"id": "p1", "caption": "Narration"}],
            {"p1": (10.0, 15.0)},
        )
        event = next(line for line in text.splitlines() if line.startswith("Dialogue: 0,"))
        self.assertIn(",0:00:10.28,0:00:14.72,", event)

        # A short clip cannot afford the normal inset; it must still stay
        # wholly within the supplied window rather than extending its end.
        short = build_ass_text(
            [{"id": "p1", "dialogue": "Short"}],
            {"p1": (2.0, 2.4)},
        )
        short_event = next(line for line in short.splitlines() if line.startswith("Dialogue: 0,"))
        self.assertIn(",0:00:02.00,0:00:02.40,", short_event)

    def test_anchors_widths_and_font_sizes_are_applied_separately(self):
        text = build_ass_text(
            [{
                "id": "p1",
                "caption": "caption",
                "caption_anchor": "top-left",
                "caption_width": 4,
                "caption_font_size": 40,
                "dialogue": "dialogue",
                "dialogue_anchor": "center-right",
                "dialogue_width": 4,
                "dialogue_font_size": 20,
            }],
            {"p1": (0, 2)},
        )
        events = [line for line in text.splitlines() if line.startswith("Dialogue: 0,")]

        self.assertEqual(len(events), 2)
        self.assertIn(r"{\an7\pos(120,76)\fs62", events[0])
        self.assertIn(r"{\an6\pos(1800,540)\fs34", events[1])
        self.assertIn("caption", events[0])
        self.assertIn("dialogue", events[1])
        self.assertNotIn("dialogue", events[0])
        self.assertNotIn("caption", events[1])

        # Widths are character widths, not frame percentages.
        wrapped = build_ass_text(
            [{"id": "p1", "caption": "one two three", "caption_width": 4}],
            {"p1": (0, 2)},
        )
        self.assertIn("one\\Ntwo\\Nthree", wrapped)

    def test_header_uses_portable_fallback_families(self):
        text = build_ass_text([{"id": "p1"}], {"p1": (0, 1)})
        self.assertIn("Style: Caption,DejaVu Serif,", text)
        self.assertIn("Style: Dialogue,DejaVu Sans,", text)
        self.assertNotIn("Cambria", text)
        self.assertNotIn("Georgia", text)

    def test_missing_timing_window_is_an_explicit_error(self):
        with self.assertRaisesRegex(KeyError, "p-missing"):
            build_ass_text([{"id": "p-missing", "caption": "text"}], {})

    def test_write_ass_creates_utf8_bom_file_without_ffmpeg(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            destination = Path(temp_dir) / "nested" / "titles.ass"
            result = write_ass(
                [{"id": "p1", "caption": "snow — quiet"}],
                {"p1": (0, 1)},
                destination,
            )

            self.assertEqual(result, destination)
            raw = destination.read_bytes()
            self.assertTrue(raw.startswith(codecs.BOM_UTF8))
            self.assertIn("snow — quiet", raw.decode("utf-8-sig"))


if __name__ == "__main__":
    unittest.main()
