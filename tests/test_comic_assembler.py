import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image, ImageChops

from comic import assembler


def panel(panel_id, aspect, **extra):
    value = {"id": panel_id, "aspect_ratio": aspect}
    value.update(extra)
    return value


class CinematicLayoutTests(unittest.TestCase):
    def test_aspect_parser_accepts_named_ratios_and_falls_back(self):
        self.assertAlmostEqual(assembler.panel_aspect_ratio({"aspect_ratio": "16:9"}), 16 / 9)
        self.assertAlmostEqual(assembler.panel_aspect_ratio({"aspect_ratio": "2.35:1"}), 2.35)
        self.assertAlmostEqual(assembler.panel_aspect_ratio({"aspect_ratio": "bad"}), 4 / 3)

    def test_t_layout_uses_a_wide_backdrop_and_aspect_matched_insets(self):
        page = {
            "layout": "t_top",
            "panels": [
                panel("wide", "16:9"),
                panel("square", "1:1"),
                panel("four_three", "4:3"),
                panel("square_2", "1:1"),
            ],
        }
        slots = assembler.compute_cinematic_layout(page, 2400, 1600, 1)
        self.assertEqual(len(slots), 4)
        self.assertEqual(slots[0]["panel_index"], 0)
        self.assertEqual(slots[0]["role"], "backdrop")
        self.assertEqual(slots[0]["box"], (0, 0, 2400, 1600))
        self.assertEqual({slot["panel_index"] for slot in slots}, {0, 1, 2, 3})
        self.assertTrue(all(slot["role"] == "inset" for slot in slots[1:]))

    def test_grid_is_edge_to_edge_and_changes_axis_weight(self):
        page = {
            "layout": "grid_2x2",
            "panels": [panel(str(index), "1:1") for index in range(4)],
        }
        first = assembler.compute_cinematic_layout(page, 2400, 1600, 0)
        second = assembler.compute_cinematic_layout(page, 2400, 1600, 1)
        self.assertEqual(first[0]["box"][:2], (0, 0))
        self.assertEqual(first[-1]["box"][0] + first[-1]["box"][2], 2400)
        self.assertEqual(first[-1]["box"][1] + first[-1]["box"][3], 1600)
        self.assertNotEqual(first[0]["box"], second[0]["box"])

    def test_overlay_templates_reserve_native_lettering_zones(self):
        page = {
            "layout": "t_bottom",
            "panels": [
                panel("wide", "16:9", caption="Keep clear", caption_anchor="top-left"),
                panel("one", "1:1"),
                panel("two", "1:1"),
                panel("three", "1:1"),
            ],
        }
        slots = assembler.compute_cinematic_layout(page, 2400, 1600, 0)
        self.assertTrue(all(slot["box"][1] > 700 for slot in slots[1:]))

        crossed = {
            "layout": "l_right",
            "panels": [
                panel("hero", "16:9", dialogue="Top left", dialogue_anchor="top-left"),
                panel("top_card", "1:1"),
                panel("bottom_card", "4:3"),
            ],
        }
        slots = assembler.compute_cinematic_layout(crossed, 2400, 1600, 0)
        self.assertGreater(slots[1]["box"][0], 1000)
        self.assertGreater(slots[1]["box"][1], 200)

    def test_crossed_insets_prefer_an_unlettered_wide_backdrop(self):
        page = {
            "layout": "l_right",
            "panels": [
                panel("lettered", "16:9", dialogue="Visible"),
                panel("quiet", "16:9"),
                panel("captioned", "16:9", caption="Visible too"),
            ],
        }
        slots = assembler.compute_cinematic_layout(page, 2400, 1600, 0)
        self.assertEqual(slots[0]["panel_index"], 1)

    def test_cinematic_page_uses_native_lettering_renderer(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            image_path = Path(temp_dir) / "panel.png"
            Image.new("RGB", (1600, 900), (70, 40, 30)).save(image_path)
            plain = {"layout": "splash", "panels": [panel("p1", "16:9")]}
            lettered = {
                "layout": "splash",
                "panels": [panel(
                    "p1", "16:9", caption="Native lettering",
                    caption_style="parchment", caption_font="serif",
                    caption_anchor="top-left",
                )],
            }
            with patch("comic.assembler.find_script_panel_image", return_value=str(image_path)):
                before = assembler.assemble_scripted_page(
                    plain, [temp_dir], "test", 1200,
                    assembler.LAYOUT_PROFILE_CINEMATIC, 0,
                )
                after = assembler.assemble_scripted_page(
                    lettered, [temp_dir], "test", 1200,
                    assembler.LAYOUT_PROFILE_CINEMATIC, 0,
                )
        self.assertEqual(after.size, (1200, 800))
        self.assertIsNotNone(
            ImageChops.difference(before.convert("RGB"), after.convert("RGB")).getbbox()
        )

    def test_script_level_profile_is_resolved(self):
        script = {"layout_profile": "cinematic-landscape"}
        self.assertEqual(
            assembler.resolve_layout_profile(None, script),
            assembler.LAYOUT_PROFILE_CINEMATIC,
        )
        with self.assertRaises(ValueError):
            assembler.resolve_layout_profile("unknown", {})


if __name__ == "__main__":
    unittest.main()
