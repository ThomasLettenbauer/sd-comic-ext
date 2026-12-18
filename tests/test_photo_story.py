import unittest
from comic import photo_story as ps


class PhotoStoryTests(unittest.TestCase):
    def setUp(self):
        self.layouts = {"grid_2x2": 4, "splash": 1}
        self.fields = ["Test", "grid_2x2", "photo", *ps.PROFILES["Standard"], "Euler a", "Automatic"]
        self.fields += [True, "Anna", -0.65, "anna", False, "Unused", 2, "ignored"]
        self.fields += [True, None, 1, ""] * 2
        for i in range(4):
            self.fields += [f"Cafe {i}", "medium", "Hallo", "", -1, False, False, "auto", 45, 32, True]
        self.data = ps.sync(ps.unpack(""), 0, self.fields, self.layouts)

    def test_roundtrip(self):
        self.assertEqual(ps.page_values(self.data, 0), self.fields)
        self.assertEqual(ps.comic_engine.collect_panel_ids(self.data), ["p0101", "p0102", "p0103", "p0104"])

    def test_shared_loras(self):
        for _, _, p, _ in ps.comic_engine.iter_panels(self.data):
            text = ps.prompt(self.data["generation"], p)
            self.assertTrue(text.startswith("<lora:Anna:-0.65>, anna, photo, Cafe"))
            self.assertNotIn("Unused", text)
            self.assertNotIn("Hallo", text)

    def test_keep_lettering(self):
        panel = self.data["pages"][0]["panels"][0]
        panel["dialogue_anchor"] = "top-left"
        loaded = ps.page_values(self.data, 0)
        ps.sync(self.data, 0, loaded, self.layouts)
        self.assertEqual(panel["dialogue_anchor"], "top-left")

    def test_no_silent_removal(self):
        self.fields[1] = "splash"
        with self.assertRaises(ValueError):
            ps.sync(self.data, 0, self.fields, self.layouts)
        self.assertEqual(len(self.data["pages"][0]["panels"]), 4)

    def test_next_page(self):
        ps.sync(self.data, 1, self.fields, self.layouts)
        self.assertEqual(self.data["pages"][1]["panels"][3]["id"], "p0204")
