import os
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace
from PIL import Image, ImageChops, ImageDraw
from comic import assembler, auto_bubble, photo_story, story_progress


class StoryDisplay(unittest.TestCase):
    def test_quiet_side(self):
        for left in [True, False]:
            im = Image.new("RGB", (800, 600), "gray")
            offset = 0 if left else 400
            for i in range(offset, offset+400, 8):
                ImageDraw.Draw(im).rectangle((i, 0, i+3, 599), fill="white")
            x, y = auto_bubble.quiet_spot(im, (300, 120))
            self.assertTrue(x >= 400 if left else x+300 <= 400)

    def test_size_and_export(self):
        data = dict(id="p0101", compact_speech=True, dialogue="Hallo!", dialogue_anchor="top-right")
        blank = Image.new("RGB", (1024, 1024), "gray")
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "1_Test_p0101.png")
            blank.save(path)
            with patch.object(photo_story, "folder", return_value=tmp):
                im = photo_story.preview({"title":"Test"},data)
                box = ImageChops.difference(blank, im.convert("RGB")).getbbox()
                self.assertGreater(box[0], 512)
                self.assertLess(box[3], 512)
                with Image.open(path) as original:
                    self.assertIsNone(ImageChops.difference(blank, original).getbbox())
                data["show_bubble"] = False
                self.assertEqual(photo_story.preview({"title":"Test"}, data),path)
                assembler.assemble_from_script_data(dict(title="Test",pages=[
                    dict(layout="splash",panels=[data])]),[tmp],tmp,1200)
                self.assertTrue(any(f.endswith(".pdf") for f in os.listdir(tmp)))

    def test_numeric_progress(self):
        state = SimpleNamespace(sampling_step=8, sampling_steps=20)
        with patch.dict(sys.modules, modules=SimpleNamespace(shared=SimpleNamespace(state=state))):
            story_progress.start(1, 3, 1, 1)
            job = story_progress.snapshot()
            self.assertEqual((job["panel"], job["step"], job["steps"]), (3, 8, 20))
            story_progress.clear()
            self.assertEqual(story_progress.snapshot(), {})

    def test_upper_preference_with_fallback(self):
        image = Image.new("RGB", (800, 600), "gray")
        draw = ImageDraw.Draw(image)
        # Mild contrast above, perfectly flat below.
        for x in range(0, 800, 8):
            draw.rectangle((x, 0, x+3, 245), fill=(136, 136, 136))
        self.assertLess(auto_bubble.quiet_spot(image, (250, 100))[1], 200)
        for x in range(0, 800, 8):
            draw.rectangle((x, 0, x+3, 245), fill="white")
        self.assertGreater(auto_bubble.quiet_spot(image, (250, 100))[1], 200)

    def test_last_run(self):
        from pathlib import Path
        with tempfile.TemporaryDirectory() as directory, patch.object(
            photo_story, "LAST_RUN", Path(directory)/"last-run.json"
        ), patch.object(photo_story, "options", return_value=("B", [], [], [])):
            with self.assertRaises(ValueError):
                photo_story.recall()
            story = {"title": "Café", "pages": [{}, {"panels": [{"seed": 42}]}]}
            photo_story.remember(story, 1, "A")
            with self.assertRaises(TypeError):
                photo_story.remember({"bad": object()}, 0, "C")
            restored, page, note = photo_story.recall()
            self.assertEqual(restored, story)
            self.assertEqual(page, 1)
            self.assertIn("Checkpoint: A", note)
