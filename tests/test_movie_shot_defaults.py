import unittest
import re

from comic.movie.prompt_builder import compile_movie_prompt
from comic.movie.shot_defaults import GENERIC_SHOT_DEFAULT, SHOT_DEFAULTS, get_shot_default
from comic.prompt_builder import SHOT_DICTION


class MovieShotDefaultsTests(unittest.TestCase):
    def setUp(self):
        self.script = {
            "characters": {"scout": {"activation": "a scout"}},
            "movie": {"native_audio": False},
        }
        self.panel = {
            "character": "scout",
            "scene": "A scout stands in a landscape.",
        }
        self.animation = {
            "prompt": "[0s-2s] The requested motion occurs once.",
            "negative_prompt": "",
            "camera_motion": None,
            "duration_s": 2,
            "audio_prompt": None,
        }

    def test_every_legacy_shot_type_has_a_data_driven_default(self):
        self.assertEqual(set(SHOT_DEFAULTS), set(SHOT_DICTION))
        for shot_type, text in SHOT_DEFAULTS.items():
            with self.subTest(shot_type=shot_type):
                self.assertTrue(text.strip())
                self.assertIn("Preserve", text)
                self.assertNotRegex(text.lower(), r"\b(pan|dolly|zoom)\b")

    def test_defaults_capture_requested_conservative_constraints(self):
        self.assertIn("micro-motion", get_shot_default("close_up"))
        self.assertIn("micro-motion", get_shot_default("extreme_close_up"))
        insert = get_shot_default("insert")
        self.assertIn("micro-motion", insert)
        self.assertIn("object motion", insert)

        wide = get_shot_default("wide")
        self.assertIn("stable geography", wide)
        self.assertIn("environmental motion", wide)
        full_body = get_shot_default("full_body")
        self.assertIn("anatomy", full_body)
        self.assertIn("whole-body continuity", full_body)
        for shot_type in ("low_angle", "high_angle"):
            text = get_shot_default(shot_type)
            self.assertIn("perspective", text)
            self.assertIn("horizon", text)
        self.assertIn("identity-revealing turns", get_shot_default("from_behind"))
        self.assertIn("profile", get_shot_default("side_profile"))

    def test_compiler_consumes_default_without_forcing_camera_move(self):
        prompt = compile_movie_prompt(self.script, self.panel, self.animation, "wide")
        self.assertIn("Shot-specific framing default:", prompt)
        self.assertIn("stable geography", prompt)
        for forced_move in ("pan", "dolly", "zoom"):
            self.assertIsNone(re.search(rf"\b{forced_move}\b", prompt.lower()))

    def test_explicit_camera_motion_remains_authoritative(self):
        animation = dict(self.animation, camera_motion="slow lateral track right")
        prompt = compile_movie_prompt(self.script, self.panel, animation, "wide")
        self.assertIn("Camera motion: slow lateral track right.", prompt)
        self.assertIn("unless explicit animation instructions request a camera", prompt)
        self.assertNotIn("Camera motion: locked off", prompt)

    def test_unknown_shot_uses_safe_generic_fallback(self):
        self.assertEqual(get_shot_default("future_shot"), GENERIC_SHOT_DEFAULT)
        with self.assertRaises(ValueError):
            get_shot_default("")
        with self.assertRaises(TypeError):
            get_shot_default(None)


if __name__ == "__main__":
    unittest.main()
