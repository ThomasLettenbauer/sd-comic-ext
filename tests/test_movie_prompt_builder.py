import unittest

from comic.movie.prompt_builder import compile_movie_prompt


class MoviePromptBuilderTests(unittest.TestCase):
    def setUp(self):
        self.script = {
            "generation": {"base_positive": "painterly dark fantasy illustration"},
            "characters": {
                "scout": {"activation": "a scout in a black winter cloak"},
            },
            "movie": {"native_audio": False},
        }
        self.panel = {
            "id": "p0101",
            "character": "scout",
            "scene": "A lone scout stands by a frozen gate.",
            "positive_extra": "snow in the foreground",
            "dialogue": "THIS MUST NOT ENTER THE PROMPT",
            "caption": "THIS CAPTION MUST NOT ENTER THE PROMPT",
        }
        self.animation = {
            "prompt": "[0s-2s] Snow drifts across the fixed frame; [2s-4s] the cloak moves once.",
            "negative_prompt": "camera cuts, subject morphing, extra people",
            "camera_motion": "locked off",
            "duration_s": 4,
            "audio_prompt": "cold wind and a faint ice crack",
        }

    def test_prompt_contains_continuity_shot_camera_timing_and_exclusions(self):
        prompt = compile_movie_prompt(self.script, self.panel, self.animation, "wide", 0)

        self.assertIn("Continuity and preservation", prompt)
        self.assertIn("Character continuity: A scout in a black winter cloak.", prompt)
        self.assertIn("Camera and framing: wide shot, environment visible.", prompt)
        self.assertIn("Camera motion: locked off", prompt)
        for term in ("no drift", "no pan", "no tilt", "no zoom"):
            self.assertIn(term, prompt)
        self.assertIn("[0s-2s] Snow drifts across the fixed frame", prompt)
        self.assertIn("Hard exclusions from negative_prompt (do not include or introduce): camera cuts, subject morphing, extra people.", prompt)
        self.assertIn("no flicker", prompt)
        self.assertIn("no identity drift", prompt)
        self.assertNotIn(self.panel["dialogue"], prompt)
        self.assertNotIn(self.panel["caption"], prompt)

    def test_no_character_panel_prohibits_people(self):
        panel = dict(self.panel, no_character=True)
        prompt = compile_movie_prompt(self.script, panel, self.animation, "insert")

        self.assertIn("no-character environment or object panel", prompt)
        self.assertIn("Do not introduce new people", prompt)
        self.assertNotIn("Character continuity:", prompt)

    def test_retry_suffix_is_only_added_after_first_retry(self):
        first = compile_movie_prompt(self.script, self.panel, self.animation, "medium", 1)
        retry = compile_movie_prompt(self.script, self.panel, self.animation, "medium", 2)

        self.assertNotIn("Retry attempt", first)
        self.assertIn("Retry attempt 2", retry)
        self.assertIn("more literal and restrained", retry)

    def test_native_audio_blocks_are_opt_in(self):
        silent = compile_movie_prompt(self.script, self.panel, self.animation, "wide")
        self.assertNotIn("overall_soundscape", silent)
        self.assertNotIn(self.animation["audio_prompt"], silent)

        audio_script = dict(self.script, movie={"native_audio": True})
        audio = compile_movie_prompt(audio_script, self.panel, self.animation, "wide")
        self.assertIn("overall_soundscape:\n" + self.animation["audio_prompt"], audio)
        self.assertIn("non_diegetic_music:\nN/A", audio)

    def test_invalid_shot_and_attempt_are_rejected(self):
        with self.assertRaises(ValueError):
            compile_movie_prompt(self.script, self.panel, self.animation, "", 0)
        with self.assertRaises(ValueError):
            compile_movie_prompt(self.script, self.panel, self.animation, "wide", -1)
        with self.assertRaises(TypeError):
            compile_movie_prompt(self.script, self.panel, self.animation, "wide", True)


if __name__ == "__main__":
    unittest.main()
