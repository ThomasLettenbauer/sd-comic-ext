import copy
import unittest

from comic.movie.schema import (
    MOVIE_DEFAULTS,
    SUPPORTED_CAMERA_MOTIONS,
    normalize_animation_config,
    normalize_movie_config,
    normalize_panel_animation,
)

class MovieSchemaTests(unittest.TestCase):
    def test_movie_defaults_are_complete(self):
        self.assertEqual(normalize_movie_config(), MOVIE_DEFAULTS)
        self.assertEqual(normalize_movie_config({}), MOVIE_DEFAULTS)

    def test_movie_overrides_are_normalized_without_mutation(self):
        movie = {
            "backend": "minimax_h3",
            "fps": 30,
            "default_duration_s": 3.5,
            "seed_strategy": "derive_from_image",
            "native_audio": True,
        }
        before = copy.deepcopy(movie)
        normalized = normalize_movie_config(movie)
        self.assertEqual(normalized, movie)
        self.assertEqual(movie, before)

    def test_fixture_normalizes_and_inherits_duration(self):
        script = {
            "movie": {"default_duration_s": 5},
            "pages": [{
                "panels": [
                    {"animation": {
                        "prompt": "Snow crosses the frame.",
                        "duration_s": 4.5,
                        "camera_motion": "locked off",
                        "seed": 310101,
                    }},
                    {"animation": {
                        "prompt": "The rider moves forward slowly.",
                        "camera_motion": "slow push in",
                    }},
                ],
            }],
        }
        movie = normalize_movie_config(script["movie"])
        first, second = script["pages"][0]["panels"]
        first_animation = normalize_animation_config(first["animation"], movie)
        second_animation = normalize_animation_config(second["animation"], movie)

        self.assertEqual(first_animation["duration_s"], 4.5)
        self.assertEqual(first_animation["duration_scale"], 1)
        self.assertEqual(first_animation["interpolation_factor"], 1)
        self.assertEqual(first_animation["seed"], 310101)
        self.assertEqual(first_animation["camera_motion"], "locked off")
        self.assertEqual(second_animation["duration_s"], 5)
        self.assertIsNone(second_animation["seed"])
        self.assertIn(second_animation["camera_motion"], SUPPORTED_CAMERA_MOTIONS)

    def test_panel_without_animation_returns_none(self):
        self.assertIsNone(normalize_animation_config(None))
        self.assertIsNone(normalize_panel_animation({"id": "legacy"}))

    def test_animation_normalization_does_not_mutate_inputs(self):
        movie = {"default_duration_s": 2}
        animation = {
            "prompt": "  snow drifts  ",
            "negative_prompt": "no cuts",
            "camera_motion": "locked off",
            "audio_prompt": "wind",
        }
        movie_before = copy.deepcopy(movie)
        animation_before = copy.deepcopy(animation)
        normalized = normalize_animation_config(animation, movie)

        self.assertEqual(normalized["prompt"], animation["prompt"])
        self.assertEqual(normalized["duration_s"], 2)
        self.assertEqual(movie, movie_before)
        self.assertEqual(animation, animation_before)

    def test_all_animation_fields_have_stable_defaults(self):
        normalized = normalize_animation_config({"prompt": "motion"})
        self.assertEqual(
            normalized,
            {
                "prompt": "motion",
                "negative_prompt": "",
                "camera_motion": None,
                "duration_s": 5,
                "duration_scale": 1,
                "interpolation_factor": 1,
                "seed": None,
                "audio_prompt": None,
            },
        )

    def test_invalid_movie_values_raise_clear_errors(self):
        with self.assertRaisesRegex(ValueError, "movie.backend"):
            normalize_movie_config({"backend": "wan"})
        with self.assertRaisesRegex(TypeError, "movie.fps"):
            normalize_movie_config({"fps": 24.0})
        with self.assertRaisesRegex(ValueError, "greater than 0"):
            normalize_movie_config({"fps": 0})
        with self.assertRaisesRegex(TypeError, "movie.native_audio"):
            normalize_movie_config({"native_audio": 0})
        with self.assertRaisesRegex(ValueError, "seed_strategy"):
            normalize_movie_config({"seed_strategy": "random"})
        with self.assertRaisesRegex(ValueError, "finite"):
            normalize_movie_config({"default_duration_s": float("nan")})
        with self.assertRaisesRegex(ValueError, "unsupported"):
            normalize_movie_config({"comfy_url": "local"})

    def test_invalid_animation_values_raise_clear_errors(self):
        with self.assertRaisesRegex(ValueError, "animation.prompt"):
            normalize_animation_config({})
        with self.assertRaisesRegex(ValueError, "nonempty"):
            normalize_animation_config({"prompt": "   "})
        with self.assertRaisesRegex(TypeError, "animation.prompt"):
            normalize_animation_config({"prompt": 123})
        with self.assertRaisesRegex(ValueError, "greater than 0"):
            normalize_animation_config({"prompt": "move", "duration_s": 0})
        with self.assertRaisesRegex(ValueError, "duration_scale"):
            normalize_animation_config({"prompt": "move", "duration_scale": 0})
        with self.assertRaisesRegex(TypeError, "interpolation_factor"):
            normalize_animation_config({"prompt": "move", "interpolation_factor": 2.0})
        with self.assertRaisesRegex(ValueError, "between 1 and 4"):
            normalize_animation_config({"prompt": "move", "interpolation_factor": 5})
        with self.assertRaisesRegex(TypeError, "animation.seed"):
            normalize_animation_config({"prompt": "move", "seed": True})
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            normalize_animation_config({"prompt": "move", "seed": -1})
        with self.assertRaisesRegex(ValueError, "camera_motion"):
            normalize_animation_config({"prompt": "move", "camera_motion": "orbit"})
        with self.assertRaisesRegex(ValueError, "negative_prompt"):
            normalize_animation_config({"prompt": "move", "avoid": "cuts"})

    def test_wrong_block_types_raise_type_error(self):
        with self.assertRaisesRegex(TypeError, "movie"):
            normalize_movie_config([])
        with self.assertRaisesRegex(TypeError, "animation"):
            normalize_animation_config([])
        with self.assertRaisesRegex(TypeError, "panel"):
            normalize_panel_animation([])


if __name__ == "__main__":
    unittest.main()
