import json
import sys
import types
import unittest
from unittest.mock import patch


# The wizard's pure helpers do not require Gradio, while the optional UI
# dependency is not installed in the test environment.
sys.modules.setdefault("gradio", types.ModuleType("gradio"))

from comic import ui_wizard


class MovieWizardTests(unittest.TestCase):
    def _template(self, movie_enabled=False):
        return json.loads(
            ui_wizard._build_template(
                [],
                ui_wizard.FORMATS["strip"]["label"],
                20,
                7.5,
                512,
                768,
                "Euler a",
                "positive",
                "negative",
                movie_enabled=movie_enabled,
            )
        )

    @staticmethod
    def _panels(template):
        return [panel for page in template["pages"] for panel in page["panels"]]

    def test_legacy_template_is_unchanged_by_default(self):
        implicit_legacy = self._template()
        explicit_legacy = self._template(movie_enabled=False)

        self.assertEqual(implicit_legacy, explicit_legacy)
        self.assertNotIn("movie", implicit_legacy)
        for panel in self._panels(implicit_legacy):
            self.assertEqual(
                set(panel),
                {"id", "scene", "dialogue", "caption", "shot"},
            )
            self.assertNotIn("animation", panel)

    def test_movie_template_opt_in_adds_temporal_fields_and_default_duration(self):
        template = self._template(movie_enabled=True)

        self.assertEqual(
            template["movie"],
            {
                "backend": "minimax_h3",
                "fps": 24,
                "default_duration_s": 5,
                "seed_strategy": "derive_from_image",
                "native_audio": False,
            },
        )
        for panel in self._panels(template):
            self.assertIn("scene", panel)
            self.assertIn("shot", panel)
            self.assertEqual(
                set(panel["animation"]),
                {
                    "prompt",
                    "negative_prompt",
                    "duration_scale",
                    "interpolation_factor",
                    "audio_prompt",
                },
            )
            self.assertIn("TEMPORAL MOTION", panel["animation"]["prompt"])
            self.assertIn("first-frame", panel["animation"]["prompt"])
            self.assertIn("SHOT-SPECIFIC", panel["animation"]["negative_prompt"])
            self.assertEqual(panel["animation"]["audio_prompt"], "")
            self.assertEqual(panel["animation"]["duration_scale"], 1)
            self.assertEqual(panel["animation"]["interpolation_factor"], 1)
            # Panels inherit the root default; duration_s is only an override.
            self.assertNotIn("duration_s", panel["animation"])

    def test_movie_prompt_explains_static_scene_and_temporal_animation(self):
        template_json = ui_wizard._build_template(
            [],
            ui_wizard.FORMATS["strip"]["label"],
            20,
            7.5,
            512,
            768,
            "Euler a",
            "positive",
            "negative",
            movie_enabled=True,
        )
        with patch.object(ui_wizard, "_char_activation", return_value="a scout"):
            prompt = ui_wizard._build_llm_prompt(
                template_json,
                "A scout reaches a frozen gate.",
                "scout",
                movie_enabled=True,
            )

        self.assertIn("static scene, shot", prompt)
        self.assertIn("first-frame composition", prompt)
        self.assertIn("animation.prompt describes only the change over time", prompt)
        self.assertIn("shot-specific animation.negative_prompt", prompt)
        self.assertIn("animation.audio_prompt is optional", prompt)
        self.assertIn("movie.default_duration_s", prompt)
        self.assertIn("animation.duration_s only when", prompt)
        self.assertIn("animation.duration_scale", prompt)
        self.assertIn("animation.interpolation_factor", prompt)
        self.assertIn("Scene describes", prompt)
        self.assertIn("Shot describes", prompt)
        self.assertIn("A scout", prompt)
        self.assertIn("A scout reaches a frozen gate.", prompt)

    def test_legacy_prompt_keeps_comic_only_instructions_by_default(self):
        prompt = ui_wizard._build_llm_prompt("{}", "", "", movie_enabled=False)

        self.assertTrue(
            prompt.startswith(
                "You are writing a comic script. Fill in ONLY the scene, dialogue, "
                "and caption fields."
            )
        )
        self.assertIn("Scenes are visual", prompt)
        self.assertIn("[describe your story idea and genre here]", prompt)
        self.assertNotIn("first-frame composition", prompt)
        self.assertNotIn("animation.prompt", prompt)
        self.assertNotIn("movie.default_duration_s", prompt)

    def test_movie_mode_handler_rebuilds_template_and_prompt_together(self):
        values = (
            "scout",
            "",
            "",
            "",
            ui_wizard.FORMATS["strip"]["label"],
            20,
            7.5,
            512,
            768,
            "Euler a",
            "positive",
            "negative",
            "A scout reaches a frozen gate.",
        )
        with patch.object(
            ui_wizard,
            "_char_activation",
            return_value="a scout activation",
        ):
            with patch.object(ui_wizard, "_char_weight", return_value=0.8):
                legacy_template, legacy_prompt = ui_wizard._build_template_and_prompt(
                    *values,
                    movie_enabled=False,
                )
                movie_template, movie_prompt = ui_wizard._build_template_and_prompt(
                    *values,
                    movie_enabled=True,
                )

        self.assertNotIn("\"movie\"", legacy_template)
        self.assertNotIn("animation.prompt", legacy_prompt)
        self.assertIn("\"movie\"", movie_template)
        self.assertIn("\"animation\"", movie_template)
        self.assertIn("animation.prompt", movie_prompt)
        self.assertIn("a scout activation", movie_prompt)
        self.assertIn("A scout reaches a frozen gate.", movie_prompt)


if __name__ == "__main__":
    unittest.main()
