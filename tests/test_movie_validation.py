import json
import sys
import types
import unittest


# Gradio is provided by the host WebUI, not this repository's test runtime.
# The validator itself is pure Python, so import it with the smallest stub.
if "gradio" not in sys.modules:
    try:
        import gradio  # noqa: F401
    except ModuleNotFoundError:
        sys.modules["gradio"] = types.ModuleType("gradio")

from comic import ui_comic


def make_script(*panels, movie=None):
    script = {
        "title": "Validation sample",
        "character": {
            "lora": "",
            "activation": "a test character",
            "weight": 0.8,
        },
        "generation": {
            "width": 512,
            "height": 512,
            "steps": 20,
            "cfg": 6.0,
            "sampler": "Euler a",
        },
        "pages": [{"layout": "two_row" if len(panels) == 2 else "splash",
                   "panels": list(panels)}],
    }
    if movie is not None:
        script["movie"] = movie
    return script


def make_panel(panel_id, animation=None):
    panel = {
        "id": panel_id,
        "scene": "A test scene with a clear subject.",
        "shot": "wide",
    }
    if animation is not None:
        panel["animation"] = animation
    return panel


class MovieValidationTests(unittest.TestCase):
    def validate(self, script):
        return ui_comic._validate_script(json.dumps(script))

    def test_legacy_script_has_no_movie_warning_or_error(self):
        result = self.validate(make_script(make_panel("p0101")))

        self.assertIn("✓ Valid script", result)
        self.assertIn("Animated panels: 0", result)
        self.assertNotIn("Movie schema warnings", result)
        self.assertNotIn("✗ Invalid", result)

    def test_non_list_pages_return_clear_validation_html(self):
        script = make_script(make_panel("p0101"))
        script["pages"] = {"panels": []}

        result = self.validate(script)

        self.assertIn("✗ Invalid", result)
        self.assertIn("script.pages", result)
        self.assertIn("must be a list", result)

    def test_non_mapping_page_returns_clear_validation_html(self):
        script = make_script(make_panel("p0101"))
        script["pages"] = [[make_panel("p0101")]]

        result = self.validate(script)

        self.assertIn("✗ Invalid", result)
        self.assertIn("script.pages[0]", result)
        self.assertIn("object/mapping", result)

    def test_non_list_panels_return_clear_validation_html(self):
        script = make_script(make_panel("p0101"))
        script["pages"] = [{"panels": {"id": "p0101"}}]

        result = self.validate(script)

        self.assertIn("✗ Invalid", result)
        self.assertIn("script.pages[0].panels", result)
        self.assertIn("must be a list", result)

    def test_non_mapping_panel_returns_clear_validation_html(self):
        script = make_script(make_panel("p0101"))
        script["pages"] = [{"panels": ["not a panel"]}]

        result = self.validate(script)

        self.assertIn("✗ Invalid", result)
        self.assertIn("script.pages[0].panels[0]", result)
        self.assertIn("object/mapping", result)

    def test_preview_reports_animated_panel_count(self):
        script = make_script(
            make_panel("p0101", {"prompt": "snow drifts"}),
            make_panel("p0102", {"prompt": "the cloak moves"}),
        )

        result = self.validate(script)

        self.assertIn("✓ Valid script", result)
        self.assertIn("Animated panels: 2", result)

    def test_unknown_movie_field_is_an_error(self):
        result = self.validate(
            make_script(
                make_panel("p0101"),
                movie={"future_setting": "unsupported"},
            )
        )

        self.assertIn("✗ Invalid", result)
        self.assertIn("Movie config", result)
        self.assertIn("future_setting", result)
        self.assertNotIn("Movie schema warnings", result)

    def test_unknown_animation_field_is_an_error(self):
        result = self.validate(
            make_script(
                make_panel(
                    "p0101",
                    {"prompt": "snow drifts", "avoid": "camera cuts"},
                )
            )
        )

        self.assertIn("✗ Invalid", result)
        self.assertIn("Panel p0101", result)
        self.assertIn("avoid", result)
        self.assertNotIn("Movie schema warnings", result)

    def test_nonempty_audio_prompt_warns_when_native_audio_is_disabled(self):
        result = self.validate(
            make_script(
                make_panel(
                    "p0101",
                    {"prompt": "snow drifts", "audio_prompt": "cold wind"},
                )
            )
        )

        self.assertIn("✓ Valid script", result)
        self.assertIn("Movie schema warnings", result)
        self.assertIn("Panel p0101", result)
        self.assertIn("animation.audio_prompt", result)
        self.assertIn("movie.native_audio is false", result)

    def test_audio_prompt_does_not_warn_when_native_audio_is_enabled(self):
        result = self.validate(
            make_script(
                make_panel(
                    "p0101",
                    {"prompt": "snow drifts", "audio_prompt": "cold wind"},
                ),
                movie={"native_audio": True},
            )
        )

        self.assertIn("✓ Valid script", result)
        self.assertNotIn("Movie schema warnings", result)

    def test_missing_prompt_fails_only_for_enabled_animation(self):
        legacy = self.validate(make_script(make_panel("legacy")))
        enabled = self.validate(
            make_script(make_panel("p0101", {"duration_s": 2}))
        )

        self.assertNotIn("✗ Invalid", legacy)
        self.assertIn("✗ Invalid", enabled)
        self.assertIn("Panel p0101", enabled)
        self.assertIn("animation.prompt", enabled)

    def test_malformed_known_animation_value_names_panel(self):
        result = self.validate(
            make_script(
                make_panel(
                    "p0204",
                    {"prompt": "move", "duration_s": 0},
                )
            )
        )

        self.assertIn("✗ Invalid", result)
        self.assertIn("Panel p0204", result)
        self.assertIn("animation.duration_s", result)

    def test_unsupported_backend_fails_clearly(self):
        result = self.validate(
            make_script(
                make_panel("p0101"),
                movie={"backend": "unsupported_backend"},
            )
        )

        self.assertIn("✗ Invalid", result)
        self.assertIn("Movie config", result)
        self.assertIn("movie.backend", result)
        self.assertIn("unsupported_backend", result)

    def test_layout_warning_remains_visible_with_movie_summary(self):
        # A two_row page with one panel exercises the pre-existing layout
        # warning path without involving movie fields.
        result = self.validate(
            make_script(make_panel("p0101"))
            | {"pages": [{"layout": "two_row", "panels": [
                make_panel("p0101"),
            ]}]}
        )

        self.assertIn("⚠ Layout/panel count mismatch", result)
        self.assertIn("✓ Valid script", result)
        self.assertIn("Animated panels: 0", result)


if __name__ == "__main__":
    unittest.main()
