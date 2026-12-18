"""Camera intent must survive complete prompt compilation, including retries."""
import unittest

from comic.movie.prompt_builder import compile_movie_prompt
from comic.movie.schema import normalize_animation_config, normalize_movie_config


class CameraIntentTests(unittest.TestCase):
    def prompt(self, camera, attempt=0):
        movie = normalize_movie_config({"native_audio": True})
        script = {
            "movie": movie,
            "characters": {"worker": {"activation": "a worker in a plain wool coat"}},
            "generation": {"base_positive": "restrained cinematic illustration"},
        }
        panel = {
            "character": "worker", "scene": "A worker moves a bronze cup across a stone bench.",
            "caption": "Do not narrate this caption.",
        }
        raw = {
            "prompt": "The worker slides the cup once and releases it.",
            "duration_s": 8,
            "audio_prompt": "Bronze on stone, without speech.",
        }
        if camera is not None:
            raw["camera_motion"] = camera
        animation = normalize_animation_config(raw, movie)
        return compile_movie_prompt(script, panel, animation, "medium", attempt)

    def test_all_authored_moving_cameras_survive_the_full_prompt(self):
        for camera in (
            "slow lateral track left", "slow lateral track right", "gentle push in",
            "slow push in", "gentle pull out", "slow pull out", "pan left", "pan right",
            "tilt up", "tilt down", "zoom in", "zoom out",
        ):
            with self.subTest(camera=camera):
                prompt = self.prompt(camera)
                self.assertIn("Camera motion: " + camera, prompt)
                self.assertIn("The worker slides the cup once and releases it.", prompt)
                self.assertIn("Reframing and perspective changes produced by this move are intentional", prompt)
                self.assertNotIn("no dolly, no reframing, or perspective change", prompt)
                self.assertNotIn("preserve the exact identity, appearance, pose", prompt)
                self.assertNotIn("Do not narrate this caption.", prompt)

    def test_track_pan_and_zoom_describe_different_physical_paths(self):
        track = self.prompt("slow lateral track right")
        pan = self.prompt("pan right")
        zoom = self.prompt("zoom in")
        self.assertIn("Translate the camera slowly to its right", track)
        self.assertIn("coherent parallax", track)
        self.assertIn("from a fixed camera position", pan)
        self.assertIn("landmarks travel left", pan)
        self.assertIn("without dolly parallax", zoom)
        self.assertNotEqual(track, pan)
        self.assertNotEqual(pan, zoom)

    def test_locked_camera_preserves_subject_action(self):
        prompt = self.prompt("locked off")
        self.assertIn("no pan", prompt)
        self.assertIn("no tilt", prompt)
        self.assertIn("no zoom", prompt)
        self.assertIn("no dolly", prompt)
        self.assertIn("The worker slides the cup once and releases it.", prompt)
        self.assertNotIn("use a modest but readable move", prompt)

    def test_unspecified_camera_does_not_invent_a_move(self):
        prompt = self.prompt(None)
        self.assertIn("Camera motion: none", prompt)
        self.assertNotIn("Translate the camera", prompt)
        self.assertNotIn("Dolly gently", prompt)
        self.assertIn("authored subject or material action within this fixed view", prompt)

    def test_retry_preserves_camera_intent_and_audio(self):
        prompt = self.prompt("slow lateral track left", attempt=2)
        self.assertIn("Retry attempt 2", prompt)
        self.assertIn("authored camera path", prompt)
        self.assertIn("Do not turn a moving shot into a locked shot", prompt)
        self.assertIn("Translate the camera slowly to its left", prompt)
        self.assertIn("overall_soundscape:\nBronze on stone, without speech.", prompt)


if __name__ == "__main__":
    unittest.main()
