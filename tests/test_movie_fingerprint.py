from pathlib import Path
import tempfile
import unittest

from comic.movie.fingerprint import (
    DEFAULT_SCHEMA_VERSION,
    DEFAULT_WORKFLOW_VERSION,
    build_fingerprint_payload,
    canonicalize_settings,
    compare_manifest_fingerprint,
    compute_fingerprint,
    hash_file,
)


class MovieFingerprintTests(unittest.TestCase):
    def setUp(self):
        self.settings = {
            "model": {"name": "h3.safetensors", "precision": "fp16"},
            "sampler": {"steps": 12, "schedule": "simple"},
        }

    def _fingerprint(self, source: Path, **changes):
        values = {
            "source_image": source,
            "compiled_prompt": "snow drifts through the frame",
            "image_seed": 11,
            "video_seed": 22,
            "backend": "minimax_h3",
            "model_settings": self.settings,
            "duration_s": 5,
            "dimensions": (832, 480),
            "workflow_version": DEFAULT_WORKFLOW_VERSION,
            "schema_version": DEFAULT_SCHEMA_VERSION,
        }
        values.update(changes)
        return compute_fingerprint(**values)

    def test_file_hash_is_content_based_and_missing_files_are_clear(self):
        with tempfile.TemporaryDirectory() as tmp:
            first = Path(tmp) / "first.png"
            second = Path(tmp) / "second.png"
            first.write_bytes(b"same source bytes")
            second.write_bytes(b"same source bytes")
            self.assertEqual(hash_file(first), hash_file(second))
            second.write_bytes(b"changed source bytes")
            self.assertNotEqual(hash_file(first), hash_file(second))
            with self.assertRaises(FileNotFoundError):
                hash_file(Path(tmp) / "missing.png")

    def test_canonicalization_is_stable_for_nested_mapping_order(self):
        left = {"b": {"y": 2, "x": 1}, "a": [{"d": 4, "c": 3}]}
        right = {"a": [{"c": 3, "d": 4}], "b": {"x": 1, "y": 2}}
        self.assertEqual(canonicalize_settings(left), canonicalize_settings(right))
        self.assertNotEqual(
            canonicalize_settings(left), canonicalize_settings({"a": [1, 2], "b": {}})
        )

    def test_fingerprint_is_stable_and_changes_for_every_material_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "panel.png"
            source.write_bytes(b"panel image bytes")
            baseline = self._fingerprint(source)
            self.assertEqual(baseline, self._fingerprint(source))

            variants = (
                {"compiled_prompt": "different motion"},
                {"image_seed": 12},
                {"video_seed": 23},
                {"backend": "other_backend"},
                {"model_settings": {"model": {"name": "other.safetensors"}}},
                {"duration_s": 6},
                {"dimensions": (480, 832)},
                {"workflow_version": "minimax_h3-workflow-v2"},
                {"schema_version": "movie-schema-v2"},
            )
            for variant in variants:
                with self.subTest(variant=variant):
                    self.assertNotEqual(baseline, self._fingerprint(source, **variant))

    def test_payload_uses_source_content_not_source_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            first = Path(tmp) / "one.png"
            second = Path(tmp) / "two.png"
            first.write_bytes(b"identical")
            second.write_bytes(b"identical")
            self.assertEqual(self._fingerprint(first), self._fingerprint(second))
            payload = build_fingerprint_payload(
                source_image=first,
                compiled_prompt="prompt",
                image_seed=1,
                video_seed=2,
                backend="minimax_h3",
                model_settings={},
                duration_s=1,
                dimensions=(1, 1),
            )
            self.assertIn("source_image_sha256", payload)
            self.assertNotIn("source_image", payload)

    def test_manifest_comparison_is_boolean_and_exact(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "panel.png"
            source.write_bytes(b"panel")
            fingerprint = self._fingerprint(source)
            self.assertTrue(compare_manifest_fingerprint({"fingerprint": fingerprint}, fingerprint))
            self.assertFalse(compare_manifest_fingerprint({"fingerprint": "wrong"}, fingerprint))
            self.assertFalse(compare_manifest_fingerprint({}, fingerprint))
            self.assertTrue(compare_manifest_fingerprint(fingerprint, {"fingerprint": fingerprint}))

    def test_invalid_inputs_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "panel.png"
            source.write_bytes(b"panel")
            common = {
                "source_image": source,
                "compiled_prompt": "prompt",
                "image_seed": 1,
                "video_seed": 2,
                "backend": "minimax_h3",
                "model_settings": {},
                "duration_s": 1,
                "dimensions": (1, 1),
            }
            with self.assertRaises(TypeError):
                compute_fingerprint(**dict(common, image_seed=True))
            with self.assertRaises(TypeError):
                compute_fingerprint(**dict(common, dimensions=(1.5, 1)))
            with self.assertRaises(ValueError):
                compute_fingerprint(**dict(common, duration_s=0))
            with self.assertRaises(TypeError):
                compute_fingerprint(**dict(common, model_settings={1: "bad"}))
            with self.assertRaises(TypeError):
                compute_fingerprint(**dict(common, source_image=object()))


if __name__ == "__main__":
    unittest.main()
