import unittest

from comic.movie.seeds import MAX_VIDEO_SEED, derive_video_seed


class MovieSeedTests(unittest.TestCase):
    def test_explicit_seed_wins(self):
        self.assertEqual(
            derive_video_seed(123, "p0101", "wan", 0, explicit_video_seed=0),
            0,
        )
        self.assertEqual(
            derive_video_seed(
                123,
                "p0101",
                "wan",
                0,
                explicit_video_seed=MAX_VIDEO_SEED,
            ),
            MAX_VIDEO_SEED,
        )

    def test_derived_seed_is_stable_and_bounded(self):
        args = (123, "p0101", "wan", 0)
        first = derive_video_seed(*args)
        second = derive_video_seed(*args)
        self.assertEqual(first, second)
        self.assertGreaterEqual(first, 0)
        self.assertLessEqual(first, MAX_VIDEO_SEED)

    def test_seed_changes_for_image_and_video_identity(self):
        base = derive_video_seed(123, "p0101", "wan", 0)
        variants = {
            derive_video_seed(124, "p0101", "wan", 0),
            derive_video_seed(123, "p0102", "wan", 0),
            derive_video_seed(123, "p0101", "ltx", 0),
            derive_video_seed(123, "p0101", "wan", 1),
        }
        self.assertNotIn(base, variants)
        self.assertEqual(len(variants), 4)

    def test_invalid_inputs_are_rejected(self):
        with self.assertRaises(TypeError):
            derive_video_seed("123", "p0101", "wan", 0)
        with self.assertRaises(TypeError):
            derive_video_seed(123, 101, "wan", 0)
        with self.assertRaises(ValueError):
            derive_video_seed(123, "", "wan", 0)
        with self.assertRaises(ValueError):
            derive_video_seed(123, "p0101", "wan", -1)
        with self.assertRaises(TypeError):
            derive_video_seed(123, "p0101", "wan", 0, explicit_video_seed=True)
        with self.assertRaises(ValueError):
            derive_video_seed(123, "p0101", "wan", 0, explicit_video_seed=-1)
        with self.assertRaises(ValueError):
            derive_video_seed(
                123,
                "p0101",
                "wan",
                0,
                explicit_video_seed=MAX_VIDEO_SEED + 1,
            )


if __name__ == "__main__":
    unittest.main()
