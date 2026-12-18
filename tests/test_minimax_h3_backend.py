import unittest

from comic.movie.backends.minimax_h3 import (
    DEFAULT_MODEL_CONFIG,
    DEFAULT_SAMPLING_CONFIG,
    DEFAULT_UPSCALE_CONFIG,
    MAX_VIDEO_SEED,
    build_workflow,
    frame_count_for_duration,
    resolve_sampling_config,
    resolve_upscale_config,
    workflow,
)


class MiniMaxH3WorkflowTests(unittest.TestCase):
    def test_silent_graph_has_proven_nodes_and_inputs(self):
        graph = build_workflow(
            image_key="uploads/anchor.png",
            compiled_prompt="snow drifts through the frame",
            width=832,
            height=480,
            seed=123,
            output_prefix="movie/p0101",
        )

        self.assertEqual(set(graph), {str(index) for index in range(1, 15)})
        self.assertEqual(graph["4"]["inputs"]["image"], "uploads/anchor.png")
        self.assertEqual(graph["6"]["inputs"]["prompt"], "snow drifts through the frame")
        self.assertEqual(graph["6"]["inputs"]["first_frame"], ["5", 0])
        self.assertEqual(graph["5"]["inputs"]["width"], 832)
        self.assertEqual(graph["5"]["inputs"]["height"], 480)
        self.assertEqual(graph["6"]["inputs"]["width"], 832)
        self.assertEqual(graph["6"]["inputs"]["height"], 480)
        self.assertEqual(graph["8"]["inputs"]["noise_seed"], 123)
        self.assertEqual(graph["14"]["inputs"]["filename_prefix"], "movie/p0101")
        self.assertNotIn("audio", graph["13"]["inputs"])
        self.assertNotIn("15", graph)
        self.assertNotIn("16", graph)
        self.assertNotIn("17", graph)

    def test_model_configuration_overrides_loader_inputs(self):
        graph = build_workflow(
            "upload.png",
            "compiled motion prompt",
            640,
            640,
            7,
            "prefix",
            model_config={
                "model": "custom-unet.safetensors",
                "text_encoder": "custom-clip.safetensors",
                "video_vae": "custom-video-vae.safetensors",
                "audio_vae": "custom-audio-vae.safetensors",
            },
            native_audio=True,
        )

        self.assertEqual(graph["1"]["inputs"]["unet_name"], "custom-unet.safetensors")
        self.assertEqual(graph["2"]["inputs"]["clip_name"], "custom-clip.safetensors")
        self.assertEqual(graph["3"]["inputs"]["vae_name"], "custom-video-vae.safetensors")
        self.assertEqual(graph["15"]["inputs"]["vae_name"], "custom-audio-vae.safetensors")

    def test_native_audio_branch_adds_only_audio_nodes_and_connections(self):
        graph = workflow(
            "upload.png",
            "prompt",
            480,
            832,
            0,
            filename_prefix="native/audio",
            native_audio=True,
        )

        self.assertEqual(graph["15"]["class_type"], "VAELoader")
        self.assertEqual(graph["16"]["class_type"], "MiniMaxH3SigmaShift")
        self.assertEqual(graph["17"]["class_type"], "VAEDecodeAudio")
        self.assertEqual(graph["7"]["inputs"]["model"], ["16", 0])
        self.assertEqual(graph["10"]["inputs"]["model"], ["16", 0])
        self.assertEqual(graph["17"]["inputs"], {"samples": ["11", 0], "vae": ["15", 0]})
        self.assertEqual(graph["13"]["inputs"]["audio"], ["17", 0])
        self.assertEqual(graph["13"]["inputs"]["bit_depth"], 8)

    def test_timing_uses_minimax_alignment_and_create_video_fps(self):
        # The proven prototype's five-second, 24-fps request is 120 frames,
        # which MiniMax H3 aligns upward to the 17k + 5 grid at 124.
        self.assertEqual(frame_count_for_duration(5, 24), 124)

        graph = build_workflow(
            "upload.png",
            "timed prompt",
            640,
            480,
            7,
            "prefix",
            duration_s=2,
            fps=30,
        )
        self.assertEqual(graph["6"]["inputs"]["length"], 73)
        self.assertEqual(graph["13"]["inputs"]["fps"], 30)

    def test_timing_is_validated_before_workflow_construction(self):
        for bad_duration in (0, -1, float("nan"), float("inf"), 10**400, "5", True):
            with self.subTest(duration_s=bad_duration):
                with self.assertRaises((TypeError, ValueError)):
                    frame_count_for_duration(bad_duration, 24)

        for bad_fps in (0, -1, 0.5, float("nan"), float("inf"), 10**400, "24", True):
            with self.subTest(fps=bad_fps):
                with self.assertRaises((TypeError, ValueError)):
                    frame_count_for_duration(5, bad_fps)

        with self.assertRaisesRegex(ValueError, "aligned frame count"):
            frame_count_for_duration(1000, 24)

    def test_dimensions_and_seed_are_validated(self):
        valid = ("upload.png", "prompt", 1, 1, MAX_VIDEO_SEED, "prefix")
        graph = build_workflow(*valid)
        self.assertEqual(graph["8"]["inputs"]["noise_seed"], MAX_VIDEO_SEED)

        for bad_width in (0, -1, 1.5, True):
            with self.subTest(width=bad_width):
                with self.assertRaises((TypeError, ValueError)):
                    build_workflow("upload.png", "prompt", bad_width, 1, 0, "prefix")
        for bad_seed in (-1, MAX_VIDEO_SEED + 1, 1.5, False):
            with self.subTest(seed=bad_seed):
                with self.assertRaises((TypeError, ValueError)):
                    build_workflow("upload.png", "prompt", 1, 1, bad_seed, "prefix")

    def test_defaults_match_prototype_models_and_each_call_is_fresh(self):
        first = build_workflow("upload.png", "prompt", 640, 640, 1, "prefix")
        second = build_workflow("upload.png", "prompt", 640, 640, 1, "prefix")
        self.assertEqual(first["1"]["inputs"]["unet_name"], DEFAULT_MODEL_CONFIG["unet_name"])
        self.assertEqual(first, second)
        first["6"]["inputs"]["prompt"] = "changed"
        self.assertEqual(second["6"]["inputs"]["prompt"], "prompt")

    def test_sampling_config_supports_runtime_tuning_and_turbo_lora(self):
        graph = build_workflow(
            "upload.png",
            "prompt",
            832,
            480,
            1,
            "prefix",
            native_audio=True,
            sampling_config={
                "steps": 8,
                "sampler_name": "euler",
                "scheduler": "simple",
                "weight_dtype": "fp8_e4m3fn_fast",
                "clip_device": "cpu",
                "lora_name": "minimax_h3_turbo_v4_step600_ema_pruned.safetensors",
                "lora_strength": 0.9,
            },
        )

        self.assertEqual(graph["1"]["inputs"]["weight_dtype"], "fp8_e4m3fn_fast")
        self.assertEqual(graph["2"]["inputs"]["device"], "cpu")
        self.assertEqual(graph["9"]["inputs"]["sampler_name"], "euler")
        self.assertEqual(graph["10"]["inputs"]["steps"], 8)
        self.assertEqual(graph["18"]["class_type"], "LoraLoaderModelOnly")
        self.assertEqual(graph["16"]["inputs"]["model"], ["18", 0])

    def test_sampling_config_rejects_pdd_as_an_ordinary_lora(self):
        with self.assertRaisesRegex(ValueError, "dedicated PDD loader"):
            resolve_sampling_config({"lora_name": "MiniMax-H3-FL2VA-Acc-8Step_PDD.safetensors"})

        self.assertEqual(
            resolve_sampling_config()["steps"],
            DEFAULT_SAMPLING_CONFIG["steps"],
        )

    def test_latent_upscale_splits_av_and_rewires_decode(self):
        graph = build_workflow(
            "upload.png",
            "prompt",
            832,
            480,
            1,
            "prefix",
            upscale_config={"enabled": True},
        )

        self.assertEqual(graph["19"]["class_type"], "LTXVSeparateAVLatent")
        self.assertEqual(graph["19"]["inputs"]["av_latent"], ["11", 0])
        self.assertEqual(graph["20"]["class_type"], "MinimaxH3LatentUpscaler3D")
        self.assertEqual(graph["20"]["inputs"]["latent"], ["19", 0])
        self.assertEqual(graph["20"]["inputs"]["mode"], "scale by multiplier")
        self.assertEqual(graph["20"]["inputs"]["mode.scale"], 2.0)
        self.assertEqual(
            graph["20"]["inputs"]["model_name"],
            DEFAULT_UPSCALE_CONFIG["model_name"],
        )
        self.assertTrue(graph["20"]["inputs"]["enable_temporal_chunking"])
        self.assertTrue(graph["20"]["inputs"]["force_unload"])
        self.assertEqual(graph["20"]["inputs"]["precision"], "fp16")
        self.assertEqual(graph["12"]["inputs"]["samples"], ["20", 0])
        self.assertNotIn("15", graph)
        self.assertNotIn("audio", graph["13"]["inputs"])

    def test_latent_upscale_keeps_audio_on_the_separated_stream(self):
        graph = build_workflow(
            "upload.png",
            "prompt",
            832,
            480,
            1,
            "prefix",
            native_audio=True,
            upscale_config={"enabled": True, "scale": 2},
        )

        self.assertEqual(graph["17"]["inputs"]["samples"], ["19", 1])
        self.assertEqual(graph["17"]["inputs"]["vae"], ["15", 0])
        self.assertEqual(graph["12"]["inputs"]["samples"], ["20", 0])
        self.assertEqual(graph["13"]["inputs"]["audio"], ["17", 0])

    def test_upscale_config_is_validated_and_defaults_stay_off(self):
        resolved = resolve_upscale_config()
        self.assertFalse(resolved["enabled"])
        self.assertEqual(resolved["scale"], 2.0)
        self.assertIsNot(resolved, DEFAULT_UPSCALE_CONFIG)

        with self.assertRaisesRegex(ValueError, "unsupported field"):
            resolve_upscale_config({"refine": True})
        with self.assertRaisesRegex(ValueError, "greater than 1.0"):
            resolve_upscale_config({"enabled": True, "scale": 1.0})
        with self.assertRaisesRegex(ValueError, "between"):
            resolve_upscale_config({"scale": 4.5})
        with self.assertRaises(TypeError):
            resolve_upscale_config({"enabled": 1})


if __name__ == "__main__":
    unittest.main()
