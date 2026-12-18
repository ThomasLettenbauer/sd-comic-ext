import copy
import json
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from comic.movie.backends import build_latent_decode_workflow
from comic.movie.backends.minimax_h3 import build_workflow, workflow
from comic_cli.build_minimax_h3_workflow import main


SAMPLE = dict(image_key="anchor.png", compiled_prompt="Snow falls.",
              width=832, height=480, seed=123, output_prefix="clips/shot",
              latent_output_prefix="latents/shot")


class H3LatentWorkflowTests(unittest.TestCase):
    def assert_links_valid(self, graph):
        # Every graph edge resolves; no latent-only branch keeps orphan decoders.
        for node in graph.values():
            for value in node["inputs"].values():
                if isinstance(value, list):
                    self.assertIn(value[0], graph)
                    self.assertIsInstance(value[1], int)

    def test_sample_only_saves_split_video_and_preserves_sampling(self):
        graph = build_workflow(**SAMPLE, decode=False)
        ordinary = build_workflow(**{k: v for k, v in SAMPLE.items()
                                     if k != "latent_output_prefix"})
        for node_id in map(str, range(1, 12)):
            self.assertEqual(graph[node_id], ordinary[node_id])
        self.assertEqual(graph["19"]["inputs"], {"av_latent": ["11", 0]})
        self.assertEqual(graph["21"], {
            "class_type": "SaveLatent",
            "inputs": {"samples": ["19", 0], "filename_prefix": "latents/shot_video"},
        })
        self.assertFalse({"VAEDecode", "VAEDecodeAudio", "CreateVideo", "SaveVideo",
                          "MinimaxH3LatentUpscaler3D"} &
                         {node["class_type"] for node in graph.values()})
        self.assertNotIn("22", graph)
        self.assert_links_valid(graph)

    def test_audio_sample_only_keeps_sigma_shift_and_saves_audio_half(self):
        graph = build_workflow(**SAMPLE, native_audio=True, save_audio_latent=True,
                               decode=False, sampling_config={"steps": 8, "lora_name": "turbo.safetensors"})
        self.assertEqual(graph["22"]["inputs"], {
            "samples": ["19", 1], "filename_prefix": "latents/shot_audio"})
        self.assertEqual(graph["16"]["inputs"]["model"], ["18", 0])
        self.assertEqual(graph["7"]["inputs"]["model"], ["16", 0])
        self.assertEqual(graph["10"]["inputs"]["steps"], 8)
        self.assertNotIn("15", graph)
        self.assert_links_valid(graph)

    def test_save_before_immediate_decode_or_upscale(self):
        for upscale in (False, True):
            for save_audio in (False, True):
                with self.subTest(upscale=upscale, save_audio=save_audio):
                    graph = build_workflow(**SAMPLE, native_audio=True,
                                           save_audio_latent=save_audio,
                                           upscale_config={"enabled": upscale})
                    self.assertEqual(graph["21"]["inputs"]["samples"], ["19", 0])
                    if upscale:
                        self.assertEqual(graph["20"]["inputs"]["latent"], ["21", 0])
                        self.assertEqual(graph["12"]["inputs"]["samples"], ["20", 0])
                    else:
                        self.assertEqual(graph["12"]["inputs"]["samples"], ["21", 0])
                    self.assertEqual(graph["17"]["inputs"]["samples"],
                                     ["22", 0] if save_audio else ["19", 1])
                    self.assert_links_valid(graph)

    def test_deferred_graph_loads_actual_keys_and_never_samples(self):
        video = "latents/shot_video_00007_.latent [output]"
        audio = "latents/shot_audio_00003_.latent [output]"
        graph = build_latent_decode_workflow(video, "clips/final", audio_latent_key=audio,
                                             fps=30, model_config={"video_vae": "video.safetensors",
                                                                   "audio_vae": "audio.safetensors"},
                                             upscale_config={"scale": 3, "device": "cpu", "precision": "fp32"})
        self.assertEqual(graph["1"]["inputs"], {"latent": video})
        self.assertEqual(graph["2"]["inputs"], {"latent": audio})
        self.assertEqual(graph["20"]["inputs"]["latent"], ["1", 0])
        self.assertEqual(graph["20"]["inputs"]["mode.scale"], 3)
        self.assertEqual(graph["20"]["inputs"]["precision"], "fp32")
        self.assertEqual(graph["12"]["inputs"]["samples"], ["20", 0])
        self.assertEqual(graph["17"]["inputs"]["samples"], ["2", 0])
        self.assertEqual(graph["3"]["inputs"]["vae_name"], "video.safetensors")
        self.assertEqual(graph["15"]["inputs"]["vae_name"], "audio.safetensors")
        self.assertEqual(graph["13"]["inputs"], {"images": ["12", 0], "fps": 30,
                                               "audio": ["17", 0], "bit_depth": 8})
        self.assertEqual(graph["14"]["inputs"]["filename_prefix"], "clips/final")
        self.assertEqual({n["class_type"] for n in graph.values()},
                         {"LoadLatent", "VAELoader", "VAEDecode", "VAEDecodeAudio",
                          "CreateVideo", "SaveVideo", "MinimaxH3LatentUpscaler3D"})
        self.assert_links_valid(graph)

    def test_deferred_defaults_and_no_audio(self):
        graph = build_latent_decode_workflow("video.latent", "final")
        self.assertEqual(graph["20"]["inputs"]["mode.scale"], 2)
        self.assertNotIn("audio", graph["13"]["inputs"])
        self.assertNotIn("15", graph)
        native = build_latent_decode_workflow("video.latent", "final", upscale_config={"enabled": False})
        self.assertNotIn("20", native)
        self.assertEqual(native["12"]["inputs"]["samples"], ["1", 0])
        self.assert_links_valid(native)

    def test_invalid_save_combinations_are_rejected(self):
        base = {k: v for k, v in SAMPLE.items() if k != "latent_output_prefix"}
        for opts in ({"decode": False}, {"save_audio_latent": True},
                     {"latent_output_prefix": "x", "save_audio_latent": True},
                     {"latent_output_prefix": "x", "decode": False, "upscale_config": {"enabled": True}},
                     {"decode": 0}, {"save_audio_latent": 1}, {"latent_output_prefix": " "}):
            with self.subTest(opts=opts), self.assertRaises((TypeError, ValueError)):
                build_workflow(**base, **opts)

    def test_deferred_validation_and_config_not_mutated(self):
        for opts in ({"video_latent_key": " "}, {"audio_latent_key": ""},
                     {"fps": float("nan")}, {"upscale_config": []},
                     {"upscale_config": {"scale": 5}}, {"output_prefix": ""}):
            with self.subTest(opts=opts), self.assertRaises((TypeError, ValueError)):
                build_latent_decode_workflow(**{"video_latent_key": "x.latent", "output_prefix": "final", **opts})
        config = {"scale": 2.5}
        original = copy.deepcopy(config)
        first = build_latent_decode_workflow("x.latent", "final", upscale_config=config)
        first["20"]["inputs"]["mode.scale"] = 3
        self.assertEqual(config, original)
        self.assertEqual(build_latent_decode_workflow("x.latent", "final", upscale_config=config)["20"]["inputs"]["mode.scale"], 2.5)

    def test_wrapper_forwards_save_options(self):
        kwargs = {k: v for k, v in SAMPLE.items() if k not in {"compiled_prompt", "output_prefix"}}
        self.assertEqual(workflow(**kwargs, prompt="Snow falls.", filename_prefix="clips/shot", decode=False),
                         build_workflow(**SAMPLE, decode=False))

    def test_offline_cli_exports_both_graphs_and_preserves_existing_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for stage, config in (("sample", {**SAMPLE, "decode": False}),
                                  ("decode", {"video_latent_key": "actual.latent [output]", "output_prefix": "final"})):
                source, target = root / (stage + ".json"), root / (stage + "-workflow.json")
                source.write_text(json.dumps(config), encoding="utf-8")
                argv = [stage, "--config", str(source), "--output", str(target)]
                with patch.object(socket, "socket", side_effect=AssertionError("network forbidden")):
                    self.assertEqual(main(argv), 0)
                graph = json.loads(target.read_text(encoding="utf-8"))
                self.assert_links_valid(graph)
                expected = build_workflow(**config) if stage == "sample" else build_latent_decode_workflow(**config)
                self.assertEqual(graph, expected)
                before = target.read_bytes()
                with self.assertRaises(SystemExit):
                    main(argv)
                self.assertEqual(target.read_bytes(), before)
                # Exercise the documented command as an independent process.
                cli_target = root / (stage + "-cli.json")
                result = subprocess.run([sys.executable, str(Path(__file__).resolve().parents[1] /
                                        "scripts/build_minimax_h3_workflow.py"), stage,
                                        "--config", str(source), "--output", str(cli_target)],
                                        cwd=root, capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(json.loads(cli_target.read_text(encoding="utf-8")), expected)


if __name__ == "__main__":
    unittest.main()
