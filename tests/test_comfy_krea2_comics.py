import importlib.util
import json
import sys
import unittest
from pathlib import Path


MODULE_PATH = Path(__file__).resolve().parents[1] / "comic_cli" / "comfy_krea2_comics.py"
SPEC = importlib.util.spec_from_file_location("comfy_krea2_comics", MODULE_PATH)
module = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = module
SPEC.loader.exec_module(module)


class KreaPromptTests(unittest.TestCase):
    def setUp(self):
        self.script = {
            "title": "Test Comic",
            "character": {
                "activation": "an engineer in a blue coat",
            },
            "generation": {
                "base_positive": "painterly fantasy illustration, cold moonlight",
            },
            "pages": [{
                "layout": "splash",
                "panels": [{
                    "id": "p0101",
                    "scene": "wide view of the engineer crossing a bridge",
                    "positive_extra": "one figure, strong silhouette",
                    "shot": "wide",
                }],
            }],
        }

    def test_compiler_uses_natural_brief_and_excludes_lettering(self):
        prompt = module.compile_krea_prompt(self.script, self.script["pages"][0]["panels"][0], 0)
        self.assertIn("Camera: wide shot, environment visible.", prompt)
        self.assertIn("Visual traits: an engineer in a blue coat.", prompt)
        self.assertIn("One figure, strong silhouette.", prompt)
        self.assertIn("panel borders", prompt)
        self.assertNotIn("Finished comic panel", prompt)
        self.assertNotIn("Composition priorities", prompt)
        self.assertNotIn("Character continuity", prompt)
        self.assertNotIn("Inked graphic-novel comic illustration", prompt)
        self.assertNotIn("cel-shaded", prompt)
        self.assertNotIn("bold black outlines", prompt)
        self.assertNotIn("hard-edged shadows", prompt)
        self.assertNotIn("<lora:", prompt)

    def test_no_character_is_explicit(self):
        panel = dict(self.script["pages"][0]["panels"][0], no_character=True)
        prompt = module.compile_krea_prompt(self.script, panel, 0)
        self.assertIn("No people are in this picture.", prompt)
        self.assertNotIn("Visual traits", prompt)

    def test_extreme_close_up_does_not_restate_full_body_identity(self):
        panel = dict(self.script["pages"][0]["panels"][0], shot="extreme_close_up")
        prompt = module.compile_krea_prompt(self.script, panel, 0)
        self.assertNotIn("Visual traits", prompt)
        self.assertIn("Camera: extreme close-up, macro detail.", prompt)
        self.assertNotIn("cel-shaded", prompt)

    def test_parse_only_panel_ids(self):
        self.assertEqual(module._parse_only_panel_ids("p0202", None), {"p0202"})
        self.assertEqual(
            module._parse_only_panel_ids(None, "p0202, p0301 p0901"),
            {"p0202", "p0301", "p0901"},
        )
        self.assertIsNone(module._parse_only_panel_ids(None, None))
        with self.assertRaises(ValueError):
            module._parse_only_panel_ids("p0202", "p0301")

    def test_workflow_serializes_dynamic_model_inputs(self):
        workflow = module.workflow_for(
            "prompt", "Krea 2 Medium Turbo", "16:9", "low", 123, "test/output"
        )
        encoded = json.dumps(workflow)
        self.assertIn('"class_type": "Krea2ImageNode"', encoded)
        inputs = workflow["1"]["inputs"]
        self.assertEqual(inputs["model"], "Krea 2 Medium Turbo")
        self.assertEqual(inputs["model.aspect_ratio"], "16:9")
        self.assertEqual(inputs["model.creativity"], "low")
        self.assertEqual(workflow["2"]["inputs"]["images"], ["1", 0])

    def test_local_workflow_matches_official_turbo_recipe(self):
        workflow = module.local_workflow_for("prompt", "4:5", 123, "test/output")
        self.assertEqual(workflow["2"]["inputs"]["type"], "krea2")
        self.assertEqual(workflow["6"]["inputs"]["width"], 896)
        self.assertEqual(workflow["6"]["inputs"]["height"], 1152)
        sampler = workflow["7"]["inputs"]
        self.assertEqual(sampler["steps"], 8)
        self.assertEqual(sampler["cfg"], 1.0)
        self.assertEqual(sampler["sampler_name"], "euler")
        self.assertEqual(sampler["scheduler"], "simple")

    def test_local_workflow_exposes_runtime_sampling_and_memory_controls(self):
        workflow = module.local_workflow_for(
            "prompt",
            "1:1",
            123,
            "test/output",
            steps=10,
            cfg=1.2,
            sampler_name="res_multistep",
            scheduler="beta",
            weight_dtype="fp8_e4m3fn_fast",
            clip_device="cpu",
        )
        self.assertEqual(workflow["1"]["inputs"]["weight_dtype"], "fp8_e4m3fn_fast")
        self.assertEqual(workflow["2"]["inputs"]["device"], "cpu")
        sampler = workflow["7"]["inputs"]
        self.assertEqual(sampler["steps"], 10)
        self.assertEqual(sampler["cfg"], 1.2)
        self.assertEqual(sampler["sampler_name"], "res_multistep")
        self.assertEqual(sampler["scheduler"], "beta")

    def test_local_workflow_supports_img2img_init(self):
        workflow = module.local_workflow_for(
            "prompt",
            "16:9",
            123,
            "test/output",
            init_image="sd_comic_ext/test/anchor.png",
            denoise=0.57,
        )
        self.assertEqual(workflow["6"]["class_type"], "LoadImage")
        self.assertEqual(workflow["10"]["class_type"], "ImageScale")
        self.assertEqual(workflow["10"]["inputs"]["width"], 1344)
        self.assertEqual(workflow["10"]["inputs"]["height"], 768)
        self.assertEqual(workflow["11"]["class_type"], "VAEEncode")
        self.assertEqual(workflow["7"]["inputs"]["latent_image"], ["11", 0])
        self.assertEqual(workflow["7"]["inputs"]["denoise"], 0.57)

    def test_local_workflow_supports_script_wide_latent_hires(self):
        workflow = module.local_workflow_for(
            "prompt",
            "4:3",
            123,
            "test/output",
            latent_hires={"enabled": True, "scale": 1.5, "denoise": 0.50},
        )
        self.assertEqual(workflow["12"]["class_type"], "LatentUpscaleBy")
        self.assertEqual(workflow["12"]["inputs"]["scale_by"], 1.5)
        self.assertEqual(workflow["13"]["class_type"], "KSampler")
        self.assertEqual(workflow["13"]["inputs"]["latent_image"], ["12", 0])
        self.assertEqual(workflow["13"]["inputs"]["denoise"], 0.5)
        self.assertEqual(workflow["8"]["inputs"]["samples"], ["13", 0])

    def test_explicit_script_wide_hires_off_disables_it(self):
        script = dict(self.script)
        script["generation"] = {
            **self.script["generation"],
            "latent_hires": False,
        }
        panel = script["pages"][0]["panels"][0]
        panel["hires"] = True
        self.assertFalse(module.resolve_latent_hires(script["generation"]).enabled)
        workflow = module.local_workflow_for(
            "prompt", "16:9", 123, "test/output", latent_hires=False
        )
        self.assertNotIn("12", workflow)
        self.assertEqual(workflow["8"]["inputs"]["samples"], ["7", 0])

    def test_init_from_must_reference_an_earlier_panel(self):
        panel = self.script["pages"][0]["panels"][0]
        panel["init_from"] = "future_panel"
        panel["init_denoise"] = 0.5
        errors = module.validate_script(self.script, Path("test.json"))
        self.assertTrue(any("must reference an earlier panel" in error for error in errors))

    def test_aspect_ratio_uses_nearest_supported_shape(self):
        self.assertEqual(module.closest_aspect_ratio(1600, 900), "16:9")
        self.assertEqual(module.closest_aspect_ratio(800, 1000), "4:5")
        self.assertEqual(module.closest_aspect_ratio(700, 1200), "9:16")

    def test_script_tag_exactly_matches_assembler(self):
        script = {"title": "Pilot Study 01 - The Cold Geometry"}
        self.assertEqual(module.script_tag(script), "Pilot_Study_01___The")

    def test_pause_seconds_cli_defaults_and_parses(self):
        old = sys.argv
        try:
            sys.argv = ["comfy_krea2_comics.py"]
            args = module.parse_args()
            self.assertEqual(args.pause_seconds, 0.0)
            sys.argv = ["comfy_krea2_comics.py", "--pause-seconds", "30"]
            args = module.parse_args()
            self.assertEqual(args.pause_seconds, 30.0)
        finally:
            sys.argv = old


class KreaAspectAndSeedTests(unittest.TestCase):
    def _script(self, layout, panels):
        return {
            "title": "The Fourteenth Shell and the Warm Glass",
            "character": {"activation": "a shellwright"},
            "pages": [{"layout": layout, "panels": panels}],
        }

    def test_iter_panel_specs_honors_supported_panel_aspect_ratio(self):
        splash = self._script("splash", [{
            "id": "p0101",
            "scene": "workshop on a cliff",
            "no_character": True,
            "aspect_ratio": "16:9",
        }])
        t_bottom = self._script("t_bottom", [
            {"id": "p0401", "scene": "diagram", "no_character": True, "aspect_ratio": "4:3"},
            {"id": "p0402", "scene": "stone", "no_character": True, "aspect_ratio": "4:3"},
            {"id": "p0403", "scene": "palm", "no_character": True, "aspect_ratio": "1:1"},
            {"id": "p0404", "scene": "fingertips", "no_character": True, "aspect_ratio": "1:1"},
        ])

        splash_specs = list(module.iter_panel_specs(splash))
        self.assertEqual(splash_specs[0][3], "16:9")
        self.assertNotEqual(
            module.closest_aspect_ratio(
                *self._slot_size("splash", 1, 0)
            ),
            "16:9",
            "splash slot must disagree with the authored 16:9 so this is a real override",
        )

        t_bottom_specs = list(module.iter_panel_specs(t_bottom))
        self.assertEqual([spec[3] for spec in t_bottom_specs], ["4:3", "4:3", "1:1", "1:1"])
        self.assertEqual(
            module.closest_aspect_ratio(*self._slot_size("t_bottom", 4, 3)),
            "16:9",
            "t_bottom last slot must disagree with the authored 1:1 so this is a real override",
        )

    def test_iter_panel_specs_falls_back_to_page_slot_when_aspect_ratio_absent(self):
        script = self._script("splash", [{
            "id": "p0101",
            "scene": "workshop on a cliff",
            "no_character": True,
        }])
        spec = list(module.iter_panel_specs(script))[0]
        slot_w, slot_h = self._slot_size("splash", 1, 0)
        self.assertEqual(spec[3], module.closest_aspect_ratio(slot_w, slot_h))

    def test_iter_panel_specs_rejects_unsupported_aspect_ratio(self):
        script = self._script("splash", [{
            "id": "p0101",
            "scene": "workshop on a cliff",
            "no_character": True,
            "aspect_ratio": "21:9",
        }])
        with self.assertRaises(ValueError) as raised:
            list(module.iter_panel_specs(script))
        self.assertIn("unsupported aspect_ratio", str(raised.exception))

    def test_scene_tag_owns_continuity_seed_over_explicit_panel_seeds(self):
        script = {"title": "The Fourteenth Shell and the Warm Glass"}
        first = {
            "id": "p0201",
            "scene_tag": "recipe_inventory",
            "seed": 1927616435,
        }
        second = {
            "id": "p0202",
            "scene_tag": "recipe_inventory",
            "seed": 1181837153,
        }
        third = {
            "id": "p0301",
            "scene_tag": "recipe_preparation",
            "seed": 1333760130,
        }
        shared = module.stable_seed(script, first, 1)
        self.assertEqual(shared, module.stable_seed(script, second, 1))
        self.assertNotEqual(shared, first["seed"])
        self.assertNotEqual(shared, second["seed"])
        self.assertNotEqual(shared, module.stable_seed(script, third, 2))

    def test_explicit_panel_seed_used_only_without_scene_tag(self):
        script = {"title": "The Fourteenth Shell and the Warm Glass"}
        explicit = {"id": "p9901", "seed": 4242}
        untitled = {"id": "p9902"}
        self.assertEqual(module.stable_seed(script, explicit, 0), 4242)
        page_seed = module.stable_seed(script, untitled, 0)
        self.assertNotEqual(page_seed, 4242)
        self.assertEqual(page_seed, module.stable_seed(script, {"id": "p9903"}, 0))
        self.assertNotEqual(page_seed, module.stable_seed(script, untitled, 1))

    def _slot_size(self, layout, panel_count, panel_index):
        from comic import assembler

        usable_w = assembler.SCRIPT_PAGE_WIDTH - assembler.SCRIPT_PAGE_MARGIN * 2
        slots, _ = assembler.compute_layout(
            layout, usable_w, assembler.SCRIPT_PANEL_GAP, panel_count
        )
        _, _, slot_w, slot_h = slots[panel_index]
        return slot_w, slot_h


if __name__ == "__main__":
    unittest.main()
