import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
from comic import photo_story as ps, story_regions as rp


class StoryRegions(unittest.TestCase):
    def setUp(self):
        self.layouts = {"two_row": 2}
        self.data = {"title": "Test", "pages": [{"layout": "two_row", "panels": [
            {"scene": "living room", "id": "p0101", "shot": "full_body"},
            {"scene": "door", "id": "p0102"}]}]}
        values = ps.story_values(self.data, 0)
        values[-32:-28] = ["white hair", "red", "dark hair", "green"]
        values[-28:-21] = ["A | B", "seated", "", "standing", "blue", 60, "Attention"]
        values[-21] = "B"
        ps.sync_story(self.data, 0, values, self.layouts)
        self.gen = self.data["generation"]
        self.pair, self.solo = self.data["pages"][0]["panels"]
        self.runner = NS(inputs=[None]*26, alwayson_scripts=[
            NS(title=lambda: "Regional Prompter", args_from=1, args_to=21),
            NS(title=lambda: "ADetailer", args_from=21, args_to=26)])
        self.modules = NS(scripts=NS(scripts_txt2img=self.runner))
        ctx = patch.dict(sys.modules, modules=self.modules)
        ctx.start()
        self.addCleanup(ctx.stop)

    def test_order(self):
        common, left, right = ps.prompt(self.gen, self.pair).split("\nBREAK\n")
        self.assertIn("living room", common)
        self.assertEqual(left, "seated, white hair, red")
        self.assertEqual(right, "standing, dark hair, blue")
        self.pair["cast_order"] = "B | A"
        self.assertEqual(ps.prompt(self.gen, self.pair).split("\nBREAK\n"), [common, right, left])

    def test_solo_and_free(self):
        self.assertTrue(ps.prompt(self.gen, self.solo).endswith("dark hair, green"))
        self.solo["cast_order"] = "Frei"
        self.assertEqual(ps.prompt(self.gen, self.solo), ps.prompt({}, {"scene": "door"}))
        p = NS()
        rp.configure(p, self.solo, False)
        self.assertFalse(hasattr(p, "scripts"))

    def test_recall_and_new(self):
        v = ps.story_values(self.data, 0)
        ps.sync_story(self.data, 1, v, self.layouts, new=True)
        self.assertEqual(ps.story_values(self.data, 1)[-32:], v[-32:-28]+list(rp.DEFAULT)*4)
        with tempfile.TemporaryDirectory() as tmp, patch.object(ps, "LAST_RUN", Path(tmp)/"last.json"):
            ps.remember(self.data, 0, "")
            data, page, _ = ps.recall()
            self.assertEqual(ps.story_values(data, page), v)

    def test_both_extensions(self):
        p = NS()
        rp.configure(p, self.pair, True)
        self.assertEqual(p.script_args[7:13], ("3,2", "0.2", False, True, False, "Attention"))
        self.assertTrue(p.script_args[21])
        q = NS()
        rp.configure(q, self.solo, True)
        self.assertFalse(q.script_args[1])
        self.assertTrue(q.script_args[21])

    def test_sampler_setup_preserves_story_settings(self):
        self.runner.inputs.extend(NS(value=v) for v in (20, "Euler a", "Automatic"))
        self.runner.alwayson_scripts.append(NS(title=lambda: "Sampler", args_from=26, args_to=29))

        class Processing:
            @property
            def script_args(self):
                return self.args

            @script_args.setter
            def script_args(self, args):
                self.args = args
                # A1111 calls ScriptSampler.setup when script_args is assigned.
                self.steps, self.sampler_name, self.scheduler = args[26:29]

        for panel, ad in ((self.pair, False), (self.pair, True), (self.solo, True)):
            with self.subTest(order=panel["cast_order"], ad=ad):
                p = Processing()
                expected = (8, "DPM++ SDE", "Karras")
                p.steps, p.sampler_name, p.scheduler = expected
                rp.configure(p, panel, ad)
                self.assertEqual((p.steps, p.sampler_name, p.scheduler), expected)
                self.assertEqual(p.script_args[26:29], expected)

    def test_missing(self):
        self.runner.alwayson_scripts.pop(0)
        with self.assertRaisesRegex(ValueError, "Regional Prompter fehlt"):
            rp.configure(NS(), self.pair, False)
        rp.configure(NS(), self.solo, False)

    def test_lora(self):
        self.gen["actor_a"] = "<lora:actor:1>"
        with self.assertRaises(ValueError):
            ps.prompt(self.gen, self.pair)
        self.pair.update(rp_mode="Latent", left_percent=40)
        self.assertIn("<lora:actor:1>", ps.prompt(self.gen, self.pair))
        p = NS()
        rp.configure(p, self.pair, False)
        self.assertEqual((p.script_args[7], p.script_args[12]), ("2,3", "Latent"))

    def test_renderer(self):
        self.gen.update(steps=8, sampler="DPM++ SDE", scheduler="Karras", cfg=2.0)
        calls = []
        def process(p):
            calls.append(p)
            p.extra_generation_params = {"RP Active": True}
            return NS(images=[object()], info="")
        self.modules.shared = NS(sd_model=None, state=NS(interrupted=False))
        self.modules.processing = NS(StableDiffusionProcessingTxt2Img=lambda **kw: NS(close=lambda: None, **kw),
                                     process_images=process)
        with tempfile.TemporaryDirectory() as tmp, patch.object(ps, "folder", return_value=tmp), \
             patch.object(ps.generation_engine, "_save_images", return_value=["ok"]):
            ps.render(self.data, self.pair, 123)
            ps.render(self.data, self.solo, 456)
        self.assertEqual(calls[0].prompt.count("BREAK"), 2)
        self.assertTrue(calls[0].script_args[1])
        self.assertNotIn("BREAK", calls[1].prompt)
        self.assertFalse(hasattr(calls[1], "scripts"))

    def test_ui_roundtrip(self):
        events = {}
        class Widget:
            def __init__(self, *args, **kw):
                self.name = kw.get("label") or (args[0] if args else "")
            def __enter__(self):
                return self
            def __exit__(self, *args):
                pass
            def click(self, fn, inputs=None, outputs=None, **kw):
                events[str(self.name)] = (fn, inputs, outputs)
                return self
            change = click
            def then(self, *args, **kwargs):
                pass
        gr = NS(**{k: Widget for k in "Row Column Accordion Textbox Button Dropdown State Slider Checkbox Markdown HTML Number Image Gallery Radio".split()}, update=dict)
        self.modules.shared = NS(cmd_opts=NS(no_gradio_queue=True))
        with patch.dict(sys.modules, gradio=gr), patch.object(ps, "options", return_value=("model", ["Euler a"], ["Automatic"], [])), patch.object(ps, "preview", return_value=None):
            wire = ps.build(self.layouts, ["medium", "full_body"])
            wire(Widget(), None, None)
            load, inputs, outputs = events["Aus Comic laden"]
            values = ps.story_values(self.data, 0)
            self.assertEqual(len(inputs), len(values)+3)
            result = load(json.dumps(self.data), 0, *values, "")
            self.assertEqual(len(result), len(outputs))
            self.assertEqual(result[3:3+len(values)], values)
            self.assertEqual(result[-3].count("BREAK"), 2)
            self.assertEqual(events["Seiten tauschen"][0]("A | B", 60), ("B | A", 40))
