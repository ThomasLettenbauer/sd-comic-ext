import json
import sys
import tempfile
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
from comic import comic_engine as engine
from comic import cast_editor as editor
from comic.regional import attach, compose


class RegionalTests(unittest.TestCase):
    def setUp(self):
        self.raw = editor.demo()
        self.data = json.loads(self.raw)
        self.pair, self.solo = editor.panels(self.data).values()
        self.cast = self.data["comic_cast"]
        self.inputs = editor.values(self.data, "p0101")

    def test_roundtrip(self):
        self.inputs[13] = "blue blouse"
        raw, prompt = editor.apply(self.raw, "p0101", self.inputs, "Lounge")
        data = json.loads(raw)
        self.assertEqual(editor.values(data, "p0101"), self.inputs)
        self.assertIn("blue blouse", prompt)
        self.assertNotIn("red floral", prompt)
        self.assertEqual(data["cast_templates"]["Lounge"]["percent"], 60)
        self.assertIn("RP Attention", engine.preview_script(data))

    def test_solo(self):
        prompt = compose(self.cast, self.solo, "photograph")
        self.assertNotIn("BREAK", prompt)
        self.assertNotIn("green blouse", prompt)
        attach(None, prompt)

    def test_legacy(self):
        c = dict(activation="person")
        self.assertEqual(engine.resolve_panel_character({"character": c}, {}), c)
        self.assertEqual(engine.build_panel_prompt(c, {"scene": "home"}, ""), "person, home")

    def test_invalid(self):
        self.inputs[15] = "A"
        with self.assertRaises(ValueError):
            editor.apply(self.raw, "p0101", self.inputs)

    def test_lora(self):
        self.inputs[3] = "<lora:abc:0.8>"
        with self.assertRaises(ValueError):
            editor.apply(self.raw, "p0101", self.inputs)
        self.inputs[9] = "Latent"
        _, prompt = editor.apply(self.raw, "p0101", self.inputs)
        self.assertIn("<lora:abc:0.8>", prompt.split("BREAK")[1])

    def test_generation(self):
        rp = NS(title=lambda: "Regional Prompter", args_from=3, args_to=23)
        runner = NS(inputs=[None]*24, alwayson_scripts=[rp])
        calls = []
        def process(p):
            calls.append(p)
            return NS(images=[object()])
        modules = NS(shared=NS(sd_model=None, state=NS(interrupted=False)),
                     scripts=NS(scripts_txt2img=runner, scripts_img2img=runner),
                     processing=NS(StableDiffusionProcessingTxt2Img=NS,
                                   StableDiffusionProcessingImg2Img=NS, process_images=process))
        with tempfile.TemporaryDirectory() as out, patch.dict(sys.modules, modules=modules), \
                patch.object(engine.gen_engine, "_save_images", return_value=["test.png"]), \
                patch.object(engine.gen_engine, "_mirror_to_default_output"), \
                patch.object(engine.gen_engine, "torch_gc"):
            result = engine.run_comic_script(self.data, out, cooldown=0)
            self.assertEqual(result["generated"], 2)
            self.assertEqual(calls[0].prompt.count("BREAK"), 2)
            self.assertEqual(calls[0].script_args[9:15], ["3,2", "0.2", False, True, False, "Attention"])
            self.assertFalse(hasattr(calls[1], "scripts"))
            prompt = compose(self.cast, self.pair, "photo")
            engine.gen_engine.generate_img2img(object(), prompt, output_dir=out)
            self.assertEqual(calls[-1].script_args[9], "3,2")
            runner.alwayson_scripts.clear()
            with self.assertRaises(RuntimeError):
                attach(NS(), prompt)

    def test_ui_events(self):
        events = {}
        class Widget:
            def __init__(self, *args, **kw):
                self.label = kw.get("label", args[0] if args else None)
            def __enter__(self):
                return self
            def __exit__(self, *exc):
                pass
            def click(self, fn, inputs, outputs):
                events[self.label] = fn, outputs
            input = click
            def change(self, *args):
                pass
        gr = NS(**{k: Widget for k in "Accordion Row Column Textbox HTML Markdown Button Dropdown Slider Radio".split()},
                update=dict, Error=ValueError)
        def run(label, *args):
            fn, outputs = events[label]
            result = fn(*args)
            self.assertEqual(len(result), len(outputs))
            return result
        with patch.dict(sys.modules, gradio=gr):
            editor.build(Widget())
            raw, _, _, _, _, *inputs = run("Beispiel starten", "")
            swap = run("Seiten tauschen", 60, *inputs[11:])
            self.assertEqual((swap[0], swap[-1]), ("B", 40))
            raw, _, _, _ = run("Panel ins JSON übernehmen", raw, "p0101", "test", *inputs)
            run("Vorlage laden", raw, "p0102", "test")
            run("Besetzung vom vorigen Panel", raw, "p0102")
            run("Panel", raw, "p0102")
            run("1.0-Zuordnung wiederherstellen", raw, "p0101")
