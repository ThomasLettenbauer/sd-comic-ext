from __future__ import annotations

import copy
import json
import tempfile
import unittest
from unittest import mock
from pathlib import Path

from PIL import Image, PngImagePlugin

from comic.reshoot import (
    ConfigValidationError,
    ReshootConfigError,
    RevisionConflictError,
    effective_prompt,
    initialize_config,
    load_config,
    save_panel_updates,
    run_candidate_generation,
    validate_config,
)


class ReshootConfigTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.script_dir = self.root / "scripts"
        self.panel_dir = self.root / "panels"
        self.fixed_dir = self.root / "fixed"
        self.script_dir.mkdir()
        self.panel_dir.mkdir()
        self.fixed_dir.mkdir()

        self.prompts = {
            "p0101": "original first\n\nwith an intentional blank line",
            "p0201": "original second",
        }
        script = {
            "title": "Disposable Comic",
            "characters": {
                "aenar": {"activation": "adult crowned king"},
            },
            "pages": [
                {
                    "layout": "splash",
                    "_comment": "opening",
                    "panels": [
                        {
                            "id": "p0101",
                            "scene": "Aenar stands above the basin.",
                            "shot": "wide",
                            "character": "aenar",
                            "caption": "A caption.",
                            "animation": {"prompt": "Begin on the still."},
                        }
                    ],
                },
                {
                    "layout": "splash",
                    "panels": [
                        {
                            "id": "p0201",
                            "scene": "An empty room.",
                            "shot": "close",
                            "no_character": True,
                            "animation": {"prompt": "Hold the empty room."},
                        }
                    ],
                },
            ],
        }
        self.script_path = self.script_dir / "disposable.json"
        self.script_path.write_text(
            json.dumps(script, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        records = []
        for page, panel_id in enumerate(self.prompts, 1):
            image_path = self.panel_dir / f"Disposable_{panel_id}.png"
            graph = {
                "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "model.safetensors"}},
                "4": {
                    "class_type": "CLIPTextEncode",
                    "inputs": {"text": self.prompts[panel_id]},
                },
                "6": {
                    "class_type": "EmptyLatentImage",
                    "inputs": {"width": 16, "height": 16, "batch_size": 1},
                },
                "7": {
                    "class_type": "KSampler",
                    "inputs": {
                        "seed": 12 + page,
                        "steps": 8,
                        "cfg": 1.0,
                        "sampler_name": "euler",
                        "scheduler": "simple",
                        "denoise": 1.0,
                    },
                },
            }
            image = Image.new("RGB", (16, 16), (20 * page, 30, 40))
            metadata = PngImagePlugin.PngInfo()
            metadata.add_text("prompt", json.dumps(graph, ensure_ascii=False))
            image.save(image_path, pnginfo=metadata)
            records.append(
                {
                    "script": self.script_path.name,
                    "page": page,
                    "panel_index": 1,
                    "panel_id": panel_id,
                    "aspect_ratio": "16:9",
                    "prompt": self.prompts[panel_id],
                    "output": str(image_path),
                    "seed": 12 + page,
                    "latent_hires": {"enabled": True, "scale": 1.5, "denoise": 0.5},
                }
            )
        (self.panel_dir / "prompts.json").write_text(
            json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        self.config_path = (
            self.root / "_local" / "reshoots" / self.script_path.stem / "reshoot.json"
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def initialize(self):
        return initialize_config(
            self.root,
            self.script_path,
            self.panel_dir,
            self.fixed_dir,
            self.config_path,
        )

    def test_initialization_snapshots_every_source_and_keeps_exact_prompt_bytes(self):
        config = self.initialize()
        self.assertEqual(set(config["panels"]), set(self.prompts))
        self.assertEqual(
            config["source"]["script_snapshot"]["title"], "Disposable Comic"
        )
        self.assertEqual(
            config["source"]["prompt_manifest_snapshot"][0]["prompt"],
            self.prompts["p0101"],
        )
        panel = config["panels"]["p0101"]
        self.assertEqual(panel["source"]["original_prompt"], self.prompts["p0101"])
        self.assertEqual(panel["source"]["embedded_prompt"], self.prompts["p0101"])
        self.assertEqual(panel["source"]["workflow"]["4"]["inputs"]["text"], self.prompts["p0101"])
        self.assertEqual(effective_prompt(panel), self.prompts["p0101"])
        self.assertEqual(validate_config(config), [])
        self.assertEqual(validate_config(config, check_sources=True), [])

    def test_partial_updates_preserve_untouched_panel_and_full_override_exactly(self):
        config = self.initialize()
        untouched_before = copy.deepcopy(config["panels"]["p0201"])
        override = "FULL OVERRIDE\n\nwith trailing newline\n"
        before_source_bytes = {
            panel_id: Path(panel["source"]["image_path"]).read_bytes()
            for panel_id, panel in config["panels"].items()
        }
        saved = save_panel_updates(
            self.config_path,
            {
                "p0101": {
                    "prompt_text": override,
                    "issues": [{"category": "framing", "observation": "too wide"}],
                    "selected_for_reshoot": True,
                    "status": "reshoot",
                }
            },
            {"p0101": 0},
            actor="qa",
        )
        self.assertEqual(effective_prompt(saved["panels"]["p0101"]), override)
        self.assertEqual(saved["panels"]["p0201"], untouched_before)
        self.assertEqual(saved["panels"]["p0101"]["source"]["original_prompt"], self.prompts["p0101"])
        self.assertEqual(saved["panels"]["p0101"]["revision"], 1)
        self.assertEqual(saved["revision"], 1)
        for panel_id, panel in saved["panels"].items():
            self.assertEqual(Path(panel["source"]["image_path"]).read_bytes(), before_source_bytes[panel_id])

    def test_disjoint_concurrent_edits_merge_but_stale_same_panel_conflicts(self):
        self.initialize()
        first = save_panel_updates(
            self.config_path, {"p0101": {"user_notes": "one"}}, {"p0101": 0}
        )
        second = save_panel_updates(
            self.config_path, {"p0201": {"user_notes": "two"}}, {"p0201": 0}
        )
        self.assertEqual(second["panels"]["p0101"]["review"]["user_notes"], "one")
        self.assertEqual(second["panels"]["p0201"]["review"]["user_notes"], "two")
        with self.assertRaises(RevisionConflictError):
            save_panel_updates(
                self.config_path, {"p0101": {"qa_notes": "stale"}}, {"p0101": 0}
            )
        self.assertEqual(load_config(self.config_path)["revision"], 2)

    def test_review_revision_is_invalidated_and_only_llm_can_certify_nonempty_prompt(self):
        self.initialize()
        reviewed = save_panel_updates(
            self.config_path,
            {"p0101": {"prompt_text": "Reviewed prompt", "llm_notes": "checked", "mark_prompt_reviewed": True}},
            {"p0101": 0},
            actor="llm",
        )
        override = reviewed["panels"]["p0101"]["prompt_override"]
        self.assertEqual(override["reviewed_revision"], override["revision"])
        with self.assertRaises(ReshootConfigError):
            save_panel_updates(
                self.config_path,
                {"p0101": {"mark_prompt_reviewed": True}},
                {"p0101": 1},
            )
        # The failed operation did not change the saved revision.
        current = load_config(self.config_path)
        self.assertEqual(current["panels"]["p0101"]["prompt_override"]["reviewed_revision"], 1)
        edited = save_panel_updates(
            self.config_path,
            {"p0101": {"user_notes": "human edit"}},
            {"p0101": 1},
        )
        self.assertIsNone(edited["panels"]["p0101"]["prompt_override"]["reviewed_revision"])
        with self.assertRaises(ReshootConfigError):
            save_panel_updates(
                self.config_path,
                {"p0201": {"prompt_text": "", "mark_prompt_reviewed": True}},
                {"p0201": 0},
                actor="llm",
            )

    def test_bad_write_path_and_unknown_id_do_not_touch_sources_or_config(self):
        source_before = (self.panel_dir / "Disposable_p0101.png").read_bytes()
        outside = self.root / "bad.json"
        with self.assertRaises(ReshootConfigError):
            initialize_config(
                self.root,
                self.script_path,
                self.panel_dir,
                self.fixed_dir,
                outside,
            )
        self.assertFalse(outside.exists())
        self.initialize()
        config_before = self.config_path.read_bytes()
        with self.assertRaises(ReshootConfigError):
            save_panel_updates(
                self.config_path, {"missing": {"user_notes": "x"}}, {"missing": 0}
            )
        self.assertEqual(self.config_path.read_bytes(), config_before)
        self.assertEqual((self.panel_dir / "Disposable_p0101.png").read_bytes(), source_before)

    def test_manifest_image_reparse_is_rejected_before_resolution(self):
        from comic import reshoot as backend

        original = backend._is_reparse_point

        def flagged(path):
            return path.name == "Disposable_p0101.png" or original(path)

        with mock.patch.object(backend, "_is_reparse_point", side_effect=flagged):
            with self.assertRaisesRegex(ReshootConfigError, "symlink/reparse"):
                self.initialize()
        self.assertFalse(self.config_path.exists())


    def test_source_drift_is_reported_without_rewriting_the_snapshot(self):
        config = self.initialize()
        image_path = Path(config["panels"]["p0101"]["source"]["image_path"])
        original = image_path.read_bytes()
        image_path.write_bytes(original + b"drift")
        try:
            errors = validate_config(load_config(self.config_path), check_sources=True)
            self.assertTrue(any("source image hash" in error for error in errors))
            self.assertEqual(
                load_config(self.config_path)["panels"]["p0101"]["source"]["image_sha256"],
                config["panels"]["p0101"]["source"]["image_sha256"],
            )
        finally:
            image_path.write_bytes(original)


if __name__ == "__main__":
    unittest.main()

class _FakeReshootComfy:
    def __init__(self) -> None:
        self.queued: list[dict] = []
        self.download_count = 0

    def queue(self, workflow):
        self.queued.append(copy.deepcopy(workflow))
        return f"job-{len(self.queued)}"

    def history(self, prompt_id):
        return {
            "status": {"status_str": "success"},
            "outputs": {
                "9": {
                    "images": [
                        {"filename": "generated.png", "subfolder": "", "type": "output"}
                    ]
                }
            },
        }

    def download_image(self, media, destination):
        self.download_count += 1
        destination.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (16, 16), (1, 2, 3)).save(destination)


class ReshootGenerationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.fixture = ReshootConfigTests(
            "test_initialization_snapshots_every_source_and_keeps_exact_prompt_bytes"
        )
        self.fixture.setUp()
        self.config_path = self.fixture.config_path
        self.fixture.initialize()
        raw = json.loads(self.config_path.read_text(encoding="utf-8"))
        # The initialization fixture intentionally has a compact graph. Add
        # the same SaveImage endpoint used by the real Krea graph in-memory.
        workflow = raw["panels"]["p0101"]["source"]["workflow"]
        workflow["9"] = {
            "class_type": "SaveImage",
            "inputs": {"filename_prefix": "original", "images": ["8", 0]},
        }
        from comic import reshoot as backend
        raw["panels"]["p0101"]["source"]["workflow_sha256"] = backend._json_hash(workflow)
        self.config_path.write_text(
            json.dumps(raw, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        save_panel_updates(
            self.config_path,
            {
                "p0101": {
                    "prompt_text": "Exact candidate\n\nwith final newline\n",
                    "selected_for_reshoot": True,
                    "status": "reshoot",
                }
            },
            {"p0101": 0},
            actor="qa",
        )
        save_panel_updates(
            self.config_path,
            {"p0101": {"mark_prompt_reviewed": True}},
            {"p0101": 1},
            actor="llm",
        )

    def tearDown(self) -> None:
        self.fixture.tearDown()

    def test_selected_candidate_is_isolated_exact_and_idempotent(self):
        before_source = (self.fixture.panel_dir / "Disposable_p0101.png").read_bytes()
        untouched_before = copy.deepcopy(
            load_config(self.config_path)["panels"]["p0201"]
        )
        client = _FakeReshootComfy()
        first = run_candidate_generation(
            self.config_path,
            round_id="round-001",
            client=client,
            panel_ids=["p0101"],
            poll_seconds=0,
            job_timeout=1,
            check_sources=False,
        )
        second = run_candidate_generation(
            self.config_path,
            round_id="round-001",
            client=client,
            panel_ids=["p0101"],
            poll_seconds=0,
            job_timeout=1,
            check_sources=False,
        )
        saved = load_config(self.config_path)
        candidate = saved["panels"]["p0101"]["candidates"][0]
        queued = client.queued[0]
        queued_prompt = next(
            node["inputs"]["text"]
            for node in queued.values()
            if node.get("class_type") == "CLIPTextEncode"
        )
        queued_prefix = next(
            node["inputs"]["filename_prefix"]
            for node in queued.values()
            if node.get("class_type") == "SaveImage"
        )
        self.assertEqual(first["completed"], 1)
        self.assertEqual(second["skipped"], 1)
        self.assertEqual(len(client.queued), 1)
        self.assertEqual(client.download_count, 1)
        self.assertEqual(queued_prompt, "Exact candidate\n\nwith final newline\n")
        self.assertTrue(queued_prefix.startswith("sd-comic-reshoots/round-001/p0101/"))
        self.assertEqual(candidate["status"], "ready")
        self.assertFalse(candidate["eligible"])
        self.assertTrue(Path(candidate["image_path"]).is_file())
        self.assertEqual(saved["panels"]["p0201"], untouched_before)
        self.assertEqual(
            (self.fixture.panel_dir / "Disposable_p0101.png").read_bytes(),
            before_source,
        )

    def test_dry_run_plans_only_selected_panels_and_writes_nothing(self):
        client = _FakeReshootComfy()
        before = self.config_path.read_bytes()
        summary = run_candidate_generation(
            self.config_path,
            round_id="round-preflight",
            client=client,
            dry_run=True,
            check_sources=False,
        )
        self.assertEqual(summary["planned"], 1)
        self.assertEqual(summary["selected_panel_ids"], ["p0101"])
        self.assertEqual(client.queued, [])
        self.assertEqual(self.config_path.read_bytes(), before)
        round_root = (
            self.fixture.root
            / "_local"
            / "reshoots"
            / "disposable"
            / "rounds"
            / "round-preflight"
        )
        self.assertFalse(round_root.exists())


    def test_interrupted_known_job_resumes_without_requeue(self):
        from comic import reshoot as backend

        config = load_config(self.config_path)
        round_root = (
            self.fixture.root
            / "_local"
            / "reshoots"
            / "disposable"
            / "rounds"
            / "round-resume"
        )
        attempt_dir = round_root / "candidates" / "p0101" / "attempt-001"
        attempt_dir.mkdir(parents=True)
        request = backend._candidate_request_for_panel(
            config, "p0101", round_root, attempt_dir
        )
        (attempt_dir / "request.json").write_text(
            json.dumps(request, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        (attempt_dir / "job.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "comic_id": "disposable",
                    "panel_id": "p0101",
                    "candidate_id": request["candidate_id"],
                    "attempt": "attempt-001",
                    "fingerprint": request["fingerprint"],
                    "request_path": str((attempt_dir / "request.json").resolve()),
                    "image_path": request["image_path"],
                    "prompt_id": "known-job",
                    "state": "waiting",
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        client = _FakeReshootComfy()
        summary = run_candidate_generation(
            self.config_path,
            round_id="round-resume",
            panel_ids=["p0101"],
            client=client,
            poll_seconds=0,
            job_timeout=1,
            check_sources=False,
        )
        saved = load_config(self.config_path)
        self.assertEqual(summary["completed"], 1)
        self.assertEqual(client.queued, [])
        self.assertEqual(client.download_count, 1)
        self.assertEqual(len(saved["panels"]["p0101"]["candidates"]), 1)
        self.assertEqual(
            saved["panels"]["p0101"]["candidates"][0]["prompt_id"], "known-job"
        )
