"""Focused tests for the standalone reshoot review helper."""
from __future__ import annotations

import copy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from comic import ui_reshoot


def panel(panel_id: str, page: int, index: int, *, prompt: str = "original full prompt") -> dict:
    return {
        "revision": 0,
        "source": {
            "image_path": "",
            "image_sha256": "source-hash",
            "original_prompt": prompt,
            "workflow": {"nodes": [1]},
            "settings": {"seed": 7},
        },
        "intention": {
            "source_page": page,
            "source_panel_index": index,
            "scene": f"scene {panel_id}",
            "shot": "tight insert",
            "first_frame_action": "hands hold the object",
            "characters": {"Aenar": "oxblood robe; iron circlet"},
            "caption": "caption",
            "dialogue": "dialogue",
        },
        "review": {
            "status": "unreviewed",
            "issues": [],
            "qa_notes": "",
            "user_notes": "",
            "llm_notes": "",
            "priority": "",
            "selected_for_reshoot": False,
        },
        "prompt_override": {"text": None, "revision": 0, "reviewed_revision": None},
        "candidates": [],
        "selected_candidate": None,
    }


def config(count: int = 8) -> dict:
    ids = [f"p{index + 1:04d}" for index in range(count)]
    return {
        "schema_version": 1,
        "comic_id": "test-comic",
        "revision": 4,
        "panel_order": ids,
        "panels": {
            panel_id: panel(panel_id, (index // 3) + 1, (index % 3) + 1)
            for index, panel_id in enumerate(ids)
        },
        "assembly": {},
    }


class ReshootUiTests(unittest.TestCase):
    def test_effective_prompt_keeps_full_override_byte_for_byte(self):
        value = "  first line\nsecond line  \n"
        record = panel("p0001", 1, 1)
        record["prompt_override"] = {"text": value, "revision": 2, "reviewed_revision": 2}
        self.assertEqual(ui_reshoot.effective_prompt(record), value)

    def test_order_batch_and_filters_preserve_configured_panel_order(self):
        value = config(13)
        value["panels"]["p0002"]["review"]["status"] = "reshoot"
        value["panels"]["p0005"]["review"]["selected_for_reshoot"] = True
        value["panels"]["p0008"]["prompt_override"] = {
            "text": "reviewed",
            "revision": 3,
            "reviewed_revision": 3,
        }
        value["panels"]["p0010"]["candidates"] = [{"id": "c1", "eligible": True}]
        self.assertEqual(ui_reshoot.batch_ids(value, batch=2), ["p0007", "p0008", "p0009", "p0010", "p0011", "p0012"])
        self.assertEqual(ui_reshoot.filtered_panel_ids(value, "reshoot"), ["p0002", "p0005"])
        self.assertEqual(ui_reshoot.filtered_panel_ids(value, "prompt-reviewed"), ["p0008"])
        self.assertEqual(ui_reshoot.filtered_panel_ids(value, "candidate-ready"), ["p0010"])
        self.assertEqual(ui_reshoot.filtered_panel_ids(value, "all", "2"), ["p0004", "p0005", "p0006"])

    def test_save_sends_only_changed_fields_and_expected_panel_revisions(self):
        value = config(7)
        calls = []

        def save(path, updates, expected, actor=""):
            calls.append((path, copy.deepcopy(updates), copy.deepcopy(expected), actor))
            updated = copy.deepcopy(value)
            updated["revision"] = 5
            updated["panels"]["p0001"]["revision"] = 1
            updated["panels"]["p0001"]["review"]["user_notes"] = "keep this"
            updated["panels"]["p0001"]["review"]["status"] = "reshoot"
            return {"config": updated, "revision": 5, "conflicts": []}

        backend = SimpleNamespace(
            save_panel_updates=save,
            load_config=lambda _path: value,
            validate_config=lambda _config, check_sources=False: [],
        )
        state = ui_reshoot.make_state("review.json", value)
        # The flat event shape matches the seven editable fields for one row.
        untouched = []
        for panel_id in state["visible_ids"][1:]:
            untouched.extend(state["rendered_values"][panel_id][field] for field in ui_reshoot.ROW_FIELDS)
        state = ui_reshoot.capture_drafts(
            state,
            ["edited full prompt", [{"category": "anatomy"}], "keep this", "qa", "high", True, "reshoot"]
            + untouched,
        )
        with patch.object(ui_reshoot, "reshoot_backend", backend):
            saved, message, conflict = ui_reshoot.save_state(state)
        self.assertFalse(conflict)
        self.assertIn("Saved revision 5", message)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][1], {
            "p0001": {
                "prompt_text": "edited full prompt",
                "issues": [{"category": "anatomy"}],
                "user_notes": "keep this",
                "qa_notes": "qa",
                "priority": "high",
                "selected_for_reshoot": True,
                "status": "reshoot",
            }
        })
        self.assertEqual(calls[0][2], {"p0001": 0})
        self.assertEqual(calls[0][3], "ui")
        self.assertFalse(saved["drafts"])

    def test_reload_preserves_local_feedback_while_accepting_external_prompt(self):
        value = config(1)
        state = ui_reshoot.make_state("review.json", value)
        state = ui_reshoot.capture_drafts(
            state,
            ["original full prompt", [], "local feedback", "", "", False, "unreviewed"]
            + [None] * (ui_reshoot.BATCH_SIZE - 1) * len(ui_reshoot.ROW_FIELDS),
        )
        remote = copy.deepcopy(value)
        remote["revision"] = 5
        remote["panels"]["p0001"]["prompt_override"] = {
            "text": "external reviewed full prompt",
            "revision": 1,
            "reviewed_revision": 1,
        }
        backend = SimpleNamespace(load_config=lambda _path: remote)
        with patch.object(ui_reshoot, "reshoot_backend", backend):
            reloaded, message = ui_reshoot.reload_state(state, [])
        self.assertIn("unsaved drafts preserved", message)
        self.assertEqual(
            ui_reshoot.card_data(reloaded["config"], reloaded, "p0001")["prompt_text"],
            "external reviewed full prompt",
        )
        self.assertEqual(reloaded["drafts"]["p0001"]["user_notes"], "local feedback")

    def test_conflict_keeps_local_draft_and_reports_external_revision(self):
        value = config(1)
        state = ui_reshoot.make_state("review.json", value)
        state = ui_reshoot.capture_drafts(
            state,
            ["local prompt", [], "", "", "", False, "unreviewed"]
            + [None] * (ui_reshoot.BATCH_SIZE - 1) * len(ui_reshoot.ROW_FIELDS),
        )
        remote = copy.deepcopy(value)
        remote["revision"] = 6
        remote["panels"]["p0001"]["revision"] = 3
        backend = SimpleNamespace(
            save_panel_updates=lambda *args, **kwargs: {
                "config": remote,
                "revision": 6,
                "conflicts": [{"panel_id": "p0001", "fields": ["prompt_text"]}],
            }
        )
        with patch.object(ui_reshoot, "reshoot_backend", backend):
            result, message, conflict = ui_reshoot.save_state(state)
        self.assertTrue(conflict)
        self.assertIn("p0001", message)
        self.assertEqual(result["drafts"]["p0001"]["prompt_text"], "local prompt")
        self.assertEqual(result["config"]["revision"], 6)

    def test_reload_detects_same_field_remote_change_before_rebasing(self):
        value = config(1)
        state = ui_reshoot.make_state("review.json", value)
        state = ui_reshoot.capture_drafts(
            state,
            ["local prompt", [], "", "", "", False, "unreviewed"],
        )
        remote = copy.deepcopy(value)
        remote["revision"] = 5
        remote["panels"]["p0001"]["revision"] = 1
        remote["panels"]["p0001"]["prompt_override"] = {
            "text": "remote prompt",
            "revision": 1,
            "reviewed_revision": None,
        }
        saves = []
        backend = SimpleNamespace(
            load_config=lambda _path: remote,
            save_panel_updates=lambda *args, **kwargs: saves.append(args),
        )
        with patch.object(ui_reshoot, "reshoot_backend", backend):
            reloaded, message = ui_reshoot.reload_state(state, [])
            blocked, save_message, conflicted = ui_reshoot.save_state(reloaded)
        self.assertIn("conflicts for p0001", message)
        self.assertTrue(conflicted)
        self.assertIn("Resolve and save again", save_message)
        self.assertFalse(saves)
        self.assertEqual(blocked["drafts"]["p0001"]["prompt_text"], "local prompt")
        self.assertEqual(blocked["field_conflicts"]["p0001"], ["prompt_text"])

    def test_build_app_has_six_rows_and_exact_asset_allowlist(self):
        value = config(1)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image = root / "p0001.png"
            image.write_bytes(b"PNG placeholder")
            value["panels"]["p0001"]["source"]["image_path"] = str(image)
            backend = SimpleNamespace(
                load_config=lambda _path: value,
                validate_config=lambda _config, check_sources=False: [],
            )
            with patch.object(ui_reshoot, "reshoot_backend", backend):
                app = ui_reshoot.build_app(root / "review.json")
            self.assertEqual(len(app._reshoot_rows), ui_reshoot.BATCH_SIZE)
            self.assertEqual(app._reshoot_allowed_paths, [str(image.resolve())])
            self.assertEqual(app._reshoot_rows[0].prompt.value, "original full prompt")
            self.assertFalse(app._reshoot_rows[0].candidate_select.interactive)


if __name__ == "__main__":
    unittest.main()
