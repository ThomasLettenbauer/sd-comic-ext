import json
import wave
from array import array

import pytest

from comic_agent import Engine
from comic_agent.music import MusicEngine, compile_score
from comic_agent.production import overview
from comic_agent.schemas import OperationEnvelope, RequestedBy, Target
from .test_production import modular_script, operation, write


def script():
    return {"pages": [{"panels": [
        {"id": "a", "animation": {"duration_s": 0.1, "duration_scale": 2}},
        {"id": "b", "animation": {"duration_s": 0.3}},
    ]}], "music": {"cues": [{"id": "theme", "panel_id": "b", "notes": [60, 64, 67]}]}}


def test_panel_alignment_and_audible_deterministic_mix(tmp_path):
    request = {"script": script(), "config": {"sample_rate": 8000}}
    engine = MusicEngine()
    engine.execute(request, staging_dir=tmp_path / "one")
    engine.execute(request, staging_dir=tmp_path / "two")
    path = tmp_path / "one/score.wav"
    assert path.read_bytes() == (tmp_path / "two/score.wav").read_bytes()
    with wave.open(str(path)) as audio:
        assert audio.getnframes() == 4000
        assert audio.getframerate() == 8000
        samples = array("h", audio.readframes(4000))
    assert not any(samples[:1600])
    assert max(samples[1600:]) > 1000
    cue = json.loads((tmp_path / "one/cue-sheet.json").read_text())["cues"][0]
    assert cue["start_s"] == 0.2 and cue["duration_s"] == 0.3


@pytest.mark.parametrize("update", [
    {"panel_id": "missing"}, {"start_s": 2}, {"duration_s": -1},
    {"duration_s": float("nan")}, {"notes": []}, {"notes": [True]},
    {"bpm": 0}, {"instrument": "unknown"}, {"gain": 2},
])
def test_invalid_cues_rejected_before_audio(tmp_path, update):
    value = script()
    value["music"]["cues"][0].update(update)
    with pytest.raises(ValueError):
        MusicEngine().execute({"script": value}, staging_dir=tmp_path / "render")
    assert not (tmp_path / "render").exists()


def test_overlaps_limited_and_names_cannot_escape(tmp_path):
    value = script()
    value["music"]["cues"] = [
        {"id": "../../outside", "duration_s": 0.5, "gain": 1, "fade_in_s": 0, "fade_out_s": 0},
        {"id": "second", "duration_s": 0.5, "gain": 1, "fade_in_s": 0, "fade_out_s": 0},
    ]
    MusicEngine().execute({"script": value}, staging_dir=tmp_path)
    sheet = json.loads((tmp_path / "cue-sheet.json").read_text())
    assert sheet["cues"][0]["audio_file"] == "cue-001.wav"
    assert sheet["mix_gain"] < 1


def test_duplicate_ids_and_limits():
    value = script()
    value["music"]["cues"] *= 2
    with pytest.raises(ValueError, match="unique"):
        compile_score(value, {})
    value["music"]["cues"] = [{"start_s": 600, "duration_s": 1}]
    with pytest.raises(ValueError, match="score duration"):
        compile_score(value, {})


def test_native_music_review_idempotency_and_staleness(tmp_path):
    source = modular_script(tmp_path, music=True)
    write(tmp_path / "parts/music.json", {"cues": [{"panel_id": "wn001", "duration_s": 0.1}]})
    write(tmp_path / "config/music.json", {"sample_rate": 8000})
    with Engine.open(tmp_path / "project") as engine:
        imported = engine.apply(OperationEnvelope(op="import_legacy_project", target=Target(project_id=engine.project_id), params={"script_path": str(source)}))
        assert imported.status == "succeeded"
        op = operation(engine, "music")
        result = engine.apply(op)
        assert result.status == "needs_human", result
        assert {a["kind"] for a in result.outputs[0]["artifacts"]} == {"music_cue", "music_mix", "music_cue_sheet"}
        assert engine.apply(op) == result
        review = operation(engine, "music", action="review", result_operation_id=str(op.operation_id), verdict="approve")
        assert engine.apply(review).status == "failed"
        review = operation(engine, "music", action="review", result_operation_id=str(op.operation_id), verdict="approve")
        review.requested_by = RequestedBy(kind="human", id="editor")
        assert engine.apply(review).outputs[0]["status"] == "approved"
        shot = overview(engine)["scenes"][0]["shots"][0]
        assert engine.apply(OperationEnvelope(op="rewrite_prompt", target=Target(project_id=engine.project_id, shot_id=shot["id"]), params={"prompt": "New mood"})).status == "succeeded"
        assert next(s for s in overview(engine)["engines"] if s["engine"] == "music")["status"] == "stale"
