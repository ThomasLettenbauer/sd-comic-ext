from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from control_comic import media


def _fake_ffprobe(*args, **kwargs):
    payload = {
        "streams": [
            {
                "codec_type": "video",
                "codec_name": "h264",
                "width": 160,
                "height": 120,
                "pix_fmt": "yuv420p",
                "avg_frame_rate": "24/1",
            },
            {"codec_type": "audio", "codec_name": "aac", "sample_rate": "48000"},
        ],
        "format": {"format_name": "mov,mp4,m4a,3gp,3g2,mj2", "duration": "1.25"},
    }
    return SimpleNamespace(returncode=0, stdout=json.dumps(payload), stderr="")


def test_probe_media_is_mockable_and_does_not_require_ffmpeg(tmp_path: Path, monkeypatch) -> None:
    media_path = tmp_path / "panel.mp4"
    media_path.write_bytes(b"fixture media bytes")
    calls: list[list[str]] = []

    def fake_run(command, **kwargs):
        calls.append(command)
        return _fake_ffprobe()

    monkeypatch.setattr(media.subprocess, "run", fake_run)
    result = media.probe_media(media_path, ffprobe="missing-ffprobe-on-purpose")

    assert result.status == "pass"
    assert result.data["probe"]["video"]["width"] == 160
    assert result.data["probe"]["audio"]["codec_name"] == "aac"
    assert calls and calls[0][0] == "missing-ffprobe-on-purpose"
    assert any(check.check_id == "ffprobe_command" and check.status == "pass" for check in result.checks)


def test_verify_assembly_uses_the_same_mocked_probe(tmp_path: Path, monkeypatch) -> None:
    assembly = tmp_path / "movie.mp4"
    assembly.write_bytes(b"fixture assembly bytes")
    monkeypatch.setattr(media.subprocess, "run", lambda command, **kwargs: _fake_ffprobe())

    result = media.verify_assembly(assembly, ffprobe="not-installed")

    assert result.operation == "verify_assembly"
    assert any(check.check_id == "assembly.video_codec" and check.status == "pass" for check in result.checks)
    assert any(check.check_id == "assembly.audio_codec" and check.status == "pass" for check in result.checks)


def test_probe_missing_media_is_structured_error(tmp_path: Path) -> None:
    result = media.probe_media(tmp_path / "missing.mp4", ffprobe="never-called")

    assert result.status == "error"
    assert result.errors[0].code == "media_missing"
