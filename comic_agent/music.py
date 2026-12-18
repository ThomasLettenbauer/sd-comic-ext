"""Script-aligned procedural music. No network or third-party synthesizer needed."""
from __future__ import annotations

from array import array
import json
import hashlib
import math
from pathlib import Path
import sys
import wave

from .schemas import AdapterResult


def number(value, label, minimum=0, maximum=600, *, positive=False):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or not minimum <= value <= maximum
            or (positive and value == 0)):
        raise ValueError(f"{label} must be finite and between {minimum} and {maximum}" )
    return float(value)


def compile_score(script, config):
    """Resolve panel anchors against playback durations; validate before rendering."""
    music = script.get("music")
    if not isinstance(music, dict) or not isinstance(music.get("cues"), list) or not music["cues"]:
        raise ValueError("music.cues must be a nonempty array")
    movie = script.get("movie") or {}
    default = number(movie.get("default_duration_s", 5), "default_duration_s", positive=True)
    panels, cursor = {}, 0.0
    for page in script.get("pages", []):
        for panel in page.get("panels", []):
            animation = panel.get("animation") or {}
            duration = number(animation.get("duration_s", default), "duration_s", positive=True)
            duration *= number(animation.get("duration_scale", 1), "duration_scale", maximum=100, positive=True)
            panel_id = panel.get("id")
            if panel_id in panels:
                raise ValueError(f"duplicate panel id: {panel_id}")
            panels[panel_id] = (cursor, duration)
            cursor += duration
    cues, ids = [], set()
    for index, authored in enumerate(music["cues"]):
        if not isinstance(authored, dict):
            raise ValueError("each music cue must be an object")
        cue = {**config, **authored}
        cue_id = authored.get("id", f"cue-{index + 1:03d}")
        if not isinstance(cue_id, str) or not cue_id.strip() or cue_id in ids:
            raise ValueError("music cue ids must be unique nonempty strings")
        ids.add(cue_id)
        panel_id = authored.get("panel_id")
        if panel_id is not None and panel_id not in panels:
            raise ValueError(f"unknown music panel_id: {panel_id}")
        if panel_id is not None and "start_s" in authored:
            raise ValueError("use panel_id or start_s, not both")
        anchor, span = panels[panel_id] if panel_id is not None else (0, cursor or default)
        start = anchor + number(authored.get("offset_s", 0), "offset_s") if panel_id is not None else number(authored.get("start_s", 0), "start_s")
        if panel_id is None and "offset_s" in authored:
            raise ValueError("offset_s requires panel_id")
        duration = number(authored.get("duration_s", span), "cue duration_s", positive=True)
        notes = cue.get("notes", [48, 55, 60, 63])
        if not isinstance(notes, list) or not 1 <= len(notes) <= 128 or any(
            isinstance(note, bool) or not isinstance(note, int) or not 21 <= note <= 108 for note in notes
        ):
            raise ValueError("notes must contain 1..128 MIDI integers in 21..108")
        instrument = cue.get("instrument", "piano")
        if instrument not in {"piano", "pad", "sine"}:
            raise ValueError("instrument must be piano, pad, or sine")
        cues.append({"id": cue_id, "panel_id": panel_id, "start_s": start, "duration_s": duration,
                     "prompt": authored.get("prompt", ""), "notes": notes, "instrument": instrument,
                     "bpm": number(cue.get("bpm", 80), "bpm", 20, 300),
                     "gain": number(cue.get("gain", 0.3), "gain", maximum=1),
                     "fade_in_s": number(cue.get("fade_in_s", 0.05), "fade_in_s"),
                     "fade_out_s": number(cue.get("fade_out_s", 0.25), "fade_out_s")})
    length = max(c["start_s"] + c["duration_s"] for c in cues)
    number(length, "score duration_s", maximum=600, positive=True)
    if len(cues) > 128 or sum(c["duration_s"] for c in cues) > 1800:
        raise ValueError("score exceeds 128 cues or 1800 total cue seconds")
    return {"schema_version": 1, "duration_s": length, "cues": cues}


def write_wav(path, samples, sample_rate):
    pcm = array("h", (round(max(-1, min(1, value)) * 32767) for value in samples))
    if sys.byteorder != "little":
        pcm.byteswap()
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(sample_rate)
        output.writeframes(pcm.tobytes())


class MusicEngine:
    version = "1"

    def execute(self, request, *, staging_dir: Path):
        config = request.get("config", {})
        rate = config.get("sample_rate", 24000)
        if isinstance(rate, bool) or rate not in (8000, 16000, 24000, 44100, 48000):
            raise ValueError("sample_rate must be 8000, 16000, 24000, 44100, or 48000")
        rate = int(rate)
        score = compile_score(request["script"], config)
        staging_dir.mkdir(parents=True, exist_ok=True)
        mix = array("f", [0]) * math.ceil(score["duration_s"] * rate)
        artifacts = []
        for index, cue in enumerate(score["cues"]):
            samples = array("f")
            beat = 60 / cue["bpm"]
            for frame in range(round(cue["duration_s"] * rate)):
                time = frame / rate
                note = cue["notes"][int(time / beat) % len(cue["notes"])]
                phase = 2 * math.pi * (440 * 2 ** ((note - 69) / 12)) * (time % beat)
                signal = math.sin(phase)
                if cue["instrument"] == "piano":
                    signal = (signal + 0.25 * math.sin(2 * phase)) / 1.25 * math.exp(-3 * (time % beat) / beat)
                # Short note envelopes suppress clicks between pitches.
                envelope = min(1, (time % beat) / 0.01, (beat - time % beat) / 0.01)
                if cue["instrument"] == "pad":
                    envelope *= math.sin(math.pi * (time % beat) / beat)
                fade = min(1, time / max(cue["fade_in_s"], 1 / rate),
                           (cue["duration_s"] - time) / max(cue["fade_out_s"], 1 / rate))
                samples.append(signal * envelope * fade * cue["gain"])
            filename = f"cue-{index + 1:03d}.wav"
            write_wav(staging_dir / filename, samples, rate)
            cue["audio_file"] = filename
            cue["audio_sha256"] = hashlib.sha256((staging_dir / filename).read_bytes()).hexdigest()
            artifacts.append({"path": str(staging_dir / filename), "kind": "music_cue", "media_type": "audio/wav"})
            offset = round(cue["start_s"] * rate)
            for frame, sample in enumerate(samples):
                if offset + frame < len(mix):
                    mix[offset + frame] += sample
        peak = max((abs(value) for value in mix), default=0)
        scale = min(1, 0.98 / peak) if peak else 1
        write_wav(staging_dir / "score.wav", (value * scale for value in mix), rate)
        score.update(sample_rate=rate, mix_file="score.wav", mix_gain=scale,
                     mix_sha256=hashlib.sha256((staging_dir / "score.wav").read_bytes()).hexdigest(),
                     input_fingerprint=request.get("input_fingerprint"), renderer="procedural-v1")
        manifest = staging_dir / "cue-sheet.json"
        manifest.write_text(json.dumps(score, indent=2, allow_nan=False), encoding="utf-8")
        artifacts.extend([{"path": str(staging_dir / "score.wav"), "kind": "music_mix", "media_type": "audio/wav"},
                          {"path": str(manifest), "kind": "music_cue_sheet", "media_type": "application/json"}])
        return AdapterResult(status="succeeded", artifacts=artifacts,
                             provenance={"provider": "builtin_procedural", "version": self.version,
                                         "sample_rate": rate, "cue_count": len(score["cues"]),
                                         "prompt_interpretation": False})


def create():
    return MusicEngine()
