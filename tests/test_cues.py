import json
import shutil
import subprocess

import pytest

import cues
import store
from conftest import run_cli


def _pack(tmp_path):
    d = tmp_path / "pack" / "analysis" / "V01"
    store.write_json(d / "measure.json", {"video": {"duration_s": 20}, "cuts": [{"t": 2.0}, {"t": 8.0}]})
    store.write_json(d / "motion.json", {"elements": [{"t0": 4.0}, {"t0": 12.0}], "camera_moves": []})
    store.write_json(d / "sound.json", {"sfx": [{"t": 2.05, "class_guess": "riser"}, {"t": 8.1, "class_guess": "riser"},
                                               {"t": 4.02, "class_guess": "click"}, {"t": 15.0, "class_guess": "boom"}]})
    store.write_json(tmp_path / "pack" / "fingerprint.json", {"layers": {"sound": {"metrics": {
        "sfx_per_min": {"median": 9.0}, "sfx_level_vs_voice_db": {"median": -12.0}}}}})
    return tmp_path / "pack"


def test_map_is_measured_from_references(tmp_path):
    m, ev = cues.learn_map(_pack(tmp_path))
    assert m["cut"] == "riser" and m["entrance"] == "click" and m["camera"] == "whoosh"  # camera: default
    assert ev["cut"] == {"riser": 2}


def test_draft_budget_level_and_merge(tmp_path):
    measure = {"video": {"duration_s": 20}, "cuts": [{"t": 1.0}, {"t": 6.0}]}
    motion = {"elements": [{"t0": 1.1}, {"t0": 3.0}, {"t0": 9.0}], "camera_moves": [{"t0": 14.0}]}
    doc = cues.draft(measure, motion, _pack(tmp_path))
    assert doc["events_seen"] == 6 and doc["level_db"] == -15.0          # -12 is clamped into the band
    assert len(doc["cues"]) == 3                                          # 9/min over 20 s
    assert [c["event"] for c in doc["cues"]] == ["cut", "entrance", "cut"]  # 1.1 merged into the cut at 1.0; cuts first
    assert doc["cues"][0]["class"] == "riser"


def test_check_rules():
    doc = {"cues": [{"n": 1, "t": 1, "event": "cut", "level_db": -18, "file": "a.wav"},
                    {"n": 2, "t": 3, "event": "cut", "level_db": -18, "file": "a.wav"},
                    {"n": 3, "t": 9, "event": "cut", "level_db": -18, "file": "a.wav"},
                    {"n": 4, "t": 12, "event": "", "level_db": -5, "file": None}]}
    p = cues.check(doc)
    assert any("used 3 times" in x for x in p)
    assert any("twice within 2.0 s" in x for x in p)
    assert any(x.startswith("cue 4: no visible event") for x in p)
    assert any("cue 4: level -5" in x for x in p) and any("cue 4: no file" in x for x in p)
    ok = {"cues": [{"n": 1, "t": 1, "event": "cut", "level_db": -18, "file": "a.wav"}]}
    assert cues.check(ok) == []
    assert "| 1 | 1.00 | קאט |" in cues.sheet(ok)


def test_cli_draft_and_check(tmp_path):
    store.write_json(tmp_path / "m.json", {"video": {"duration_s": 10}, "cuts": [{"t": 2.0}]})
    r = run_cli("cues.py", "draft", "--measure", tmp_path / "m.json", "--out", tmp_path / "c.json")
    assert r.returncode == 0, r.stderr
    assert run_cli("cues.py", "check", tmp_path / "c.json").returncode == 1  # no files chosen yet
    assert run_cli("cues.py", "draft", "--measure", tmp_path / "nope.json", "--out", tmp_path / "x.json").returncode == 2


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg")
def test_previews(tmp_path):
    v, m = tmp_path / "d.mp4", tmp_path / "song.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=160x284:r=25:d=3", "-f", "lavfi",
                    "-i", "sine=f=300:d=3", "-shortest", "-pix_fmt", "yuv420p", str(v)], check=True)
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=f=600:d=5", str(m)], check=True)
    r = run_cli("cues.py", "previews", "--video", v, "--tracks", m, "--out", tmp_path / "pv", "--len", "2")
    assert r.returncode == 0, r.stderr
    doc = json.loads((tmp_path / "pv" / "music-previews.json").read_text(encoding="utf-8"))
    assert len(doc["previews"]) == 1 and (tmp_path / "pv" / "music-01-song.mp4").is_file()
