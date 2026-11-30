import json
import shutil
import subprocess

import pytest

import reframe as rf
from conftest import run_cli


def test_crop_size_keeps_height_or_width():
    assert rf.crop_size(1920, 1080, 9 / 16) == (606, 1080)
    assert rf.crop_size(1000, 1000, 16 / 9) == (1000, 562)


def test_centres_interpolate_and_hold():
    track = [{"t": 0.0, "box": [0.4, 0.2, 0.2, 0.3]}, {"t": 1.0, "box": [0.6, 0.2, 0.2, 0.3]}]
    xs, n = rf.centres(track, 40, 20)
    assert n == 2 and xs[0] == pytest.approx(0.5) and xs[10] == pytest.approx(0.6) and xs[-1] == pytest.approx(0.7)
    assert rf.centres([], 10, 25) == (None, 0)


def test_calm_path_deadzone_and_cut():
    xs = [0.50, 0.51, 0.49, 0.52] * 10 + [0.80] * 20   # small wobble, then a shot change
    out = rf.calm_path(xs, 25, smooth_s=0.4, deadzone=0.03, jump=0.15)
    assert len(out) == len(xs)
    assert max(out[:40]) - min(out[:40]) < 1e-9        # the wobble is inside the dead zone
    assert out[40] == pytest.approx(0.80)              # the crop cuts with the shot, no slide


def test_plan_crop_clamps_inside_frame():
    track = [{"t": 0.0, "box": [0.95, 0.2, 0.1, 0.3]}]
    plan = rf.plan_crop(track, 1920, 1080, 25, 10)
    assert plan["crop_w"] == 606 and all(k["x"] == 1920 - 606 for k in plan["keys"])
    assert rf.sendcmd_text(plan["keys"]).count("crop x") == 1


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg")
def test_cli_renders_vertical(tmp_path):
    src = tmp_path / "wide.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=320x180:r=25:d=2",
                    "-f", "lavfi", "-i", "sine=f=440:d=2", "-shortest", "-pix_fmt", "yuv420p", str(src)], check=True)
    track = tmp_path / "track.json"
    track.write_text(json.dumps([{"t": 0, "box": [0.2, 0.3, 0.1, 0.2]}, {"t": 1.5, "box": [0.7, 0.3, 0.1, 0.2]}]))
    r = run_cli("reframe.py", src, "--out", tmp_path / "tall", "--track", track, "--width", 180)
    assert r.returncode == 0, r.stderr
    plan = json.loads((tmp_path / "tall.reframe.json").read_text(encoding="utf-8"))
    assert plan["crop_w"] == 100 and plan["crop_h"] == 180
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height", "-of", "csv=p=0", str(tmp_path / "tall.mp4")],
                         capture_output=True, text=True).stdout.strip()
    assert out == "180,324"
    r = run_cli("reframe.py", tmp_path / "tall.mp4", "--out", tmp_path / "x", "--track", track)
    assert r.returncode == 2  # already vertical
    empty = tmp_path / "empty.json"
    empty.write_text("[]")
    assert run_cli("reframe.py", src, "--out", tmp_path / "y", "--track", empty).returncode == 1
