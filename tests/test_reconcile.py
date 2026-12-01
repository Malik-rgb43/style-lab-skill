"""reconcile.py: named elements from a read + measured layers -> names from the read, times and curves measured."""
import json

import reconcile as R


def _pack(tmp_path):
    a = tmp_path / "analysis" / "V01"
    a.mkdir(parents=True)
    (a / "shots.json").write_text(json.dumps({"cuts": [{"t": 2.2}, {"t": 5.2}]}))
    moves = [{"prop": "scale", "t0": 1.05, "dur_s": 0.4, "dur_f": 12, "ease_name": "back.out",
              "speed_curve": "back.out-1.7"},
             {"prop": "y", "t0": 1.05, "dur_s": 2.4, "ease_name": "linear", "speed_curve": "ramp.glide"}]
    (a / "elements_layers.json").write_text(json.dumps({"fps": 30, "elements": [
        {"id": "L0", "kind": "text", "label": "Hello", "t0": 1.0, "t1": 2.2, "seed_box": [0.2, 0.2, 0.3, 0.05],
         "moves": moves},
        {"id": "L1", "kind": "caption", "label": "x", "t0": 3.0, "t1": 3.5, "seed_box": [0.8, 0.9, 0.05, 0.02]}]}))
    (a / "timeline.json").write_text(json.dumps({"tracks": [{"colours": [{"hex": "#D8D8D6", "share": 0.5}]}]}))
    read = {"cuts": [{"t": 2.0}, {"t": 5.0}],
            "elements": [{"id": "bg", "what": "background", "t_in": 0, "t_out": 6, "box": [0, 0, 100, 100],
                          "enter": {"how": "cut on"}},
                         {"id": "e1", "what": "text line", "text": "Hello", "t_in": 0.8, "t_out": 2.0,
                          "box": [19, 19, 32, 7], "enter": {"how": "pop with overshoot"}}],
            "design_system": {"palette": "#d8d8d6 ground, #ff0000 accent"}}
    return a, read


def test_names_from_read_times_and_curves_measured(tmp_path):
    a, read = _pack(tmp_path)
    res = R.reconcile(read, a)
    assert res["clock_offset_s"] == 0.2
    e1 = next(e for e in res["elements"] if e["read_id"] == "e1")
    assert e1["status"] == "measured" and e1["measured_ids"] == ["L0"] and e1["t_in"] == 1.0
    assert [m["prop"] for m in e1["entrance"]] == ["scale"]  # the 2.4 s y move is life, not the entrance
    assert e1["life"][0]["prop"] == "y"
    assert [n["id"] for n in res["noise"]] == ["L1"]  # the full-frame background does not swallow it
    pal = {p["hex"]: p["status"] for p in res["design"]["palette"]}
    assert pal["#D8D8D6"] == "seen" and pal["#FF0000"] != "seen"


def test_summary_groups_entrances(tmp_path):
    a, read = _pack(tmp_path)
    (a / "reconciled.json").write_text(json.dumps(R.reconcile(read, a)))
    s = R.summary(tmp_path)
    assert s["scale"]["dur_s"]["median"] == 0.4 and s["scale"]["eases"][0][0] == "back.out"


def test_read_cut_far_from_measured_is_flagged():
    off, pairs, missed = R.clock_offset([1.0, 4.0, 9.0], [1.2, 4.2])
    assert round(off, 2) == 0.2 and missed == [9.0]


def test_summary_leaves_out_held_out_videos(tmp_path):
    a, read = _pack(tmp_path)
    (a / "reconciled.json").write_text(json.dumps(R.reconcile(read, a)))
    (tmp_path / "fingerprint.json").write_text(json.dumps({"held_out": ["V01"]}))
    assert R.summary(tmp_path) == {}
    assert R.summary(tmp_path, include_held_out=True)["scale"]["elements"] == 1


def test_all_skips_a_video_without_elements(tmp_path, capsys):
    a, read = _pack(tmp_path)
    (a / "gemini_read.json").write_text(json.dumps(read))
    b = tmp_path / "analysis" / "V02"
    b.mkdir()
    (b / "gemini_read.json").write_text(json.dumps(read))
    assert R.main([str(tmp_path), "--all"]) == 0
    out = capsys.readouterr().out
    assert "V02: skipped" in out and (a / "reconciled.json").is_file()
