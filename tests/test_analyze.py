"""analyze.py: the one-command A2 runner (order, caching, profile skipping, failures never stop the run)."""
import json

import analyze


def test_order_puts_needs_first():
    order = analyze.order()
    assert set(order) == set(analyze.STEPS)
    for s, (_, needs, _, _) in analyze.STEPS.items():
        for n in needs:
            assert order.index(n) < order.index(s), (n, s)


def test_profile_tools_union_when_mixed():
    tools = analyze.profile_tools({"kind": "motion_graphics", "second": "talking_head", "mixed": True})
    assert "layers" in tools and "measure_video" in tools
    assert analyze.profile_tools({"kind": "no_such_kind"}) is None


def _fake(monkeypatch, fail=()):
    calls = []

    def run_one(argv, timeout):
        calls.append(argv[0])
        out = [argv[i + 1] for i, a in enumerate(argv[:-1]) if a == "--out"]
        if argv[0] in fail:
            return 1, "boom", 0.0
        if argv[0] == "measure_video.py":
            (argv[3] / "measure.json").write_text("{}")
        elif argv[0] == "stems.py":
            argv[3].mkdir(parents=True, exist_ok=True)
            (argv[3] / "rest.wav").write_text("x")
            (argv[3] / "voice.wav").write_text("x")
        elif argv[0] == "timeline.py":
            (argv[3] / "timeline.json").write_text("{}")
        elif argv[0] == "score.py":
            (argv[3] / "edit.score").write_text("x")
        elif argv[0] == "decompose.py":
            pass
        elif argv[0] == "video_kind.py":
            out[0].write_text(json.dumps({"kind": "motion_graphics", "second": "kinetic_type", "confidence": 0.9}))
        elif out:
            out[0].write_text("{}")
        return 0, "ok", 0.0
    monkeypatch.setattr(analyze, "run_one", run_one)
    return calls


def _ctx(tmp_path):
    v = tmp_path / "v.mp4"
    v.write_bytes(b"0")
    return {"video": v, "dir": tmp_path / "a", "pack": None, "id": None, "language": "auto", "model": "small",
            "words_src": None, "use_profile": True, "profile": None}


def test_runs_all_then_caches(tmp_path, monkeypatch):
    calls = _fake(monkeypatch)
    st = analyze.analyze(_ctx(tmp_path), jobs=2, log=lambda *a: None)
    assert st["measure"]["state"] == "done" and st["timeline"]["state"] == "done"
    assert st["decompose"]["state"] == "skipped"  # no pack
    n = len(calls)
    st2 = analyze.analyze(_ctx(tmp_path), jobs=2, log=lambda *a: None)
    assert st2["measure"]["state"] == "cached" and len(calls) == n


def test_failed_step_blocks_only_its_dependants(tmp_path, monkeypatch):
    _fake(monkeypatch, fail=("layers.py",))
    st = analyze.analyze(_ctx(tmp_path), jobs=2, log=lambda *a: None)
    assert st["layers"]["state"] == "failed"
    assert st["keyframes"]["state"] in ("blocked", "skipped")
    assert st["look"]["state"] == "done" and st["beats"]["state"] == "done"


def test_words_copied_from_given_file(tmp_path, monkeypatch):
    _fake(monkeypatch)
    w = tmp_path / "w.json"
    w.write_text('{"words": []}')
    ctx = _ctx(tmp_path)
    ctx["words_src"] = str(w)
    st = analyze.analyze(ctx, steps={"words"}, log=lambda *a: None)
    assert st["words"]["state"] == "done" and (ctx["dir"] / "words.json").read_text() == '{"words": []}'


def test_measure_out_json_path_means_its_folder(tmp_path, monkeypatch):
    import measure_video as mv
    seen = {}
    class Stop(Exception):
        pass

    def fake(video, out, **k):
        seen["out"] = out
        raise Stop
    monkeypatch.setattr(mv, "measure", fake)
    v = tmp_path / "v.mp4"
    v.write_bytes(b"0")
    import pytest
    with pytest.raises(Stop):
        mv.main([str(v), "--out", str(tmp_path / "a" / "measure.json")])
    assert seen["out"] == tmp_path / "a"


def test_newer_input_makes_dependants_stale(tmp_path, monkeypatch):
    import os
    calls = _fake(monkeypatch)
    ctx = _ctx(tmp_path)
    analyze.analyze(ctx, jobs=2, log=lambda *a: None)
    look = ctx["dir"] / "look.json"
    t = (ctx["dir"] / "timeline.json").stat().st_mtime
    os.utime(look, (t + 10, t + 10))  # look re-run after the timeline was built
    calls.clear()
    st = analyze.analyze(ctx, jobs=2, log=lambda *a: None)
    assert st["look"]["state"] == "cached"
    assert "timeline.py" in calls and st["timeline"]["state"] == "done"
    assert st["score"]["state"] == "done"  # built on the new timeline


def test_no_audio_stream_skips_audio_steps(tmp_path, monkeypatch):
    calls = _fake(monkeypatch)
    ctx = _ctx(tmp_path)
    ctx["has_audio"] = False
    st = analyze.analyze(ctx, jobs=2, log=lambda *a: None)
    for s in ("words", "stems", "beats", "listen"):
        assert st[s]["state"] == "skipped" and "no audio" in st[s]["why"]
    assert "transcribe_words.py" not in calls and st["measure"]["state"] == "done"
