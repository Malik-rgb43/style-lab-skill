"""Plan 8: the deep-analysis tools (no network, no real models: the math and the gates)."""
import hashlib
import io
import json

import numpy as np
import pytest

from conftest import run_cli


# ---------------------------------------------------------------- fetch_model (multi-file)

class Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


def test_fetch_multi_file_and_models_md(home, monkeypatch):
    import fetch_model as fm
    blobs = {"https://x/a.onnx": b"a" * 50, "https://x/b.bin": b"b" * 20}
    files = [{"file": "a.onnx", "url": "https://x/a.onnx", "bytes": 50, "sha256": hashlib.sha256(blobs["https://x/a.onnx"]).hexdigest()},
             {"file": "b.bin", "url": "https://x/b.bin", "bytes": 20, "sha256": hashlib.sha256(blobs["https://x/b.bin"]).hexdigest()}]
    monkeypatch.setitem(fm.MODELS, "two", {"dir": "two", "files": files, "source": "test source", "licence": "MIT",
                                           "use": "a test"})
    p = fm.fetch("two", opener=lambda url, timeout=None: Resp(blobs[url]))
    assert p.name == "a.onnx" and fm.is_ready("two") and fm.is_present("two")
    md = (home / "models" / "MODELS.md").read_text(encoding="utf-8")
    assert "## two" in md and "MIT" in md and files[1]["sha256"] in md
    fm.record("two")
    assert (home / "models" / "MODELS.md").read_text(encoding="utf-8").count("## two") == 1


def test_every_model_has_source_licence_and_hash():
    import fetch_model as fm
    for name, m in fm.MODELS.items():
        assert m.get("licence") and m.get("source") and m.get("use"), name
        for _, f in fm._files(name):
            assert len(f["sha256"]) == 64 and f["bytes"] > 0 and f["url"].startswith("https://"), name
    assert "NC" in fm.MODELS["cotracker3"]["licence"]


# ---------------------------------------------------------------- gpu

def test_gpu_status_without_venv(home):
    import gpu
    s = gpu.status()
    assert s["ok"] is False and "gpu.py create" in s["hint"]
    assert gpu.reexec("x.py", []) is None


def test_gpu_create_needs_yes(home):
    import gpu
    assert gpu.main(["create"]) == 2
    assert not (home / "venvs" / "gpu").exists()


# ---------------------------------------------------------------- content_read

def test_content_estimate_scales_with_fps():
    import content_read as cr
    a, b = cr.estimate(60, 2), cr.estimate(60, 5)
    assert a["usd"][0] < b["usd"][0] and a["video_tokens"] < b["video_tokens"]


def test_content_validate_and_scrub():
    import content_read as cr
    info = {"duration_s": 10.0}
    doc = cr.skeleton("V01", info, cr.frame_times(10.0), "claude")
    assert cr.validate(doc) == []
    doc["beats"] = [{"what": "a strong opening", "start": 0, "end": 2}]
    doc["frames"][0]["read"] = "a person talks"
    doc["status"] = "done"
    errs = cr.validate(doc)
    assert any("judgement word" in e for e in errs)
    doc["beats"][0]["what"] = "the host holds up a phone"
    assert cr.validate(doc) == []
    doc["sections"] = [{"role": "intro", "start": 0, "end": 1, "text": "", "job": ""}]
    assert any("role" in e for e in cr.validate(doc))


def test_content_normalise_clamps_and_drops_bad_boxes():
    import content_read as cr
    doc = cr.skeleton("V01", {"duration_s": 5.0}, [0.0], "gemini")
    doc["frames"] = [{"t": 9, "on_screen_text": "", "focus": "", "read": "x",
                      "elements": [{"kind": "face", "label": "a", "box_2d": [10, 10, 500, 500]},
                                   {"kind": "face", "label": "b", "box_2d": [600, 10, 500, 500]}]}]
    doc["beats"] = [{"what": "x", "start": -1, "end": 7}]
    cr.normalise(doc, 5.0)
    assert doc["frames"][0]["t"] == 5.0 and len(doc["frames"][0]["elements"]) == 1
    assert doc["beats"][0]["start"] == 0.0 and doc["beats"][0]["end"] == 5.0


def test_content_words_block():
    import content_read as cr
    assert "[1.20] hello" in cr.words_block({"words": [{"w": "hello", "s": 1.2}]})
    assert "No transcript" in cr.words_block(None)


def test_content_cli_gemini_needs_yes_and_never_calls(tmp_path, monkeypatch):
    import content_read as cr
    monkeypatch.setattr(cr, "_need_tools", lambda: None)
    monkeypatch.setattr(cr, "probe", lambda v: {"duration_s": 12.0, "width": 1080, "height": 1920,
                                                "has_audio": True})
    monkeypatch.setattr(cr, "gemini_call", lambda *a, **k: pytest.fail("no call without --yes"))
    v = tmp_path / "v.mp4"
    v.write_bytes(b"x")
    assert cr.main(["gemini", str(v), "--pack", str(tmp_path), "--id", "V01"]) == 2
    assert cr.main(["gemini", str(v), "--pack", str(tmp_path), "--id", "V01", "--fps", "9", "--yes"]) == 2
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert cr.main(["gemini", str(v), "--pack", str(tmp_path), "--id", "V01", "--yes"]) == 3
    assert not (tmp_path / "analysis" / "V01" / "content.json").exists()


def test_content_cli_bad_id(tmp_path, monkeypatch):
    import content_read as cr
    monkeypatch.setattr(cr, "_need_tools", lambda: None)
    monkeypatch.setattr(cr, "probe", lambda v: {"duration_s": 2.0, "width": 10, "height": 10, "has_audio": False})
    assert cr.main(["local", "v.mp4", "--pack", str(tmp_path), "--id", "../x"]) == 2


# ---------------------------------------------------------------- shots

def test_shots_windows_cover_every_frame():
    import shots
    for n in (1, 49, 50, 51, 100, 237):
        starts, pad_end = shots.windows(n)
        covered = len(starts) * (shots.WIN - 2 * shots.CTX)
        assert covered >= n and (shots.CTX + n + pad_end - shots.WIN) % 50 == 0


def test_shots_transitions_hard_and_gradual():
    import shots
    single = np.zeros(100)
    many = np.zeros(100)
    single[30] = 0.9
    single[60:66] = 0.7
    many[60:66] = 0.8
    cuts = shots.transitions(single, many, 25.0)
    assert [c["kind"] for c in cuts] == ["hard", "gradual"]
    assert cuts[0]["frame"] == 30 and cuts[1]["dur_f"] == 6 and cuts[1]["t_end"] == round(66 / 25, 3)
    sh = shots.shots_of(cuts, 4.0)
    assert len(sh) == 3 and sh[0]["t1"] == cuts[0]["t"] and sh[2]["t0"] == cuts[1]["t_end"]


def test_shots_agreement():
    import shots
    g = shots.agreement([{"t": 1.0}, {"t": 2.0}], [{"t": 1.02}, {"t": 3.0}, {"t": 2.5, "kind": "jump"}], 30.0)
    assert g["both"] == 1 and g["model_only"] == [2.0] and g["measured_only"] == [3.0]


# ---------------------------------------------------------------- beats

def test_beats_split_and_aggregate_keep_first():
    import beats
    n = 3200
    spect = np.zeros((n, beats.MELS), np.float32)
    chunks, starts = beats.split_piece(spect)
    assert all(c.shape == (beats.CHUNK, beats.MELS) for c in chunks)
    assert starts[-1] == n - (beats.CHUNK - beats.BORDER)
    preds = [np.full(beats.CHUNK, k, np.float32) for k in range(len(chunks))]
    agg = beats.aggregate(preds, starts, n)
    assert agg[0] == 0 and (agg > -1000).all()


def test_beats_peaks_and_summary():
    import beats
    logits = np.full(500, -5.0, np.float32)
    for f in range(25, 500, 25):
        logits[f] = 3.0
        logits[f + 1] = 3.0  # neighbours merge
    b = beats.peaks(logits)
    assert len(b) == 19 and abs(b[1] - b[0] - 0.5) < 0.03
    s = beats.summary(b, b[::4])
    assert abs(s["bpm"] - 120) < 3 and s["meter"] == 4
    assert beats.summary(b, b)["meter"] is None


def test_beats_log_mel_frames():
    import beats
    fb = np.ones((513, beats.MELS), np.float32) / 513
    m = beats.log_mel(np.zeros(22050, np.float32), fb)
    assert m.shape == (1 + 22050 // beats.HOP, beats.MELS)


# ---------------------------------------------------------------- stems

def test_stems_stft_istft_roundtrip():
    import stems
    x = np.sin(np.arange(stems.CHUNK) / 30.0).astype(np.float32)
    S = stems.stft(x)
    assert S.shape == (1025, 801)
    y = stems.istft(S, stems.CHUNK)
    assert np.abs(x - y).max() < 1e-3


def test_stems_demix_identity_model():
    import stems

    class Echo:
        def get_inputs(self):
            return [type("I", (), {"name": "mix_spec"})()]

        def run(self, _, feed):
            return [feed["mix_spec"] * 0.5]
    mix = (0.1 * np.random.default_rng(1).standard_normal((2, stems.SR * 10))).astype(np.float32)
    v = stems.demix(mix, Echo())
    assert v.shape == mix.shape and np.abs(v - 0.5 * mix).max() < 2e-3


# ---------------------------------------------------------------- sfx_detect

def test_sfx_features_shape_and_mel_filters():
    import sfx_detect as sd
    fb = sd.mel_filters()
    assert fb.shape == (513, 64) and (fb >= 0).all() and (fb.sum(axis=0) > 0).all()
    f = sd.features(np.zeros(4800, np.float32) + 0.01, fb)
    assert f.shape == (1, 1, 1001, 64)


def test_sfx_detect_needs_model(home, tmp_path):
    import sfx_detect as sd
    (tmp_path / "s.json").write_text("{}")
    assert sd.main(["x.wav", "--sound", str(tmp_path / "s.json")]) == 3


# ---------------------------------------------------------------- track_elements

def test_track_seeds_from_content_merge_same_element():
    import track_elements as te
    doc = {"frames": [
        {"t": 0.0, "elements": [{"kind": "text", "label": "Hello", "box_2d": [100, 100, 200, 400]}]},
        {"t": 0.5, "elements": [{"kind": "text", "label": "hello", "box_2d": [110, 120, 210, 420]},
                                {"kind": "prop", "label": "phone", "box_2d": [500, 500, 800, 700]}]}]}
    seeds = te.seeds_from_content(doc)
    assert [(s["label"].lower(), s["t"]) for s in seeds] == [("hello", 0.0), ("phone", 0.5)]
    assert seeds[0]["box"] == pytest.approx([0.1, 0.1, 0.3, 0.1])


def test_track_shot_edges_prefer_model_cuts():
    import track_elements as te
    m = {"cuts": [{"t": 1.0}], "cuts_model": {"cuts": [{"t": 2.0, "kind": "hard"},
                                                      {"t": 3.0, "kind": "gradual", "t_end": 3.4}]}}
    assert te.shot_edges(m, 5.0) == [0.0, 2.0, 3.4, 5.0]


def test_track_one_follows_a_moving_square():
    pytest.importorskip("cv2")
    import track_elements as te
    frames = []
    for k in range(20):
        f = np.full((120, 160), 40, np.uint8)
        x = 20 + 3 * k
        f[40:70, x:x + 30] = 220
        f[50:60, x + 10:x + 20] = 90
        frames.append(f)
    st = te.track_one(frames, 0, 0, 19, [20 / 160, 40 / 120, 30 / 160, 30 / 120])
    assert len(st) == 20
    assert st[19]["x"] - st[0]["x"] == pytest.approx(57 / 160, abs=0.02)


def test_track_moves_fit_speed_library(monkeypatch, tmp_path):
    import track_elements as te
    v = [0.0] * 5 + [0.3 * (1 - (1 - k / 14) ** 3) for k in range(15)] + [0.3] * 5
    mv = te.moves_of(v, 30.0, "x", 0.0, None)
    assert mv and mv[0]["prop"] == "x" and mv[0]["ease_name"] and "speed_curve" not in mv[0]


def test_track_craft_helpers():
    import track_elements as te
    cc = te.custom_curve([0, 0.5, 1], [0, 0.8, 1], n=5)
    assert cc["kind"] == "keys" and len(cc["keys"]) == 5 and cc["keys"][-1][:2] == [1.0, 1.0]
    st = {f: {"x": 0.1 + 0.02 * f, "y": 0.1 + 0.02 * f - 0.002 * f * (10 - f), "cam_dx": 0.01 * f, "cam_dy": 0.0}
          for f in range(11)}
    a = te.arcs([{"prop": "x", "t0": 0.0, "t1": 1.0}, {"prop": "y", "t0": 0.0, "t1": 1.0}], st, list(range(11)), 10)
    assert a and a[0]["arc_ratio"] > 0.05
    assert te.parallax(st, list(range(11))) == pytest.approx(2.0, abs=0.01)
    layers = te.depth_layers([{"id": "a", "parallax": 1.0}, {"id": "b", "parallax": 1.05}, {"id": "c", "parallax": 0.4}])
    assert [g["elements"] for g in layers] == [["c"], ["a", "b"]]
    els = [{"id": "a", "moves": [{"prop": "x", "t0": 1.0, "t1": 1.5, "dur_s": 0.5, "delta": 0.2}]},
           {"id": "b", "moves": [{"prop": "x", "t0": 1.2, "t1": 1.6, "dur_s": 0.4, "delta": 0.1},
                                 {"prop": "x", "t0": 1.1, "t1": 1.4, "dur_s": 0.3, "delta": -0.1}]}]
    ln = te.linked(els, 30)
    assert len(ln) == 1 and ln[0]["lead"] == "a" and ln[0]["offset_f"] == 6 and ln[0]["overlap_share"] == 0.75
    ft = te.follow_through([{"prop": "y", "t0": 0.0, "t1": 0.5}, {"prop": "scale", "t0": 0.2, "t1": 0.8}], 30)
    assert ft == [{"after": "y", "prop": "scale", "t": 0.5, "frames": 9}]


def test_fingerprint_motion_craft():
    import fingerprint as fp
    doc = {"elements": [{"moves": [{"prop": "x", "blur": {"sharpness_drop": 0.6, "peak_px_per_f": 20},
                                    "custom_curve": {"kind": "keys"}},
                                   {"prop": "y", "blur": {"sharpness_drop": 0.0, "peak_px_per_f": 2}}],
                         "arcs": [{"arc_ratio": 0.1}], "follow_through": [{"frames": 6}]}],
           "linked": [{"offset_f": 4, "overlap_share": 0.5}], "depth_layers": [{"layers": [{}, {}]}]}
    c = fp.motion_craft({"V1": {"elements": doc}}, ["V1"])
    assert c["blur_sharpness_drop"]["median"] == 0.6 and c["custom_curve_share"]["median"] == 0.5
    assert c["linked_offset_f"]["median"] == 4 and c["depth_layers"]["median"] == 2


# ---------------------------------------------------------------- lut_fit

def test_lut_identity_when_source_is_reference():
    import lut_fit as lf
    rng = np.random.default_rng(0)
    rgb = rng.random((5000, 3)).astype(np.float32)
    lab = lf.rgb_to_oklab(rgb)
    model = lf.fit(lab, lab)
    back = lf.oklab_to_rgb(lf.apply(model, lab))
    assert np.abs(back - rgb).mean() < 0.02
    assert np.abs(lf.oklab_to_rgb(lab) - rgb).max() < 1e-3


def test_lut_moves_source_towards_reference(tmp_path):
    import lut_fit as lf
    rng = np.random.default_rng(1)
    src = lf.rgb_to_oklab(rng.random((4000, 3)).astype(np.float32) * 0.6)
    ref = lf.rgb_to_oklab(np.clip(rng.random((4000, 3)).astype(np.float32) * 0.8 + [0.2, 0.1, 0.0], 0, 1))
    model = lf.fit(src, ref)
    before = lf.distance(lf.stats(src), lf.stats(ref))
    after = lf.distance(lf.stats(lf.apply(model, src)), lf.stats(ref))
    assert after["L"] < before["L"] and after["colour"] < before["colour"]
    table = lf.bake(model, 5)
    lf.write_cube(tmp_path / "g.cube", table, 5)
    lines = (tmp_path / "g.cube").read_text().splitlines()
    assert "LUT_3D_SIZE 5" in lines and len(lines) == 4 + 125


# ---------------------------------------------------------------- font_id

def test_font_id_find_box_prefers_content_label():
    import font_id
    content = {"frames": [{"t": 1.0, "elements": [{"kind": "text", "label": "Big Sale!",
                                                   "box_2d": [100, 200, 300, 800]}]}]}
    assert font_id.find_box(content, None, "big sale", 1.2) == pytest.approx([0.2, 0.1, 0.6, 0.2])
    m = {"text": {"boxes": [{"t": 5.0, "box": [0.1, 0.1, 0.5, 0.1], "h_pct": 10}]}}
    assert font_id.find_box(content, m, "other", 5.1) == [0.1, 0.1, 0.5, 0.1]
    assert font_id.find_box(content, m, "other", 9.0) is None


# ---------------------------------------------------------------- wiring

def test_fingerprint_content_events_and_clap_names():
    import fingerprint as fp
    a = {"measure": {"cuts": [{"t": 1.0}], "cuts_model": {"cuts": [{"t": 1.5, "kind": "hard"},
                                                                    {"t": 3.0, "kind": "gradual"}]}},
         "motion": None, "manual": [],
         "sound": {"sfx": [{"t": 2.0, "class_guess": "click"}, {"t": 4.0, "class_guess": "click"}],
                   "sfx_clap": [{"t": 2.0, "label": "impact hit", "p": 0.8}, {"t": 4.0, "label": "pop", "p": 0.1}]},
         "content": {"hooks": {"text": {"what": "STOP", "start": 0.2, "end": 1.0}},
                     "sections": [{"role": "hook", "start": 0.0}, {"role": "cta", "start": 8.0}],
                     "power_words": [{"word": "free", "t": 6.0}]}}
    ev = fp.events(a, words=False)
    types = [e["type"] for e in ev]
    assert types.count("cut") == 1 and "transition" in types and 1.0 not in [e["t"] for e in ev if e["type"] == "cut"]
    assert "sfx:impact_hit" in types and "sfx:click" in types
    assert {"hook:text", "section:hook", "section:cta", "content:power_word"} <= set(types)
    assert fp.layer_of("section:cta") == "content" and fp.layer_of("content:power_word") == "content"
    assert "content" in fp.measured_layers(a, words_ok=False)


def test_fingerprint_speed_curves():
    import fingerprint as fp
    an = {"V1": {"elements": {"elements": [{"moves": [{"speed_curve": "dec.land", "prop": "y", "dur_f": 12},
                                                      {"speed_curve": "dec.land", "prop": "x", "dur_f": 14}]}]}},
          "V2": {"motion": {"elements_v2": [{"moves": [{"speed_curve": "dec.land", "prop": "y", "dur_f": 10},
                                                       {"speed_curve": "acc.leave", "prop": "y"}]}]}}}
    rows = fp.speed_curves(an, ["V1", "V2"])
    assert rows[0]["id"] == "dec.land" and rows[0]["seen_in"] == 2 and rows[0]["moves"] == 3
    assert rows[0]["props"] == {"y": 2, "x": 1}


def test_creator_candidates_with_content():
    import creator
    content = {"source": "claude", "format": "talking head", "hooks": {"text": {"what": "x"}},
               "sections": [{"role": "hook", "start": 0.0, "text": "hi", "job": "opens"}],
               "power_words": [{"word": "free", "t": 3.0, "why": "greed"}],
               "beats": [{"what": "a phone appears", "start": 2.0}]}
    out = creator.candidates({"cuts": [], "shots": []}, None, content)
    src = [c["source"] for c in out["candidates"]]
    assert src == ["section", "beat", "power_word"] and out["content"]["format"] == "talking head"
    assert "content" not in creator.candidates({"cuts": [], "shots": []})


def test_doctor_deep_stage_and_gpu_line(home, monkeypatch, capsys):
    import doctor
    assert "deep" in doctor.STAGES and "content_cloud" in doctor.PAID_STAGES
    data = {"local": {"gpu": {"ok": False, "note": "no gpu venv", "hint": "h"}}, "stages": {}}
    doctor.print_table(data)
    assert capsys.readouterr().out.startswith("[gpu]")
    assert doctor.check_deep_model("model_clap")["ok"] is False


def test_cli_help_runs():
    for s in ("content_read.py", "shots.py", "track_elements.py", "beats.py", "stems.py", "sfx_detect.py",
              "font_id.py", "lut_fit.py", "gpu.py"):
        r = run_cli(s, "--help")
        assert r.returncode == 0, (s, r.stderr)
