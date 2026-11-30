"""Plan 9: benchmark, hearing, video kind, layers, keyframes, timeline, vocab, text, sync, patterns, proof, score.
No network and no models: the math, the parsers and one tiny rendered case."""
import json
import shutil

import numpy as np
import pytest

from conftest import run_cli

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg missing")


# ---------------------------------------------------------------- bench_gen / bench

def test_curves_and_hold_keys():
    import bench_gen as bg
    c = bg.curves()
    cid = c.pick(np.random.default_rng(1))
    assert c.value(cid, 0) == 0 and c.value(cid, 1) == 1
    L = bg.Layer("L", "graphic", "card", np.zeros((4, 4, 4), np.float32), 1, 0.5, 0.5)
    bg._anim(L, "x", 10, 20, 0.2, 0.5, cid)
    assert L.value("x", 0) == 0.2 and L.value("x", 25) == 0.5  # held before and after the move
    assert 0.2 <= L.value("x", 15) <= 0.7
    L.stepped_fps = 12
    assert L.value("x", 15) == L.value("x", 15.1)


def test_labels_of_moves():
    import bench_gen as bg
    assert bg.label_of({"x": (0.2, 0.5)}, False) == "slide-r"
    assert bg.label_of({"y": (0.6, 0.4)}, False) == "slide-u"
    assert bg.label_of({"scale": (0.0, 1.0)}, True) == "pop-overshoot"
    assert bg.label_of({"opacity": (0, 1)}, False) == "fade"
    assert bg.label_of({}, False) == "cut"


def test_mix_kinds_keep_shape():
    import bench_gen as bg
    A = np.zeros((32, 18, 3), np.float32)
    B = np.ones((32, 18, 3), np.float32)
    for k in bg.TRANSITIONS:
        out = bg.mix(k, A, B, 0.5)
        assert out.shape == A.shape
    w = bg.mix("wipe-r", A, B, 0.5)
    assert w[:, :8].mean() > 0.9 and w[:, 12:].mean() < 0.1


def test_recipe_truth_without_encoding():
    import bench_gen as bg
    case = bg.recipe_cuts("c", 5, 0)
    acc = {}
    fr = case.frame(case.cuts[0]["f0"], acc)
    assert fr.shape == (bg.H, bg.W, 3)
    t = bg.truth_of(case, acc)
    assert t["schema"] == "bench_truth/1" and t["cuts"] and t["cuts"][0]["kind"] in bg.TRANSITIONS


def test_bench_score_cuts_and_acc():
    import bench
    acc = bench.Acc()
    truth = {"cuts": [{"frame": 30, "f0": 30, "f1": 30, "coarse": "hard", "kind": "hard"},
                      {"frame": 60, "f0": 58, "f1": 65, "coarse": "gradual", "kind": "dissolve"}]}
    bench.score_cuts(acc, truth, [{"frame": 31, "coarse": "hard"}, {"frame": 62, "coarse": "gradual"},
                                  {"frame": 90, "coarse": "hard"}], "x.")
    out = acc.out()
    assert out["x.cut_r"]["value"] == 1.0 and abs(out["x.cut_p"]["value"] - 2 / 3) < 1e-3
    assert "x.cut_f1" in out and out["x.coarse_kind_acc"]["value"] == 1.0
    assert bench.iou([0, 0, 1, 1], [0, 0, 0.5, 1]) == 0.5


def test_bench_compare_direction():
    import bench
    a = {"tools": {"layers": {"layers.in_err_f": {"value": 5, "n": 3}, "layers.det_r": {"value": 0.5, "n": 3}}}}
    b = {"tools": {"layers": {"layers.in_err_f": {"value": 2, "n": 3}, "layers.det_r": {"value": 0.4, "n": 3}}}}
    rows = {r["metric"]: r for r in bench.compare(a, b)}
    assert rows["layers.in_err_f"]["better"] is True and rows["layers.det_r"]["better"] is False


def test_bench_cli_bad_input(tmp_path):
    r = run_cli("bench.py", "score", tmp_path)
    assert r.returncode == 2


# ---------------------------------------------------------------- a tiny rendered case through layers / keyframes

@needs_ffmpeg
def test_layers_and_keyframes_on_a_tiny_case(tmp_path):
    import bench_gen as bg
    import keyframes
    import layers
    rng = np.random.default_rng(4)
    case = bg.Case("tiny", "motion", 4, 1.2, w=120, h=200, bg="flat")
    sh = case.add_shot(0, case.n - 1, "flat", palette=[(30, 30, 40)] * 3)
    L = bg.Layer("C", "graphic", "card", bg.rounded_rect(50, 30, (240, 200, 40), 6), 1, 0.5, 0.5)
    bg.add_enter(L, rng, 8, 10, kind="slide", from_off=0.3, prop="x")
    sh["layers"].append(L)
    acc = {}
    wav = tmp_path / "a.wav"
    bg.write_wav(wav, np.zeros(int(1.3 * bg.SR), np.float32))
    bg._encode((case.frame(f, acc) for f in range(case.n)), case.n, case.w, case.h, wav, tmp_path / "t.mp4")
    doc = layers.run(tmp_path / "t.mp4", None, None, None, use_ocr=False, width=120)
    assert layers.validate(doc) == []
    got = [x for x in doc["layers"] if x["type"] == "graphic"]
    assert got and abs(got[0]["in_f"] - 8) <= 3
    kf = keyframes.run(doc)
    assert kf["layers"][0]["props"]


# ---------------------------------------------------------------- keyframes, timeline, score

def test_keys_for_finds_a_move_and_rebuilds():
    import keyframes
    v = [0.2] * 10 + list(0.2 + 0.3 * (1 - (1 - np.linspace(0, 1, 12)) ** 3)) + [0.5] * 12
    fs = list(range(len(v)))
    k = keyframes.keys_for("x", fs, v, 30.0, None)
    assert k["moves"] and 8 <= k["moves"][0]["f0"] <= 12
    assert k["rmse"] < 0.02 and k["raw"] is None
    assert keyframes.entrance_label([{"prop": "x", "delta": 0.3, "overshoot": 0}]) == "slide-r"


def _tl_dir(tmp_path, vid="V01", t_in=10):
    d = tmp_path / "pack" / "analysis" / vid
    d.mkdir(parents=True)
    lay = {"schema": "layers/1", "fps": 30.0, "frames": 90, "width": 360, "height": 640,
           "layers": [{"id": "L0", "shot": 0, "type": "graphic", "in_f": t_in, "out_f": 80, "t0": t_in / 30,
                       "t1": 80 / 30, "rest_box": [0.3, 0.7, 0.2, 0.1], "z": 1, "colours": [{"hex": "#FF0000", "share": 0.9}],
                       "radius_px": 8.0, "shadow": None, "from": ["change"], "boxes": {}, "series": {}}]}
    kf = {"schema": "keyframes/1", "fps": 30.0, "layers": [
        {"id": "L0", "type": "graphic", "in_f": t_in, "out_f": 80, "source": "layers",
         "props": {"y": {"keys": [{"f": t_in, "v": 0.9, "ease": "fb.out"}, {"f": t_in + 10, "v": 0.75, "ease": "hold"}],
                         "moves": [{"f0": t_in, "f1": t_in + 10, "dur_f": 10, "bezier": [0, 0, 0.58, 1],
                                    "bezier_rmse": 0.01, "prop": "y", "delta": -0.15, "curve": "fb.out"}],
                         "rmse": 0.001, "raw": None, "stepped_fps": None}},
         "enter": {"f0": t_in, "dur_f": 10, "props": ["y"], "curve": "fb.out", "family": "decelerate",
                   "bezier": [0, 0, 0.58, 1], "label": "slide-u", "overshoot": 0},
         "exit": None, "anchor": {"kind": "frame", "place": "bottom centre"}, "size_h": 0.1}]}
    (d / "layers.json").write_text(json.dumps(lay), encoding="utf-8")
    (d / "keyframes.json").write_text(json.dumps(kf), encoding="utf-8")
    (d / "words.json").write_text(json.dumps({"words": [{"word": "price", "start": 0.3, "end": 0.6}]}), encoding="utf-8")
    return d


def test_timeline_build_and_score_round_trip(tmp_path):
    import score
    import timeline
    d = _tl_dir(tmp_path)
    tl = timeline.build(d)
    assert timeline.validate(tl) == []
    assert tl["tracks"][0]["enter"]["label"] == "slide-u" and "sound" in tl["missing"]
    (d / "timeline.json").write_text(json.dumps(tl), encoding="utf-8")
    md = timeline.to_md(tl)
    assert "slide-u" in md
    doc = score.from_timeline(d)
    text = score.to_text(doc)
    assert score.from_text(text) == score.normalise(doc)
    errs, _notes = score.check(score.from_text(text))
    assert errs == []


def test_score_check_catches_unknowns_and_diff():
    import score
    text = ('score 1 video=V aspect=9:16 fps=30 dur=2.00s kind=?\nskin c1="#FF0000"\n'
            'shot 1 t=0.00-2.00 in=start section=hook said="hi" why=?\n'
            '  ev L0 pattern=P9 type=graphic on=bogus:1 anchor="upper side" size=5%h enter=slide-u/10f/no.such.curve '
            'out=cut z=1 colour=c7\n')
    doc = score.from_text(text)
    errs, _ = score.check(doc)
    joined = " ".join(errs)
    assert "P9" in joined and "trigger" in joined and "anchor" in joined and "c7" in joined
    b = json.loads(json.dumps(doc))
    b["shots"][0]["events"][0]["enter"] = "fade/6f/fb.out"
    out = score.diff(doc, b)
    assert any("enter" in x for x in out)


def test_score_resolve_triggers():
    import score
    words = [{"w": "price", "t": "1.00s"}]
    assert abs(score.resolve_time('word:"price"-3f', words, [], {}, 30) - 0.9) < 1e-6
    assert score.resolve_time("beat:1+0f", words, [0.5, 1.0], {}, 30) == 1.0
    assert score.resolve_time("at:2.50s", words, [], {}, 30) == 2.5
    assert abs(score.resolve_time("after:L1.in+6f", words, [], {"L1": 1.0}, 30) - 1.2) < 1e-6


# ---------------------------------------------------------------- patterns, sync, proof

def test_patterns_mine_needs_two_videos_and_apply(tmp_path):
    import patterns
    import timeline
    for vid, t in (("V01", 10), ("V02", 14)):
        d = _tl_dir(tmp_path, vid, t)
        (d / "timeline.json").write_text(json.dumps(timeline.build(d)), encoding="utf-8")
    pack = tmp_path / "pack"
    doc = patterns.mine(pack)
    assert len(doc["patterns"]) == 1 and doc["patterns"][0]["seen_in"] == ["V01", "V02"]
    errs, warns = patterns.validate(doc)
    assert errs == [] and warns
    (pack / "patterns.json").write_text(json.dumps(doc), encoding="utf-8")
    p = patterns.apply(pack, "P1", {})
    assert p["structure"]["enter"]["label"] == "slide-u"
    one = patterns.mine(pack, exclude={"V02"})
    assert one["patterns"] == [] and one["one_offs"]


def test_sync_pairs_and_triggers(tmp_path):
    import sync
    d = _tl_dir(tmp_path, t_in=10)
    doc = sync.run(d)
    trig = doc["triggers"][0]
    assert trig["kind"] == "word" and trig["ref"] == "price" and trig["offset_f"] == 1
    assert any(p["a"] == "word" and p["b"] == "layer_in" for p in doc["pairs"])
    pooled = sync.pool([doc, doc])
    assert pooled["videos"] == 2


def test_pattern_proof_math():
    import pattern_proof as pp
    a = np.random.default_rng(1).integers(0, 255, (40, 30, 3), dtype=np.uint8)
    assert abs(pp.ssim(a, a) - 1.0) < 1e-6
    assert pp.curve_rmse({"bezier": [0, 0, 0.58, 1]}, {"bezier": [0, 0, 0.58, 1]}) == 0.0
    assert pp.parse_ref("V03@12.4") == ("V03", 12.4)


# ---------------------------------------------------------------- vocab, text, kind, listen

def test_vocab_fit_predict_and_features():
    import vocab
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(0, 1, (40, 5)), rng.normal(3, 1, (40, 5))])
    y = np.array([0] * 40 + [1] * 40)
    m = vocab.fit(X, y, 2)
    assert np.argmax(vocab.predict(m, np.full(5, 3.0))) == 1
    frames = [np.full((40, 24, 3), v, np.uint8) for v in [10] * 8 + [200] * 9]
    f = vocab.transition_features(frames)
    assert np.isfinite(f).all()
    ser = [(0.5, 0.9, 1.0, 0.2)] + [(0.5, 0.5, 1.0, 1.0)] * 9
    assert np.isfinite(vocab.enter_features(ser, (0.5, 0.5), (0.2, 0.1))).all()


def test_vocab_shipped_models_load():
    import vocab
    for head in vocab.HEADS:
        m = vocab.load_model(head)
        if m is None:
            pytest.skip("vocab models not trained in this checkout")
        assert m["classes"] == vocab.HEADS[head] and m["acc"] is not None


def test_text_blobs_and_rtl():
    import text_timeline as tt
    ink = np.zeros((10, 60), bool)
    ink[:, 2:12] = True
    ink[:, 20:30] = True
    ink[:, 31:40] = True
    assert tt.word_blobs(ink, 10) == [(2, 12), (20, 40)]
    assert tt.is_rtl("שלום") and not tt.is_rtl("hello")


def test_video_kind_rules_and_decide():
    import video_kind as vk
    mg = {"flat_share": 0.7, "grain": 0.0, "face_share": 0.0, "elements_per_s": 0.4, "change": 0.04, "rect_edges": 0.0}
    th = {"face_share": 0.9, "face_size": 0.12, "speech_share": 0.8, "text_frames_per_s": 0.0, "grain": 1.2}
    assert max(vk.rule_scores(mg).items(), key=lambda kv: kv[1])[0] == "motion_graphics"
    assert max(vk.rule_scores(th).items(), key=lambda kv: kv[1])[0] == "talking_head"
    k, second, mixed = vk.decide({"a": 0.5, "b": 0.47, "c": 0.1})
    assert k == "a" and mixed
    assert vk.profile("motion_graphics")["tools"]


def test_listen_pieces_without_models():
    import listen
    w = listen.words_of({"words": [{"w": "a", "start_ms": 100, "end_ms": 300}, {"word": "b", "start": 0.5}]})
    assert [x["w"] for x in w] == ["a", "b"] and w[0]["t0"] == 0.1
    b, d = listen.builds_drops([-30, -28, -25, -22, -20, -19, -35, -36])
    assert b and d
    assert listen.coarse(0) == "speech" and listen.coarse(140) == "music"


def test_listen_no_speech_is_not_applicable(tmp_path, monkeypatch):
    import listen
    monkeypatch.setattr(listen, "load_mono", lambda p, sr=listen.SR: np.zeros(sr * 2, np.float32) + 1e-4)
    monkeypatch.setattr(listen, "models_dir", lambda: tmp_path / "none")
    doc = listen.run("x.wav")
    assert doc["speech"] is None and "speech" in doc["not_applicable"]
