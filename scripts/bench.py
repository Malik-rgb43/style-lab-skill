#!/usr/bin/env python3
"""Measure the measurer: test videos with known truth, and a score for every analysis tool against that truth.

Every claim of the analysis gets a number this way: how many elements a tool finds and how many it invents, how
many frames its entrances are off, how close its curves are, how often it names the transition or the text reveal
right. One table per tool, never one score for everything. Run it after any change to an analysis tool, and keep
the report beside the last one (`compare`).

    bench.py gen --out <dir> [--seed 1] [--cases all|motion,cuts,text,layers,kinds] [--jobs 4]
    bench.py degrade <dir> --out <dir2> [--scale 0.6] [--crf 32]
    bench.py score <dir> [--tools all|shots,measure,motion,elements,...] [--out report.json] [--md report.md] [--fresh]
    bench.py compare <before.json> <after.json> [--md diff.md]
    bench.py tools

gen renders the cases with bench_gen.py (numpy + Pillow + OpenCV + ffmpeg, deterministic per seed): motion (cards,
panels, icons on library curves, holds, exits, a stagger group, a stepped layer, motion blur, a label attached to a
card), cuts (shots joined by every transition kind, cuts on beats, a whoosh or hit on each transition), text (the
reveal kinds, a caption tied to words.json), layers (footage window, shadowed panel, text, ui panel, caption, a
vignette overlay, overlapping on purpose), kinds (one synthetic case per video kind: motion graphics, screen
recording with a cursor, slideshow, kinetic type, live action, montage to music). Each case is <name>.mp4 (360x640,
30 fps, with sound), <name>.truth.json (schema bench_truth/1, the conventions are in bench_gen.py) and, when text is
said, <name>.words.json.

degrade re-encodes every case smaller and at a low bitrate (what social video does to a reference): the clean
benchmark is an upper bound, the degraded one is closer to real references. Report both.

score runs each tool on each case (outputs cached in <dir>/runs/<case>/; --fresh reruns) and scores it:
  shots / measure   cut precision, recall, F1 (a hard cut within 2 frames, a gradual one inside its span +-2),
                    frame error, hard-vs-gradual accuracy, transition kind accuracy when the tool names kinds
  motion            track_motion elements against the animated layers (no boxes: matched by life span and area):
                    precision, recall, entrance frame error, move duration error, curve RMSE, stepped-layer hit,
                    stagger interval error; camera moves: found, duration error
  elements          track_elements from oracle seeds (the true box mid-hold): track found, box IoU over the life,
                    entrance start and duration error, curve RMSE, curve family hit, exact curve hit;
                    and from measure.json text seeds: seed precision against the true layers
  masks             SAM's object flag on the measure-seeded elements: real objects kept, noise dropped
  layers, keyframes, video_kind, vocab, text_timeline, sync, listen
                    the Plan 9 tools, scored once they exist (a tool that is not there is "not run", never zero)
A metric that no case could measure is left out of the table (n = 0), and every number says how many cases it rests on.

Exit codes: 0 ok, 2 bad input, 3 ffmpeg missing.
"""
import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import store  # noqa: E402

SCHEMA = "bench_report/1"
HARD_TOL_F = 2
FPS = 30


# ------------------------------------------------------------------ generating

def _gen_one(args):
    recipe, seed, k, out = args
    import bench_gen
    t = bench_gen.make_case(recipe, seed * 1000 + k * 17 + hash_recipe(recipe), k, out)
    return t["case"]


def hash_recipe(r):
    return sum(ord(c) * (i + 1) for i, c in enumerate(r)) % 997


def gen(out, seed=1, cases="all", jobs=4):
    import bench_gen
    names = list(bench_gen.RECIPES) if cases == "all" else [c.strip() for c in cases.split(",") if c.strip()]
    bad = [c for c in names if c not in bench_gen.RECIPES]
    if bad:
        raise ValueError(f"unknown case set(s): {', '.join(bad)} (known: {', '.join(bench_gen.RECIPES)})")
    work = [(r, seed, k, str(out)) for r in names for k in range(bench_gen.RECIPES[r][1])]
    Path(out).mkdir(parents=True, exist_ok=True)
    if jobs <= 1:
        done = [_gen_one(w) for w in work]
    else:
        with ProcessPoolExecutor(max_workers=jobs) as ex:
            done = list(ex.map(_gen_one, work))
    store.write_json(Path(out) / "bench.json", {"schema": "bench_set/1", "seed": seed, "cases": done,
                                                 "degraded": None, "curves": bench_gen.curves().source})
    return done


def degrade(src, out, scale=0.6, crf=32):
    src, out = Path(src), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    meta = store.read_json(src / "bench.json", None) or {}
    for mp4 in sorted(src.glob("*.mp4")):
        name = mp4.stem
        r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(mp4), "-vf",
                            f"scale=trunc(iw*{scale}/2)*2:trunc(ih*{scale}/2)*2", "-c:v", "libx264", "-crf", str(crf),
                            "-preset", "veryfast", "-c:a", "aac", "-b:a", "64k", str(out / mp4.name)],
                           capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(r.stderr[-300:])
        t = json.loads((src / f"{name}.truth.json").read_text(encoding="utf-8"))
        t["w"], t["h"] = int(t["w"] * scale) // 2 * 2, int(t["h"] * scale) // 2 * 2
        t["degraded"] = {"scale": scale, "crf": crf}
        (out / f"{name}.truth.json").write_text(json.dumps(t, indent=1), encoding="utf-8")
        w = src / f"{name}.words.json"
        if w.is_file():
            shutil.copy(w, out / w.name)
    meta["degraded"] = {"scale": scale, "crf": crf, "from": src.name}
    store.write_json(out / "bench.json", meta)


# ------------------------------------------------------------------ small helpers

def cases_of(d):
    return sorted(p.name[:-len(".truth.json")] for p in Path(d).glob("*.truth.json"))


def truth_of(d, name):
    return json.loads((Path(d) / f"{name}.truth.json").read_text(encoding="utf-8"))


def iou(a, b):
    if not a or not b:
        return 0.0
    ax1, ay1, ax2, ay2 = a[0], a[1], a[0] + a[2], a[1] + a[3]
    bx1, by1, bx2, by2 = b[0], b[1], b[0] + b[2], b[1] + b[3]
    iw, ih = max(0.0, min(ax2, bx2) - max(ax1, bx1)), max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    u = a[2] * a[3] + b[2] * b[3] - inter
    return inter / u if u > 0 else 0.0


_CURVES = None


def curve_fn(cid):
    global _CURVES
    if _CURVES is None:
        import bench_gen
        _CURVES = bench_gen.curves()
    return lambda x: _CURVES.value(cid, x)


def family_of(cid):
    if not cid:
        return None
    curve_fn(cid)
    return _CURVES.family(cid)


def curve_rmse(truth_cid, measured):
    """RMSE (progress units) between the true curve and a measured move (its bezier, or its custom keys)."""
    import track_motion as tm
    x = np.linspace(0, 1, 41)
    t = np.array([curve_fn(truth_cid)(v) for v in x])
    if measured.get("custom_curve") and measured["custom_curve"].get("keys"):
        k = np.array([[a, b] for a, b, *_ in measured["custom_curve"]["keys"]], float)
        m = np.interp(x, k[:, 0], k[:, 1])
    elif measured.get("keys_norm"):
        k = np.array(measured["keys_norm"], float)
        m = np.interp(x, k[:, 0], k[:, 1])
    elif measured.get("bezier"):
        m = tm.bezier_y(x, measured["bezier"])
    else:
        return None
    return float(np.sqrt(np.mean((m - t) ** 2)))


class Acc:
    """Metric accumulator: values per metric, then mean / share with n."""

    def __init__(self):
        self.v = {}

    def add(self, k, x):
        if x is None or (isinstance(x, float) and not math.isfinite(x)):
            return
        self.v.setdefault(k, []).append(float(x))

    def ratio(self, k, num, den):
        self.v.setdefault(k + "#num", []).append(float(num))
        self.v.setdefault(k + "#den", []).append(float(den))

    def out(self):
        res = {}
        for k, vals in self.v.items():
            if k.endswith("#den"):
                continue
            if k.endswith("#num"):
                base = k[:-4]
                den = sum(self.v[base + "#den"])
                if den > 0:
                    res[base] = {"value": round(sum(vals) / den, 4), "n": int(den)}
                continue
            res[k] = {"value": round(float(np.mean(vals)), 4), "median": round(float(np.median(vals)), 4),
                      "n": len(vals)}
        for k in list(res):
            if k.endswith("_p") and k[:-2] + "_r" in res:
                p, r = res[k]["value"], res[k[:-2] + "_r"]["value"]
                res[k[:-2] + "_f1"] = {"value": round(2 * p * r / (p + r), 4) if p + r else 0.0,
                                       "n": res[k]["n"]}
        return dict(sorted(res.items()))


# ------------------------------------------------------------------ running tools

def py(script, *args, timeout=900):
    t0 = time.time()
    r = subprocess.run([sys.executable, str(HERE / script), *map(str, args)], capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=timeout)
    return r.returncode, (r.stdout + r.stderr)[-600:], round(time.time() - t0, 2)


def _cached(run_dir, out_name, fresh, fn):
    p = run_dir / out_name
    if p.is_file() and not fresh:
        return store.read_json(p, None), "cached"
    code, log, secs = fn(p)
    status = {"code": code, "log": log, "secs": secs}
    store.write_json(run_dir / (out_name + ".run.json"), status)
    return (store.read_json(p, None) if p.is_file() and code == 0 else None), status


def oracle_boxes(truth):
    out = []
    for L in truth["layers"]:
        if L["in_f"] is None or not L["boxes"]:
            continue
        frames = sorted(int(f) for f in L["boxes"])
        lo = (L.get("enter") or {}).get("f1", frames[0]) + 3
        hi = (L.get("exit") or {}).get("f0", frames[-1]) - 3
        cand = [f for f in frames if lo <= f <= hi] or frames
        f = cand[len(cand) // 2]
        x, y, w, h = L["boxes"][str(f)]
        out.append({"id": L["id"], "label": L["type"], "kind": L["type"], "t": round(f / truth["fps"], 4),
                    "box_2d": [round(y * 1000), round(x * 1000), round((y + h) * 1000), round((x + w) * 1000)]})
    return out


RUNNERS = {}


def runner(name, needs=()):
    def deco(fn):
        RUNNERS[name] = (fn, needs)
        return fn
    return deco


@runner("measure")
def run_measure(d, case, rd, fresh):
    return _cached(rd, "measure.json", fresh,
                   lambda p: py("measure_video.py", d / f"{case}.mp4", "--out", rd, "--faces", "off"))


@runner("shots")
def run_shots(d, case, rd, fresh):
    return _cached(rd, "shots.json", fresh, lambda p: py("shots.py", d / f"{case}.mp4", "--out", p))


@runner("motion", needs=("measure",))
def run_motion(d, case, rd, fresh):
    return _cached(rd, "motion.json", fresh,
                   lambda p: py("track_motion.py", d / f"{case}.mp4", "--measure", rd / "measure.json", "--out", p))


@runner("elements", needs=("measure",))
def run_elements(d, case, rd, fresh):
    t = truth_of(d, case)
    store.write_json(rd / "oracle_boxes.json", oracle_boxes(t))
    a = _cached(rd, "elements_oracle.json", fresh,
                lambda p: py("track_elements.py", d / f"{case}.mp4", "--boxes", rd / "oracle_boxes.json",
                             "--measure", rd / "measure.json", "--out", p))
    b = _cached(rd, "elements.json", fresh,
                lambda p: py("track_elements.py", d / f"{case}.mp4", "--measure", rd / "measure.json", "--out", p))
    return {"oracle": a[0], "measure": b[0]}, {"oracle": a[1], "measure": b[1]}


@runner("masks", needs=("elements",))
def run_masks(d, case, rd, fresh):
    if not (rd / "elements.json").is_file():
        return None, "no elements.json"
    return _cached(rd, "masks.json", fresh,
                   lambda p: py("masks.py", d / f"{case}.mp4", "--elements", rd / "elements.json", "--out", p,
                                "--max-frames", 40))


def _plan9(script, out_name, *args):
    def fn(d, case, rd, fresh):
        if not (HERE / script).is_file():
            return None, "not built"
        extra = [a(d, case, rd) if callable(a) else a for a in args]
        return _cached(rd, out_name, fresh, lambda p: py(script, *[x for x in extra if x is not None], "--out", p))
    return fn


def _words(d, case, rd):
    w = Path(d) / f"{case}.words.json"
    return w if w.is_file() else None


def _opt(flag, name):
    return lambda d, case, rd: None if not (rd / name).is_file() else f"{flag}={rd / name}"


RUNNERS["video_kind"] = (_plan9("video_kind.py", "kind.json", lambda d, c, r: d / f"{c}.mp4",
                                _opt("--measure", "measure.json"), _opt("--motion", "motion.json")), ("measure", "motion"))
RUNNERS["layers"] = (_plan9("layers.py", "layers.json", lambda d, c, r: d / f"{c}.mp4",
                            _opt("--measure", "measure.json"), _opt("--motion", "motion.json")), ("measure", "motion"))
def run_keyframes(d, case, rd, fresh):
    """track_elements seeded from layers.json, then keyframes.py on both."""
    if not (HERE / "keyframes.py").is_file():
        return None, "not built"
    if not (rd / "layers.json").is_file():
        return None, {"code": "no layers.json"}
    _cached(rd, "elements_layers.json", fresh,
            lambda p: py("track_elements.py", d / f"{case}.mp4", "--layers", rd / "layers.json", "--out", p))
    extra = ["--elements", rd / "elements_layers.json"] if (rd / "elements_layers.json").is_file() else []
    return _cached(rd, "keyframes.json", fresh,
                   lambda p: py("keyframes.py", rd / "layers.json", *extra, "--out", p))


RUNNERS["keyframes"] = (run_keyframes, ("layers",))
RUNNERS["vocab"] = (_plan9("vocab.py", "vocab.json", "label-video", lambda d, c, r: d / f"{c}.mp4",
                           _opt("--shots", "shots.json"), _opt("--keyframes", "keyframes.json"),
                           _opt("--layers", "layers.json")), ("shots", "keyframes"))
RUNNERS["text_timeline"] = (_plan9("text_timeline.py", "text.json", lambda d, c, r: d / f"{c}.mp4",
                                   _opt("--layers", "layers.json"),
                                   lambda d, c, r: None if not _words(d, c, r) else f"--words={_words(d, c, r)}"),
                            ("layers",))
RUNNERS["listen"] = (_plan9("listen.py", "listen.json", lambda d, c, r: d / f"{c}.mp4",
                            lambda d, c, r: None if not _words(d, c, r) else f"--words={_words(d, c, r)}"), ())
RUNNERS["sync"] = (_plan9("sync.py", "sync.json", "--dir", lambda d, c, r: r,
                          lambda d, c, r: None if not _words(d, c, r) else f"--words={_words(d, c, r)}"),
                   ("sound", "beats", "keyframes", "text_timeline", "listen"))
RUNNERS["sound"] = (lambda d, c, r, fresh: _cached(r, "sound.json", fresh, lambda p: py(
    "sound_events.py", d / f"{c}.mp4", "--out", p, "--measure", r / "measure.json")), ("measure",))
RUNNERS["beats"] = (lambda d, c, r, fresh: _cached(r, "beats.json", fresh, lambda p: py(
    "beats.py", d / f"{c}.mp4", "--out", p)), ())


# ------------------------------------------------------------------ scoring

def score_cuts(acc, truth, found, prefix):
    """found: [{frame, coarse hard|gradual, kind?}]"""
    tc = truth["cuts"]
    used = set()
    hits = 0
    for c in tc:
        lo, hi = (c["frame"] - HARD_TOL_F, c["frame"] + HARD_TOL_F) if c["coarse"] == "hard" else \
            (c["f0"] - HARD_TOL_F, c["f1"] + HARD_TOL_F)
        best = None
        for i, f in enumerate(found):
            if i in used or not (lo <= f["frame"] <= hi):
                continue
            err = abs(f["frame"] - c["frame"]) if c["coarse"] == "hard" else \
                max(0, c["f0"] - f["frame"], f["frame"] - c["f1"])
            if best is None or err < best[1]:
                best = (i, err)
        if best is None:
            continue
        used.add(best[0])
        hits += 1
        f = found[best[0]]
        acc.add(prefix + "frame_err_f", best[1])
        acc.ratio(prefix + "coarse_kind_acc", int(f.get("coarse") == c["coarse"]), 1)
        if f.get("kind") is not None:
            acc.ratio(prefix + "kind_acc", int(f["kind"] == c["kind"]), 1)
            if c["kind"] != "hard":
                acc.ratio(prefix + "kind_acc_gradual", int(f["kind"] == c["kind"]), 1)
    acc.ratio(prefix + "cut_p", hits, len(found))
    acc.ratio(prefix + "cut_r", hits, len(tc))


def found_shots(doc, fps):
    out = []
    for c in (doc or {}).get("cuts") or []:
        fr = c.get("frame", round(c["t"] * fps))
        out.append({"frame": int(fr), "coarse": "gradual" if c.get("kind") == "gradual" else "hard",
                    "kind": c.get("label") or c.get("kind_fine")})
    return out


def found_measure(doc, fps):
    return [{"frame": int(round(c["t"] * fps)), "coarse": "gradual" if c.get("kind") == "gradual" else "hard",
             "kind": c.get("kind_fine")} for c in (doc or {}).get("cuts") or [] if c.get("kind") != "jump"]


def animated(truth):
    return [L for L in truth["layers"] if L["in_f"] is not None and (L.get("enter") or L.get("exit"))]


def _area(L):
    b = L.get("rest_box")
    return b[2] * b[3] if b else 0.0


def match_moves(acc, prefix, truth_move, moves, fps, t_shift=0.0, family_key=None):
    """The measured move nearest the true one (same property): start / duration error, curve RMSE, family hit."""
    if not truth_move:
        return
    props = [p for p in truth_move["props"] if p in ("x", "y", "scale", "opacity", "rotation")]
    cand = [m for m in moves if m.get("prop") in props]
    acc.ratio(prefix + "move_found", int(bool(cand)), 1)
    if not cand:
        return
    m = min(cand, key=lambda m: abs(float(m["t0"]) * fps - truth_move["f0"]))
    if abs(float(m["t0"]) * fps - truth_move["f0"]) > 12:
        return
    acc.add(prefix + "move_start_err_f", abs(float(m["t0"]) * fps - truth_move["f0"]))
    if m.get("dur_f") is not None:
        acc.add(prefix + "move_dur_err_f", abs(float(m["dur_f"]) - truth_move["dur_f"]))
    r = curve_rmse(truth_move["curve"], m)
    acc.add(prefix + "curve_rmse", r)
    sc = m.get(family_key) if family_key else None
    if family_key:
        acc.ratio(prefix + "curve_family_hit", int(bool(sc) and family_of(sc) == truth_move["family"]), 1)
        acc.ratio(prefix + "curve_exact_hit", int(sc == truth_move["curve"]), 1)


def score_motion(acc, truth, doc):
    fps = truth["fps"]
    if doc is None:
        return
    targets = animated(truth)
    els = doc.get("elements") or []
    used, matched = set(), {}
    for L in targets:
        best = None
        for i, e in enumerate(els):
            if i in used:
                continue
            e0, e1 = float(e["t0"]) * fps, float(e["t1"]) * fps
            ov = max(0.0, min(e1, L["out_f"]) - max(e0, L["in_f"]))
            life = max(1.0, e1 - e0)
            ar = (e.get("area") or 0) / max(1e-6, _area(L))
            if ov / life < 0.5 or not (0.25 <= ar <= 4.0):
                continue
            sc = ov / life - abs(math.log(max(ar, 1e-3)))
            if best is None or sc > best[1]:
                best = (i, sc)
        if best:
            used.add(best[0])
            matched[L["id"]] = els[best[0]]
    acc.ratio("motion.el_p", len(used), len(els))
    acc.ratio("motion.el_r", len(matched), len(targets))
    for L in targets:
        e = matched.get(L["id"])
        if not e:
            continue
        if L.get("enter"):
            acc.add("motion.entry_err_f", abs(float(e["t0"]) * fps - L["in_f"]))
        match_moves(acc, "motion.", L.get("enter"), e.get("moves") or [], fps)
        if L.get("stepped_fps"):
            acc.ratio("motion.stepped_hit", int(any((m.get("step_f") or 1) > 1 for m in e.get("moves") or [])), 1)
    for g in truth.get("stagger") or []:
        groups = doc.get("stagger_groups") or []
        best = None
        for gg in groups:
            iv = (gg.get("stagger") or gg).get("intervals") or []
            if len(iv) >= 2:
                err = abs(float(np.median(iv)) * fps - g["offset_f"])
                best = err if best is None else min(best, err)
        acc.ratio("motion.stagger_found", int(best is not None), 1)
        acc.add("motion.stagger_interval_err_f", best)
    for c in truth.get("camera") or []:
        if c["prop"] == "shake":
            continue
        cm = [m for m in doc.get("camera_moves") or [] if m.get("prop") == c["prop"]]
        acc.ratio("motion.camera_found", int(bool(cm)), 1)
        if cm:
            m = min(cm, key=lambda m: abs(float(m["t0"]) * fps - c["f0"]))
            acc.add("motion.camera_dur_err_f", abs(float(m["dur_f"]) - (c["f1"] - c["f0"])))


def score_elements(acc, truth, docs):
    fps = truth["fps"]
    od = (docs or {}).get("oracle")
    if od:
        byid = {e["id"]: e for e in od.get("elements") or []}
        for L in animated(truth):
            e = byid.get(L["id"])
            ok = bool(e and e.get("track"))
            acc.ratio("elements.track_found", int(ok), 1)
            if not ok:
                continue
            tr = e["track"]
            ious = []
            for k, b in enumerate(tr["boxes"]):
                f = int(round((tr["t0"] + k / tr["fps"]) * fps))
                tb = L["boxes"].get(str(f))
                if tb:
                    ious.append(iou(b, tb))
            acc.add("elements.box_iou", float(np.mean(ious)) if ious else None)
            if L.get("enter"):
                acc.add("elements.entry_err_f", abs(float(tr["t0"]) * fps - L["in_f"]))
            match_moves(acc, "elements.", L.get("enter"), e.get("moves") or [], fps, family_key="speed_curve")
    md = (docs or {}).get("measure")
    if md:
        real = 0
        for e in md.get("elements") or []:
            f = str(int(round(e.get("seed_t", e.get("t", 0.0)) * fps)))
            if any(iou(e.get("seed_box", e.get("box")), L["boxes"].get(f)) >= 0.3 for L in truth["layers"]):
                real += 1
        acc.ratio("elements.seed_precision", real, len(md.get("elements") or []))


def score_masks(acc, truth, doc, rd):
    els = store.read_json(rd / "elements.json", None)
    if not doc or not els:
        return
    fps = truth["fps"]
    real = {}
    for e in els.get("elements") or []:
        f = str(int(round(e.get("seed_t", e.get("t", 0.0)) * fps)))
        real[e["id"]] = any(iou(e.get("seed_box", e.get("box")), L["boxes"].get(f)) >= 0.3 for L in truth["layers"])
    for m in doc.get("elements") or []:
        if m.get("id") in real and m.get("object") is not None:
            acc.ratio("masks.object_acc", int(bool(m["object"]) == real[m["id"]]), 1)


SCORERS = {}


def scorer(name):
    def deco(fn):
        SCORERS[name] = fn
        return fn
    return deco


@scorer("shots")
def _s_shots(acc, truth, out, rd):
    if out is not None:
        score_cuts(acc, truth, found_shots(out, truth["fps"]), "shots.")


@scorer("measure")
def _s_measure(acc, truth, out, rd):
    if out is not None:
        score_cuts(acc, truth, found_measure(out, truth["fps"]), "measure.")


@scorer("motion")
def _s_motion(acc, truth, out, rd):
    score_motion(acc, truth, out)


@scorer("elements")
def _s_elements(acc, truth, out, rd):
    score_elements(acc, truth, out)


@scorer("masks")
def _s_masks(acc, truth, out, rd):
    score_masks(acc, truth, out, rd)


def _plan9_scorer(name):
    """Plan 9 tools score themselves: <tool>.bench_score(acc, truth, out, run_dir) when the tool has it."""
    def fn(acc, truth, out, rd):
        if out is None or not (HERE / f"{name}.py").is_file():
            return
        mod = __import__(name)
        if hasattr(mod, "bench_score"):
            mod.bench_score(acc, truth, out, rd)
    return fn


for _n, _f in (("video_kind", "video_kind"), ("layers", "layers"), ("keyframes", "keyframes"), ("vocab", "vocab"),
               ("text_timeline", "text_timeline"), ("listen", "listen"), ("sync", "sync")):
    SCORERS[_n] = _plan9_scorer(_f)

SCORERS["sound"] = SCORERS["beats"] = lambda acc, truth, out, rd: None  # inputs of sync, scored through it
ORDER = ["measure", "shots", "motion", "elements", "masks", "video_kind", "layers", "keyframes", "vocab",
         "text_timeline", "listen", "sound", "beats", "sync"]


def score(d, tools="all", fresh=False, only=None, log=print):
    d = Path(d)
    names = cases_of(d)
    if only:
        names = [n for n in names if n in only.split(",") or any(n.startswith(o) for o in only.split(","))]
    want = ORDER if tools == "all" else [t.strip() for t in tools.split(",")]
    order = [t for t in ORDER if t in want or any(t in RUNNERS[w][1] for w in want if w in RUNNERS)]
    accs = {t: Acc() for t in order}
    status = {t: {"ok": 0, "failed": [], "not_run": None, "secs": 0.0} for t in order}
    per_case = {}
    for name in names:
        truth = truth_of(d, name)
        rd = d / "runs" / name
        rd.mkdir(parents=True, exist_ok=True)
        per_case[name] = {}
        for t in order:
            fn, _needs = RUNNERS[t]
            try:
                out, st = fn(d, name, rd, fresh)
            except subprocess.TimeoutExpired:
                out, st = None, {"code": "timeout"}
            if st == "not built":
                status[t]["not_run"] = "not built"
                continue
            codes = [s.get("code") for s in (st.values() if isinstance(st, dict) and "code" not in st else [st])
                     if isinstance(s, dict)]
            if any(c not in (0, None) for c in codes):
                status[t]["failed"].append({"case": name, "code": codes, "log": str(st)[-300:]})
            else:
                status[t]["ok"] += 1
            for s in (st.values() if isinstance(st, dict) and "code" not in st else [st]):
                if isinstance(s, dict):
                    status[t]["secs"] += float(s.get("secs") or 0)
            a1 = Acc()
            try:
                SCORERS[t](a1, truth, out, rd)
                SCORERS[t](accs[t], truth, out, rd)
            except Exception as e:  # a scorer bug must not hide the other tools' numbers
                status[t].setdefault("score_errors", []).append(f"{name}: {type(e).__name__}: {str(e)[:120]}")
            per_case[name][t] = a1.out()
        log(f"  scored {name}")
    meta = store.read_json(d / "bench.json", None) or {}
    return {"schema": SCHEMA, "dir": d.name, "cases": len(names), "degraded": meta.get("degraded"),
            "curves": meta.get("curves"), "tools": {t: accs[t].out() for t in order},
            "status": {t: dict(s, secs=round(s["secs"], 1), failed=s["failed"][:5], n_failed=len(s["failed"]))
                       for t, s in status.items()},
            "per_case": per_case, "when": time.strftime("%Y-%m-%d %H:%M")}


LOWER_IS_BETTER = ("_err", "rmse")


def to_md(rep):
    lines = [f"# Benchmark: {rep['dir']} ({rep['cases']} cases"
             + (f", degraded x{rep['degraded']['scale']} crf {rep['degraded']['crf']}" if rep.get("degraded") else ", clean")
             + f", {rep.get('when', '')})", ""]
    for t, mets in rep["tools"].items():
        st = rep["status"].get(t, {})
        head = f"## {t}"
        if st.get("not_run"):
            lines += [head, "", f"not run: {st['not_run']}", ""]
            continue
        lines += [head + f"  (ran on {st.get('ok', 0)} cases, {st.get('n_failed', 0)} failed, {st.get('secs', 0)} s)", ""]
        if not mets:
            lines += ["no metric could be measured", ""]
            continue
        lines += ["| metric | value | n |", "|---|---|---|"]
        for k, v in mets.items():
            lines.append(f"| {k} | {v['value']} | {v['n']} |")
        lines.append("")
    return "\n".join(lines)


def compare(a, b):
    rows = []
    for t in sorted(set(a["tools"]) | set(b["tools"]), key=lambda t: ORDER.index(t) if t in ORDER else 99):
        ma, mb = a["tools"].get(t, {}), b["tools"].get(t, {})
        for k in sorted(set(ma) | set(mb)):
            va, vb = (ma.get(k) or {}).get("value"), (mb.get(k) or {}).get("value")
            better = None
            if va is not None and vb is not None and va != vb:
                low = any(s in k for s in LOWER_IS_BETTER)
                better = (vb < va) if low else (vb > va)
            rows.append({"tool": t, "metric": k, "before": va, "after": vb,
                         "n_before": (ma.get(k) or {}).get("n"), "n_after": (mb.get(k) or {}).get("n"),
                         "better": better})
    return rows


def compare_md(rows, a, b):
    lines = [f"# Benchmark: {a.get('dir')} ({a.get('when', '')}) -> {b.get('dir')} ({b.get('when', '')})", "",
             "| tool | metric | before | after | n | |", "|---|---|---|---|---|---|"]
    for r in rows:
        mark = "" if r["better"] is None else ("better" if r["better"] else "worse")
        if r["before"] is None:
            mark = "new"
        lines.append(f"| {r['tool']} | {r['metric']} | {r['before'] if r['before'] is not None else '-'} | "
                     f"{r['after'] if r['after'] is not None else '-'} | {r['n_after'] or r['n_before'] or ''} | {mark} |")
    return "\n".join(lines)


def main(argv=None):
    store.print_utf8()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen")
    g.add_argument("--out", required=True)
    g.add_argument("--seed", type=int, default=1)
    g.add_argument("--cases", default="all")
    g.add_argument("--jobs", type=int, default=max(1, min(6, (os.cpu_count() or 2) // 2)))
    dg = sub.add_parser("degrade")
    dg.add_argument("dir")
    dg.add_argument("--out", required=True)
    dg.add_argument("--scale", type=float, default=0.6)
    dg.add_argument("--crf", type=int, default=32)
    s = sub.add_parser("score")
    s.add_argument("dir")
    s.add_argument("--tools", default="all")
    s.add_argument("--only", help="case names or prefixes, comma separated")
    s.add_argument("--out")
    s.add_argument("--md")
    s.add_argument("--fresh", action="store_true")
    c = sub.add_parser("compare")
    c.add_argument("before")
    c.add_argument("after")
    c.add_argument("--md")
    sub.add_parser("tools")
    a = ap.parse_args(argv)
    if a.cmd in ("gen", "degrade") and not shutil.which("ffmpeg"):
        print("missing: ffmpeg", file=sys.stderr)
        return 3
    if a.cmd == "gen":
        try:
            done = gen(a.out, a.seed, a.cases, a.jobs)
        except ValueError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
        print(f"wrote {len(done)} cases to {a.out}")
        return 0
    if a.cmd == "degrade":
        if not Path(a.dir).is_dir() or not cases_of(a.dir):
            print(f"error: no cases in {a.dir}", file=sys.stderr)
            return 2
        degrade(a.dir, a.out, a.scale, a.crf)
        print(f"wrote degraded cases to {a.out}")
        return 0
    if a.cmd == "score":
        if not Path(a.dir).is_dir() or not cases_of(a.dir):
            print(f"error: no cases in {a.dir}", file=sys.stderr)
            return 2
        bad = [t for t in a.tools.split(",") if a.tools != "all" and t not in RUNNERS]
        if bad:
            print(f"error: unknown tool(s): {', '.join(bad)} (known: {', '.join(ORDER)})", file=sys.stderr)
            return 2
        rep = score(a.dir, a.tools, a.fresh, a.only)
        if a.out:
            store.write_json(a.out, rep)
        md = to_md(rep)
        if a.md:
            Path(a.md).write_text(md, encoding="utf-8")
        print(md)
        return 0
    if a.cmd == "compare":
        A, B = store.read_json(Path(a.before), None), store.read_json(Path(a.after), None)
        if not A or not B:
            print("error: give two report.json files", file=sys.stderr)
            return 2
        md = compare_md(compare(A, B), A, B)
        if a.md:
            Path(a.md).write_text(md, encoding="utf-8")
        print(md)
        return 0
    if a.cmd == "tools":
        for t in ORDER:
            fn, needs = RUNNERS[t]
            print(f"{t:14s} needs {', '.join(needs) or '-'}")
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
