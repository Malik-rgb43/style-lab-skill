#!/usr/bin/env python3
"""Keyframes: turn each layer's per-frame series into what an editor set, the fewest keys [{f, v}] with an ease per
segment, holds, stepped animation and anchors, and keep the error of rebuilding the series from those keys.

    keyframes.py <dir>/layers.json --out <dir>/keyframes.json [--elements elements.json] [--faces measure.json]

Series come from layers.json (x, y, scale, opacity of each layer per frame: on the benchmark these beat the point
tracks on flat graphics, which have too few corners for Lucas-Kanade). --elements (track_elements.py seeded with
`--layers`) adds rotation, which boxes cannot see, and stands in for a layer that has no series.

Per layer and property:
  - moves are found with track_motion.segment_moves (the noise floor, held pictures and the 15-sigma delta rule);
    the series between moves are holds (a hold key at the start of each);
  - each move's progress is fitted with track_motion.fit_bezier and against the motion-speeds library (the
    library curve's id when its value RMSE is within 0.03, else `custom` with its measured keys);
  - stepped_fps: when the property updates in steps (held pictures between changes), the rate of the steps;
  - overshoot / anticipation are extra keys only when measured (the fitted progress goes past 1 or under 0);
  - the series is rebuilt from the keys and the RMSE kept per property; a segment that does not rebuild within
    tolerance (2 % of the frame for x / y, 0.04 for scale and opacity) stays as raw samples (`raw`), never invented.
Anchors per layer (first that fits within 2 %): `attached_to` another layer it moves with (same x / y deltas over
its life), the face box (above / beside / over), the frame (thirds and centre). Sizes as a share of frame height.

Writes keyframes.json (schema "keyframes/1"): {layers: [{id, type, in_f, out_f, props: {x: {keys, moves,
stepped_fps, rmse, raw}}, enter, exit, anchor, size_h}]}. Exit codes: 0 ok, 2 bad input.
"""
import argparse
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import store  # noqa: E402

SCHEMA = "keyframes/1"
PROPS = ("x", "y", "scale", "rotation", "opacity")
MIN_DELTA = {"x": 0.01, "y": 0.01, "scale": 0.04, "rotation": 2.0, "opacity": 0.15}
TOL = {"x": 0.02, "y": 0.02, "scale": 0.04, "rotation": 2.0, "opacity": 0.06}
LIB_RMSE = 0.03
ATTACH_TOL = 0.02


def _num(v):
    return v is not None and isinstance(v, (int, float)) and math.isfinite(v)


def series_from_layer(L):
    """{prop: (frames, values)} from a layers.json layer (gaps filled by holding the last value)."""
    keys = L.get("series_keys") or ["x", "y", "w", "h", "scale", "opacity"]
    ser = L.get("series") or {}
    fs = sorted(int(f) for f in ser)
    out = {}
    for p in ("x", "y", "scale", "opacity"):
        if p not in keys:
            continue
        k = keys.index(p)
        vals, last = [], None
        for f in fs:
            v = ser[str(f)][k]
            if _num(v):
                last = v
            vals.append(last)
        first = next((v for v in vals if v is not None), None)
        if first is None:
            continue
        vals = [first if v is None else v for v in vals]
        out[p] = (fs, vals)
    return out


def series_from_element(e):
    tr = e.get("track") or {}
    if not tr:
        return {}
    fps = tr.get("fps") or 30.0
    f0 = int(round(tr["t0"] * fps))
    n = len(tr.get("x") or [])
    fs = list(range(f0, f0 + n))
    return {p: (fs, list(tr[p])) for p in PROPS if tr.get(p) and len(tr[p]) == n}


def _speeds():
    try:
        import track_elements as te
        return te._speeds()
    except Exception:
        return None


def fit_move(vals, i0, i1, spd):
    import numpy as np
    import track_motion as tm
    seg = np.asarray(vals[i0:i1 + 1], float)
    delta = float(seg[-1] - seg[0])
    if abs(delta) < 1e-9:
        return None
    prog = (seg - seg[0]) / delta
    bez, rmse = tm.fit_bezier(prog)
    out = {"bezier": list(bez), "bezier_rmse": round(float(rmse), 4), "ease_name": tm.nearest_named(bez),
           "overshoot": round(float(max(0.0, prog.max() - 1.0)), 4),
           "anticipation": round(float(max(0.0, -prog.min())), 4)}
    if spd:
        S, C, pre = spd
        import track_elements as te
        ts = list(np.linspace(0.0, 1.0, len(prog)))
        try:
            grid = np.interp(te.PREFILTER_GRID, ts, prog)
            near = np.argsort(np.sqrt(((pre["table"] - grid) ** 2).mean(axis=1)))[:te.PREFILTER_N]
            sub = dict(pre["lib"], curves=[pre["curves"][k] for k in near])
            got = S.fit(sub, C.fit_series(ts, [float(x) for x in prog]), n=3)
            best = got["nearest"][0]
            out["curve"] = best["id"] if best["value_rmse"] <= LIB_RMSE else "custom"
            out["curve_near"] = [{"id": c["id"], "rmse": round(c["value_rmse"], 4)} for c in got["nearest"]]
            out["family"] = next((c.get("family") for c in pre["curves"] if c["id"] == best["id"]), None)
        except Exception as e:
            out["curve"] = "custom"
            out["fit_error"] = str(e)[:100]
    else:
        out["curve"] = "custom"
    if out["curve"] == "custom":
        grid = np.linspace(0, 1, 13)
        out["keys_norm"] = [[round(float(g), 4), round(float(v), 4)]
                            for g, v in zip(grid, np.interp(grid, np.linspace(0, 1, len(prog)), prog))]
    return out


def curve_value(m, x):
    import numpy as np
    import track_motion as tm
    if m.get("curve") and m["curve"] != "custom":
        spd = _speeds_cache()
        if spd:
            S, C, pre = spd
            c = next((c for c in pre["curves"] if c["id"] == m["curve"]), None)
            if c:
                return np.array([C.value(c["curve"], float(v)) for v in x])
    if m.get("keys_norm"):
        k = np.asarray(m["keys_norm"], float)
        return np.interp(x, k[:, 0], k[:, 1])
    return tm.bezier_y(np.asarray(x, float), m["bezier"])


_SPD = {"v": False}


def _speeds_cache():
    if _SPD["v"] is False:
        _SPD["v"] = _speeds()
    return _SPD["v"]


def stepped_rate(vals, fps):
    """The rate of held pictures inside moves: fps / median run length of equal values (None when smooth)."""
    import numpy as np
    v = np.asarray(vals, float)
    d = np.abs(np.diff(v))
    if len(d) < 6:
        return None
    moving = d > 1e-4
    if moving.sum() < 3:
        return None
    runs, cur = [], 0
    for i in range(len(d)):
        if d[i] <= 1e-4 * max(1.0, abs(v).max()):
            cur += 1
        else:
            if cur:
                runs.append(cur + 1)
            cur = 0
    held = [r for r in runs if r <= 4]
    active = int(moving.sum())
    if len(held) >= 3 and len(held) >= 0.3 * active:
        return round(fps / float(np.median(held)), 2)
    return None


def keys_for(prop, fs, vals, fps, spd):
    import numpy as np
    import track_motion as tm
    v = np.asarray(vals, float)
    if len(v) < 3:
        return None
    segs = [(a, b) for a, b in tm.segment_moves(v, fps, min_delta=MIN_DELTA.get(prop, 0.0)) if b - a >= 2]
    keys, moves = [], []
    last_end = 0
    for a, b in segs:
        if a > last_end or not keys:
            keys.append({"f": fs[last_end], "v": round(float(v[last_end]), 5), "ease": "hold"})
        fm = fit_move(v, a, b, spd)
        if not fm:
            continue
        keys.append({"f": fs[a], "v": round(float(v[a]), 5), "ease": fm["curve"]})
        keys.append({"f": fs[b], "v": round(float(v[b]), 5), "ease": "hold"})
        moves.append(dict(fm, f0=fs[a], f1=fs[b], dur_f=fs[b] - fs[a], delta=round(float(v[b] - v[a]), 5),
                          t0=round(fs[a] / fps, 4), prop=prop))
        last_end = b
    if not keys:
        keys = [{"f": fs[0], "v": round(float(np.median(v)), 5), "ease": "hold"}]
    # rebuild and keep the error
    rebuilt = np.full(len(v), keys[0]["v"])
    for m in moves:
        i0, i1 = fs.index(m["f0"]), fs.index(m["f1"])
        x = np.linspace(0, 1, i1 - i0 + 1)
        rebuilt[i0:i1 + 1] = v[i0] + (v[i1] - v[i0]) * curve_value(m, x)
        rebuilt[i1 + 1:] = v[i1]
    err = float(np.sqrt(np.mean((rebuilt - v) ** 2)))
    raw = None
    if err > TOL[prop]:
        raw = [round(float(x), 5) for x in v]
    return {"keys": keys, "moves": moves, "rmse": round(err, 5), "raw": raw,
            "stepped_fps": stepped_rate(v, fps)}


def anchor_of(L, all_layers, faces=None):
    rb = L.get("rest_box") or [0, 0, 0, 0]
    cx, cy = rb[0] + rb[2] / 2.0, rb[1] + rb[3] / 2.0
    for o in all_layers:
        if o["id"] == L["id"] or o.get("shot") != L.get("shot"):
            continue
        common = sorted(set(L.get("boxes", {})) & set(o.get("boxes", {})), key=int)
        if len(common) < 6:
            continue
        dx = [L["boxes"][f][0] - o["boxes"][f][0] for f in common]
        dy = [L["boxes"][f][1] - o["boxes"][f][1] for f in common]
        moved = max(abs(o["boxes"][common[-1]][0] - o["boxes"][common[0]][0]),
                    abs(o["boxes"][common[-1]][1] - o["boxes"][common[0]][1]))
        if moved > 0.03 and max(dx) - min(dx) <= ATTACH_TOL and max(dy) - min(dy) <= ATTACH_TOL:
            return {"kind": "attached", "to": o["id"], "offset": [round(sum(dx) / len(dx), 4), round(sum(dy) / len(dy), 4)]}
    fb = (faces or {}).get("box_median") if faces else None
    if isinstance(fb, list) and len(fb) == 4 and (faces.get("share") or 0) >= 0.4:
        fx, fy, fw, fh = fb
        place = "above face" if cy < fy else "below face" if cy > fy + fh * 1.5 else \
            ("left of face" if cx < fx else "right of face" if cx > fx + fw else "over face")
        return {"kind": "face", "place": place, "offset": [round(cx - (fx + fw / 2), 4), round(cy - (fy + fh / 2), 4)]}
    col = "left third" if cx < 1 / 3 else "right third" if cx > 2 / 3 else "centre"
    row = "top" if cy < 1 / 3 else "bottom" if cy > 2 / 3 else "middle"
    return {"kind": "frame", "place": f"{row} {col}", "centre": [round(cx, 4), round(cy, 4)]}


def run(layers_doc, elements=None, faces=None):
    fps = layers_doc.get("fps") or 30.0
    spd = _speeds_cache()
    els = {e["id"]: e for e in (elements or {}).get("elements") or []}
    out = []
    for L in layers_doc.get("layers") or []:
        if "vignette" in (L.get("from") or []):
            out.append({"id": L["id"], "type": L["type"], "in_f": L["in_f"], "out_f": L["out_f"], "props": {},
                        "enter": None, "exit": None, "anchor": {"kind": "frame", "place": "full frame"},
                        "size_h": 1.0, "source": "none"})
            continue
        e = els.get(L["id"])
        ser = series_from_layer(L)
        src = "layers"
        es = series_from_element(e) if e else {}
        if not ser and es:
            ser, src = es, "elements"
        elif "rotation" in es:  # boxes cannot see rotation: the point tracks can
            ser["rotation"] = es["rotation"]
            src = "layers + elements rotation"
        props = {}
        for p, (fs, vals) in ser.items():
            k = keys_for(p, fs, vals, fps, spd)
            if k:
                props[p] = k
        moves = sorted((m for p in props.values() for m in p["moves"]), key=lambda m: m["f0"])
        enter = [m for m in moves if m["f0"] - L["in_f"] <= 4]
        exit_ = [m for m in moves if L["out_f"] - m["f1"] <= 4 and m not in enter]
        out.append({"id": L["id"], "type": L["type"], "in_f": L["in_f"], "out_f": L["out_f"], "source": src,
                    "props": props, "enter": summary(enter), "exit": summary(exit_),
                    "anchor": anchor_of(L, layers_doc.get("layers") or [], faces),
                    "size_h": round((L.get("rest_box") or [0, 0, 0, 0])[3], 4)})
    return {"schema": SCHEMA, "fps": fps, "layers": out, "curves_from": "motion-speeds" if spd else "bezier only"}


def summary(ms):
    if not ms:
        return None
    main = max(ms, key=lambda m: m["dur_f"])
    props = sorted({m["prop"] for m in ms})
    label = entrance_label(ms)
    return {"f0": min(m["f0"] for m in ms), "dur_f": main["dur_f"], "props": props, "curve": main.get("curve"),
            "family": main.get("family"), "bezier": main["bezier"], "label": label,
            "overshoot": max(m["overshoot"] for m in ms)}


def entrance_label(ms):
    by = {m["prop"]: m for m in ms}
    if "scale" in by:
        return "pop-overshoot" if by["scale"]["overshoot"] > 0.02 else "scale"
    for p, (neg, pos) in (("x", ("l", "r")), ("y", ("u", "d"))):
        if p in by:
            return "slide-" + (pos if by[p]["delta"] > 0 else neg)
    if "opacity" in by:
        return "fade"
    return "cut"


def bench_score(acc, truth, doc, rd):
    import bench
    import layers as LY
    lay = store.read_json(Path(rd) / "layers.json", None) if rd else None
    if not doc or not lay:
        return
    kmap = {k["id"]: k for k in doc.get("layers") or []}
    for T, F, _m in LY.match(truth, lay):
        K = kmap.get(F["id"])
        en = T.get("enter")
        if not K or not en:
            continue
        ke = K.get("enter")
        acc.ratio("keyframes.enter_found", int(bool(ke)), 1)
        if not ke:
            continue
        acc.add("keyframes.enter_start_err_f", abs(ke["f0"] - en["f0"]))
        acc.add("keyframes.enter_dur_err_f", abs(ke["dur_f"] - en["dur_f"]))
        acc.ratio("keyframes.enter_label_acc", int(ke["label"] == en["label"]), 1)
        acc.ratio("keyframes.curve_family_hit", int(bool(ke.get("family")) and ke["family"] == en["family"]), 1)
        acc.ratio("keyframes.curve_exact_hit", int(ke.get("curve") == en["curve"]), 1)
        mv = max((m for p in K["props"].values() for m in p["moves"] if m["f0"] == ke["f0"]),
                 key=lambda m: m["dur_f"], default=None)
        if mv:
            acc.add("keyframes.curve_rmse", bench.curve_rmse(en["curve"], dict(mv, custom_curve=None)))
        if T.get("stepped_fps"):
            st = [p.get("stepped_fps") for p in K["props"].values() if p.get("stepped_fps")]
            acc.ratio("keyframes.stepped_hit", int(bool(st)), 1)
        else:
            acc.ratio("keyframes.smooth_kept", int(not any(p.get("stepped_fps") for p in K["props"].values())), 1)
        if T.get("attached_to"):
            acc.ratio("keyframes.attached_hit", int(K["anchor"]["kind"] == "attached"), 1)
    for K in doc.get("layers") or []:
        for p in K["props"].values():
            acc.ratio("keyframes.rebuilt_within_tol", int(p["raw"] is None), 1)


def main(argv=None):
    store.print_utf8()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("layers")
    ap.add_argument("--out", required=True)
    ap.add_argument("--elements")
    ap.add_argument("--faces", help="measure.json (its faces_summary places the face anchor)")
    a = ap.parse_args(argv)
    lay = store.read_json(Path(a.layers), None)
    if not lay or lay.get("schema") != "layers/1":
        print(f"error: not a layers.json: {a.layers}", file=sys.stderr)
        return 2
    els = store.read_json(Path(a.elements), None) if a.elements else None
    faces = (store.read_json(Path(a.faces), None) or {}).get("faces_summary") if a.faces else None
    doc = run(lay, els, faces)
    store.write_json(a.out, doc)
    n = sum(len(p["moves"]) for L in doc["layers"] for p in L["props"].values())
    print(f"wrote {a.out}: {len(doc['layers'])} layers, {n} moves; curves from {doc['curves_from']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
