#!/usr/bin/env python3
"""Per-element motion of one video: every element that pulls the eye, tracked by its own points, with x, y, scale,
rotation and opacity per frame, the camera taken out, each move fitted to a cubic bezier and to the nearest measured
speed curve of the motion-speeds skill.

track_motion.py finds moves from what changes on screen; this tool starts from WHAT the element is (a box with a
label, from content.json or given by hand) and follows that one thing through its shot, so a card, a word or a
product keeps its identity and its real speed curve.

    track_elements.py <video> --out <dir>/elements.json [--layers layers.json] [--content content.json] [--measure measure.json]
                      [--boxes boxes.json] [--motion motion.json] [--width 480]

Seeds (where each element is and when), first found wins:
  --layers    layers.json of layers.py (one seed per layer at its rest frame, ids kept: keyframes.py --elements
              joins the tracks back to the layers)
  --boxes     [{id?, label, t, box_2d: [ymin, xmin, ymax, xmax] 0..1000}]
  --content   content.json frames[].elements (the same label in following frames is one element; first sighting)
  --measure   measure.json text boxes with h_pct >= 4 ([x, y, w, h] fractions), one per box position
Shots come from measure.json "cuts_model" (shots.py) when present, else its "cuts"; an element is followed back to
its shot's start and forward to its end, so its entrance and exit are inside the track.

How (engine opencv, free and local): Shi-Tomasi corners inside the box (a 6x6 grid when the box is flat), pyramidal
Lucas-Kanade frame to frame with a forward-backward check (error under 1 px); a RANSAC similarity per step gives the
element's translation, scale and rotation. The camera is the same fit on the points outside the element; the
element's own motion is its screen motion with the camera's taken out (`local`). Opacity is the box's contrast
against a ring around it, relative to the seed frame. A track stops when fewer than 4 points survive.
CoTracker3 (denser, occlusion-aware point tracks) is pinned in fetch_model.py but not wired: it needs the
`cotracker` package and torch on the CPU, and its weights are CC-BY-NC 4.0 (non-commercial only).

Moves: track_motion.segment_moves on each property; a move needs 4+ frames, a change of at least 2 % of the frame
(x, y), 5 % scale, 2 degrees or 0.3 opacity, and a bezier fit within 0.08 rmse (else it is jitter); per move the bezier fit (track_motion.fit_bezier), the
nearest named ease and the nearest curves of the motion-speeds library (its speeds.fit, in process, on the 12
library curves nearest by value: a vectorised pre-filter, since the full fit is pure Python). The library
is found at $MOTION_SPEEDS_DIR or ~/.claude/skills/motion-speeds; without it the speed fit is not_run.

What top edits do, measured per element: the full per-frame curves (track: x, y, scale, rotation, opacity with
the camera out, plus screen_x / screen_y); per move a "custom_curve" (the measured keys in motion-speeds format)
when the nearest library curve is more than 0.03 off; per position move "blur" (the sharpness drop at peak speed
against the frame before, and the peak px per frame); "arcs" (how far an x+y path bows from the straight line);
"parallax" (its motion against the camera's: 1 = the background plane) and "follow_through" (scale / rotation
still settling after the position move ends). Across elements: "depth_layers" (elements of a shot grouped by
parallax factor) and "linked" (moves of different elements on the same property and direction starting within
0.5 s: the offset in frames and the overlap share, i.e. the stagger and overlapping action).

Writes elements.json (schema "elements/1") and, with --motion, motion.json "elements_v2" (the same list).
Exit codes: 0 ok, 2 bad input or no seeds, 3 a tool is missing (cv2, numpy, ffmpeg).
"""
import argparse
import importlib.util
import json
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import store  # noqa: E402

SCHEMA = "elements/1"
MIN_POINTS = 4
FB_MAX_PX = 1.0
TEXT_MIN_H_PCT = 4.0
PROPS = ("x", "y", "scale", "rotation", "opacity")
MIN_MOVE_F = 4
MIN_DELTA = {"x": 0.02, "y": 0.02, "scale": 0.05, "rotation": 2.0, "opacity": 0.3}
MAX_FIT_RMSE = 0.08
CUSTOM_RMSE = 0.03
LINK_WINDOW_S = 0.5
DEPTH_GAP = 0.2
PREFILTER_GRID = [i / 40 for i in range(41)]
PREFILTER_N = 12  # the library's own fit runs on the 12 curves nearest by value (it is pure Python: ~3 s per move)


class BadInput(ValueError):
    pass


# ------------------------------------------------------------------ seeds

def _box_from_2d(b):
    ymin, xmin, ymax, xmax = [float(v) / 1000.0 for v in b]
    return [xmin, ymin, xmax - xmin, ymax - ymin]


def _same_box(a, b, tol=0.08):
    return all(abs(a[i] - b[i]) <= tol for i in range(4))


def seeds_from_boxes(items):
    out = []
    for k, it in enumerate(items or []):
        b = it.get("box_2d")
        if isinstance(b, list) and len(b) == 4 and isinstance(it.get("t"), (int, float)):
            out.append({"id": it.get("id") or f"b{k}", "label": it.get("label") or "", "kind": it.get("kind") or "",
                        "t": float(it["t"]), "box": _box_from_2d(b), "from": "boxes"})
    return out


def seeds_from_content(doc):
    """First sighting of each element; the same label at a near box in a following frame read is the same one."""
    out, live = [], []
    for f in sorted((doc or {}).get("frames") or [], key=lambda f: f.get("t", 0)):
        seen = []
        for e in f.get("elements") or []:
            b = e.get("box_2d")
            if not (isinstance(b, list) and len(b) == 4):
                continue
            box = _box_from_2d(b)
            key = (str(e.get("kind")), str(e.get("label", "")).strip().lower())
            hit = next((s for s in live if s["key"] == key and _same_box(s["last"], box, 0.25)), None)
            if hit:
                hit["last"] = box
                seen.append(hit)
                continue
            s = {"id": f"c{len(out)}", "label": e.get("label", ""), "kind": e.get("kind", ""), "t": float(f["t"]),
                 "box": box, "from": "content", "key": key, "last": box}
            out.append(s)
            seen.append(s)
        live = seen
    for s in out:
        s.pop("key")
        s.pop("last")
    return out


def seeds_from_layers(doc):
    """One seed per layer of layers.json (its box at the rest frame); the overlay of the whole frame is skipped."""
    out = []
    for L in (doc or {}).get("layers") or []:
        s = L.get("seed")
        if not s or L.get("type") == "overlay":
            continue
        out.append({"id": L["id"], "label": L.get("text") or L["type"], "kind": L["type"], "t": float(s["t"]),
                    "box": _box_from_2d(s["box_2d"]), "from": "layers"})
    return out


def seeds_from_measure(m):
    out, last = [], []
    for b in sorted(((m or {}).get("text") or {}).get("boxes") or [], key=lambda b: b.get("t", 0)):
        box = b.get("box")
        if not (isinstance(box, list) and len(box) == 4) or (b.get("h_pct") or 0) < TEXT_MIN_H_PCT:
            continue
        if any(_same_box(box, x[1], 0.04) and b["t"] - x[0] < 1.0 for x in last):
            last = [(b["t"], box) if _same_box(box, x[1], 0.04) else x for x in last]
            continue
        out.append({"id": f"t{len(out)}", "label": "text", "kind": "text", "t": float(b["t"]), "box": list(box),
                    "from": "measure"})
        last.append((b["t"], box))
    return out


def shot_edges(m, dur):
    cm = (m or {}).get("cuts_model")
    cuts = cm.get("cuts") if isinstance(cm, dict) else (m or {}).get("cuts")
    edges = [0.0]
    for c in cuts or []:
        if not isinstance(c, dict) or c.get("kind") == "jump" or not isinstance(c.get("t"), (int, float)):
            continue
        edges.append(float(c.get("t_end") or c["t"]))
    edges.append(dur)
    return sorted(set(edges))


# ------------------------------------------------------------------ tracking

def _cv():
    import cv2
    return cv2


def _points_in(gray, box, mask_out=None):
    """Corners inside the box (pixel coords, float32 [n,1,2]); a grid when the box has too few."""
    import numpy as np
    cv2 = _cv()
    h, w = gray.shape
    x0, y0 = max(0, int(box[0] * w)), max(0, int(box[1] * h))
    x1, y1 = min(w, int((box[0] + box[2]) * w)), min(h, int((box[1] + box[3]) * h))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    mask = np.zeros_like(gray)
    mask[y0:y1, x0:x1] = 255
    if mask_out is not None:
        mask[mask_out > 0] = 0
    p = cv2.goodFeaturesToTrack(gray, maxCorners=80, qualityLevel=0.01, minDistance=3, mask=mask, blockSize=5)
    if p is None or len(p) < 8:
        xs, ys = np.linspace(x0 + 2, x1 - 3, 6), np.linspace(y0 + 2, y1 - 3, 6)
        grid = np.array([[[x, y]] for y in ys for x in xs], np.float32)
        p = grid if p is None else np.concatenate([p.astype(np.float32), grid])
    return p.astype(np.float32)


def _lk(a, b, pts):
    """Points tracked a -> b with a forward-backward check: (good old, good new)."""
    import numpy as np
    cv2 = _cv()
    if pts is None or len(pts) == 0:
        return pts, pts
    lk = dict(winSize=(21, 21), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    nb, st, _ = cv2.calcOpticalFlowPyrLK(a, b, pts, None, **lk)
    back, st2, _ = cv2.calcOpticalFlowPyrLK(b, a, nb, None, **lk)
    err = np.linalg.norm((pts - back).reshape(-1, 2), axis=1)
    ok = (st.reshape(-1) == 1) & (st2.reshape(-1) == 1) & (err < FB_MAX_PX)
    return pts[ok], nb[ok]


def _sim(p0, p1):
    """(dx, dy, scale, rotation_deg) of the similarity p0 -> p1, or None."""
    cv2 = _cv()
    if p0 is None or len(p0) < MIN_POINTS:
        return None
    M, inl = cv2.estimateAffinePartial2D(p0, p1, method=cv2.RANSAC, ransacReprojThreshold=2.0)
    if M is None:
        return None
    s = math.hypot(M[0, 0], M[1, 0])
    return float(M[0, 2]), float(M[1, 2]), s, math.degrees(math.atan2(M[1, 0], M[0, 0])), M


def _contrast(gray, box):
    import numpy as np
    h, w = gray.shape
    x0, y0 = max(0, int(box[0] * w)), max(0, int(box[1] * h))
    x1, y1 = min(w, int((box[0] + box[2]) * w)), min(h, int((box[1] + box[3]) * h))
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    inner = gray[y0:y1, x0:x1].astype(float)
    pad = max(3, int(0.15 * max(x1 - x0, y1 - y0)))
    X0, Y0, X1, Y1 = max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad)
    ring = gray[Y0:Y1, X0:X1].astype(float)
    ring_mean = (ring.sum() - inner.sum()) / max(1, ring.size - inner.size)
    return float(np.abs(inner - ring_mean).mean() + inner.std())


def _box_mask(shape, box, grow=0.05):
    import numpy as np
    h, w = shape
    m = np.zeros(shape, np.uint8)
    x0, y0 = max(0, int((box[0] - grow) * w)), max(0, int((box[1] - grow) * h))
    x1, y1 = min(w, int((box[0] + box[2] + grow) * w)), min(h, int((box[1] + box[3] + grow) * h))
    m[y0:y1, x0:x1] = 255
    return m


def track_one(frames, seed_f, f0, f1, box):
    """Follow one element from frame seed_f back to f0 and forward to f1 (inclusive). Returns {frame: state}."""
    h, w = frames[0].shape
    cx, cy = box[0] + box[2] / 2, box[1] + box[3] / 2
    base_c = _contrast(frames[seed_f], box) or 1.0
    st = {seed_f: {"x": cx, "y": cy, "scale": 1.0, "rotation": 0.0, "opacity": 1.0,
                   "cam_dx": 0.0, "cam_dy": 0.0, "cam_scale": 1.0, "cam_rot": 0.0, "box": list(box)}}
    for direction, stop in ((1, f1), (-1, f0)):
        cur = dict(st[seed_f])
        pts = _points_in(frames[seed_f], box)
        bg = _points_in(frames[seed_f], [0, 0, 1, 1], mask_out=_box_mask((h, w), box))
        f = seed_f
        while f != stop:
            g = f + direction
            a, b = frames[f], frames[g]
            p0, p1 = _lk(a, b, pts)
            el = _sim(p0, p1)
            if el is None:
                break
            q0, q1 = _lk(a, b, bg)
            cam = _sim(q0, q1)
            dx, dy, s, r, _ = el
            cur = dict(cur)
            cur["x"] += dx / w
            cur["y"] += dy / h
            cur["scale"] *= s
            cur["rotation"] += r
            if cam is not None:
                cur["cam_dx"] += cam[0] / w
                cur["cam_dy"] += cam[1] / h
                cur["cam_scale"] *= cam[2]
                cur["cam_rot"] += cam[3]
            bw, bh = box[2] * cur["scale"], box[3] * cur["scale"]
            cur["box"] = [cur["x"] - bw / 2, cur["y"] - bh / 2, bw, bh]
            c = _contrast(b, cur["box"])
            cur["opacity"] = round(min(1.5, (c or 0.0) / base_c), 4)
            st[g] = cur
            pts = p1.reshape(-1, 1, 2)
            bg = q1.reshape(-1, 1, 2) if q1 is not None and len(q1) >= MIN_POINTS else \
                _points_in(b, [0, 0, 1, 1], mask_out=_box_mask((h, w), cur["box"]))
            if len(pts) < MIN_POINTS:
                break
            f = g
    return st


# ------------------------------------------------------------------ moves

def _speeds():
    d = os.environ.get("MOTION_SPEEDS_DIR")
    root = Path(d) if d else Path.home() / ".claude" / "skills" / "motion-speeds"
    sp = root / "scripts" / "speeds.py"
    if not sp.is_file():
        return None
    sys.path.insert(0, str(sp.parent))
    try:
        import numpy as np
        import speeds as S
        import curves as C
        lib = S.lib()
        usable = [c for c in lib["curves"] if c.get("family") != "loop"]
        table = np.array([[C.value(c["curve"], x) for x in PREFILTER_GRID] for c in usable], float)
        return S, C, {"lib": lib, "curves": usable, "table": table}
    except Exception:
        return None


def custom_curve(ts, prog, n=13):
    """The measured move as a motion-speeds custom curve: {"kind": "keys", "keys": [[t, v, [0, 0, 1, 1]] ...]}
    (n keys, linear between them), usable with speeds.py export / compare like a library curve."""
    import numpy as np
    grid = np.linspace(0.0, 1.0, n)
    vals = np.interp(grid, ts, prog)
    return {"kind": "keys", "keys": [[round(float(t), 4), round(float(v), 4), [0, 0, 1, 1]]
                                     for t, v in zip(grid, vals)]}


def _sharpness(gray, box):
    import numpy as np
    cv2 = _cv()
    h, w = gray.shape
    x0, y0 = max(0, int(box[0] * w)), max(0, int(box[1] * h))
    x1, y1 = min(w, int((box[0] + box[2]) * w)), min(h, int((box[1] + box[3]) * h))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    return float(np.var(cv2.Laplacian(gray[y0:y1, x0:x1], cv2.CV_64F)))


def add_blur(moves, frames, st, fps):
    """Per position move: how much the element's edges soften at its peak speed against the frame just before
    (or after) the move (sharpness_drop 0..1, Laplacian variance inside its box) and its peak speed in px per
    frame at the analysis width. A fast move with no drop has no motion blur (an AI tell when the speed is high)."""
    import numpy as np
    h, w = frames[0].shape
    for m in moves:
        if m["prop"] not in ("x", "y"):
            continue
        f0, f1 = int(round(m["t0"] * fps)), int(round(m["t1"] * fps))
        span = [f for f in range(f0, f1 + 1) if f in st]
        if len(span) < 3:
            continue
        sx = np.array([st[f]["x"] * w for f in span])
        sy = np.array([st[f]["y"] * h for f in span])
        sp = np.hypot(np.diff(sx), np.diff(sy))
        pk = span[int(np.argmax(sp)) + 1]
        rest = next((f for f in (f0 - 1, f0 - 2, f1 + 1, f1 + 2) if f in st), None)
        a = _sharpness(frames[pk], st[pk]["box"])
        b = _sharpness(frames[rest], st[rest]["box"]) if rest is not None else None
        m["blur"] = {"peak_px_per_f": round(float(sp.max()), 2), "analysis_width": w,
                     "sharpness_drop": round(float(np.clip(1 - a / b, 0, 1)), 3) if a is not None and b else None}


def arcs(moves, st, idx, fps):
    """Moves where x and y change together: how far the path bows from the straight line (arc_ratio = the largest
    distance from the chord over the chord's length; 0 = straight), to which side and where."""
    import numpy as np
    out = []
    xs = [m for m in moves if m["prop"] == "x"]
    for my in (m for m in moves if m["prop"] == "y"):
        for mx in xs:
            if min(mx["t1"], my["t1"]) - max(mx["t0"], my["t0"]) < 3 / fps:
                continue
            t0, t1 = min(mx["t0"], my["t0"]), max(mx["t1"], my["t1"])
            fr = [f for f in idx if t0 * fps - 0.5 <= f <= t1 * fps + 0.5]
            if len(fr) < 4:
                continue
            P = np.array([[st[f]["x"], st[f]["y"]] for f in fr])
            c = P[-1] - P[0]
            L = float(np.hypot(*c))
            if L < 0.02:
                continue
            d = (c[0] * (P[:, 1] - P[0, 1]) - c[1] * (P[:, 0] - P[0, 0])) / L
            k = int(np.argmax(np.abs(d)))
            out.append({"t0": round(t0, 4), "t1": round(t1, 4), "arc_ratio": round(abs(float(d[k])) / L, 4),
                        "side": "left" if d[k] > 0 else "right", "peak_at": round(k / max(1, len(fr) - 1), 3)})
    return out


def parallax(st, idx):
    """The element's motion against the camera's over its track: its screen displacement along the camera's,
    over the camera's (1 = moves with the background plane, under 1 = farther, over 1 = nearer). None when the
    camera moves under 2 % of the frame."""
    import numpy as np
    a, b = st[idx[0]], st[idx[-1]]
    cam = np.array([b["cam_dx"] - a["cam_dx"], b["cam_dy"] - a["cam_dy"]])
    n2 = float(cam @ cam)
    if n2 < 0.02 ** 2:
        return None
    scr = np.array([b["x"] - a["x"], b["y"] - a["y"]])
    return round(float(scr @ cam / n2), 3)


def depth_layers(els):
    """Elements grouped by parallax factor (a new layer where the sorted factors jump by DEPTH_GAP or more)."""
    rows = sorted((e["parallax"], e["id"]) for e in els if e.get("parallax") is not None)
    layers, cur = [], []
    for f, i in rows:
        if cur and f - cur[-1][0] > DEPTH_GAP:
            layers.append(cur)
            cur = []
        cur.append((f, i))
    if cur:
        layers.append(cur)
    return [{"factor": round(sum(f for f, _ in g) / len(g), 3), "elements": [i for _, i in g]} for g in layers]


def linked(els, fps):
    """Pairs of elements whose moves on the same property and in the same direction start within LINK_WINDOW_S:
    the offset between them in frames and how much the two moves overlap (overlap_share of the shorter one): the
    stagger and overlapping action, never all on one frame, never an even step."""
    out = []
    moves = [(e["id"], m) for e in els for m in e["moves"]]
    for i, (ea, a) in enumerate(moves):
        for eb, b in moves[i + 1:]:
            if ea == eb or a["prop"] != b["prop"] or (a["delta"] > 0) != (b["delta"] > 0):
                continue
            if abs(b["t0"] - a["t0"]) > LINK_WINDOW_S:
                continue
            lead_a = a["t0"] <= b["t0"]
            lead, follow = (a, b) if lead_a else (b, a)
            ov = min(a["t1"], b["t1"]) - max(a["t0"], b["t0"])
            short = min(a["dur_s"], b["dur_s"]) or 1e-9
            out.append({"lead": ea if lead_a else eb, "follow": eb if lead_a else ea, "prop": a["prop"],
                        "t0": lead["t0"], "offset_f": int(round((follow["t0"] - lead["t0"]) * fps)),
                        "overlap_share": round(max(0.0, ov) / short, 3)})
    out.sort(key=lambda r: (r["t0"], r["offset_f"]))
    return out


def follow_through(moves, fps):
    """After a position move, the scale / rotation moves that start inside it and end after it: how many frames
    the element keeps settling (follow-through)."""
    out = []
    for p in (m for m in moves if m["prop"] in ("x", "y")):
        for o in (m for m in moves if m["prop"] in ("scale", "rotation")):
            if p["t0"] <= o["t0"] <= p["t1"] and o["t1"] > p["t1"]:
                out.append({"after": p["prop"], "prop": o["prop"], "t": p["t1"],
                            "frames": int(round((o["t1"] - p["t1"]) * fps))})
    return out


def series_of(st, prop, frames_idx, camera_out=True):
    out = []
    for f in frames_idx:
        s = st[f]
        v = s[prop]
        if camera_out:
            if prop == "x":
                v -= s["cam_dx"]
            elif prop == "y":
                v -= s["cam_dy"]
            elif prop == "scale":
                v /= s["cam_scale"] or 1.0
            elif prop == "rotation":
                v -= s["cam_rot"]
        out.append(v)
    return out


def moves_of(values, fps, prop, t_first, spd):
    import numpy as np
    import track_motion as tm
    v = np.asarray(values, float)
    out = []
    unit = {"x": "frame", "y": "frame", "scale": "x", "rotation": "deg", "opacity": "x"}[prop]
    for i0, i1 in tm.segment_moves(v, fps):
        if i1 - i0 < MIN_MOVE_F:
            continue
        seg = v[i0:i1 + 1]
        delta = float(seg[-1] - seg[0])
        if abs(delta) < MIN_DELTA[prop]:
            continue
        prog = (seg - seg[0]) / delta
        bez, rmse = tm.fit_bezier(prog)
        if rmse > MAX_FIT_RMSE:  # jitter or a broken track, not a designed move
            continue
        sp = np.abs(np.diff(seg)) * fps
        mv = {"prop": prop, "t0": round(t_first + i0 / fps, 4), "t1": round(t_first + i1 / fps, 4),
              "dur_f": int(i1 - i0), "dur_s": round((i1 - i0) / fps, 4), "delta": round(delta, 5), "unit": unit,
              "peak_at": round(float(np.argmax(sp)) / max(1, len(sp) - 1), 3),
              "overshoot": round(float(max(0.0, prog.max() - 1.0)), 4),
              "bezier": list(bez), "rmse": round(float(rmse), 5), "ease_name": tm.nearest_named(bez),
              "custom_ease": tm.custom_ease(bez)}
        if spd:
            S, C, pre = spd
            ts = list(np.linspace(0.0, 1.0, len(prog)))
            try:
                on_grid = np.interp(PREFILTER_GRID, ts, prog)
                near = np.argsort(np.sqrt(((pre["table"] - on_grid) ** 2).mean(axis=1)))[:PREFILTER_N]
                sub = dict(pre["lib"], curves=[pre["curves"][k] for k in near])
                got = S.fit(sub, C.fit_series(ts, [float(x) for x in prog]), n=3)
                mv["speed_curve"] = got["nearest"][0]["id"]
                mv["speed_curves"] = [{k: c[k] for k in ("id", "value_rmse", "speed_shape_rmse")}
                                      for c in got["nearest"]]
                mv["speed_profile"] = got["measured_profile"]
                mv["speed_exact"] = bool(got.get("exact"))
                if got["nearest"][0]["value_rmse"] > CUSTOM_RMSE:  # no library curve is close: keep the real one
                    mv["custom_curve"] = custom_curve(ts, prog)
            except Exception as e:  # a degenerate series: keep the bezier, say why the library fit is missing
                mv["speed_curve"] = None
                mv["speed_fit_error"] = str(e)[:120]
        out.append(mv)
    return out


# ------------------------------------------------------------------ main

def analyse(video, seeds, measure=None, width=480, engine="opencv"):
    import numpy as np
    import measure_video
    frames, fps = measure_video.decode_gray(video, width)
    n = len(frames)
    if n < 3:
        raise BadInput("the video has fewer than 3 frames")
    dur = n / fps
    edges = shot_edges(measure, dur)
    spd = _speeds()
    not_run = [] if spd else ["speed_fit (motion-speeds skill not found)"]
    els = []
    for s in seeds:
        sf = min(n - 1, max(0, int(round(s["t"] * fps))))
        lo = max([e for e in edges if e <= s["t"] + 1e-6] or [0.0])
        hi = min([e for e in edges if e > s["t"] + 1e-6] or [dur])
        f0, f1 = int(math.ceil(lo * fps)), min(n - 1, int(math.floor(hi * fps)) - 1)
        f0 = min(f0, sf)
        f1 = max(f1, sf)
        st = track_one(frames, sf, f0, f1, s["box"])
        idx = sorted(st)
        if len(idx) < 3:
            els.append(dict(s, frames=len(idx), track=None, moves=[], note="lost at once"))
            continue
        t_first = idx[0] / fps
        moves = []
        for p in PROPS:
            moves += moves_of(series_of(st, p, idx), fps, p, t_first, spd)
        moves.sort(key=lambda m: (m["t0"], m["prop"]))
        add_blur(moves, frames, st, fps)
        cam = [m for p in ("x", "y") for m in moves_of([st[f]["cam_d" + p] for f in idx], fps, p, t_first, None)]
        track = {"t0": round(t_first, 4), "t1": round(idx[-1] / fps, 4), "fps": round(fps, 3),
                 **{p: [round(v, 5) for v in series_of(st, p, idx)] for p in PROPS},
                 "screen_x": [round(st[f]["x"], 5) for f in idx], "screen_y": [round(st[f]["y"], 5) for f in idx],
                 "boxes": [[round(v, 4) for v in st[f]["box"]] for f in idx]}
        els.append({"id": s["id"], "label": s["label"], "kind": s["kind"], "seed_t": s["t"], "seed_box": s["box"],
                    "from": s["from"], "frames": len(idx), "t0": track["t0"], "t1": track["t1"],
                    "entered_in_shot": idx[0] > f0, "left_in_shot": idx[-1] < f1,
                    "moves": moves, "camera_moves_during": len(cam), "arcs": arcs(moves, st, idx, fps),
                    "parallax": parallax(st, idx), "follow_through": follow_through(moves, fps), "track": track})
    curves = {}
    for e in els:
        for m in e["moves"]:
            if m.get("speed_curve"):
                curves[m["speed_curve"]] = curves.get(m["speed_curve"], 0) + 1
    by_shot = {}
    for e in els:
        if e.get("track"):
            by_shot.setdefault(max([x for x in edges if x <= e["seed_t"] + 1e-6] or [0.0]), []).append(e)
    layers = [{"shot_t0": k, "layers": depth_layers(v)} for k, v in sorted(by_shot.items())]
    return {"schema": SCHEMA, "engine": engine, "fps": round(fps, 3), "frames": n, "width": width,
            "elements": els, "speed_curves": sorted(curves.items(), key=lambda kv: -kv[1]),
            "custom_curves": sum(1 for e in els for m in e["moves"] if m.get("custom_curve")),
            "depth_layers": [x for x in layers if len(x["layers"]) > 1],
            "linked": linked([e for e in els if e["moves"]], fps)[:200],
            "not_run": not_run}


def main(argv=None):
    store.print_utf8()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--out", required=True)
    ap.add_argument("--content")
    ap.add_argument("--measure")
    ap.add_argument("--boxes")
    ap.add_argument("--layers", help="layers.json of layers.py: one seed per layer (it supersedes the other seeds)")
    ap.add_argument("--motion", help="motion.json to receive elements_v2")
    ap.add_argument("--engine", choices=["opencv"], default="opencv")
    ap.add_argument("--width", type=int, default=480)
    a = ap.parse_args(argv)
    for mod in ("numpy", "cv2"):
        if importlib.util.find_spec(mod) is None:
            print(f"missing: {mod} (pip install {'opencv-python' if mod == 'cv2' else mod})", file=sys.stderr)
            return 3
    if not Path(a.video).is_file():
        print(f"error: no such video: {a.video}", file=sys.stderr)
        return 2
    rd = lambda p: store.read_json(Path(p), None) if p else None  # noqa: E731
    measure = rd(a.measure)
    seeds = []
    if a.layers:
        seeds = seeds_from_layers(rd(a.layers))
    if not seeds and a.boxes:
        seeds = seeds_from_boxes(rd(a.boxes))
    if not seeds and a.content:
        seeds = seeds_from_content(rd(a.content))
    if not seeds and measure:
        seeds = seeds_from_measure(measure)
    if not seeds:
        print("error: no seeds: give --boxes, --content with frame elements, or --measure with text boxes",
              file=sys.stderr)
        return 2
    try:
        doc = analyse(a.video, seeds, measure, a.width)
    except BadInput as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    store.write_json(a.out, doc)
    if a.motion:
        store.update_json(Path(a.motion), {}, lambda d: d.update(elements_v2=doc["elements"],
                                                                 elements_v2_curves=doc["speed_curves"]))
    nm = sum(len(e["moves"]) for e in doc["elements"])
    top = ", ".join(f"{k} x{v}" for k, v in doc["speed_curves"][:3]) or "none"
    print(f"wrote {a.out}: {len(doc['elements'])} elements, {nm} moves; speed curves: {top}")
    return 0


if __name__ == "__main__":
    sys.exit(store.exit_on_lock_timeout(main))
