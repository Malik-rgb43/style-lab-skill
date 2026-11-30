#!/usr/bin/env python3
"""Depth of a reference, frame by frame, with Depth Anything V2 Small (ONNX): how many depth layers a shot has,
how shallow its depth of field is, and which element sits in front of which (and of the speaker). On the GPU
through DirectML when the gpu venv exists.

    depth.py <video> --out <dir>/depth.json [--measure measure.json] [--elements elements.json] [--masks masks.json]
             [--every 0.5] [--png]

Per sampled frame (every --every s, at least 3 per shot; shots from measure.json cuts_model or cuts):
  - the model gives relative inverse depth (bigger = nearer); it is normalised per frame to 0..1 (2nd..98th
    percentile), so numbers compare between frames but are not metres;
  - layers: the peaks of the smoothed depth histogram that hold at least 4 % of the frame (1 = flat, a screen
    recording or a card; 3+ = a real set with foreground, subject and background);
  - dof: the sharpness (Laplacian energy in 16 x 16 tiles) of the tiles at the focus depth (the sharpest tiles'
    depth) against the tiles far from it; dof_ratio = far / near sharpness (1 = deep focus, under 0.4 = a shallow,
    lens-like depth of field) and focus_depth;
  - elements (with --elements): each element on the frame gets the median depth inside its mask (masks.json) or
    its tracked box; per shot z_order lists them nearest first, with the depth of the faces/people of the content
    read when present, so "the card floats in front of the speaker" is a measurement.
Per shot: median layers, dof_ratio, depth_range (p90 - p10 of the raw depth, relative). --png writes the
depth maps (8-bit, analysis width) to <out dir>/depth/.

Model: `fetch_model.py depth_anything --yes` (99 MB, Apache-2.0 for the Small model). Exit codes: 0 ok, 2 bad
input, 3 the model or a package is missing.
"""
import argparse
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import store  # noqa: E402

TARGET = 518
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
LAYER_MIN_SHARE = 0.04
TILE = 16


def model_path():
    return store.path("models", "depth_anything_v2_small.onnx")


def input_size(h, w):
    """DPT resize: keep the aspect with the scale closest to 1 of the two, round to a multiple of 14."""
    sh, sw = TARGET / h, TARGET / w
    s = sw if abs(1 - sw) < abs(1 - sh) else sh
    return max(14, int(round(h * s / 14)) * 14), max(14, int(round(w * s / 14)) * 14)


def preprocess(rgb):
    import cv2
    import numpy as np
    h, w = input_size(*rgb.shape[:2])
    x = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_CUBIC).astype(np.float32) / 255.0
    x = (x - np.array(MEAN, np.float32)) / np.array(STD, np.float32)
    return x.transpose(2, 0, 1)[None].astype(np.float32)


def normalise(d):
    import numpy as np
    lo, hi = np.percentile(d, 2), np.percentile(d, 98)
    return np.clip((d - lo) / (hi - lo), 0, 1) if hi > lo else np.zeros_like(d)


def layers(dn, bins=64):
    """Depth layers: histogram peaks (smoothed) each holding at least LAYER_MIN_SHARE of the frame."""
    import numpy as np
    hist, _ = np.histogram(dn, bins=bins, range=(0, 1))
    k = np.array([1, 4, 6, 4, 1], float) / 16
    sm = np.convolve(np.pad(hist.astype(float), 2, mode="edge"), k, mode="valid")
    total = sm.sum() or 1.0
    peaks = []
    for i in range(bins):
        if sm[i] <= 0 or (i > 0 and sm[i] < sm[i - 1]) or (i < bins - 1 and sm[i] < sm[i + 1]):
            continue
        lo = i
        while lo > 0 and sm[lo - 1] <= sm[lo] and sm[lo - 1] > 0.25 * sm[i]:
            lo -= 1
        hi = i
        while hi < bins - 1 and sm[hi + 1] <= sm[hi] and sm[hi + 1] > 0.25 * sm[i]:
            hi += 1
        share = sm[lo:hi + 1].sum() / total
        if share >= LAYER_MIN_SHARE and not any(abs(i - p["bin"]) < 4 for p in peaks):
            peaks.append({"bin": i, "depth": round((i + 0.5) / bins, 3), "share": round(float(share), 3)})
    return sorted(peaks, key=lambda p: -p["depth"])


def dof(gray, dn):
    """(dof_ratio, focus_depth): sharpness far from the focus depth over sharpness at it."""
    import cv2
    import numpy as np
    lap = np.abs(cv2.Laplacian(gray.astype(np.float32), cv2.CV_32F))
    h, w = gray.shape
    rows = []
    for y in range(0, h - TILE + 1, TILE):
        for x in range(0, w - TILE + 1, TILE):
            rows.append((float(lap[y:y + TILE, x:x + TILE].mean()), float(np.median(dn[y:y + TILE, x:x + TILE]))))
    if len(rows) < 8:
        return None, None
    a = np.array(rows)
    textured = a[a[:, 0] > np.percentile(a[:, 0], 20)]
    if len(textured) < 8:
        return None, None
    top = textured[textured[:, 0] >= np.percentile(textured[:, 0], 90)]
    focus = float(np.median(top[:, 1]))
    dist = np.abs(textured[:, 1] - focus)
    near, far = textured[dist < 0.1], textured[dist > 0.35]
    if len(near) < 3 or len(far) < 3:
        return None, round(focus, 3)
    return round(float(np.median(far[:, 0]) / max(np.median(near[:, 0]), 1e-6)), 3), round(focus, 3)


def grab(video, t, width):
    import numpy as np
    r = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t:.4f}", "-i", str(video), "-frames:v", "1", "-vf",
                        f"scale={width}:-2", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdin=subprocess.DEVNULL,
                       capture_output=True)
    if r.returncode or not r.stdout:
        return None
    h = len(r.stdout) // 3 // width
    return np.frombuffer(r.stdout[:width * h * 3], np.uint8).reshape(h, width, 3)


def duration(video):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1",
                        str(video)], stdin=subprocess.DEVNULL, capture_output=True, text=True)
    try:
        return float(r.stdout.strip())
    except ValueError:
        return None


def shot_edges(measure, dur):
    import track_elements
    return track_elements.shot_edges(measure or {}, dur)


def sample_plan(edges, every):
    ts = []
    for a, b in zip(edges, edges[1:]):
        n = max(3, int((b - a) / every))
        span = b - a
        if span <= 0.08:
            continue
        ts += [round(a + span * (k + 0.5) / n, 4) for k in range(n)]
    return ts


def _region_depth(dn, el_masks, el, t):
    """Median depth of an element at time t: its SAM mask's bbox if a mask sample is within 0.15 s, else its box."""
    import numpy as np
    h, w = dn.shape
    box = None
    for s in el_masks.get(el["id"], []):
        if isinstance(s.get("bbox"), list) and abs(s["t"] - t) <= 0.15:
            box = s["bbox"]
            break
    if box is None:
        tr = el.get("track") or {}
        if not (tr.get("boxes") and tr["t0"] <= t <= tr["t1"]):
            return None
        k = int(round((t - tr["t0"]) * tr["fps"]))
        box = tr["boxes"][min(max(k, 0), len(tr["boxes"]) - 1)]
    x0, y0 = max(0, int(box[0] * w)), max(0, int(box[1] * h))
    x1, y1 = min(w, int((box[0] + box[2]) * w)), min(h, int((box[1] + box[3]) * h))
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    return round(float(np.median(dn[y0:y1, x0:x1])), 3)


def run(video, measure=None, elements=None, masks=None, content=None, every=0.5, width=480, png_dir=None):
    import cv2
    import numpy as np
    import gpu
    sess, provider = gpu.session(model_path())
    name = sess.get_inputs()[0].name
    dur = duration(video) or 0.0
    edges = shot_edges(measure, dur)
    els = [e for e in (elements or {}).get("elements") or [] if e.get("track")]
    obj = {m["id"]: m.get("object", True) for m in (masks or {}).get("elements") or []}
    els = [e for e in els if obj.get(e["id"], True)]
    el_masks = {m["id"]: m.get("samples") or [] for m in (masks or {}).get("elements") or []}
    people = []
    for f in (content or {}).get("frames") or []:
        for e in f.get("elements") or []:
            if e.get("kind") in ("face", "person") and isinstance(e.get("box_2d"), list):
                y0, x0, y1, x1 = [v / 1000 for v in e["box_2d"]]
                people.append({"t": f["t"], "box": [x0, y0, x1 - x0, y1 - y0], "label": e.get("label", "")})
    frames = []
    for t in sample_plan(edges, every):
        rgb = grab(video, t, width)
        if rgb is None:
            continue
        raw = sess.run(None, {name: preprocess(rgb)})[0][0]
        raw = cv2.resize(raw, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
        dn = normalise(raw)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        ratio, focus = dof(gray, dn)
        row = {"t": t, "layers": layers(dn), "dof_ratio": ratio, "focus_depth": focus,
               "depth_range": round(float(np.percentile(raw, 90) - np.percentile(raw, 10)), 4),
               "elements": {}}
        for e in els:
            v = _region_depth(dn, el_masks, e, t)
            if v is not None:
                row["elements"][e["id"]] = v
        for p in people:
            if abs(p["t"] - t) <= 0.3:
                x0, y0 = int(p["box"][0] * dn.shape[1]), int(p["box"][1] * dn.shape[0])
                x1, y1 = int((p["box"][0] + p["box"][2]) * dn.shape[1]), int((p["box"][1] + p["box"][3]) * dn.shape[0])
                if x1 - x0 > 2 and y1 - y0 > 2:
                    row["person_depth"] = round(float(np.median(dn[y0:y1, x0:x1])), 3)
        if png_dir:
            Path(png_dir).mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(Path(png_dir) / f"depth_{t:07.3f}.png"), (dn * 255).astype(np.uint8))
        frames.append(row)
    shots = []
    for a, b in zip(edges, edges[1:]):
        fr = [f for f in frames if a <= f["t"] < b]
        if not fr:
            continue
        dz = {}
        for f in fr:
            for k, v in f["elements"].items():
                dz.setdefault(k, []).append(v)
        z = sorted(((float(np.median(v)), k) for k, v in dz.items()), reverse=True)
        pd = [f["person_depth"] for f in fr if "person_depth" in f]
        pmed = float(np.median(pd)) if pd else None
        ratios = [f["dof_ratio"] for f in fr if f["dof_ratio"] is not None]
        shots.append({"t0": round(a, 3), "t1": round(b, 3),
                      "layers": int(np.median([len(f["layers"]) for f in fr])),
                      "dof_ratio": round(float(np.median(ratios)), 3) if ratios else None,
                      "depth_range": round(float(np.median([f["depth_range"] for f in fr])), 4),
                      "person_depth": round(pmed, 3) if pmed is not None else None,
                      "z_order": [{"id": k, "depth": round(d, 3),
                                   "vs_person": (None if pmed is None else "front" if d > pmed + 0.05
                                                 else "behind" if d < pmed - 0.05 else "same")} for d, k in z]})
    return {"schema": "depth/1", "engine": "depth-anything-v2-small", "provider": provider, "every_s": every,
            "width": width, "frames": frames, "shots": shots}


def main(argv=None):
    store.print_utf8()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--out", required=True)
    ap.add_argument("--measure")
    ap.add_argument("--elements")
    ap.add_argument("--masks")
    ap.add_argument("--content")
    ap.add_argument("--every", type=float, default=0.5)
    ap.add_argument("--width", type=int, default=480)
    ap.add_argument("--png", action="store_true")
    raw = sys.argv[1:] if argv is None else argv
    a = ap.parse_args(raw)
    if not model_path().is_file():
        print("missing: the Depth Anything model: fetch_model.py depth_anything --yes (99 MB, Apache-2.0; after a "
              "yes)", file=sys.stderr)
        return 3
    import gpu
    rc = gpu.reexec(__file__, raw)
    if rc is not None:
        return rc
    gone = [m for m in ("numpy", "cv2", "onnxruntime") if importlib.util.find_spec(m) is None]
    if gone:
        print(f"missing: {', '.join(gone)}", file=sys.stderr)
        return 3
    if not Path(a.video).is_file() or a.every <= 0:
        print("error: a readable video and --every above 0 are needed", file=sys.stderr)
        return 2
    rd = lambda p: store.read_json(Path(p), None) if p else None  # noqa: E731
    doc = run(a.video, rd(a.measure), rd(a.elements), rd(a.masks), rd(a.content), a.every, a.width,
              Path(a.out).parent / "depth" if a.png else None)
    store.write_json(a.out, doc)
    lay = [s["layers"] for s in doc["shots"]]
    print(f"wrote {a.out}: {len(doc['frames'])} frames, {len(doc['shots'])} shots, depth layers per shot "
          f"{lay[:12]}{'...' if len(lay) > 12 else ''} ({doc['provider']})")
    return 0


if __name__ == "__main__":
    sys.exit(store.exit_on_lock_timeout(main))
