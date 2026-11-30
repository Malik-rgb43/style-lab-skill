#!/usr/bin/env python3
"""Exact masks of the tracked elements with SAM 2.1 (hiera-tiny, ONNX): each element of elements.json, at sampled
frames along its track, gets its real shape, so its size, fill, opacity and whether something passes in front of
it are measured on the element itself and not on a box. On the GPU through DirectML when the gpu venv exists.

    masks.py <video> --elements <dir>/elements.json --out <dir>/masks.json [--every 0.25] [--max-frames 160]
             [--png]

Per sampled frame (every --every s inside each element's track, plus its first and last frame and the start,
peak and end of each of its moves) the frame is encoded once and every element on it is prompted with its tracked
box (elements.json track.boxes). The best of SAM's three masks (by its IoU score) is kept.

Per element: samples [{t, area, fill, bbox, iou, opacity}] where area is the mask's share of the frame, fill =
mask area / its own bounding box (1 = a rectangle, lower = a rounded or irregular shape), opacity = the contrast
inside the mask against a ring around it relative to the first sample; shape_change (the largest 1 - IoU between
consecutive masks after centring and scaling: high = the shape itself changes, a morph or a reveal);
occluded_at (samples where the mask holds under 60 % of the area its tracked scale predicts: something is in
front of it); scale_mask (mask-area scale against the first sample, square-rooted, beside the tracked scale).
object: SAM's median IoU score is 0.5 or more (under it the box holds no real object: a noise seed, dropped by
decompose.py). --png saves each mask (analysis width) to <out dir>/masks/<element>_<t>.png for the board.

Model: `fetch_model.py sam2 --yes` (155 MB, Apache-2.0). Exit codes: 0 ok, 2 bad input, 3 the model or a package
is missing.
"""
import argparse
import importlib.util
import math
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import store  # noqa: E402

SIZE = 1024
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
OCCLUDED = 0.6
OBJECT_IOU = 0.5  # SAM's own confidence: under it the tracked box holds no real object (noise seed)


def model_dir():
    return store.path("models", "sam2")


def grab(video, t, width):
    import numpy as np
    r = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t:.4f}", "-i", str(video), "-frames:v", "1", "-vf",
                        f"scale={width}:-2", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdin=subprocess.DEVNULL,
                       capture_output=True)
    if r.returncode or not r.stdout:
        return None
    n = len(r.stdout) // 3
    h = n // width
    return np.frombuffer(r.stdout[:width * h * 3], np.uint8).reshape(h, width, 3)


def preprocess(rgb):
    import cv2
    import numpy as np
    x = cv2.resize(rgb, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    x = (x - np.array(MEAN, np.float32)) / np.array(STD, np.float32)
    return x.transpose(2, 0, 1)[None].astype(np.float32)


class Sam:
    def __init__(self):
        import gpu
        d = model_dir()
        self.enc, self.provider = gpu.session(d / "vision_encoder.onnx")
        self.dec, _ = gpu.session(d / "prompt_encoder_mask_decoder.onnx")

    def embed(self, rgb):
        return self.enc.run(None, {"pixel_values": preprocess(rgb)})

    def mask(self, emb, box, shape):
        """Binary mask (frame size) and SAM's IoU score for one box [x, y, w, h] in fractions."""
        import cv2
        import numpy as np
        x, y, w, h = box
        b = np.array([[[x * SIZE, y * SIZE, (x + w) * SIZE, (y + h) * SIZE]]], np.float32)
        feed = {"input_points": np.zeros((1, 1, 0, 2), np.float32), "input_labels": np.zeros((1, 1, 0), np.int64),
                "input_boxes": b, "image_embeddings.0": emb[0], "image_embeddings.1": emb[1],
                "image_embeddings.2": emb[2]}
        iou, masks, _ = self.dec.run(None, feed)
        k = int(np.argmax(iou[0, 0]))
        logit = cv2.resize(masks[0, 0, k], (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
        return logit > 0, float(iou[0, 0, k])


def _contrast(gray, m):
    import numpy as np
    import cv2
    if m.sum() < 4:
        return None
    ring = cv2.dilate(m.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool) & ~m
    if ring.sum() < 4:
        return None
    inner = gray[m].astype(float)
    return float(abs(inner.mean() - gray[ring].mean()) + inner.std())


def _norm_mask(m, n=64):
    """The mask cropped to its bounding box and resized to n x n (for shape comparison)."""
    import cv2
    import numpy as np
    ys, xs = np.nonzero(m)
    if len(xs) < 4:
        return None
    c = m[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.uint8)
    return cv2.resize(c, (n, n), interpolation=cv2.INTER_NEAREST).astype(bool)


def sample_times(el, every):
    tr = el.get("track") or {}
    t0, t1 = tr.get("t0"), tr.get("t1")
    if not isinstance(t0, (int, float)) or not isinstance(t1, (int, float)):
        return []
    ts = {round(t0, 4), round(t1, 4)}
    k = 0
    while t0 + k * every < t1:
        ts.add(round(t0 + k * every, 4))
        k += 1
    for m in el.get("moves") or []:
        a, b = m.get("t0"), m.get("t1")
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            ts |= {round(a, 4), round(b, 4), round(a + (m.get("peak_at") or 0.5) * (b - a), 4)}
    return sorted(t for t in ts if t0 <= t <= t1)


def box_at(el, t):
    tr = el["track"]
    boxes = tr.get("boxes") or []
    if not boxes:
        return None
    k = int(round((t - tr["t0"]) * tr["fps"]))
    return boxes[min(max(k, 0), len(boxes) - 1)]


def scale_at(el, t):
    tr = el["track"]
    sc = tr.get("scale") or []
    if not sc:
        return 1.0
    k = int(round((t - tr["t0"]) * tr["fps"]))
    return float(sc[min(max(k, 0), len(sc) - 1)])


def run(video, elements, every=0.25, max_frames=160, width=480, png_dir=None):
    import cv2
    import numpy as np
    els = [e for e in elements.get("elements") or [] if e.get("track") and e["track"].get("boxes")]
    plan = {}
    for e in els:
        for t in sample_times(e, every):
            plan.setdefault(round(t * 25) / 25, []).append(e["id"])  # frames within 40 ms share one encode
    times = sorted(plan)
    if len(times) > max_frames:
        keep = set(np.linspace(0, len(times) - 1, max_frames).round().astype(int))
        times = [t for k, t in enumerate(times) if k in keep]
    sam = Sam()
    by_id = {e["id"]: e for e in els}
    out = {e["id"]: [] for e in els}
    prev = {}
    for t in times:
        rgb = grab(video, t, width)
        if rgb is None:
            continue
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        emb = sam.embed(rgb)
        for eid in plan[t]:
            e = by_id[eid]
            box = box_at(e, t)
            if not box or box[2] <= 0 or box[3] <= 0:
                continue
            m, iou = sam.mask(emb, box, gray.shape)
            area = float(m.mean())
            ys, xs = np.nonzero(m)
            if len(xs) < 4:
                out[eid].append({"t": t, "area": 0.0, "iou": round(iou, 3), "empty": True})
                continue
            bw, bh = (xs.max() - xs.min() + 1), (ys.max() - ys.min() + 1)
            row = {"t": t, "area": round(area, 5), "fill": round(float(m.sum()) / (bw * bh), 3),
                   "bbox": [round(xs.min() / m.shape[1], 4), round(ys.min() / m.shape[0], 4),
                            round(bw / m.shape[1], 4), round(bh / m.shape[0], 4)],
                   "iou": round(iou, 3), "contrast": _contrast(gray, m), "tracked_scale": round(scale_at(e, t), 4)}
            nm = _norm_mask(m)
            if eid in prev and nm is not None and prev[eid] is not None:
                inter = (nm & prev[eid]).sum()
                union = (nm | prev[eid]).sum()
                row["shape_iou_prev"] = round(float(inter / union), 3) if union else None
            prev[eid] = nm
            if png_dir:
                Path(png_dir).mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(Path(png_dir) / f"{eid}_{t:07.3f}.png"), (m * 255).astype(np.uint8))
            out[eid].append(row)
    res = []
    for eid, rows in out.items():
        good = [r for r in rows if not r.get("empty")]
        if not good:
            res.append({"id": eid, "samples": rows, "note": "no mask"})
            continue
        base = good[0]
        c0 = base.get("contrast") or None
        for r in good:
            r["opacity"] = round(min(1.5, (r.get("contrast") or 0) / c0), 3) if c0 else None
            r["scale_mask"] = round(math.sqrt(r["area"] / base["area"]), 4) if base["area"] else None
            expect = base["area"] * (r["tracked_scale"] / (base["tracked_scale"] or 1.0)) ** 2
            r["occluded"] = bool(expect > 0 and r["area"] < OCCLUDED * expect)
        sc = [1 - r["shape_iou_prev"] for r in good if isinstance(r.get("shape_iou_prev"), float)]
        res.append({"id": eid, "label": by_id[eid].get("label", ""), "kind": by_id[eid].get("kind", ""),
                    "samples": rows, "fill": round(float(np.median([r["fill"] for r in good])), 3),
                    "shape_change": round(max(sc), 3) if sc else 0.0,
                    "occluded_at": [r["t"] for r in good if r["occluded"]],
                    "iou_median": round(float(np.median([r["iou"] for r in good])), 3),
                    "object": bool(np.median([r["iou"] for r in good]) >= OBJECT_IOU)})
    return {"schema": "masks/1", "engine": "sam2.1-hiera-tiny", "provider": sam.provider, "frames": len(times),
            "every_s": every, "width": width, "elements": res}


def main(argv=None):
    store.print_utf8()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--elements", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--every", type=float, default=0.25)
    ap.add_argument("--max-frames", type=int, default=160)
    ap.add_argument("--width", type=int, default=480)
    ap.add_argument("--png", action="store_true")
    raw = sys.argv[1:] if argv is None else argv
    a = ap.parse_args(raw)
    d = model_dir()
    if not all((d / f).is_file() for f in ("vision_encoder.onnx", "vision_encoder.onnx_data",
                                           "prompt_encoder_mask_decoder.onnx")):
        print("missing: the SAM 2 model: fetch_model.py sam2 --yes (155 MB, Apache-2.0; after a yes)", file=sys.stderr)
        return 3
    import gpu
    rc = gpu.reexec(__file__, raw)
    if rc is not None:
        return rc
    gone = [m for m in ("numpy", "cv2", "onnxruntime") if importlib.util.find_spec(m) is None]
    if gone:
        print(f"missing: {', '.join(gone)}", file=sys.stderr)
        return 3
    if not Path(a.video).is_file() or a.every <= 0 or a.max_frames < 1:
        print("error: a readable video, --every above 0 and --max-frames 1+ are needed", file=sys.stderr)
        return 2
    el = store.read_json(Path(a.elements), None)
    if not isinstance(el, dict) or not el.get("elements"):
        print("error: elements.json is missing or empty (run track_elements.py first)", file=sys.stderr)
        return 2
    doc = run(a.video, el, a.every, a.max_frames, a.width, Path(a.out).parent / "masks" if a.png else None)
    store.write_json(a.out, doc)
    occl = sum(1 for e in doc["elements"] if e.get("occluded_at"))
    morph = sum(1 for e in doc["elements"] if (e.get("shape_change") or 0) > 0.3)
    print(f"wrote {a.out}: {len(doc['elements'])} elements on {doc['frames']} frames ({doc['provider']}); "
          f"{morph} change shape, {occl} pass behind something")
    return 0


if __name__ == "__main__":
    sys.exit(store.exit_on_lock_timeout(main))
