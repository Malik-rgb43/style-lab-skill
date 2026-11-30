#!/usr/bin/env python3
"""Layers, not boxes: the stack an editor built, recovered from the picture. Each layer gets its life (in / out
frame), its box every frame, its type from editing signals, its place in the stack (z), how it sits on the plate
(opacity, soft edge, shadow, corner radius, colours) and the per-frame series keyframes.py turns into keys.

    layers.py <video> --out <dir>/layers.json [--measure measure.json] [--motion motion.json]
              [--content content.json] [--words words.json] [--no-ocr] [--width 360]

Seeds (three kinds, merged; a layer keeps the list of what found it):
  change   per shot, the frame is compared with the shot's own first and last frames (medians of 5 frames): what
           differs from both came in or went out during the shot. Each differing component is followed frame to
           frame by its predicted region (last mask moved by its velocity, grown a little); a component that
           touches one tracked layer belongs to it, a part that lands as a new region on an existing layer is
           split off as a new layer (a panel arriving on a picture-in-picture). A shot whose plate moves (camera,
           live footage: more than half the frame differs) is compared with a running median instead.
  static   layers that sit on screen for the whole shot: on a grainy plate, patches with no grain and one flat
           colour; on a flat plate, regions of a colour far from the plate's own.
  ocr      lines of text read by rapidocr every 0.5 s (when it is installed), grouped into lines.
  content  content.json boxes (Claude's or Gemini's read), when given.
Seeds of the same thing (box IoU 0.5 or more over the frames both are seen) are one layer.

Type (rule, then the evidence in `type_why`):
  overlay  covers 60 % of the frame or more and is faint (a vignette, grain, light leak)
  caption  text whose centre sits in the bottom 30 %, or text built word by word under words.json
  text     OCR words inside, or a text-like region (many small strokes, two colours, wide)
  ui       rectangular, light, with inner rows or buttons (rectangle edges inside)
  footage  grain inside like the plate's, or many natural colours
  graphic  the rest: flat colours, exact edges, no grain
Per layer: z (in an overlap, whose colour shows), opacity (contrast with the plate at rest against the layer's own),
edge_soft_px (the alpha ramp across the border), shadow (a darker band outside the bottom-right edge), radius_px
(from how much of the box a rounded rectangle fills), colours (the 3 main colours with shares), `series` per
frame {x, y, w, h, scale, opacity} (frame fractions; scale against the rest size) for keyframes.py, and
`seed` (one box at the rest frame) for `track_elements.py --layers`.

Writes layers.json (schema "layers/1"). Exit codes: 0 ok, 2 bad input, 3 numpy or opencv missing.
"""
import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import store  # noqa: E402

SCHEMA = "layers/1"
END_K = 5               # frames in the first / last median of a shot
MIN_AREA = 0.0025       # a layer covers at least this share of the frame (at its biggest)
MIN_LIFE_F = 8          # ... and lives this many frames
DYNAMIC_SHARE = 0.5     # more than this share of the frame differs = the plate itself moves
GROW_PX = 4             # the predicted region grows this much (plus the speed)
SPLIT_GAIN = 0.2        # a component this much bigger than the layer's last mask ...
SPLIT_MIN = 0.003       # ... with a new part this big (share of the frame) = a new layer landed on it
SEED_IOU = 0.5
OVERLAY_AREA = 0.6
CAPTION_Y = 0.7
OCR_EVERY_S = 0.5


class BadInput(Exception):
    pass


def _cv():
    import cv2
    return cv2


def decode(video, width):
    import numpy as np
    import video_kind as vk
    rgb, fps = vk.decode_rgb(video, width)
    if len(rgb) < 3:
        raise BadInput("the video has fewer than 3 frames")
    return rgb, fps


def shots_of(measure, n, fps):
    cm = (measure or {}).get("cuts_model") or {}
    cuts = cm.get("cuts") if cm.get("cuts") else (measure or {}).get("cuts") or []
    out, prev = [], 0
    for c in sorted(cuts, key=lambda c: c["t"]):
        if c.get("kind") == "jump":
            continue
        f = int(round(c["t"] * fps))
        g = int(c.get("dur_f") or 0)
        a, b = (f, f) if c.get("kind") != "gradual" else (f, f + max(0, g - 1))
        if a - 1 - prev >= MIN_LIFE_F:
            out.append((prev, a - 1))
        prev = b + 1 if c.get("kind") == "gradual" else a
    if n - 1 - prev >= 2:
        out.append((prev, n - 1))
    return out or [(0, n - 1)]


def own_shots(rgb, fps):
    import measure_video as mv
    cuts = [c for c in mv.detect_cuts(rgb.mean(axis=3).astype("uint8"), fps) if c["kind"] != "jump"]
    return shots_of({"cuts": cuts}, len(rgb), fps)


def diff(a, b):
    import numpy as np
    return np.abs(a.astype(np.int16) - b.astype(np.int16)).max(axis=2)


def noise_level(fr):
    import numpy as np
    vals = []
    for i in range(1, min(len(fr), 12)):
        d = diff(fr[i], fr[i - 1])
        still = d < 12
        if still.mean() > 0.2:
            vals.append(float(np.median(d[still])))
    return float(np.median(vals)) if vals else 0.0


def clean(mask, cv2, join=False):
    """Open away specks, close small gaps; join=True also closes the gaps between letters and words of a line."""
    import numpy as np
    m = mask.astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 15) if join else (5, 5), np.uint8))
    return m > 0


def fg_masks(fr, cv2):
    """Per frame of a shot: what differs from the shot's start and end plates (or from a running median)."""
    import numpy as np
    n = len(fr)
    k = min(END_K, max(1, n // 4))
    bs, be = np.median(fr[:k], axis=0).astype(np.uint8), np.median(fr[-k:], axis=0).astype(np.uint8)
    thr = max(22.0, 4.0 * noise_level(fr))
    plate = clean_plate(bs, be, thr, cv2)
    masks = [clean(diff(f, plate) > thr, cv2, join=True) for f in fr]
    share = float(np.median([m.mean() for m in masks]))
    dynamic = share > DYNAMIC_SHARE
    if dynamic:
        masks = []
        for i in range(n):
            lo, hi = max(0, i - 12), min(n, i + 13)
            med = np.median(fr[lo:hi:3], axis=0).astype(np.uint8)
            masks.append(clean(diff(fr[i], med) > thr * 1.5, cv2, join=True))
    return masks, plate, be, thr, dynamic


def clean_plate(bs, be, thr, cv2):
    """The plate without the layers that come or go: where the start and end frames differ, one of them shows a
    layer and the other the plate; the plate is the one continuous with the ring of pixels around the region."""
    import numpy as np
    plate = bs.copy()
    dif = clean(diff(bs, be) > thr, cv2).astype(np.uint8)
    n_lab, lab, stats, _ = cv2.connectedComponentsWithStats(dif, 8)
    for c in range(1, n_lab):
        reg = lab == c
        ring = (cv2.dilate(reg.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0) & ~reg
        edge_in = reg & (cv2.dilate(ring.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
        if ring.sum() < 10 or edge_in.sum() < 10:
            continue
        outside = np.median(bs[ring].astype(np.float32), axis=0)
        ds = np.abs(bs[edge_in].astype(np.float32) - outside).max(axis=1).mean()
        de = np.abs(be[edge_in].astype(np.float32) - outside).max(axis=1).mean()
        if de < ds:
            plate[reg] = be[reg]
    return plate


def bbox(m):
    import numpy as np
    ys, xs = np.nonzero(m)
    if len(xs) == 0:
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)]


def same_line(a, b):
    """b sits beside a on the same line (a word or letters added to a line of text grow it, not a new layer)."""
    if not a or not b:
        return False
    top, bot = max(a[1], b[1]), min(a[1] + a[3], b[1] + b[3])
    if bot - top < 0.6 * min(a[3], b[3]) or not (0.5 <= b[3] / max(1, a[3]) <= 1.8):
        return False
    gap = max(b[0] - (a[0] + a[2]), a[0] - (b[0] + b[2]), 0)
    return gap <= 1.5 * a[3]


def change_tracks(masks, f0, cv2, min_px):
    """Region tracking: [{frames: {f: mask}, ...}] for one shot."""
    import numpy as np
    h, w = masks[0].shape
    live, done = [], []
    for i, m in enumerate(masks):
        f = f0 + i
        n_lab, lab, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), 8)
        preds = []
        for tr in live:
            last = tr["last"]
            vx, vy = tr["vel"]
            M = np.float32([[1, 0, vx], [0, 1, vy]])
            p = cv2.warpAffine(last.astype(np.uint8), M, (w, h)) > 0
            r = int(GROW_PX + 1.5 * math.hypot(vx, vy))
            p = cv2.dilate(p.astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8)) > 0
            preds.append(p)
        got = {id(tr): np.zeros((h, w), bool) for tr in live}
        new_parts = []
        for c in range(1, n_lab):
            if stats[c, cv2.CC_STAT_AREA] < 20:
                continue
            comp = lab == c
            hits = [j for j, p in enumerate(preds) if (comp & p).any()]
            if not hits:
                if stats[c, cv2.CC_STAT_AREA] >= min_px * 0.5:
                    new_parts.append(comp)
                continue
            if len(hits) == 1:
                tr = live[hits[0]]
                extra = comp & ~preds[hits[0]]
                last_a = tr["last"].sum()
                if (comp.sum() > (1 + SPLIT_GAIN) * last_a and extra.sum() >= SPLIT_MIN * h * w
                        and last_a >= min_px):
                    ex = clean(extra, cv2)
                    if ex.sum() >= SPLIT_MIN * h * w and not same_line(bbox(tr["last"]), bbox(ex)):
                        new_parts.append(ex)
                        got[id(tr)] |= comp & ~ex
                        continue
                got[id(tr)] |= comp
            else:  # split by the nearest prediction
                dists = []
                for j in hits:
                    dt = cv2.distanceTransform((~preds[j]).astype(np.uint8), cv2.DIST_L2, 3)
                    dists.append(dt)
                near = np.argmin(np.stack(dists), axis=0)
                for k, j in enumerate(hits):
                    got[id(live[j])] |= comp & (near == k)
        still = []
        for tr in live:
            g = got[id(tr)]
            if g.sum() >= 12:
                cy, cx = np.nonzero(g)
                ly, lx = np.nonzero(tr["last"])
                tr["vel"] = (0.6 * tr["vel"][0] + 0.4 * (cx.mean() - lx.mean()),
                             0.6 * tr["vel"][1] + 0.4 * (cy.mean() - ly.mean()))
                tr["last"] = g
                tr["frames"][f] = g
                tr["miss"] = 0
                still.append(tr)
            else:
                tr["miss"] += 1
                if tr["miss"] <= 3:
                    still.append(tr)
                else:
                    done.append(tr)
        for p in new_parts:
            still.append({"frames": {f: p}, "last": p, "vel": (0.0, 0.0), "miss": 0})
        live = still
    return [t for t in done + live if len(t["frames"]) >= MIN_LIFE_F
            and max(v.sum() for v in t["frames"].values()) >= min_px]


def static_regions(bs, be, fr, thr, noise, cv2, min_px):
    """Regions on screen for the whole shot that look made, not filmed."""
    import numpy as np
    h, w = bs.shape[:2]
    same = diff(bs, be) <= thr
    f = bs.astype(np.float32)
    mean = cv2.blur(f, (7, 7))
    var = (cv2.blur(f * f, (7, 7)) - mean * mean).max(axis=2)
    flat = var < 4.0
    if noise >= 1.5:  # a grainy plate: no grain + flat = made
        tn = np.zeros((h, w), np.float32)
        cnt = 0
        for i in range(1, min(len(fr), 10)):
            tn += diff(fr[i], fr[i - 1]).astype(np.float32)
            cnt += 1
        tn /= max(1, cnt)
        cand = flat & (tn < max(1.0, 0.35 * noise)) & same
    else:  # a flat plate: a colour far from the plate's own
        border = np.concatenate([bs[0], bs[-1], bs[:, 0], bs[:, -1]]).reshape(-1, 3)
        q = (border // 16).astype(np.int32)
        keys, counts = np.unique(q[:, 0] * 256 + q[:, 1] * 16 + q[:, 2], return_counts=True)
        k = keys[np.argmax(counts)]
        plate = np.array([k // 256, (k // 16) % 16, k % 16]) * 16 + 8
        cand = (np.abs(bs.astype(np.int16) - plate).max(axis=2) > 40) & same
    cand = clean(cand, cv2)
    n_lab, lab, stats, _ = cv2.connectedComponentsWithStats(cand.astype(np.uint8), 8)
    g = bs.astype(np.float32).mean(axis=2)
    grad = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    out = []
    for c in range(1, n_lab):
        a = stats[c, cv2.CC_STAT_AREA]
        x, y, bw, bh = stats[c, :4]
        if a < min_px or (bw >= 0.95 * w and bh >= 0.95 * h):
            continue
        reg = lab == c
        border = reg & ~(cv2.erode(reg.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
        if float(np.median(grad[border])) < 40:  # a soft edge: part of a picture, not a made layer
            continue
        out.append(reg)
    return out


def vignette(plate):
    """A darkening toward the corners (an overlay layer): corner patches against the centre, or None."""
    import numpy as np
    g = plate.astype(np.float32).mean(axis=2)
    h, w = g.shape
    k = max(4, min(h, w) // 8)
    corners = np.mean([g[:k, :k].mean(), g[:k, -k:].mean(), g[-k:, :k].mean(), g[-k:, -k:].mean()])
    centre = g[h // 2 - h // 6:h // 2 + h // 6, w // 2 - w // 6:w // 2 + w // 6].mean()
    mid = np.mean([g[h // 2 - k:h // 2 + k, :k].mean(), g[h // 2 - k:h // 2 + k, -k:].mean()])
    if centre < 20 or corners / centre > 0.72 or not (corners < mid < centre * 1.02):
        return None
    return round(float(1 - corners / centre), 3)


def ocr_lines(fr, f0, fps, engine):
    """[(frame, [x, y, w, h] px, text)] of text lines read every OCR_EVERY_S."""
    out = []
    step = max(1, int(round(OCR_EVERY_S * fps)))
    for i in range(0, len(fr), step):
        try:
            res, _ = engine(fr[i][..., ::-1])
        except Exception:
            continue
        for box, text, score in res or []:
            xs, ys = [p[0] for p in box], [p[1] for p in box]
            if float(score) < 0.5 or not str(text).strip():
                continue
            out.append((f0 + i, [int(min(xs)), int(min(ys)), int(max(xs) - min(xs)), int(max(ys) - min(ys))],
                        str(text).strip()))
    return out


def iou_px(a, b):
    if not a or not b:
        return 0.0
    ix = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = a[2] * a[3] + b[2] * b[3] - inter
    return inter / u if u else 0.0


# ------------------------------------------------------------------ per layer properties

def grain_inside(fr, frames, masks_by_f):
    import numpy as np
    vals = []
    fs = sorted(frames)
    for a, b in zip(fs, fs[1:]):
        if b != a + 1:
            continue
        m = _cv().erode((masks_by_f[a] & masks_by_f[b]).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        if m.sum() < 50:
            continue
        d = diff(fr[b], fr[a])[m]
        still = d < 12  # a moving layer's own motion is not grain
        if still.mean() < 0.5:
            continue
        vals.append(float(np.median(d[still])))
        if len(vals) >= 8:
            break
    return float(np.median(vals)) if vals else None


def colours(px, k=3):
    import numpy as np
    if len(px) < 10:
        return []
    q = (px // 24).astype(np.int32)
    keys, counts = np.unique(q[:, 0] * 4096 + q[:, 1] * 64 + q[:, 2], return_counts=True)
    order = np.argsort(-counts)[:k]
    out = []
    for i in order:
        sel = (q[:, 0] * 4096 + q[:, 1] * 64 + q[:, 2]) == keys[i]
        c = np.median(px[sel], axis=0).astype(int)
        out.append({"hex": "#%02X%02X%02X" % tuple(int(v) for v in c), "share": round(float(counts[i] / len(px)), 3)})
    return out


def radius_px(mask):
    import numpy as np
    b = bbox(mask)
    if not b or b[2] < 8 or b[3] < 8:
        return None
    area = float(mask.sum())
    box = b[2] * b[3]
    fill = area / box
    if fill < 0.75:  # not a rectangle (a disc fills 0.785: treated as a circle below)
        return None
    if abs(b[2] - b[3]) <= 2 and 0.75 <= fill <= 0.81:
        return round(b[2] / 2.0, 1)
    r = math.sqrt(max(0.0, box - area) / (4 - math.pi))
    return round(min(r, min(b[2], b[3]) / 2.0), 1)


def edge_soft(frame, plate, mask, cv2):
    """Width in px over which the layer's difference from the plate climbs 10 % -> 90 % across its border."""
    import numpy as np
    d = diff(frame, plate).astype(np.float32)
    inside = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 3)
    outside = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 3)
    sd = np.where(mask, inside, -outside)
    prof = []
    for r in range(-6, 7):
        sel = (sd > r - 0.5) & (sd <= r + 0.5)
        prof.append(float(np.median(d[sel])) if sel.sum() > 5 else np.nan)
    prof = np.asarray(prof)
    if not np.isfinite(prof).all() or prof[-1] - prof[0] < 10:
        return None
    lo, hi = prof[0] + 0.1 * (prof[-1] - prof[0]), prof[0] + 0.9 * (prof[-1] - prof[0])
    a = next((i for i, v in enumerate(prof) if v >= lo), 0)
    b = next((i for i, v in enumerate(prof) if v >= hi), len(prof) - 1)
    return float(max(0, b - a))


def shadow_of(frame, plate, mask, cv2):
    """A darker band just outside the bottom / right edge: {offset_px, darken} or None."""
    import numpy as np
    g, p = frame.mean(axis=2), plate.mean(axis=2)
    ring = cv2.dilate(mask.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    band = ring & ~mask
    ys, xs = np.nonzero(mask)
    if len(ys) == 0 or band.sum() < 30:
        return None
    cy, cx = ys.mean(), xs.mean()
    by, bx = np.nonzero(band)
    below = (by > cy) & (bx > cx - (xs.max() - xs.min()) / 2)
    above = by < cy
    if below.sum() < 10 or above.sum() < 10:
        return None
    dark_b = float(np.median((p - g)[by[below], bx[below]]))
    dark_a = float(np.median((p - g)[by[above], bx[above]]))
    if dark_b - dark_a < 6:
        return None
    return {"darken": round(dark_b - dark_a, 1), "side": "below"}


def rect_inside(frame, mask):
    import numpy as np
    b = bbox(mask)
    if not b:
        return 0.0
    g = frame[b[1]:b[1] + b[3], b[0]:b[0] + b[2]].mean(axis=2)
    if g.shape[0] < 8 or g.shape[1] < 8:
        return 0.0
    gy = np.abs(np.diff(g, axis=0)) > 15
    rows = (gy.mean(axis=1) > 0.6).sum()
    return float(rows) / g.shape[0]


def texty(frame, mask, plate):
    """A text-like region: many small strokes that differ from the plate, wider than tall."""
    import numpy as np
    cv2 = _cv()
    b = bbox(mask)
    if not b or b[2] < 2 * b[3] * 0.8:
        return False
    d = diff(frame, plate) > 30
    sub = (d & mask)[b[1]:b[1] + b[3], b[0]:b[0] + b[2]].astype(np.uint8)
    n, _, st, _ = cv2.connectedComponentsWithStats(sub, 8)
    small = sum(1 for c in range(1, n) if st[c, cv2.CC_STAT_AREA] < 0.2 * sub.size)
    fill = sub.mean()
    return small >= 3 and fill < 0.6


def classify(L, fr, plate, plate_noise, h, w, words_t):
    """(type, why) from editing signals."""
    rest = L["rest_f"]
    m = L["masks"][rest]
    area = m.mean()
    frame = fr[rest]
    bx = L["boxes"][rest]
    cy = (bx[1] + bx[3] / 2.0) / h
    contrast = float(diff(frame, plate)[m].mean()) if m.any() else 0.0
    if area >= OVERLAY_AREA and contrast < 60:
        return "overlay", f"covers {area:.0%} of the frame at low contrast ({contrast:.0f})"
    is_text = bool(L.get("text")) or texty(frame, m, plate)
    if is_text:
        word_built = len(words_t) and L.get("grew_in_steps")
        if cy >= CAPTION_Y or word_built:
            return "caption", f"text with its centre at {cy:.0%} of the height" + (" built in steps" if word_built else "")
        return "text", "OCR words inside" if L.get("text") else "text-like strokes"
    ri = rect_inside(frame, m)
    bright = float(frame[m].mean()) / 255.0 if m.any() else 0.0
    if ri >= 0.08 and bright > 0.6 and area > 0.04:
        return "ui", f"light ({bright:.2f}) with inner rows ({ri:.2f})"
    gr = L.get("grain")
    ncol = len(L.get("colour_bins") or [])
    if (gr is not None and plate_noise >= 1.5 and gr >= 0.6 * plate_noise) or ncol >= 14:
        return "footage", f"grain {gr} against the plate's {plate_noise:.1f}" if gr is not None else f"{ncol} colours"
    return "graphic", f"flat ({ncol} colour bins), grain {gr}"


def z_order(layers, fr):
    """In each overlap, the layer whose own colour shows is in front. Returns {id: z} (1 = back)."""
    import numpy as np
    ids = [L["id"] for L in layers]
    above = {i: set() for i in ids}
    for i, A in enumerate(layers):
        for B in layers[i + 1:]:
            common = sorted(set(A["masks"]) & set(B["masks"]))
            if not common:
                continue
            f = common[len(common) // 2]
            ba, bb = bbox(A["masks"][f]), bbox(B["masks"][f])
            if not ba or not bb:
                continue
            x0, y0 = max(ba[0], bb[0]), max(ba[1], bb[1])
            x1, y1 = min(ba[0] + ba[2], bb[0] + bb[2]), min(ba[1] + ba[3], bb[1] + bb[3])
            if x1 - x0 < 4 or y1 - y0 < 4:
                continue
            ov = np.zeros_like(A["masks"][f])  # the boxes' overlap where either layer shows
            ov[y0:y1, x0:x1] = True
            ov &= A["masks"][f] | B["masks"][f]
            if ov.sum() < 30:
                continue
            ca, cb = A.get("colour_ref"), B.get("colour_ref")
            if ca is None or cb is None:
                continue
            px = fr[f][ov].astype(np.float32)
            da = np.abs(px - ca).sum(axis=1).mean()
            db = np.abs(px - cb).sum(axis=1).mean()
            if abs(da - db) < 15:
                continue
            if da < db:
                above[A["id"]].add(B["id"])
            else:
                above[B["id"]].add(A["id"])
    z = {}

    def depth(i, seen=()):
        if i in z:
            return z[i]
        if i in seen:
            return 1
        z[i] = 1 + max([depth(j, seen + (i,)) for j in above[i]] or [0])
        return z[i]
    for i in ids:
        depth(i)
    return z


# ------------------------------------------------------------------ the run

def run(video, measure=None, content=None, words=None, use_ocr=True, width=360):
    import numpy as np
    cv2 = _cv()
    rgb, fps = decode(video, width)
    n, h, w = rgb.shape[:3]
    shots = shots_of(measure, n, fps) if measure else own_shots(rgb, fps)
    engine = None
    not_run = []
    if use_ocr:
        try:
            from rapidocr_onnxruntime import RapidOCR
            engine = RapidOCR()
        except Exception:
            not_run.append("ocr (pip install rapidocr-onnxruntime)")
    else:
        not_run.append("ocr (--no-ocr)")
    words_t = [float(x.get("start", x.get("s", 0))) for x in ((words or {}).get("words") if isinstance(words, dict)
                                                              else words or [])]
    min_px = MIN_AREA * h * w
    layers = []
    shot_info = []
    for si, (f0, f1) in enumerate(shots):
        fr = rgb[f0:f1 + 1]
        if len(fr) < 3:
            continue
        masks, bs, be, thr, dynamic = fg_masks(fr, cv2)
        noise = noise_level(fr)
        shot_info.append({"shot": si, "f0": f0, "f1": f1, "dynamic_plate": dynamic, "noise": round(noise, 2)})
        cand = []
        for tr in change_tracks(masks, f0, cv2, min_px):
            cand.append({"masks": tr["frames"], "from": ["change"]})
        for m in static_regions(bs, be, fr, thr, noise, cv2, min_px):
            pres = {}
            ref = bs[m].astype(np.int16)
            for i in range(len(fr)):
                d = np.abs(fr[i][m].astype(np.int16) - ref).max(axis=1)
                if (d <= thr).mean() >= 0.6:
                    pres[f0 + i] = m
            if len(pres) >= MIN_LIFE_F:
                cand.append({"masks": pres, "from": ["static"]})
        if engine is not None:
            lines = ocr_lines(fr, f0, fps, engine)
            groups = []
            for f, b, text in lines:
                g = next((g for g in groups if iou_px(g["box"], b) >= 0.4 and f - g["last"] <= 2 * fps), None)
                if g:
                    g["last"], g["box"] = f, b
                    g["texts"].append(text)
                    g["fs"].append(f)
                else:
                    groups.append({"box": b, "last": f, "texts": [text], "fs": [f]})
            for g in groups:
                x, y, bw, bh = g["box"]
                m = np.zeros((h, w), bool)
                m[max(0, y - 2):y + bh + 2, max(0, x - 2):x + bw + 2] = True
                hits = []
                for c in cand:
                    mid = sorted(c["masks"])[len(c["masks"]) // 2]
                    cm = c["masks"][mid]
                    inside = (cm & m).sum() / max(1, cm.sum())
                    if iou_px(bbox(cm), g["box"]) >= 0.3 or (cm & m).sum() > 0.5 * m.sum() or inside >= 0.6:
                        hits.append(c)
                hit = hits[0] if hits else None
                for other in hits[1:]:  # pieces of one line of text (words that came in one by one): one layer
                    if "change" not in other["from"] or "change" not in hit["from"]:
                        continue
                    for f, mm in other["masks"].items():
                        hit["masks"][f] = hit["masks"][f] | mm if f in hit["masks"] else mm
                    cand[:] = [c for c in cand if c is not other]
                text = max(g["texts"], key=len)
                if hit:
                    hit["text"] = text
                    hit["from"].append("ocr")
                else:
                    a, b = max(f0, min(g["fs"]) - int(OCR_EVERY_S * fps)), min(f1, max(g["fs"]) + int(OCR_EVERY_S * fps))
                    cand.append({"masks": {f: m for f in range(a, b + 1)}, "from": ["ocr"], "text": text})
        for c in content_seeds(content, si, f0, f1, fps, h, w):
            if not any(iou_px(bbox(cc["masks"][sorted(cc["masks"])[len(cc["masks"]) // 2]]), c["box"]) >= SEED_IOU
                       for cc in cand):
                m = np.zeros((h, w), bool)
                x, y, bw, bh = c["box"]
                m[y:y + bh, x:x + bw] = True
                cand.append({"masks": {f: m for f in range(c["a"], c["b"] + 1)}, "from": ["content"],
                             "label": c["label"]})
        merged = merge(cand)
        plate = bs
        for c in merged:
            L = finish(c, fr, f0, plate, be, fps, h, w, noise, words_t)
            if L:
                L["shot"] = si
                layers.append(L)
        vg = vignette(np.median(fr[::max(1, len(fr) // 9)], axis=0)) if not dynamic else None
        if vg is not None:
            full = np.ones((h, w), bool)
            layers.append({"shot": si, "masks": {f: full for f in range(f0, f1 + 1)},
                           "boxes": {f: [0, 0, w, h] for f in range(f0, f1 + 1)}, "rest_f": (f0 + f1) // 2,
                           "from": ["vignette"], "text": None, "label": None, "type": "overlay",
                           "type_why": f"the corners are {vg:.0%} darker than the centre (a vignette)",
                           "opacity": vg, "edge_soft_px": None, "shadow": None, "radius_px": None, "colours": [],
                           "grain": None, "z": 99, "series": {}})
    for i, L in enumerate(layers):
        L["id"] = f"L{i}"
    by_shot = {}
    for L in layers:
        by_shot.setdefault(L["shot"], []).append(L)
    for si, ls in by_shot.items():
        z = z_order(ls, rgb)
        for L in ls:
            L["z"] = L["z"] if "vignette" in L["from"] else z.get(L["id"], 1)
    out = []
    for L in layers:
        out.append(publish(L, fps, w, h))
    types = {}
    for L in out:
        types[L["type"]] = types.get(L["type"], 0) + 1
    return {"schema": SCHEMA, "fps": round(fps, 4), "frames": n, "width": w, "height": h, "shots": shot_info,
            "layers": out, "types": types, "not_run": not_run}


def content_seeds(content, si, f0, f1, fps, h, w):
    out = []
    for fr in (content or {}).get("frames") or []:
        t = float(fr.get("t", -1))
        f = int(round(t * fps))
        if not (f0 <= f <= f1):
            continue
        for e in fr.get("elements") or []:
            b = e.get("box_2d")
            if isinstance(b, list) and len(b) == 4:
                ymin, xmin, ymax, xmax = [float(v) / 1000.0 for v in b]
                out.append({"box": [int(xmin * w), int(ymin * h), int((xmax - xmin) * w), int((ymax - ymin) * h)],
                            "a": max(f0, f - int(fps // 2)), "b": min(f1, f + int(fps // 2)),
                            "label": e.get("label", "")})
    return out


def merge(cand):
    """Seeds of one thing (box IoU >= SEED_IOU over the frames both have) become one."""
    out = []
    for c in sorted(cand, key=lambda c: -len(c["masks"])):
        hit = None
        for o in out:
            common = sorted(set(o["masks"]) & set(c["masks"]))
            if common:
                ious = [iou_px(bbox(o["masks"][f]), bbox(c["masks"][f])) for f in common[::max(1, len(common) // 8)]]
                if sum(ious) / len(ious) >= SEED_IOU:
                    hit = o
                    break
            else:  # back to back in time at the same place: an entrance tracked by change, then a static rest
                fo, fc = sorted(o["masks"]), sorted(c["masks"])
                for a, b in ((fo[-1], fc[0]), (fc[-1], fo[0])):
                    if 0 < b - a <= 3:
                        A = o["masks"][a] if a in o["masks"] else c["masks"][a]
                        B = c["masks"][b] if b in c["masks"] else o["masks"][b]
                        if iou_px(bbox(A), bbox(B)) >= SEED_IOU:
                            hit = o
        if hit:
            for f, m in c["masks"].items():
                hit["masks"][f] = (hit["masks"][f] | m) if f in hit["masks"] and "change" in c["from"] else \
                    hit["masks"].get(f, m)
            hit["from"] = sorted(set(hit["from"]) | set(c["from"]))
            for k in ("text", "label"):
                if c.get(k) and not hit.get(k):
                    hit[k] = c[k]
        else:
            out.append(dict(c, masks=dict(c["masks"])))
    return out


def finish(c, fr, f0, plate, plate_end, fps, h, w, noise, words_t):
    import numpy as np
    cv2 = _cv()
    masks = {f: m for f, m in c["masks"].items() if m.any()}
    if len(masks) < MIN_LIFE_F:
        return None
    fs = sorted(masks)
    areas = np.array([masks[f].sum() for f in fs], float)
    if areas.max() < MIN_AREA * h * w:
        return None
    boxes = {f: bbox(masks[f]) for f in fs}
    edge = {f: (b[0] <= 1 or b[1] <= 1 or b[0] + b[2] >= w - 1 or b[1] + b[3] >= h - 1) for f, b in boxes.items()}
    big = areas >= 0.8 * np.percentile(areas, 90)
    calm = [f for f, ok in zip(fs, big) if ok and not edge[f]] or [f for f, ok in zip(fs, big) if ok] or fs
    rest = calm[len(calm) // 2]
    rm = masks[rest]
    pl = plate if not (diff(fr[rest - f0], plate)[rm].mean() < 10) else plate_end
    if diff(fr[rest - f0], pl)[rm].mean() < 10:  # on screen for the whole shot: paint the plate in under it
        grow = cv2.dilate(rm.astype(np.uint8), np.ones((9, 9), np.uint8))
        pl = cv2.inpaint(np.ascontiguousarray(pl), grow, 7, cv2.INPAINT_TELEA)
    px = fr[rest - f0][rm]
    q = (px // 24).astype(np.int32)
    if len(px):  # colour bins that hold at least 1 % of the layer (edges and codec noise do not count)
        keys, cnt = np.unique(q[:, 0] * 4096 + q[:, 1] * 64 + q[:, 2], return_counts=True)
        bins = keys[cnt >= 0.01 * len(px)]
    else:
        bins = []
    L = {"masks": masks, "boxes": boxes, "rest_f": rest, "from": c["from"], "text": c.get("text"),
         "label": c.get("label"), "colour_ref": np.median(px, axis=0) if len(px) else None,
         "colour_bins": list(bins[:64]), "colours": colours(px)}
    L["grain"] = grain_inside(fr, [f - f0 for f in fs], {f - f0: masks[f] for f in fs})
    steps = 0
    for a, b in zip(fs, fs[1:]):
        if areas[fs.index(b)] > 1.25 * areas[fs.index(a)] and areas[fs.index(a)] > 0:
            steps += 1
    L["grew_in_steps"] = steps >= 2
    Lr = dict(L, masks={0: rm}, boxes={0: boxes[rest]}, rest_f=0)
    t, why = classify(Lr, fr[rest - f0:rest - f0 + 1], pl, noise, h, w, words_t)
    L["type"], L["type_why"] = t, why
    rest_contrast = float(diff(fr[rest - f0], pl)[rm].mean()) if rm.any() else 0.0
    own = np.abs(L["colour_ref"] - np.median(pl[rm], axis=0)).max() if rm.any() else 0.0
    L["opacity"] = round(float(min(1.0, rest_contrast / max(1.0, own))), 3) if t == "overlay" else 1.0
    L["edge_soft_px"] = edge_soft(fr[rest - f0], pl, rm, cv2)
    L["shadow"] = shadow_of(fr[rest - f0], pl, rm, cv2)
    L["radius_px"] = radius_px(rm) if t in ("graphic", "ui", "footage") else None
    # per-frame series: centre, size, scale against rest, opacity over the rest mask moved to the frame's box
    rb = boxes[rest]
    rcx, rcy = rb[0] + rb[2] / 2.0, rb[1] + rb[3] / 2.0
    ys, xs = np.nonzero(rm)
    ser = {}
    for f in fs:
        b = boxes[f]
        cx, cy = b[0] + b[2] / 2.0, b[1] + b[3] / 2.0
        if edge[f]:  # partly off screen: the far edge and the rest size place the centre
            if b[0] <= 1 and b[2] < rb[2]:
                cx = b[0] + b[2] - rb[2] / 2.0
            elif b[0] + b[2] >= w - 1 and b[2] < rb[2]:
                cx = b[0] + rb[2] / 2.0
            if b[1] <= 1 and b[3] < rb[3]:
                cy = b[1] + b[3] - rb[3] / 2.0
            elif b[1] + b[3] >= h - 1 and b[3] < rb[3]:
                cy = b[1] + rb[3] / 2.0
        sc = math.sqrt(areas[fs.index(f)] / max(1.0, rm.sum())) if not edge[f] else None
        dx, dy = int(round(cx - rcx)), int(round(cy - rcy))
        yy, xx = ys + dy, xs + dx
        ok = (yy >= 0) & (yy < h) & (xx >= 0) & (xx < w)
        op = None
        if ok.sum() > 20 and rest_contrast > 5:
            op = float(diff(fr[f - f0][yy[ok], xx[ok]][None], pl[yy[ok], xx[ok]][None]).mean()) / rest_contrast
        ser[f] = [round(cx / w, 5), round(cy / h, 5), round(b[2] / w, 5), round(b[3] / h, 5),
                  None if sc is None else round(sc, 4), None if op is None else round(min(1.5, op), 4)]
    L["series"] = ser
    return L


def publish(L, fps, w, h):
    fs = sorted(L["boxes"])
    rb = L["boxes"][L["rest_f"]]
    frac = lambda b: [round(b[0] / w, 4), round(b[1] / h, 4), round(b[2] / w, 4), round(b[3] / h, 4)]  # noqa: E731
    rest = frac(rb)
    return {"id": L["id"], "shot": L["shot"], "type": L["type"], "type_why": L["type_why"], "from": L["from"],
            "in_f": fs[0], "out_f": fs[-1], "t0": round(fs[0] / fps, 4), "t1": round(fs[-1] / fps, 4),
            "rest_f": L["rest_f"], "rest_box": rest, "area": round(rest[2] * rest[3], 4), "z": L.get("z", 1),
            "text": L.get("text"), "label": L.get("label"), "opacity": L["opacity"],
            "edge_soft_px": L["edge_soft_px"], "shadow": L["shadow"], "radius_px": L["radius_px"],
            "colours": L["colours"], "grain": None if L["grain"] is None else round(L["grain"], 2),
            "boxes": {str(f): frac(L["boxes"][f]) for f in fs},
            "series_keys": ["x", "y", "w", "h", "scale", "opacity"],
            "series": {str(f): v for f, v in L["series"].items()},
            "seed": {"id": L["id"], "label": L["type"], "kind": L["type"], "t": round(L["rest_f"] / fps, 4),
                     "box_2d": [round(rest[1] * 1000), round(rest[0] * 1000), round((rest[1] + rest[3]) * 1000),
                                round((rest[0] + rest[2]) * 1000)]}}


def validate(doc):
    errs = []
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA:
        return ["schema is not layers/1"]
    for L in doc.get("layers") or []:
        for k in ("id", "type", "in_f", "out_f", "rest_box", "boxes", "z"):
            if k not in L:
                errs.append(f"{L.get('id')}: no {k}")
        if L.get("type") not in ("overlay", "caption", "text", "ui", "footage", "graphic"):
            errs.append(f"{L.get('id')}: unknown type {L.get('type')}")
    return errs


# ------------------------------------------------------------------ benchmark

def match(truth, doc):
    """[(truth layer, found layer, mean IoU)] by the mean box IoU over the frames both have (>= 0.5)."""
    import bench
    pairs = []
    for T in truth["layers"]:
        if T["in_f"] is None:
            continue
        for F in doc.get("layers") or []:
            common = [f for f in F["boxes"] if f in T["boxes"]]
            if len(common) < 3:
                continue
            m = sum(bench.iou(F["boxes"][f], T["boxes"][f]) for f in common) / len(common)
            if m >= 0.5:
                pairs.append((m, T["id"], F["id"]))
    pairs.sort(reverse=True)
    used_t, used_f, out = set(), set(), []
    tl = {T["id"]: T for T in truth["layers"]}
    fl = {F["id"]: F for F in doc.get("layers") or []}
    for m, t, f in pairs:
        if t in used_t or f in used_f:
            continue
        used_t.add(t)
        used_f.add(f)
        out.append((tl[t], fl[f], m))
    return out


def bench_score(acc, truth, doc, rd):
    if not doc:
        return
    found = doc.get("layers") or []
    real = [T for T in truth["layers"] if T["in_f"] is not None]
    pairs = match(truth, doc)
    acc.ratio("layers.det_p", len(pairs), len(found))
    acc.ratio("layers.det_r", len(pairs), len(real))
    for T, F, m in pairs:
        acc.add("layers.box_iou", m)
        acc.add("layers.in_err_f", abs(F["in_f"] - T["in_f"]))
        acc.add("layers.out_err_f", abs(F["out_f"] - T["out_f"]))
        acc.ratio("layers.type_acc", int(F["type"] == T["type"]), 1)
        acc.ratio(f"layers.type_acc.{T['type']}", int(F["type"] == T["type"]), 1)
        if T.get("radius_px") is not None and F.get("radius_px") is not None and T["shape"] != "icon":
            scale = truth["w"] / 360.0 * (doc["width"] / truth["w"])
            acc.add("layers.radius_err_px", abs(F["radius_px"] - T["radius_px"] * scale))
        if T["type"] == "graphic":
            acc.ratio("layers.shadow_acc", int(bool(F.get("shadow")) == bool(T.get("shadow"))), 1)
    byt = {T["id"]: F for T, F, _ in pairs}
    for i, A in enumerate(real):
        for B in real[i + 1:]:
            if A["shot"] != B["shot"] or A["z"] == B["z"] or A["id"] not in byt or B["id"] not in byt:
                continue
            common = [f for f in A["boxes"] if f in B["boxes"]]
            if not any(__import__("bench").iou(A["boxes"][f], B["boxes"][f]) > 0 for f in common):
                continue
            fa, fb = byt[A["id"]], byt[B["id"]]
            if fa["z"] == fb["z"]:
                acc.ratio("layers.z_pair_acc", 0, 1)
            else:
                acc.ratio("layers.z_pair_acc", int((fa["z"] > fb["z"]) == (A["z"] > B["z"])), 1)


def main(argv=None):
    store.print_utf8()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--out", required=True)
    ap.add_argument("--measure")
    ap.add_argument("--motion")
    ap.add_argument("--content")
    ap.add_argument("--words")
    ap.add_argument("--no-ocr", action="store_true")
    ap.add_argument("--width", type=int, default=360)
    a = ap.parse_args(argv)
    for mod in ("numpy", "cv2"):
        if importlib.util.find_spec(mod) is None:
            print(f"missing: {mod}", file=sys.stderr)
            return 3
    if not Path(a.video).is_file():
        print(f"error: no such video: {a.video}", file=sys.stderr)
        return 2
    rd = lambda p: store.read_json(Path(p), None) if p and Path(p).is_file() else None  # noqa: E731
    try:
        doc = run(a.video, rd(a.measure), rd(a.content), rd(a.words), not a.no_ocr, a.width)
    except (BadInput, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    errs = validate(doc)
    if errs:
        print("internal: layers.json failed validation: " + "; ".join(errs[:5]), file=sys.stderr)
        return 1
    store.write_json(a.out, doc)
    print(f"wrote {a.out}: {len(doc['layers'])} layers {doc['types']}; not run: {', '.join(doc['not_run']) or 'none'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
