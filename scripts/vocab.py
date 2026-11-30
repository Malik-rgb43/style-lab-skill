#!/usr/bin/env python3
"""The editing vocabulary: name each transition, each text reveal and each layer entrance the way an editor would,
with small classifiers trained on synthetic events whose truth is known (no cloud, no big model).

    vocab.py train [--n 160] [--seed 3] [--heads transition] [--out assets/vocab]   data, fit, weights + accuracy
    vocab.py label-video <video> --out vocab.json [--shots shots.json] [--measure measure.json]
                         [--layers layers.json] [--keyframes keyframes.json]
    vocab.py label <pack> --id V01                             the same into analysis/V01/vocab.json
    vocab.py info                                              the shipped models: classes, accuracy

Heads and classes:
  transition  hard, dissolve, whip-l/r/u/d, zoom-in, zoom-out, flash, wipe-l/r/u/d   (glitch is not generated yet:
              a glitch reads as its nearest class)
  text        cut-on, fade, word-by-word, typewriter, mask-rise, scale-pop, slide
  enter       cut, fade, slide-l/r/u/d, scale, pop-overshoot      (direction = direction of travel)
Features (measured, the same code in training and labelling):
  transition  17 frames around the cut at 64 x 112: frame difference, mean level (flashes), the global shift
              between frames (phase correlation: whips), which half of the frame turns into the new shot first
              (wipes), sharpness (blur), the zoom fit (a frame against the previous one scaled up / down); each
              profile resampled to 9 points
  text        the layer's box over its entrance: ink per vertical strip over time (left to right, flipped so the
              side that fills first is the left: Hebrew reads the same as English), the ink centre's rise, the
              box's growth, the contrast level (fades)
  enter       the layer's series over its entrance (x, y offset from rest in box sizes, scale, opacity)
Model: a softmax regression (numpy, standardised features, L2), 20 % held out. assets/vocab/<head>.json holds the
weights, the classes, the feature version, the held-out accuracy and the confusion table. Under p 0.6 a label is
"unsure" and the top 3 are kept.

Exit codes: 0 ok, 2 bad input, 3 numpy or opencv missing.
"""
import argparse
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import store  # noqa: E402

SCHEMA = "vocab/1"
FEATURE_VERSION = 1
UNSURE_P = 0.6
TR_W, TR_H, TR_HALF = 64, 112, 8
TXT_STRIPS, TXT_T, TXT_WIN = 6, 10, 36
ENT_T, ENT_WIN = 10, 26
HEADS = {
    "transition": ["hard", "dissolve", "whip-l", "whip-r", "whip-u", "whip-d", "zoom-in", "zoom-out", "flash",
                   "wipe-l", "wipe-r", "wipe-u", "wipe-d"],
    "text": ["cut-on", "fade", "word-by-word", "typewriter", "mask-rise", "scale-pop", "slide"],
    "enter": ["cut", "fade", "slide-l", "slide-r", "slide-u", "slide-d", "scale", "pop-overshoot"],
}


def assets_dir():
    return HERE.parent / "assets" / "vocab"


def _resample(v, n):
    import numpy as np
    v = np.asarray(v, float)
    if len(v) == 0:
        return np.zeros(n)
    if len(v) == 1:
        return np.full(n, v[0])
    return np.interp(np.linspace(0, len(v) - 1, n), np.arange(len(v)), v)


# ------------------------------------------------------------------ features

def transition_features(frames):
    """frames: 2*TR_HALF+1 RGB uint8 frames (any size) centred on the cut."""
    import cv2
    import numpy as np
    g = [cv2.resize(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), (TR_W, TR_H)).astype(np.float32) / 255.0 for f in frames]
    A, B = g[0], g[-1]
    diff, lum, sx, sy, sharp, zin, zout = [], [], [], [], [], [], []
    halves = {k: [] for k in ("l", "r", "u", "d")}
    win = cv2.createHanningWindow((TR_W, TR_H), cv2.CV_32F)
    for i in range(1, len(g)):
        a, b = g[i - 1], g[i]
        diff.append(float(np.abs(b - a).mean()))
        (dx, dy), resp = cv2.phaseCorrelate(a, b, win)
        sx.append(dx / TR_W * float(resp > 0.05))
        sy.append(dy / TR_H * float(resp > 0.05))
        sharp.append(float(cv2.Laplacian(b, cv2.CV_32F).var()))
        for s, lst in ((1.12, zin), (1 / 1.12, zout)):
            M = cv2.getRotationMatrix2D((TR_W / 2, TR_H / 2), 0, s)
            z = cv2.warpAffine(a, M, (TR_W, TR_H), borderMode=cv2.BORDER_REFLECT)
            lst.append(float(np.abs(b - z).mean()) - diff[-1])
    for f in g:
        lum.append(float(f.mean()))
        dA, dB = np.abs(f - A), np.abs(f - B)
        nearB = (dB < dA).astype(np.float32)
        h2, w2 = TR_H // 2, TR_W // 2
        halves["l"].append(nearB[:, :w2].mean())
        halves["r"].append(nearB[:, w2:].mean())
        halves["u"].append(nearB[:h2].mean())
        halves["d"].append(nearB[h2:].mean())
    sharp = np.asarray(sharp)
    sharp = sharp / max(1e-6, float(np.median(sharp)))
    lum = np.asarray(lum)
    feats = [_resample(diff, 9), _resample(lum - (lum[0] + lum[-1]) / 2, 9), _resample(np.abs(sx), 9),
             _resample(sx, 9), _resample(np.abs(sy), 9), _resample(sy, 9), _resample(np.log(sharp + 1e-3), 9),
             _resample(zin, 9), _resample(zout, 9)]
    for k in ("l", "r", "u", "d"):
        feats.append(_resample(halves[k], 9))
    feats.append(_resample(np.asarray(halves["l"]) - np.asarray(halves["r"]), 9))
    feats.append(_resample(np.asarray(halves["u"]) - np.asarray(halves["d"]), 9))
    d = np.asarray(diff)
    feats.append(np.array([d.max(), (d > 0.5 * d.max()).sum() / len(d), lum.max() - max(lum[0], lum[-1])]))
    return np.concatenate(feats)


def _ink(frame, plate, box, thr=30):
    import numpy as np
    x0, y0, x1, y1 = box
    d = np.abs(frame[y0:y1, x0:x1].astype(np.int16) - plate[y0:y1, x0:x1].astype(np.int16)).max(axis=2)
    return d > thr, d


def text_features(frames, plate, box):
    """frames: the layer's entrance window (RGB uint8, full frame); box: [x0, y0, x1, y1] px of the rest box grown."""
    import numpy as np
    inks, levels, cy, hs, cx = [], [], [], [], []
    for f in frames:
        m, d = _ink(f, plate, box)
        inks.append(m)
        levels.append(float(d[m].mean()) if m.any() else 0.0)
        ys, xs = np.nonzero(m)
        cy.append(ys.mean() / m.shape[0] if len(ys) else np.nan)
        cx.append(xs.mean() / m.shape[1] if len(xs) else np.nan)
        hs.append((ys.max() - ys.min() + 1) / m.shape[0] if len(ys) else 0.0)
    final = inks[-1]
    w = final.shape[1]
    edges = np.linspace(0, w, TXT_STRIPS + 1).astype(int)
    tot = np.array([max(1, final[:, edges[k]:edges[k + 1]].sum()) for k in range(TXT_STRIPS)], float)
    prof = np.array([[m[:, edges[k]:edges[k + 1]].sum() / tot[k] for k in range(TXT_STRIPS)] for m in inks])
    prof = np.clip(prof, 0, 1.5)
    first = [next((i for i, v in enumerate(prof[:, k]) if v > 0.5), len(prof)) for k in range(TXT_STRIPS)]
    if np.mean(first[TXT_STRIPS // 2:]) < np.mean(first[:TXT_STRIPS // 2]):  # fills from the right: flip
        prof = prof[:, ::-1]
        cx = [1 - v if v == v else v for v in cx]
    cyv = np.asarray(cy, float)
    fin_cy = cyv[np.isfinite(cyv)][-1] if np.isfinite(cyv).any() else 0.5
    cyv = np.where(np.isfinite(cyv), cyv - fin_cy, 0.3)
    cxv = np.asarray(cx, float)
    fin_cx = cxv[np.isfinite(cxv)][-1] if np.isfinite(cxv).any() else 0.5
    cxv = np.where(np.isfinite(cxv), cxv - fin_cx, -0.3)
    lv = np.asarray(levels) / max(1e-6, max(levels))
    hv = np.asarray(hs) / max(1e-6, hs[-1] or 1)
    feats = [_resample(prof[:, k], TXT_T) for k in range(TXT_STRIPS)]
    firsts = np.sort(np.asarray(first, float)) / len(prof)
    feats += [_resample(cyv, TXT_T), _resample(cxv, TXT_T), _resample(lv, TXT_T), _resample(hv, TXT_T), firsts,
              np.array([np.std(first) / len(prof), (np.diff(prof.sum(axis=1)) > 0.05).sum() / len(prof)])]
    return np.concatenate(feats)


def enter_features(ser, rest, size):
    """ser: [(x, y, scale, opacity)] per frame of the entrance window (None allowed); rest (x, y); size (w, h)."""
    import numpy as np
    arr = np.array([[np.nan if v is None else v for v in r] for r in ser], float)
    for k in range(arr.shape[1]):
        col = arr[:, k]
        ok = np.isfinite(col)
        if not ok.any():
            arr[:, k] = 1.0 if k >= 2 else 0.0
        else:
            arr[:, k] = np.interp(np.arange(len(col)), np.nonzero(ok)[0], col[ok])
    dx = (arr[:, 0] - rest[0]) / max(1e-3, size[0])
    dy = (arr[:, 1] - rest[1]) / max(1e-3, size[1])
    sc, op = arr[:, 2], arr[:, 3]
    feats = [_resample(np.clip(dx, -4, 4), ENT_T), _resample(np.clip(dy, -4, 4), ENT_T), _resample(sc, ENT_T),
             _resample(op, ENT_T),
             np.array([sc.max() - 1, sc.min(), op.min(), np.abs(dx).max(), np.abs(dy).max(), np.sign(dx[0]) * (abs(dx[0]) > 0.3),
                       np.sign(dy[0]) * (abs(dy[0]) > 0.3)])]
    return np.concatenate(feats)


# ------------------------------------------------------------------ synthetic training data

def gen_transition(kind, rng):
    import numpy as np
    import bench_gen as bg
    w, h = 180, 320  # full-size-like frames: the blur and edge sizes of the real transitions
    pa = [tuple(int(v) for v in rng.integers(0, 256, 3)) for _ in range(3)]
    pb = [tuple(int(v) for v in rng.integers(0, 256, 3)) for _ in range(3)]
    flatA, flatB = rng.random() < 0.3, rng.random() < 0.3
    A0 = np.ones((h, w, 3), np.float32) * np.asarray(pa[0], np.float32) / 255 if flatA else \
        bg.texture(np.random.default_rng(int(rng.integers(1 << 30))), h, w, pa)
    B0 = np.ones((h, w, 3), np.float32) * np.asarray(pb[0], np.float32) / 255 if flatB else \
        bg.texture(np.random.default_rng(int(rng.integers(1 << 30))), h, w, pb)
    dur = {"hard": 1, "dissolve": int(rng.integers(6, 16)), "flash": int(rng.integers(4, 9))}.get(
        kind, int(rng.integers(4, 9)) if kind.startswith(("whip", "zoom")) else int(rng.integers(6, 14)))
    n = 2 * TR_HALF + 1
    start = TR_HALF - dur // 2 + int(rng.integers(-1, 2))
    drift = rng.normal(0, 0.003, 2)
    out = []
    for i in range(n):
        sh = np.float32([[1, 0, drift[0] * i * w], [0, 1, drift[1] * i * h]])
        import cv2
        A = cv2.warpAffine(A0, sh, (w, h), borderMode=cv2.BORDER_REFLECT)
        B = cv2.warpAffine(B0, sh, (w, h), borderMode=cv2.BORDER_REFLECT)
        if not flatA:
            A = A + rng.normal(0, 0.02, A.shape).astype(np.float32)
        if not flatB:
            B = B + rng.normal(0, 0.02, B.shape).astype(np.float32)
        if kind == "hard":
            img = A if i < TR_HALF else B
        else:
            p = (i - start + 0.5) / dur
            img = A if p <= 0 else B if p >= 1 else bg.mix(kind, A, B, p)
        out.append((np.clip(img, 0, 1) * 255).astype(np.uint8))
    return out


def gen_text(kind, rng):
    import numpy as np
    import bench_gen as bg
    w, h = 144, 256
    case = bg.Case("t", "text", int(rng.integers(1 << 30)), 2.0, w=w, h=h)
    flat = rng.random() < 0.5
    sh = case.add_shot(0, case.n - 1, "flat" if flat else "footage")
    col = (255, 255, 255) if sum(sh["palette"][0]) < 380 or not flat else (20, 20, 25)
    words = list(rng.choice(bg.WORDS, int(rng.integers(2, 5)), replace=False))
    L = bg.make_text_layer(case, "T", words, int(rng.integers(16, 26)), col, 0.5, float(rng.uniform(0.3, 0.7)), 2,
                           kind, rng, 4, gap=int(rng.integers(2, 7)))
    sh["layers"].append(L)
    acc = {}
    frames = [(case.render_shot(sh, f, acc) * 255).astype(np.uint8) for f in range(min(case.n, 4 + TXT_WIN))]
    plate, _ = case.plate_frame(sh, 0)
    plate = (np.clip(plate, 0, 1) * 255).astype(np.uint8)
    boxes = [acc.get("T", {}).get(f, (None,))[0] for f in range(len(frames))]
    rest = next((b for b in reversed(boxes) if b), None)
    if rest is None:
        return None
    return frames[2:], plate, rest


def gen_enter(kind, rng):
    import numpy as np
    import bench_gen as bg
    w, h = 108, 192
    case = bg.Case("e", "motion", int(rng.integers(1 << 30)), 1.6, w=w, h=h)
    sh = case.add_shot(0, case.n - 1, "flat" if rng.random() < 0.5 else "footage")
    L = bg.graphic_layer(case, rng, "L", 2)
    dur = int(rng.integers(6, 18))
    if kind == "cut":
        L.in_f = 3
    elif kind == "fade":
        bg.add_enter(L, rng, 3, dur, kind="fade")
    elif kind.startswith("slide"):
        d = kind[-1]
        p = "x" if d in "lr" else "y"
        off = float(rng.uniform(0.15, 0.4)) * (1 if d in "lu" else -1)  # travel right = start left of rest
        bg.add_enter(L, rng, 3, dur, kind="slide", from_off=off, prop=p)
    elif kind == "scale":
        bg.add_enter(L, rng, 3, dur, kind="scale")
    else:
        bg.add_enter(L, rng, 3, dur, kind="pop")
    sh["layers"].append(L)
    acc = {}
    frames = [(case.render_shot(sh, f, acc) * 255).astype(np.uint8) for f in range(min(case.n, 3 + ENT_WIN))]
    plate, _ = case.plate_frame(sh, 0)
    plate = (np.clip(plate, 0, 1) * 255).astype(np.uint8)
    return frames[1:], plate


def series_from_frames(frames, plate, thr=26):
    """What layers.py measures, from frames and the plate: [(x, y, scale, opacity)] and the rest box (fractions)."""
    import numpy as np
    import layers as LY
    cv2 = LY._cv()
    masks = [LY.clean(LY.diff(f, plate) > thr, cv2) for f in frames]
    h, w = plate.shape[:2]
    rm = masks[-1]
    rb = LY.bbox(rm)
    if rb is None:
        return None
    rcx, rcy = rb[0] + rb[2] / 2, rb[1] + rb[3] / 2
    rest_c = float(LY.diff(frames[-1], plate)[rm].mean())
    ys, xs = np.nonzero(rm)
    out = []
    for f, m in zip(frames, masks):
        b = LY.bbox(m)
        if b is None or m.sum() < 6:
            out.append((None, None, None, 0.0))
            continue
        cx, cy = b[0] + b[2] / 2, b[1] + b[3] / 2
        sc = math.sqrt(m.sum() / max(1, rm.sum()))
        dx, dy = int(round(cx - rcx)), int(round(cy - rcy))
        yy, xx = ys + dy, xs + dx
        ok = (yy >= 0) & (yy < h) & (xx >= 0) & (xx < w)
        op = float(LY.diff(f[yy[ok], xx[ok]][None], plate[yy[ok], xx[ok]][None]).mean()) / max(1.0, rest_c) \
            if ok.sum() > 5 else 0.0
        out.append((cx / w, cy / h, sc, min(1.5, op)))
    return out, (rcx / w, rcy / h), (rb[2] / w, rb[3] / h)


def make_data(head, n, rng):
    import numpy as np
    X, y = [], []
    for ci, kind in enumerate(HEADS[head]):
        k = 0
        tries = 0
        while k < n and tries < 3 * n:
            tries += 1
            try:
                if head == "transition":
                    x = transition_features(gen_transition(kind, rng))
                elif head == "text":
                    g = gen_text(kind, rng)
                    if g is None:
                        continue
                    frames, plate, rb = g
                    hh, ww = plate.shape[:2]
                    box = grow_box(rb, ww, hh)
                    x = text_features(frames, plate, box)
                else:
                    frames, plate = gen_enter(kind, rng)
                    s = series_from_frames(frames, plate)
                    if s is None:
                        continue
                    x = enter_features(*s)
            except Exception:
                continue
            if not np.isfinite(x).all():
                continue
            X.append(x)
            y.append(ci)
            k += 1
    return np.asarray(X, np.float32), np.asarray(y, int)


def grow_box(rb, w, h, g=0.2):
    x, y, bw, bh = rb
    return [max(0, int((x - g * bw) * w)), max(0, int((y - g * bh) * h)), min(w, int((x + bw * (1 + g)) * w)),
            min(h, int((y + bh * (1 + g)) * h))]


# ------------------------------------------------------------------ the model

def fit(X, y, k, l2=1e-3, iters=600, lr=0.5):
    import numpy as np
    mu, sd = X.mean(axis=0), X.std(axis=0) + 1e-6
    Z = (X - mu) / sd
    W = np.zeros((Z.shape[1], k))
    b = np.zeros(k)
    Y = np.eye(k)[y]
    for _ in range(iters):
        logits = Z @ W + b
        logits -= logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        G = (P - Y) / len(Z)
        W -= lr * (Z.T @ G + l2 * W)
        b -= lr * G.sum(axis=0)
    return {"mu": mu, "sd": sd, "W": W, "b": b}


def predict(model, x):
    import numpy as np
    z = (np.asarray(x, float) - model["mu"]) / model["sd"]
    logits = z @ model["W"] + model["b"]
    logits = logits - logits.max()
    p = np.exp(logits)
    return p / p.sum()


def train(n=160, seed=3, out=None, heads=None):
    import numpy as np
    out = Path(out or assets_dir())
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    report = {}
    for head, classes in HEADS.items():
        if heads and head not in heads:
            continue
        X, y = make_data(head, n, rng)
        idx = rng.permutation(len(y))
        cut = int(len(y) * 0.8)
        tr, te = idx[:cut], idx[cut:]
        m = fit(X[tr], y[tr], len(classes))
        conf = np.zeros((len(classes), len(classes)), int)
        for i in te:
            conf[y[i], int(np.argmax(predict(m, X[i])))] += 1
        acc = float(np.trace(conf) / max(1, conf.sum()))
        full = fit(X, y, len(classes))
        doc = {"schema": "vocab_model/1", "head": head, "classes": classes, "feature_version": FEATURE_VERSION,
               "n_train": int(len(y)), "heldout_acc": round(acc, 4),
               "confusion": {"rows_true_cols_pred": classes, "matrix": conf.tolist()},
               "mu": [round(float(v), 6) for v in full["mu"]], "sd": [round(float(v), 6) for v in full["sd"]],
               "W": [[round(float(v), 6) for v in row] for row in full["W"]], "b": [round(float(v), 6) for v in full["b"]]}
        (out / f"{head}.json").write_text(json.dumps(doc), encoding="utf-8")
        report[head] = {"n": int(len(y)), "heldout_acc": round(acc, 4)}
    return report


def load_model(head):
    import numpy as np
    p = assets_dir() / f"{head}.json"
    d = store.read_json(p, None)
    if not d:
        return None
    return {"classes": d["classes"], "mu": np.asarray(d["mu"]), "sd": np.asarray(d["sd"]), "W": np.asarray(d["W"]),
            "b": np.asarray(d["b"]), "acc": d.get("heldout_acc")}


def labelled(model, x):
    import numpy as np
    p = predict(model, x)
    order = np.argsort(-p)
    top = [{"label": model["classes"][k], "p": round(float(p[k]), 3)} for k in order[:3]]
    lab = top[0]["label"] if top[0]["p"] >= UNSURE_P else "unsure"
    return {"label": lab, "p": top[0]["p"], "top3": top}


# ------------------------------------------------------------------ labelling a video

def label_video(video, shots=None, measure=None, layers=None):
    import numpy as np
    import video_kind as vk
    rgb, fps = vk.decode_rgb(video, 144)
    n = len(rgb)
    out = {"schema": SCHEMA, "fps": round(fps, 4), "transitions": [], "text": [], "enters": [], "not_run": []}
    mt = load_model("transition")
    cuts = (shots or {}).get("cuts")
    if cuts is None:
        cuts = [c for c in (measure or {}).get("cuts") or [] if c.get("kind") != "jump"]
    if mt is None:
        out["not_run"].append("transition model missing: vocab.py train")
    else:
        for c in cuts or []:
            f = int(c.get("frame", round(c["t"] * fps)))
            if c.get("kind") == "gradual":
                f += int(c.get("dur_f") or 0) // 2
            a, b = f - TR_HALF, f + TR_HALF
            if a < 0 or b >= n:
                continue
            r = labelled(mt, transition_features(list(rgb[a:b + 1])))
            out["transitions"].append(dict(r, t=round(c["t"], 4), frame=int(c.get("frame", round(c["t"] * fps)))))
    lay = (layers or {}).get("layers") or []
    if lay:
        lw, lh = (layers or {}).get("width") or 360, (layers or {}).get("height") or 640
        h, w = rgb.shape[1:3]
        mtx, me = load_model("text"), load_model("enter")
        for L in lay:
            if "vignette" in (L.get("from") or []):
                continue
            f0 = L["in_f"]
            if L["type"] in ("text", "caption") and mtx is not None:
                a, b = max(0, f0 - 1), min(n - 1, f0 - 1 + TXT_WIN)
                if b - a < 6:
                    continue
                plate = rgb[max(0, a - 2)]
                box = grow_box(L["rest_box"], w, h)
                x = text_features(list(rgb[a:b + 1]), plate, box)
                if np.isfinite(x).all():
                    out["text"].append(dict(labelled(mtx, x), id=L["id"]))
            if me is not None:  # the layer's own series (on the benchmark these beat a re-measure from the frames)
                ser = L.get("series") or {}
                keys = L.get("series_keys") or ["x", "y", "w", "h", "scale", "opacity"]
                ix = [keys.index(k) for k in ("x", "y", "scale", "opacity")]
                rows = []
                for f in range(f0 - 1, f0 - 1 + ENT_WIN):
                    r = ser.get(str(f))
                    rows.append(tuple(r[i] for i in ix) if r else (None, None, None, 0.0 if f < f0 else None))
                rb = L["rest_box"]
                x = enter_features(rows, (rb[0] + rb[2] / 2, rb[1] + rb[3] / 2), (rb[2], rb[3]))
                if np.isfinite(x).all():
                    out["enters"].append(dict(labelled(me, x), id=L["id"]))
    return out


def bench_score(acc, truth, doc, rd):
    if not doc:
        return
    for c in truth["cuts"]:
        got = min(doc.get("transitions") or [], key=lambda t: abs(t["frame"] - c["frame"]), default=None)
        if got is None or abs(got["frame"] - c["frame"]) > max(3, c["dur_f"]):
            continue
        acc.ratio("vocab.transition_acc", int(got["label"] == c["kind"]), 1)
        acc.ratio("vocab.transition_top3", int(c["kind"] in [x["label"] for x in got["top3"]]), 1)
    lay = store.read_json(Path(rd) / "layers.json", None) if rd else None
    if not lay:
        return
    import layers as LY
    byid = {F["id"]: T for T, F, _ in LY.match(truth, lay)}
    for r in doc.get("text") or []:
        T = byid.get(r["id"])
        if T and T.get("reveal"):
            acc.ratio("vocab.text_reveal_acc", int(r["label"] == T["reveal"]), 1)
    for r in doc.get("enters") or []:
        T = byid.get(r["id"])
        if T and T.get("enter") and T["enter"]["label"] in HEADS["enter"]:
            acc.ratio("vocab.enter_acc", int(r["label"] == T["enter"]["label"]), 1)


def main(argv=None):
    store.print_utf8()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--n", type=int, default=160)
    t.add_argument("--seed", type=int, default=3)
    t.add_argument("--out")
    t.add_argument("--heads", help="comma list of heads to train (default: all)")
    lv = sub.add_parser("label-video")
    lv.add_argument("video")
    lv.add_argument("--out", required=True)
    lv.add_argument("--shots")
    lv.add_argument("--measure")
    lv.add_argument("--layers")
    lv.add_argument("--keyframes")
    lb = sub.add_parser("label")
    lb.add_argument("pack")
    lb.add_argument("--id", required=True)
    sub.add_parser("info")
    a = ap.parse_args(argv)
    rd = lambda p: store.read_json(Path(p), None) if p and Path(p).is_file() else None  # noqa: E731
    if a.cmd == "train":
        rep = train(a.n, a.seed, a.out, set(a.heads.split(",")) if a.heads else None)
        print(json.dumps(rep, indent=1))
        return 0
    if a.cmd == "info":
        for h in HEADS:
            m = store.read_json(assets_dir() / f"{h}.json", None)
            print(f"{h:11s} " + (f"{len(m['classes'])} classes, held-out accuracy {m['heldout_acc']}, n {m['n_train']}"
                                 if m else "not trained (vocab.py train)"))
        return 0
    if a.cmd == "label":
        adir = Path(a.pack) / "analysis" / a.id
        refs = sorted((Path(a.pack) / "refs").glob(f"{a.id}.*"))
        video = next((p for p in refs if p.suffix.lower() in (".mp4", ".mov", ".webm", ".mkv")), None)
        if not adir.is_dir() or video is None:
            print(f"error: no analysis/{a.id} or refs/{a.id}.* in {a.pack}", file=sys.stderr)
            return 2
        doc = label_video(video, rd(adir / "shots.json"), rd(adir / "measure.json"), rd(adir / "layers.json"))
        store.write_json(adir / "vocab.json", doc)
        print(f"wrote {adir / 'vocab.json'} (run timeline.py build to fold it in)")
        return 0
    if not Path(a.video).is_file():
        print(f"error: no such video: {a.video}", file=sys.stderr)
        return 2
    doc = label_video(a.video, rd(a.shots), rd(a.measure), rd(a.layers))
    store.write_json(a.out, doc)
    print(f"wrote {a.out}: {len(doc['transitions'])} transitions, {len(doc['text'])} text reveals, "
          f"{len(doc['enters'])} entrances; not run: {', '.join(doc['not_run']) or 'none'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
