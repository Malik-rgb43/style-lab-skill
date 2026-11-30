#!/usr/bin/env python3
"""The renderer behind bench.py: short test videos where every layer, keyframe, curve, transition, text reveal,
sound and beat is known, so every analysis tool can be scored against the truth.

Deterministic (numpy + Pillow + OpenCV + ffmpeg; the same seed gives the same bytes of truth). Not a CLI: bench.py
gen calls `make_case(recipe, seed, out_dir)`.

What a case holds (any subset, by recipe):
  - a background: "footage" (a smooth random texture with film grain that changes every frame), "flat" (one colour,
    no grain: a motion-graphics plate), "ui" (a light app screen), "stills" (grainless photo-like textures);
  - 1-7 layers: card (flat rounded rectangle), panel (card with a soft drop shadow), icon (flat disc with a mark),
    pip (a grainy footage window: type footage), text (a line of words with a reveal kind), caption (text in the
    bottom band, word by word, tied to words.json), ui (a panel of rows and buttons), overlay (a full-frame vignette
    at low opacity, with grain);
  - keyframes per property (x, y, scale, rotation, opacity) on curves of the motion-speeds library when it is
    installed (else four cubic beziers), holds, exits, a stagger group with known offsets, a stepped layer (12
    pictures a second inside 30 fps), motion blur on some layers (5 sub-frames, 180 degree shutter), a layer
    attached to another (moves with it);
  - shots joined by a transition of known kind (hard, dissolve, whip-l/r/u/d, zoom-in/out, flash, wipe-l/r/u/d);
  - a camera move over the plate (or over everything) on a known curve, or a handheld shake;
  - a cursor (screen recordings), stills with a slow push (slideshows);
  - sound: beat clicks (kick on every beat, louder on the downbeat) and SFX (whoosh, pop, hit) at known offsets
    from the visual events they belong to; words.json with the time each on-screen word is SAID.

Truth conventions: frames are 0-based ints at the case fps; positions are frame fractions (x right, y down);
a layer's in_f / out_f are its first and last frame with a visible pixel (alpha > 0.1); a word's f_shown is the
first frame at least half of its ink is visible; a transition's frame is its first frame (hard: the first frame
of the new shot), f0..f1 its span; a move's label direction is the direction of travel (slide-r travels right).
"""
import json
import math
import os
import subprocess
import sys
import wave
import zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FPS = 30
W, H = 360, 640
SR = 48000
ENTER_FAMILIES = ("decelerate", "ae_influence", "ease_and_wizz", "penner", "spring", "overshoot", "ui", "text",
                  "pro", "bounce", "physical")
FALLBACK = {  # used when the motion-speeds skill is not installed: (family, cubic bezier)
    "fb.out": ("decelerate", [0.0, 0.0, 0.58, 1.0]),
    "fb.inout": ("ease_and_wizz", [0.42, 0.0, 0.58, 1.0]),
    "fb.back": ("overshoot", [0.34, 1.56, 0.64, 1.0]),
    "fb.in": ("accelerate", [0.42, 0.0, 1.0, 1.0]),
}
TRANSITIONS = ("hard", "dissolve", "whip-l", "whip-r", "whip-u", "whip-d", "zoom-in", "zoom-out", "flash",
               "wipe-l", "wipe-r", "wipe-u", "wipe-d")
REVEALS = ("cut-on", "fade", "word-by-word", "typewriter", "mask-rise", "scale-pop", "slide")
WORDS = ("make", "every", "frame", "count", "simple", "tools", "real", "growth", "start", "today", "your", "brand",
         "story", "fast", "clear", "bold", "ideas", "move", "people", "watch")


# ------------------------------------------------------------------ curves

class Curves:
    """Curve ids -> (family, value function on 0..1). The motion-speeds library when present, else FALLBACK."""

    def __init__(self):
        self.by_id, self.source = {}, "fallback"
        root = Path(os.environ.get("MOTION_SPEEDS_DIR") or Path.home() / ".claude" / "skills" / "motion-speeds")
        sp = root / "scripts" / "speeds.py"
        if sp.is_file():
            sys.path.insert(0, str(sp.parent))
            try:
                import speeds as S
                import curves as C
                for c in S.lib()["curves"]:
                    if c.get("family") in ("loop",):
                        continue
                    self.by_id[c["id"]] = (c["family"], (lambda cc: (lambda x: float(C.value(cc, x))))(c["curve"]))
                self.source = "motion-speeds"
            except Exception:
                self.by_id = {}
        if not self.by_id:
            import track_motion as tm
            for k, (fam, b) in FALLBACK.items():
                self.by_id[k] = (fam, (lambda bb: (lambda x: float(tm.bezier_y(np.array([x]), bb)[0])))(b))

    def family(self, cid):
        return self.by_id[cid][0] if cid in self.by_id else None

    def value(self, cid, x):
        if x <= 0:
            return 0.0
        if x >= 1:
            return 1.0
        return self.by_id[cid][1](x) if cid in self.by_id else x

    def pick(self, rng, families=ENTER_FAMILIES, overshoot=None):
        ids = sorted(k for k, (f, _) in self.by_id.items() if f in families)
        if overshoot is not None:
            ids = [k for k in ids if (self.peak(k) > 1.02) == overshoot] or ids
        if not ids:
            ids = sorted(self.by_id)
        return ids[int(rng.integers(len(ids)))]

    def peak(self, cid):
        return max(self.value(cid, x) for x in np.linspace(0.02, 0.98, 49))


_CURVES = None


def curves():
    global _CURVES
    if _CURVES is None:
        _CURVES = Curves()
    return _CURVES


# ------------------------------------------------------------------ drawing helpers

def _font(size):
    from PIL import ImageFont
    for name in ("arialbd.ttf", "Arial Bold.ttf", "DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size)
    except TypeError:
        return ImageFont.load_default()


def _premul(rgba):
    a = rgba[..., 3:4]
    return np.concatenate([rgba[..., :3] * a, a], axis=2).astype(np.float32)


def _pil_to_premul(img):
    return _premul(np.asarray(img.convert("RGBA"), np.float32) / 255.0)


def rounded_rect(w, h, colour, radius, stroke=None):
    from PIL import Image, ImageDraw
    img = Image.new("RGBA", (int(w), int(h)), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    fill = tuple(int(c) for c in colour) + (255,)
    d.rounded_rectangle([0, 0, int(w) - 1, int(h) - 1], radius=int(radius), fill=fill,
                        outline=tuple(stroke) + (255,) if stroke else None, width=3 if stroke else 0)
    return _pil_to_premul(img)


def icon_sprite(d, colour, mark=(255, 255, 255)):
    from PIL import Image, ImageDraw
    img = Image.new("RGBA", (int(d), int(d)), (0, 0, 0, 0))
    dr = ImageDraw.Draw(img)
    dr.ellipse([0, 0, d - 1, d - 1], fill=tuple(colour) + (255,))
    k = d / 4.0
    dr.polygon([(1.4 * k, 1.1 * k), (1.4 * k, 2.9 * k), (3.0 * k, 2.0 * k)], fill=tuple(mark) + (255,))
    return _pil_to_premul(img)


def text_sprite(text, size, colour):
    from PIL import Image, ImageDraw
    f = _font(size)
    l, t, r, b = f.getbbox(text)
    pad = max(2, size // 10)
    img = Image.new("RGBA", (r - l + 2 * pad, b - t + 2 * pad), (0, 0, 0, 0))
    ImageDraw.Draw(img).text((pad - l, pad - t), text, font=f, fill=tuple(colour) + (255,))
    return _pil_to_premul(img), f


def shadow_of(sprite, blur, alpha):
    import cv2
    a = sprite[..., 3]
    pad = int(blur * 3)
    big = np.pad(a, pad)
    k = int(blur * 2) * 2 + 1
    s = cv2.GaussianBlur(big, (k, k), blur) * alpha
    return np.dstack([np.zeros_like(s)] * 3 + [s]).astype(np.float32), pad


def texture(rng, h, w, palette, scale=40.0):
    """A smooth random picture (a stand-in for a filmed scene): low-frequency noise mapped onto 3 colours."""
    import cv2
    n = rng.standard_normal((h // 8 + 2, w // 8 + 2)).astype(np.float32)
    n = cv2.resize(n, (w, h), interpolation=cv2.INTER_CUBIC)
    n = cv2.GaussianBlur(n, (0, 0), scale / 8.0)
    n = (n - n.min()) / max(1e-6, n.max() - n.min())
    p = np.asarray(palette, np.float32) / 255.0
    lo = np.clip(n * 2, 0, 1)[..., None]
    hi = np.clip(n * 2 - 1, 0, 1)[..., None]
    img = p[0] * (1 - lo) + p[1] * lo
    img = img * (1 - hi) + p[2] * hi
    edge = cv2.Laplacian(n, cv2.CV_32F)  # a little detail so trackers find corners
    img += np.clip(edge * 6.0, -0.06, 0.06)[..., None]
    return np.clip(img, 0, 1).astype(np.float32)


def grain(f, seed, shape, sigma):
    return np.random.default_rng(seed * 100003 + f).normal(0, sigma, shape).astype(np.float32)


def warp(sprite, cx, cy, scale, rot, w=W, h=H):
    """The sprite placed with its centre at (cx, cy) px, scaled and rotated (deg): a frame-size premultiplied RGBA."""
    import cv2
    sh, sw = sprite.shape[:2]
    if scale <= 1e-4:
        return None
    a = math.radians(-rot)
    c, s = math.cos(a) * scale, math.sin(a) * scale
    M = np.array([[c, -s, cx - (c * sw / 2 - s * sh / 2)], [s, c, cy - (s * sw / 2 + c * sh / 2)]], np.float32)
    return cv2.warpAffine(sprite, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def over(dst, src, opacity=1.0):
    """src over dst (both premultiplied), in place, on the box where src has alpha only."""
    if src is None or opacity <= 0:
        return
    a = src[..., 3]
    rows = np.flatnonzero(a.max(axis=1) > 0)
    if len(rows) == 0:
        return
    cols = np.flatnonzero(a[rows[0]:rows[-1] + 1].max(axis=0) > 0)
    ys, xs = slice(rows[0], rows[-1] + 1), slice(cols[0], cols[-1] + 1)
    s = src[ys, xs]
    if opacity < 1:
        s = s * opacity
    d = dst[ys, xs]
    d[..., :3] = s[..., :3] + d[..., :3] * (1 - s[..., 3:4])
    if d.shape[2] == 4:
        d[..., 3:4] = s[..., 3:4] + d[..., 3:4] * (1 - s[..., 3:4])


def bbox_of(alpha, thr=0.1):
    ys, xs = np.nonzero(alpha > thr)
    if len(xs) == 0:
        return None
    hh, ww = alpha.shape
    return [round(xs.min() / ww, 4), round(ys.min() / hh, 4), round((xs.max() + 1 - xs.min()) / ww, 4),
            round((ys.max() + 1 - ys.min()) / hh, 4)]


# ------------------------------------------------------------------ layers

class Layer:
    def __init__(self, lid, ltype, shape, sprite, z, x, y, **kw):
        self.id, self.type, self.shape, self.sprite, self.z = lid, ltype, shape, sprite, z
        self.keys = {"x": [(0, x, None)], "y": [(0, y, None)], "scale": [(0, 1.0, None)],
                     "rotation": [(0, 0.0, None)], "opacity": [(0, 1.0, None)]}
        self.in_f, self.out_f = kw.get("in_f", 0), kw.get("out_f", 10 ** 6)
        self.stepped_fps = kw.get("stepped_fps")
        self.motion_blur = kw.get("motion_blur", False)
        self.shadow = kw.get("shadow")  # (sprite, pad)
        self.parent = kw.get("parent")
        self.grainy = kw.get("grainy", 0.0)
        self.words = kw.get("words")  # text: [{w, sprite, dx, dy, chars?}]
        self.reveal = kw.get("reveal")
        self.reveal_gap = kw.get("reveal_gap", 4)
        self.info = kw.get("info", {})
        self.enter, self.exit = None, None
        self.camera_bound = kw.get("camera_bound", False)

    def set_keys(self, prop, keys):
        self.keys[prop] = keys

    def value(self, prop, f):
        if self.stepped_fps:
            step = FPS / float(self.stepped_fps)
            f = math.floor(f / step + 1e-9) * step
        ks = self.keys[prop]
        if f <= ks[0][0]:
            return ks[0][1]
        for (f0, v0, cid), (f1, v1, _) in zip(ks, ks[1:]):
            if f0 <= f < f1:
                if v0 == v1 or cid is None:  # a hold key: the value stays until the next key
                    return v0
                return v0 + (v1 - v0) * curves().value(cid, (f - f0) / float(f1 - f0))
        return ks[-1][1]

    def keyframes_truth(self):
        out = {}
        for p, ks in self.keys.items():
            if len(ks) > 1:
                out[p] = [{"f": int(f), "v": round(float(v), 5), "curve": cid,
                           "family": curves().family(cid) if cid else None} for f, v, cid in ks]
        return out


def _anim(layer, prop, f0, f1, v0, v1, cid, hold_after=None):
    old = layer.keys[prop]
    ks = [] if len(old) == 1 else [k for k in old if k[0] < f0]  # the lone rest key is replaced, not kept
    ks.append((f0, v0, cid))
    ks.append((f1, v1, None))
    layer.keys[prop] = ks


def label_of(props, overshoot):
    """An entrance or exit label from what moves (props: {prop: (v_from, v_to)})."""
    if not props:
        return "cut"
    if "scale" in props:
        a, b = props["scale"]
        if min(a, b) < 0.15:
            return "pop-overshoot" if overshoot else "scale"
        return "scale"
    for p, sign in (("x", ("l", "r")), ("y", ("u", "d"))):
        if p in props:
            a, b = props[p]
            return "slide-" + (sign[1] if b > a else sign[0])
    if "opacity" in props:
        return "fade"
    return "cut"


# ------------------------------------------------------------------ the case builder

class Case:
    def __init__(self, name, kind, seed, dur_s, w=W, h=H, bg="footage"):
        self.name, self.kind, self.seed = name, kind, seed
        self.rng = np.random.default_rng(seed)
        self.n = int(round(dur_s * FPS))
        self.w, self.h = w, h
        self.shots = []  # [{f0, f1, bg, layers: [Layer], camera: {...}|None, shake}]
        self.cuts = []
        self.sfx = []
        self.beats, self.downbeats, self.bpm = [], [], None
        self.words_said = []
        self.cursor = None
        self.bg = bg

    # --- composing
    def add_shot(self, f0, f1, bg, palette=None, camera=None, shake=0.0, camera_all=False):
        rng = self.rng
        pal = palette or [tuple(int(v) for v in rng.integers(20, 235, 3)) for _ in range(3)]
        shot = {"f0": f0, "f1": f1, "bg": bg, "palette": pal, "layers": [], "camera": camera, "shake": shake,
                "camera_all": camera_all, "seed": int(rng.integers(1 << 30))}
        m = 1.35 if (camera or shake or bg == "stills") else 1.0
        if bg in ("footage", "stills"):
            shot["plate"] = texture(np.random.default_rng(shot["seed"]), int(self.h * m), int(self.w * m), pal)
        elif bg == "flat":
            c = np.asarray(pal[0], np.float32) / 255.0
            shot["plate"] = np.ones((int(self.h * m), int(self.w * m), 3), np.float32) * c
        elif bg == "ui":
            shot["plate"] = ui_plate(int(self.h * m), int(self.w * m), np.random.default_rng(shot["seed"]))
        self.shots.append(shot)
        return shot

    def camera_at(self, shot, f):
        cam = {"x": 0.0, "y": 0.0, "scale": 1.0, "rotation": 0.0}
        c = shot.get("camera")
        if c:
            p = c["prop"]
            if f <= c["f0"]:
                prog = 0.0
            elif f >= c["f1"]:
                prog = 1.0
            else:
                prog = curves().value(c["curve"], (f - c["f0"]) / float(c["f1"] - c["f0"]))
            cam[p] = c["v0"] + (c["v1"] - c["v0"]) * prog
        if shot.get("shake"):
            r = np.random.default_rng(shot["seed"] + 7)
            walk = np.cumsum(r.normal(0, 1, (self.n + 2, 2)), axis=0)
            walk -= np.linspace(walk[0], walk[-1], len(walk))
            k = int(min(max(f, 0), self.n))
            cam["x"] += float(walk[k, 0]) * shot["shake"]
            cam["y"] += float(walk[k, 1]) * shot["shake"]
        return cam

    def plate_frame(self, shot, f):
        import cv2
        plate = shot["plate"]
        ph, pw = plate.shape[:2]
        cam = self.camera_at(shot, f)
        s = cam["scale"]
        a = math.radians(cam["rotation"])
        c, sn = math.cos(a) * s, math.sin(a) * s
        cx, cy = pw / 2 + cam["x"] * self.w, ph / 2 + cam["y"] * self.h
        # map output px (u, v) -> plate: centre of output at (cx, cy); output = s * R * (plate - c) + out_centre
        M = np.array([[c, -sn, 0], [sn, c, 0]], np.float32)
        M[0, 2] = self.w / 2 - (c * cx - sn * cy)
        M[1, 2] = self.h / 2 - (sn * cx + c * cy)
        img = cv2.warpAffine(plate, M, (self.w, self.h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        if shot["bg"] == "footage":
            img = img + grain(f, shot["seed"], img.shape, 0.03)
        return img, cam

    def render_shot(self, shot, f, truth_acc=None):
        img, cam = self.plate_frame(shot, f)
        canvas = np.concatenate([img, np.ones(img.shape[:2] + (1,), np.float32)], axis=2)
        for L in sorted(shot["layers"], key=lambda L: L.z):
            if not (L.in_f <= f <= L.out_f):
                continue
            subs = [f + k / 10.0 for k in range(-2, 3)] if L.motion_blur and _moving(L, f) else [f]
            acc, words_mass = None, None
            for fs in subs:
                lay, info = self.layer_pixels(L, fs, cam if (shot["camera_all"] or L.camera_bound) else None)
                if lay is None:
                    continue
                acc = lay / len(subs) if acc is None else acc + lay / len(subs)
                if abs(fs - f) < 1e-9:
                    words_mass = info
            if acc is None:
                continue
            over(canvas, acc)
            if truth_acc is not None:
                truth_acc.setdefault(L.id, {})[f] = (bbox_of(acc[..., 3]), float(acc[..., 3].sum()), words_mass)
        if self.cursor and shot.get("cursor"):
            self.draw_cursor(canvas, f)
        return np.clip(canvas[..., :3], 0, 1)

    def layer_pixels(self, L, f, cam):
        x, y = L.value("x", f), L.value("y", f)
        if L.parent is not None:
            x += L.parent.value("x", f)
            y += L.parent.value("y", f)
        s, r, o = L.value("scale", f), L.value("rotation", f), L.value("opacity", f)
        if cam is not None:
            x, y = 0.5 + (x - 0.5 - cam["x"]) * cam["scale"], 0.5 + (y - 0.5 - cam["y"]) * cam["scale"]
            s *= cam["scale"]
        if o <= 0.001 or s <= 1e-3:
            return None, None
        px, py = x * self.w, y * self.h
        out = np.zeros((self.h, self.w, 4), np.float32)
        info = None
        if L.shadow is not None:
            sp, pad = L.shadow
            over(out, warp(sp, px + 4 * s, py + 8 * s, s, r, self.w, self.h))
        if L.words:
            info = self.word_pixels(L, f, out, px, py, s, r)
        else:
            spr = L.sprite
            if L.grainy:
                g = grain(int(f), zlib.crc32(L.id.encode()) % 9973, spr.shape[:2] + (3,), L.grainy)
                spr = spr.copy()
                spr[..., :3] = np.clip(spr[..., :3] + g * spr[..., 3:4], 0, None)
            over(out, warp(spr, px, py, s, r, self.w, self.h))
        if o < 1:
            out *= o
        return out, info

    def word_pixels(self, L, f, out, px, py, s, r):
        """Draw the words of a text layer as its reveal kind sets them; returns [visible ink share per word]."""
        kind, gap = L.reveal, L.reveal_gap
        f_in = L.info.get("reveal_f", L.in_f)
        shares = []
        line_bottom = py + s * L.info["line_h"] / 2.0
        for i, wd in enumerate(L.words):
            wo, dy, ws, keep = 1.0, 0.0, 1.0, None
            t = f - f_in
            if kind == "fade":
                wo = min(1.0, max(0.0, t / 8.0))
            elif kind == "word-by-word":
                wo = 1.0 if t >= i * gap else 0.0
            elif kind == "typewriter":
                keep = int(max(0, min(len(wd["w"]), math.floor(t / 2.0) + 1 - wd["c0"])))
                wo = 1.0 if keep > 0 else 0.0
            elif kind == "mask-rise":
                p = (t - i * gap) / 8.0
                dy = (1.0 - curves().value(wd["curve"], min(1, max(0, p)))) * L.info["line_h"] * 1.1 if p < 1 else 0.0
                wo = 1.0 if p > 0 else 0.0
            elif kind == "scale-pop":
                p = (t - i * gap) / 7.0
                ws = curves().value(wd["curve"], min(1, max(0, p))) if p < 1 else 1.0
                wo = 1.0 if p > 0 else 0.0
            elif kind == "slide":
                p = min(1.0, max(0.0, t / 10.0))
                wo = p
                dy = 0.0
            elif kind == "cut-on":
                wo = 1.0 if t >= 0 else 0.0
            spr = wd["sprite"]
            if keep is not None and keep < len(wd["w"]):
                cut = int(wd["prefix_px"][keep]) + 2
                spr = spr.copy()
                spr[:, cut:] = 0
            if wo <= 0 or ws <= 1e-3:
                shares.append(0.0)
                continue
            ox = wd["dx"] * s + (-(1.0 - min(1.0, max(0.0, t / 10.0))) * 0.15 * self.w if kind == "slide" else 0.0)
            lay = warp(spr, px + ox, py + (wd["dy"] + dy) * s, s * ws, r, self.w, self.h)
            if kind == "mask-rise":
                lay[int(max(0, line_bottom)):] = 0
            full = wd["mass"] * (s ** 2)
            shares.append(float(lay[..., 3].sum() * wo) / max(1e-6, full))
            over(out, lay, wo)
        return shares

    def draw_cursor(self, canvas, f):
        c = self.cursor
        x, y = c["path"](f)
        click = any(abs(f - k) <= 1 for k in c["clicks"])
        spr = c["sprite_down"] if click else c["sprite"]
        over(canvas, warp(spr, x * self.w + spr.shape[1] / 2 - 2, y * self.h + spr.shape[0] / 2 - 2, 1.0, 0.0,
                          self.w, self.h))

    # --- transitions
    def frame(self, f, truth_acc):
        shot_i = next(i for i, s in enumerate(self.shots) if s["f0"] <= f <= s["f1"])
        tr = next((c for c in self.cuts if c["f0"] <= f <= c["f1"] and c["kind"] != "hard"), None)
        if tr is None:
            return self.render_shot(self.shots[shot_i], f, truth_acc)
        a, b = self.shots[tr["from"]], self.shots[tr["to"]]
        A = self.render_shot(a, f, truth_acc if f <= a["f1"] else None)
        B = self.render_shot(b, f, truth_acc if f >= b["f0"] else None)
        p = (f - tr["f0"] + 0.5) / float(tr["f1"] - tr["f0"] + 1)
        return mix(tr["kind"], A, B, p)


def _moving(L, f):
    return any(abs(L.value(p, f + 0.5) - L.value(p, f - 0.5)) > 1e-4 for p in ("x", "y", "scale", "rotation"))


def mix(kind, A, B, p):
    import cv2
    h, w = A.shape[:2]
    if kind == "dissolve":
        return A * (1 - p) + B * p
    if kind == "flash":
        white = np.ones_like(A)
        if p < 0.5:
            return A * (1 - p * 2) + white * (p * 2)
        return white * (1 - (p - 0.5) * 2) + B * ((p - 0.5) * 2)
    if kind.startswith("whip"):
        d = kind[-1]
        sh = p  # 0..1 travel of A out, B in
        dx, dy = {"l": (-1, 0), "r": (1, 0), "u": (0, -1), "d": (0, 1)}[d]
        out = np.zeros_like(A)
        for img, off in ((A, sh), (B, sh - 1.0)):
            M = np.float32([[1, 0, dx * off * w], [0, 1, dy * off * h]])
            moved = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_CONSTANT)
            mask = cv2.warpAffine(np.ones((h, w), np.float32), M, (w, h))
            out += moved * mask[..., None]
        k = int(max(3, 0.25 * (w if dx else h) * math.sin(math.pi * p))) | 1
        return cv2.blur(out, (k, 1) if dx else (1, k))
    if kind.startswith("zoom"):  # zoom-in: push into A, B lands from big; zoom-out: A shrinks away, B grows in
        q = p * 2 if p < 0.5 else (1 - p) * 2  # 0 at the ends, 1 at the switch
        s = 1 + 1.5 * q if kind == "zoom-in" else 1 / (1 + 1.5 * q)
        img = A if p < 0.5 else B
        M = cv2.getRotationMatrix2D((w / 2, h / 2), 0, s)
        z = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)
        return cv2.blur(z, (int(11 * q) | 1,) * 2)
    if kind.startswith("wipe"):
        d = kind[-1]
        m = np.zeros((h, w), np.float32)
        if d == "l":  # the edge travels left: B shows on the right
            m[:, int(w * (1 - p)):] = 1
        elif d == "r":
            m[:, :int(w * p)] = 1
        elif d == "u":
            m[int(h * (1 - p)):] = 1
        else:
            m[:int(h * p)] = 1
        return A * (1 - m[..., None]) + B * m[..., None]
    return B if p >= 0.5 else A


def ui_plate(h, w, rng):
    from PIL import Image, ImageDraw
    img = Image.new("RGB", (w, h), (246, 247, 250))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, w, int(h * 0.08)], fill=(40, 60, 120))
    y = int(h * 0.12)
    while y < h * 0.95:
        rh = int(h * rng.uniform(0.05, 0.09))
        d.rounded_rectangle([int(w * 0.06), y, int(w * 0.94), y + rh], radius=8, fill=(255, 255, 255),
                            outline=(220, 222, 230))
        d.rectangle([int(w * 0.1), y + rh // 3, int(w * rng.uniform(0.4, 0.8)), y + rh // 3 + 6], fill=(90, 95, 110))
        y += rh + int(h * 0.02)
    return np.asarray(img, np.float32) / 255.0


def cursor_sprites():
    from PIL import Image, ImageDraw
    out = []
    for down in (False, True):
        img = Image.new("RGBA", (18, 26), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        d.polygon([(1, 1), (1, 21), (6, 16), (10, 25), (13, 24), (9, 15), (16, 15)], fill=(20, 20, 20, 255),
                  outline=(255, 255, 255, 255))
        if down:
            d.ellipse([0, 0, 8, 8], outline=(255, 80, 80, 255), width=2)
        out.append(_pil_to_premul(img))
    return out


# ------------------------------------------------------------------ recipes

def _colour(rng, light=None):
    while True:
        c = tuple(int(v) for v in rng.integers(0, 256, 3))
        lum = 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]
        if light is None or (light and lum > 150) or (not light and lum < 110):
            return c


def make_text_layer(case, lid, text_words, size, colour, x, y, z, reveal, rng, in_f, gap=4, ltype="text"):
    text_words = [str(w) for w in text_words]
    while True:  # the line fits in 86 % of the frame width
        words, sprites = [], []
        space = size * 0.3
        for w in text_words:
            spr, f = text_sprite(w, size, colour)
            sprites.append((w, spr, f))
        total = sum(s.shape[1] for _, s, _ in sprites) + space * (len(sprites) - 1)
        if total <= 0.86 * case.w or size <= 12:
            break
        size = int(size * 0.88)
    line_h = max(s.shape[0] for _, s, _ in sprites)
    cx = -total / 2.0
    c0 = 0
    cid = case_curve = curves().pick(rng, overshoot=(reveal == "scale-pop"))
    for w, spr, f in sprites:
        pad = max(2, size // 10)
        prefix = [pad + f.getlength(w[:k]) for k in range(len(w) + 1)]
        words.append({"w": w, "sprite": spr, "dx": cx + spr.shape[1] / 2.0, "dy": 0.0, "c0": c0,
                      "mass": float(spr[..., 3].sum()), "prefix_px": prefix, "curve": case_curve})
        cx += spr.shape[1] + space
        c0 += len(w) + 1
    L = Layer(lid, ltype, "text", None, z, x, y, words=words, reveal=reveal, reveal_gap=gap, in_f=in_f,
              info={"line_h": line_h, "reveal_f": in_f, "size_px": size, "colour": colour, "text": " ".join(text_words),
                    "reveal_curve": cid if reveal in ("mask-rise", "scale-pop") else None,
                    "box_px": [total, line_h]})
    return L


def add_enter(L, rng, f0, dur, kind=None, from_off=None, cid=None, prop=None):
    """An entrance: props animate from an offset to the rest values. kind: slide|scale|pop|fade|rotate."""
    kind = kind or ["slide", "scale", "pop", "fade", "slide", "rotate"][int(rng.integers(6))]
    cid = cid or curves().pick(rng, overshoot=(kind == "pop") if kind in ("pop", "scale") else None)
    props = {}
    if kind == "slide":
        p = prop or ["x", "y"][int(rng.integers(2))]
        rest = L.keys[p][0][1]
        off = from_off if from_off is not None else float(rng.choice([-1, 1]) * rng.uniform(0.15, 0.4))
        _anim(L, p, f0, f0 + dur, rest + off, rest, cid)
        props[p] = (rest + off, rest)
        if rng.random() < 0.5:
            _anim(L, "opacity", f0, f0 + max(3, dur // 2), 0.0, 1.0, cid)
            props["opacity"] = (0.0, 1.0)
    elif kind in ("scale", "pop"):
        a = 0.0 if kind == "pop" else float(rng.uniform(0.4, 0.7))
        _anim(L, "scale", f0, f0 + dur, a, 1.0, cid)
        props["scale"] = (a, 1.0)
        if kind == "scale":
            _anim(L, "opacity", f0, f0 + max(3, dur // 2), 0.0, 1.0, cid)
            props["opacity"] = (0.0, 1.0)
    elif kind == "fade":
        _anim(L, "opacity", f0, f0 + dur, 0.0, 1.0, cid)
        props["opacity"] = (0.0, 1.0)
    elif kind == "rotate":
        a = float(rng.choice([-1, 1]) * rng.uniform(12, 30))
        _anim(L, "rotation", f0, f0 + dur, a, 0.0, cid)
        _anim(L, "opacity", f0, f0 + max(3, dur // 2), 0.0, 1.0, cid)
        props["rotation"] = (a, 0.0)
        props["opacity"] = (0.0, 1.0)
    L.in_f = f0
    ov = curves().peak(cid) > 1.02
    L.enter = {"f0": int(f0), "f1": int(f0 + dur), "dur_f": int(dur), "curve": cid, "family": curves().family(cid),
               "props": sorted(props), "label": label_of(props, ov) if kind != "rotate" else "rotate",
               "overshoot": ov}
    return L


def add_exit(L, rng, f0, dur, kind=None):
    kind = kind or ["slide", "fade", "scale"][int(rng.integers(3))]
    cid = curves().pick(rng, families=("accelerate", "ease_and_wizz", "penner", "ae_influence"))
    props = {}
    if kind == "slide":
        p = ["x", "y"][int(rng.integers(2))]
        rest = L.value(p, f0)
        off = float(rng.choice([-1, 1]) * rng.uniform(0.3, 0.6))
        _anim(L, p, f0, f0 + dur, rest, rest + off, cid)
        props[p] = (rest, rest + off)
    elif kind == "scale":
        _anim(L, "scale", f0, f0 + dur, L.value("scale", f0), 0.0, cid)
        props["scale"] = (1.0, 0.0)
    else:
        _anim(L, "opacity", f0, f0 + dur, 1.0, 0.0, cid)
        props["opacity"] = (1.0, 0.0)
    L.out_f = f0 + dur
    L.exit = {"f0": int(f0), "f1": int(f0 + dur), "dur_f": int(dur), "curve": cid, "family": curves().family(cid),
              "props": sorted(props), "label": label_of(props, False)}
    return L


def graphic_layer(case, rng, lid, z, shape=None, light_bg=False):
    shape = shape or ["card", "panel", "icon"][int(rng.integers(3))]
    col = _colour(rng, light=not light_bg)
    x, y = float(rng.uniform(0.25, 0.75)), float(rng.uniform(0.2, 0.8))
    info = {"colour": col}
    shadow = None
    if shape == "icon":
        d = int(case.w * rng.uniform(0.12, 0.2))
        spr = icon_sprite(d, col)
        info["radius_px"] = d / 2.0
    else:
        w, h = int(case.w * rng.uniform(0.35, 0.6)), int(case.h * rng.uniform(0.08, 0.16))
        rad = int(rng.choice([0, 8, 16, 28]))
        spr = rounded_rect(w, h, col, rad)
        info["radius_px"] = rad
        if shape == "panel":
            shadow = shadow_of(spr, 6, 0.55)
            info["shadow"] = {"blur_px": 6, "offset_px": [4, 8], "alpha": 0.55}
    hw, hh = spr.shape[1] / 2.0 / case.w + 0.03, spr.shape[0] / 2.0 / case.h + 0.03
    x, y = min(max(x, hw), 1 - hw), min(max(y, hh), 1 - hh)  # the whole layer is on screen at rest
    return Layer(lid, "graphic", shape, spr, z, x, y, shadow=shadow, info=info)


def pip_layer(case, rng, lid, z):
    w, h = int(case.w * rng.uniform(0.4, 0.6)), int(case.h * rng.uniform(0.18, 0.28))
    tex = texture(np.random.default_rng(int(rng.integers(1 << 30))), h, w, [_colour(rng) for _ in range(3)])
    rad = int(rng.choice([0, 12, 24]))
    mask = rounded_rect(w, h, (255, 255, 255), rad)[..., 3:4]
    spr = np.concatenate([tex * mask, mask], axis=2).astype(np.float32)
    return Layer(lid, "footage", "pip", spr, z, float(rng.uniform(0.3, 0.7)), float(rng.uniform(0.25, 0.7)),
                 grainy=0.03, info={"radius_px": rad})


def overlay_layer(case, lid, z, opacity=0.35):
    yy, xx = np.mgrid[0:case.h, 0:case.w].astype(np.float32)
    r = np.sqrt(((xx - case.w / 2) / (case.w / 2)) ** 2 + ((yy - case.h / 2) / (case.h / 2)) ** 2)
    a = np.clip((r - 0.5) / 0.9, 0, 1) * 0.9 + 0.1
    spr = np.dstack([np.zeros_like(a)] * 3 + [a]).astype(np.float32)
    L = Layer(lid, "overlay", "vignette", spr, z, 0.5, 0.5, grainy=0.0, info={"opacity": opacity})
    L.keys["opacity"] = [(0, opacity, None)]
    return L


def ui_layer(case, rng, lid, z):
    from PIL import Image, ImageDraw
    w, h = int(case.w * 0.8), int(case.h * 0.3)
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([0, 0, w - 1, h - 1], radius=14, fill=(255, 255, 255, 255), outline=(210, 214, 224, 255))
    f = _font(14)
    for k in range(3):
        yy = 14 + k * (h - 28) // 3
        d.rounded_rectangle([12, yy, w - 12, yy + (h - 40) // 3 - 4], radius=8, fill=(238, 241, 247, 255))
        d.text((22, yy + 6), WORDS[int(rng.integers(len(WORDS)))].upper(), font=f, fill=(40, 50, 70, 255))
        d.rounded_rectangle([w - 70, yy + 6, w - 22, yy + 24], radius=9, fill=(60, 110, 240, 255))
    return Layer(lid, "ui", "ui", _pil_to_premul(img), z, 0.5, float(rng.uniform(0.35, 0.65)), info={"radius_px": 14})


def _sfx_for(case, layer, rng, lead_f=None, kind=None):
    if layer.enter is None:
        return
    lead = int(rng.integers(-2, 4)) if lead_f is None else lead_f
    kind = kind or ("pop" if layer.enter["label"] in ("pop-overshoot", "scale") else "whoosh")
    t_f = layer.enter["f0"] - lead
    case.sfx.append({"t": round(max(0, t_f) / FPS, 4), "f": int(max(0, t_f)), "kind": kind, "layer": layer.id,
                     "event": "enter", "lead_f": int(lead)})


def recipe_motion(name, seed, k):
    rng = np.random.default_rng(seed)
    bg = "footage" if k % 2 == 0 else "flat"
    case = Case(name, "motion", seed, 4.0, bg=bg)
    shot = case.add_shot(0, case.n - 1, bg)
    light = bg == "flat" and sum(shot["palette"][0]) > 380
    z = 1
    nl = int(rng.integers(2, 4))
    for i in range(nl):
        L = graphic_layer(case, rng, f"L{i}", z, light_bg=light)
        z += 1
        f0 = int(rng.integers(6, 50))
        add_enter(L, rng, f0, int(rng.integers(8, 20)))
        if rng.random() < 0.4:
            add_exit(L, rng, int(rng.integers(f0 + 40, case.n - 14)), int(rng.integers(6, 12)))
        if i == 0 and k % 3 == 1:
            L.stepped_fps = 12
            L.info["stepped"] = True
        if i == 1 and k % 3 == 2:
            L.motion_blur = True
        shot["layers"].append(L)
        _sfx_for(case, L, rng)
    if rng.random() < 0.6:  # a label attached to the first card: moves with it
        par = shot["layers"][0]
        t = make_text_layer(case, "T0", list(rng.choice(WORDS, 2)), 22, (255, 255, 255) if not light else (20, 20, 20),
                            0.0, 0.0, z, "cut-on", rng, par.in_f)
        t.parent = par
        t.in_f = par.in_f
        t.out_f = par.out_f
        t.info["attached_to"] = par.id
        z += 1
        shot["layers"].append(t)
    # a stagger group: 3-4 icons on one row with known offsets
    m = int(rng.integers(3, 5))
    gap = int(rng.integers(3, 7))
    f0 = int(rng.integers(20, 60))
    cid = curves().pick(rng)
    kind = ["pop", "slide", "fade"][int(rng.integers(3))]
    yrow = float(rng.uniform(0.75, 0.88))
    col = _colour(rng, light=not light)
    for j in range(m):
        d = int(case.w * 0.13)
        L = Layer(f"S{j}", "graphic", "icon", icon_sprite(d, col), z, 0.2 + j * 0.6 / max(1, m - 1), yrow,
                  info={"stagger_group": "G0", "stagger_index": j, "colour": col})
        z += 1
        add_enter(L, rng, f0 + j * gap, 10, kind=kind, from_off=0.12 if kind == "slide" else None, cid=cid, prop="y")
        shot["layers"].append(L)
    case.stagger = [{"group": "G0", "members": [f"S{j}" for j in range(m)], "offset_f": gap, "kind": kind}]
    if k % 2 == 1:
        add_beats(case, rng)
    return case


def add_beats(case, rng, bpm=None):
    bpm = bpm or float(rng.choice([100, 110, 120, 128]))
    step = 60.0 / bpm
    t = float(rng.uniform(0.05, 0.3))
    i = 0
    while t < case.n / FPS - 0.05:
        case.beats.append(round(t, 4))
        if i % 4 == 0:
            case.downbeats.append(round(t, 4))
        t += step
        i += 1
    case.bpm = bpm


def recipe_cuts(name, seed, k):
    rng = np.random.default_rng(seed)
    case = Case(name, "cuts", seed, 5.0)
    add_beats(case, rng, 120.0)
    nshots = 4
    kinds = list(TRANSITIONS)
    bounds = [0]
    # cuts land on beats (a montage habit), every 2-3 beats
    bi = 2
    while len(bounds) < nshots and bi < len(case.beats):
        bounds.append(int(round(case.beats[bi] * FPS)))
        bi += int(rng.integers(2, 4))
    bounds.append(case.n)
    for i in range(len(bounds) - 1):
        bg = ["footage", "flat", "footage", "stills"][int(rng.integers(4))]
        case.add_shot(bounds[i], bounds[i + 1] - 1, bg)
    for i in range(1, len(case.shots)):
        kind = kinds[(k * 3 + i * 5 + int(rng.integers(3))) % len(kinds)]
        c = case.shots[i]["f0"]
        dur = {"hard": 0, "dissolve": 10, "flash": 6, "zoom-in": 6, "zoom-out": 6}.get(kind, 8 if "wipe" in kind else 6)
        f0 = c - dur // 2
        f1 = f0 + dur - 1 if dur else c
        f0 = c if dur == 0 else f0
        case.cuts.append({"frame": int(c if dur == 0 else f0), "f0": int(f0), "f1": int(f1), "t": round(c / FPS, 4),
                          "kind": kind, "coarse": "hard" if dur == 0 else "gradual", "dur_f": int(dur),
                          "from": i - 1, "to": i})
        if kind != "hard":
            case.sfx.append({"t": round(f0 / FPS, 4), "f": int(f0), "kind": "whoosh" if "whip" in kind or "zoom" in kind
                             else "hit", "event": "transition", "cut": len(case.cuts) - 1, "lead_f": 0})
    if rng.random() < 0.7:
        sh = case.shots[int(rng.integers(len(case.shots)))]
        L = graphic_layer(case, rng, "L0", 2)
        add_enter(L, rng, sh["f0"] + 4, 10)
        L.out_f = sh["f1"]
        sh["layers"].append(L)
    return case


def recipe_text(name, seed, k):
    rng = np.random.default_rng(seed)
    bg = ["flat", "footage"][k % 2]
    case = Case(name, "text", seed, 4.0, bg=bg)
    shot = case.add_shot(0, case.n - 1, bg)
    light = bg == "flat" and sum(shot["palette"][0]) > 380
    col = (20, 20, 25) if light else (255, 255, 255)
    nlines = int(rng.integers(1, 3))
    said_lead = int(rng.integers(-3, 5))  # frames the word is SAID before it is SHOWN (negative: shown first)
    case.said_lead_f = said_lead
    for i in range(nlines):
        reveal = REVEALS[(k * 2 + i) % len(REVEALS)]
        words = list(rng.choice(WORDS, int(rng.integers(2, 5)), replace=False))
        f_in = int(rng.integers(8, 30)) + i * 40
        L = make_text_layer(case, f"T{i}", words, int(rng.integers(26, 44)), col, 0.5, 0.35 + i * 0.18, 2 + i,
                            reveal, rng, f_in, gap=int(rng.integers(3, 7)))
        shot["layers"].append(L)
    if rng.random() < 0.5:  # a caption in the bottom band, word by word, tied to speech
        words = list(rng.choice(WORDS, 3, replace=False))
        L = make_text_layer(case, "C0", words, 24, (255, 255, 255), 0.5, 0.86, 9, "word-by-word", rng,
                            int(rng.integers(20, 50)), gap=int(rng.integers(5, 9)), ltype="caption")
        L.shadow = None
        shot["layers"].append(L)
    return case


def recipe_layers(name, seed, k):
    rng = np.random.default_rng(seed)
    case = Case(name, "layers", seed, 4.0, bg="footage")
    shot = case.add_shot(0, case.n - 1, "footage")
    z = 1
    p = pip_layer(case, rng, "P0", z)
    add_enter(p, rng, int(rng.integers(4, 20)), 12, kind="scale")
    shot["layers"].append(p)
    z += 1
    g = graphic_layer(case, rng, "G0", z, shape="panel")
    g.keys["x"][0] = (0, float(p.keys["x"][0][1] + rng.uniform(-0.15, 0.15)), None)  # overlaps the pip: z order
    g.keys["y"][0] = (0, float(p.keys["y"][-1][1] + rng.uniform(0.05, 0.12)), None)
    add_enter(g, rng, int(rng.integers(20, 40)), 10)
    shot["layers"].append(g)
    z += 1
    t = make_text_layer(case, "T0", list(rng.choice(WORDS, 3, replace=False)), 30, (255, 255, 255), 0.5, 0.15, z,
                        REVEALS[k % len(REVEALS)], rng, int(rng.integers(10, 30)))
    shot["layers"].append(t)
    z += 1
    if k % 2 == 0:
        u = ui_layer(case, rng, "U0", z)
        add_enter(u, rng, int(rng.integers(40, 70)), 12, kind="slide")
        shot["layers"].append(u)
        z += 1
    c = make_text_layer(case, "C0", list(rng.choice(WORDS, 3, replace=False)), 22, (255, 255, 255), 0.5, 0.9, z,
                        "word-by-word", rng, int(rng.integers(30, 60)), gap=6, ltype="caption")
    shot["layers"].append(c)
    z += 1
    shot["layers"].append(overlay_layer(case, "O0", 50, opacity=float(rng.uniform(0.25, 0.45))))
    return case


def recipe_kind(name, seed, k):
    """One case per synthetic video kind (video_kind.py truth)."""
    rng = np.random.default_rng(seed)
    kinds = ["motion_graphics", "screen_recording", "slideshow", "kinetic_type", "live_action", "montage"]
    vk = kinds[k % len(kinds)]
    if vk == "motion_graphics":
        case = recipe_motion(name, seed, 3)
        case.shots[0]["bg"] = "flat"
        c = np.asarray(case.shots[0]["palette"][0], np.float32) / 255.0
        case.shots[0]["plate"] = np.ones_like(case.shots[0]["plate"]) * c
    elif vk == "screen_recording":
        case = Case(name, "kind", seed, 5.0, bg="ui")
        sh = case.add_shot(0, case.n - 1, "ui", camera={"prop": "scale", "f0": 70, "f1": 90, "v0": 1.0, "v1": 1.6,
                                                         "curve": curves().pick(rng, families=("camera", "ui", "decelerate"))},
                           camera_all=True)
        pts = [(0.3, 0.3, 0), (0.7, 0.45, 40), (0.5, 0.6, 80), (0.25, 0.75, 120), (0.6, 0.4, case.n)]
        clicks = [40, 80, 120]

        def path(f, pts=pts):
            for (x0, y0, f0), (x1, y1, f1) in zip(pts, pts[1:]):
                if f0 <= f <= f1:
                    p = (f - f0) / float(max(1, f1 - f0))
                    p = 0.5 - 0.5 * math.cos(math.pi * min(1, p * 1.4))
                    return x0 + (x1 - x0) * p, y0 + (y1 - y0) * p
            return pts[-1][0], pts[-1][1]

        a, b = cursor_sprites()
        case.cursor = {"path": path, "clicks": clicks, "sprite": a, "sprite_down": b}
        sh["cursor"] = True
        case.cursor_truth = {"clicks_f": clicks, "path": [[round(path(f)[0], 4), round(path(f)[1], 4)]
                                                          for f in range(case.n)]}
        u = ui_layer(case, rng, "U0", 3)
        add_enter(u, rng, 100, 10, kind="scale")
        sh["layers"].append(u)
    elif vk == "slideshow":
        case = Case(name, "kind", seed, 6.0, bg="stills")
        bounds = [0, 60, 120, case.n]
        for i in range(3):
            case.add_shot(bounds[i], bounds[i + 1] - 1, "stills",
                          camera={"prop": "scale", "f0": bounds[i], "f1": bounds[i + 1] - 1, "v0": 1.0, "v1": 1.12,
                                  "curve": curves().pick(rng, families=("camera", "ease_and_wizz", "decelerate"))})
        for i in (1, 2):
            c = bounds[i]
            case.cuts.append({"frame": c - 6, "f0": c - 6, "f1": c + 5, "t": round(c / FPS, 4), "kind": "dissolve",
                              "coarse": "gradual", "dur_f": 12, "from": i - 1, "to": i})
    elif vk == "kinetic_type":
        case = Case(name, "kind", seed, 4.0, bg="flat")
        sh = case.add_shot(0, case.n - 1, "flat", palette=[(12, 12, 16)] * 3)
        for i in range(3):
            L = make_text_layer(case, f"T{i}", list(rng.choice(WORDS, 2, replace=False)), 40, (255, 255, 255), 0.5,
                                0.3 + i * 0.2, 2 + i, REVEALS[(i + k) % len(REVEALS)], rng, 6 + i * 30)
            sh["layers"].append(L)
    elif vk == "live_action":
        case = Case(name, "kind", seed, 5.0, bg="footage")
        bounds = [0, 55, 100, case.n]
        for i in range(3):
            cam = None
            if i == 1:
                cam = {"prop": "x", "f0": bounds[i] + 5, "f1": bounds[i + 1] - 5, "v0": -0.06, "v1": 0.06,
                       "curve": curves().pick(rng, families=("camera", "ease_and_wizz"))}
            case.add_shot(bounds[i], bounds[i + 1] - 1, "footage", camera=cam, shake=0.0025 if i != 1 else 0.0)
        for i in (1, 2):
            c = bounds[i]
            case.cuts.append({"frame": c, "f0": c, "f1": c, "t": round(c / FPS, 4), "kind": "hard", "coarse": "hard",
                              "dur_f": 0, "from": i - 1, "to": i})
    else:  # montage to music
        case = Case(name, "kind", seed, 5.0, bg="footage")
        add_beats(case, rng, 128.0)
        bounds = [0]
        for b in [int(round(t * FPS)) for t in case.beats[1::2]] + [case.n]:
            if b - bounds[-1] >= 8 and case.n - b >= 8 or b == case.n:
                bounds.append(b)
        for i in range(len(bounds) - 1):
            case.add_shot(bounds[i], bounds[i + 1] - 1, ["footage", "stills"][i % 2])
        for i in range(1, len(case.shots)):
            c = case.shots[i]["f0"]
            case.cuts.append({"frame": c, "f0": c, "f1": c, "t": round(c / FPS, 4), "kind": "hard", "coarse": "hard",
                              "dur_f": 0, "from": i - 1, "to": i})
    case.kind = "kind"
    case.video_kind = vk
    return case


RECIPES = {"motion": (recipe_motion, 6), "cuts": (recipe_cuts, 6), "text": (recipe_text, 6),
           "layers": (recipe_layers, 4), "kinds": (recipe_kind, 6)}


# ------------------------------------------------------------------ sound

def _env(n, attack, decay):
    t = np.arange(n) / SR
    return np.minimum(1.0, t / max(attack, 1e-4)) * np.exp(-t / max(decay, 1e-4))


def render_audio(case, n_samples, rng):
    y = rng.normal(0, 0.002, n_samples).astype(np.float32)  # room tone
    for t in case.beats:
        i = int(t * SR)
        n = int(0.25 * SR)
        tt = np.arange(n) / SR
        down = t in case.downbeats
        kick = np.sin(2 * np.pi * (55 + 90 * np.exp(-tt * 30)) * tt) * _env(n, 0.002, 0.09) * (0.8 if down else 0.55)
        seg = y[i:i + n]
        seg += kick[:len(seg)].astype(np.float32)
    for s in case.sfx:
        i = int(s["t"] * SR)
        if s["kind"] == "pop":
            n = int(0.06 * SR)
            snd = np.sin(2 * np.pi * 900 * np.arange(n) / SR) * _env(n, 0.001, 0.015) * 0.5
        elif s["kind"] == "hit":
            n = int(0.3 * SR)
            snd = rng.normal(0, 1, n) * _env(n, 0.001, 0.06) * 0.5
        else:  # whoosh: band noise that swells then fades
            import scipy.signal as ss
            n = int(0.35 * SR)
            b, a = ss.butter(2, [600 / (SR / 2), 4000 / (SR / 2)], "band")
            snd = ss.lfilter(b, a, rng.normal(0, 1, n)) * np.sin(np.pi * np.arange(n) / n) ** 2 * 0.6
            snd *= np.minimum(1, np.arange(n) / (0.004 * SR))
        seg = y[i:i + len(snd)]
        seg += snd[:len(seg)].astype(np.float32)
    return np.clip(y, -1, 1)


def write_wav(path, y):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(y, -1, 1) * 32767).astype("<i2").tobytes())


# ------------------------------------------------------------------ writing a case

def _encode(frames_iter, n, w, h, wav, out, crf=16):
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(FPS),
           "-i", "-", "-i", str(wav), "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-preset", "medium",
           "-crf", str(crf), "-pix_fmt", "yuv420p", "-g", "60", "-c:a", "aac", "-b:a", "128k", "-shortest",
           "-movflags", "+faststart", str(out)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    for fr in frames_iter:
        p.stdin.write((np.clip(fr, 0, 1) * 255 + 0.5).astype(np.uint8).tobytes())
    p.stdin.close()
    err = p.stderr.read().decode("utf-8", "replace")
    if p.wait() != 0:
        raise RuntimeError("ffmpeg failed: " + err[-400:])


def make_case(recipe, seed, k, out_dir, name=None):
    """Render one case: <out>/<name>.mp4, <name>.truth.json, <name>.words.json (when text is said). Returns truth."""
    fn, _ = RECIPES[recipe]
    name = name or f"{recipe}_{k:02d}"
    case = fn(name, seed, k)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    acc = {}
    frames = (case.frame(f, acc) for f in range(case.n))
    rng = np.random.default_rng(seed + 99)
    wav = out_dir / f"{name}.wav"
    write_wav(wav, render_audio(case, int(case.n / FPS * SR) + SR // 10, rng))
    _encode(frames, case.n, case.w, case.h, wav, out_dir / f"{name}.mp4")
    wav.unlink()
    truth = truth_of(case, acc)
    (out_dir / f"{name}.truth.json").write_text(json.dumps(truth, ensure_ascii=False, indent=1), encoding="utf-8")
    if truth["words_said"]:
        (out_dir / f"{name}.words.json").write_text(json.dumps({"words": truth["words_said"]}, indent=1),
                                                    encoding="utf-8")
    return truth


def truth_of(case, acc):
    layers = []
    words_said = []
    lead = getattr(case, "said_lead_f", 2)
    for si, shot in enumerate(case.shots):
        for L in shot["layers"]:
            seen = acc.get(L.id, {})
            vis = sorted(f for f, (bb, mass, _) in seen.items() if bb is not None)
            boxes = {str(f): seen[f][0] for f in vis}
            full_mass = max([seen[f][1] for f in vis] or [0.0])
            row = {"id": L.id, "shot": si, "type": L.type, "shape": L.shape, "z": L.z,
                   "in_f": vis[0] if vis else None, "out_f": vis[-1] if vis else None,
                   "keyframes": L.keyframes_truth(), "enter": L.enter, "exit": L.exit,
                   "stepped_fps": L.stepped_fps, "motion_blur": bool(L.motion_blur),
                   "attached_to": L.info.get("attached_to"), "stagger_group": L.info.get("stagger_group"),
                   "stagger_index": L.info.get("stagger_index"),
                   "colour": list(L.info["colour"]) if L.info.get("colour") else None,
                   "radius_px": L.info.get("radius_px"), "shadow": L.info.get("shadow"),
                   "opacity_rest": round(float(L.keys["opacity"][-1][1]), 3), "boxes": boxes,
                   "rest_box": boxes.get(str(vis[len(vis) // 2])) if vis else None,
                   "camera_bound": bool(shot["camera_all"] or L.camera_bound)}
            if L.words:
                row["text"] = L.info["text"]
                row["reveal"] = L.reveal
                row["reveal_gap_f"] = L.reveal_gap
                row["reveal_curve"] = L.info.get("reveal_curve")
                ws = []
                for i, wd in enumerate(L.words):
                    f_shown = next((f for f in sorted(seen) if seen[f][2] and i < len(seen[f][2])
                                    and seen[f][2][i] >= 0.5), None)
                    ws.append({"w": wd["w"], "f_shown": f_shown})
                    if f_shown is not None:
                        s = (f_shown + lead) / FPS
                        words_said.append({"word": wd["w"], "start": round(s, 3), "end": round(s + 0.25, 3),
                                           "layer": L.id})
                row["words"] = ws
            layers.append(row)
    cams = []
    for si, s in enumerate(case.shots):
        if s.get("camera"):
            c = s["camera"]
            cams.append({"shot": si, "prop": c["prop"], "f0": c["f0"], "f1": c["f1"], "v0": c["v0"], "v1": c["v1"],
                         "curve": c["curve"], "family": curves().family(c["curve"]), "all_layers": s["camera_all"]})
        if s.get("shake"):
            cams.append({"shot": si, "prop": "shake", "amp": s["shake"]})
    words_said.sort(key=lambda w: w["start"])
    return {"schema": "bench_truth/1", "case": case.name, "recipe": case.kind, "seed": case.seed,
            "video_kind": getattr(case, "video_kind", None), "fps": FPS, "w": case.w, "h": case.h,
            "frames": case.n, "duration_s": round(case.n / FPS, 4), "curves_source": curves().source,
            "shots": [{"f0": s["f0"], "f1": s["f1"], "bg": s["bg"]} for s in case.shots],
            "cuts": [{k: v for k, v in c.items() if k not in ("from", "to")} for c in case.cuts],
            "camera": cams, "layers": layers, "stagger": getattr(case, "stagger", []),
            "audio": {"bpm": case.bpm, "beats": case.beats, "downbeats": case.downbeats, "sfx": case.sfx},
            "words_said": words_said, "said_lead_f": lead if words_said else None,
            "cursor": getattr(case, "cursor_truth", None)}
