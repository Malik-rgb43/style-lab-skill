#!/usr/bin/env python3
"""Fit a 3D LUT (.cube) that gives our footage the grade of the references: tone curve, colour of the shadows,
mids and highlights (split toning) and saturation, measured from their frames, never guessed.

    lut_fit.py --ref V01.mp4 [--ref V02.mp4 ...] --source our_clip.mp4 [--source ...] --out grade.cube
               [--size 33] [--frames 24] [--strength 1.0] [--report grade.json]

A reference has no ungraded original, so the LUT maps the colour distribution of OUR footage (--source: the raw
clips the edit will use) onto the references' distribution, in Oklab:
  - lightness: quantile mapping (101 quantiles of L, made monotone and smoothed), so the contrast curve, the black
    and white points and the mid-tone placement follow the references;
  - colour: in five lightness bands (deep shadows .. highlights) the mean and spread of a and b are matched, which
    carries split toning (e.g. teal shadows, warm highlights) and the saturation per band; bands blend smoothly.
--strength blends the mapping with the identity (0.5 = half the grade). Frames are sampled evenly (--frames per
video, 320 px wide); a still image (.png/.jpg) counts as one frame. Apply with ffmpeg `-vf lut3d=grade.cube`, in
DaVinci Resolve, Premiere or After Effects.

The report (grade.json, schema "grade/1") holds the L quantiles and band means of the references, of the source
before and of the source after the LUT, and the residual distance (Oklab x 100, like a delta E): what the LUT
reaches and what it cannot. It is a starting grade: check a still side by side with a reference before using it.
Exit codes: 0 ok, 2 bad input, 3 a tool is missing (ffmpeg, numpy).
"""
import argparse
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import store  # noqa: E402

BANDS = [0.0, 0.25, 0.45, 0.65, 0.82, 1.01]
QN = 101
IMG_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


# ------------------------------------------------------------------ colour

def srgb_to_lin(c):
    import numpy as np
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def lin_to_srgb(c):
    import numpy as np
    c = np.clip(c, 0, None)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(c, 1 / 2.4) - 0.055)


def rgb_to_oklab(rgb):
    import numpy as np
    lin = srgb_to_lin(rgb)
    M1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566],
                   [0.0883024619, 0.2817188376, 0.6299787005]])
    M2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099],
                   [0.0259040371, 0.7827717662, -0.8086757660]])
    lms = np.cbrt(lin @ M1.T)
    return lms @ M2.T


def oklab_to_rgb(lab):
    import numpy as np
    M2i = np.array([[1.0, 0.3963377774, 0.2158037573], [1.0, -0.1055613458, -0.0638541728],
                    [1.0, -0.0894841775, -1.2914855480]])
    M1i = np.array([[4.0767416621, -3.3077115913, 0.2309699292], [-1.2684380046, 2.6097574011, -0.3413193965],
                    [-0.0041960863, -0.7034186147, 1.7076147010]])
    lms = (lab @ M2i.T) ** 3
    return np.clip(lin_to_srgb(lms @ M1i.T), 0, 1)


# ------------------------------------------------------------------ sampling

def sample(paths, frames=24, width=320):
    """All pixels of the sampled frames as float RGB 0..1 [n, 3]."""
    import numpy as np
    out = []
    for p in paths:
        p = Path(p)
        if p.suffix.lower() in IMG_EXT:
            cmd = ["ffmpeg", "-v", "error", "-i", str(p), "-vf", f"scale={width}:-2", "-f", "rawvideo",
                   "-pix_fmt", "rgb24", "-"]
        else:
            r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of",
                                "default=nw=1:nk=1", str(p)], stdin=subprocess.DEVNULL, capture_output=True,
                               text=True)
            try:
                dur = float(r.stdout.strip())
            except ValueError:
                raise ValueError(f"not a readable video: {p}")
            rate = max(frames / max(dur, 0.1), 0.01)
            cmd = ["ffmpeg", "-v", "error", "-i", str(p), "-vf", f"fps={rate:.5f},scale={width}:-2", "-frames:v",
                   str(frames), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
        r = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True)
        if r.returncode or not r.stdout:
            raise ValueError(f"ffmpeg could not read {p}")
        out.append(np.frombuffer(r.stdout, np.uint8).reshape(-1, 3).astype(np.float32) / 255.0)
    return np.concatenate(out)


# ------------------------------------------------------------------ the fit

def _monotone(q):
    import numpy as np
    q = np.maximum.accumulate(np.asarray(q, float))
    k = np.array([1, 2, 3, 2, 1], float) / 9
    sm = np.convolve(np.pad(q, 2, mode="edge"), k, mode="valid")
    return np.maximum.accumulate(sm)


def _band_w(L):
    """Soft membership of each L in the five bands [n, 5] (rows sum to 1)."""
    import numpy as np
    centres = np.array([(a + b) / 2 for a, b in zip(BANDS, BANDS[1:])])
    w = np.exp(-((L[:, None] - centres[None, :]) / 0.12) ** 2)
    return w / np.maximum(w.sum(axis=1, keepdims=True), 1e-9)


def stats(lab):
    import numpy as np
    L = lab[:, 0]
    qs = np.linspace(0, 100, QN)
    bands = []
    for a, b in zip(BANDS, BANDS[1:]):
        m = (L >= a) & (L < b)
        sel = lab[m]
        bands.append({"L": [round(a, 2), round(min(b, 1.0), 2)], "share": round(float(m.mean()), 4),
                      "a_mean": round(float(sel[:, 1].mean()), 5) if len(sel) else 0.0,
                      "b_mean": round(float(sel[:, 2].mean()), 5) if len(sel) else 0.0,
                      "a_std": round(float(sel[:, 1].std()), 5) if len(sel) > 1 else 0.0,
                      "b_std": round(float(sel[:, 2].std()), 5) if len(sel) > 1 else 0.0,
                      "chroma": round(float(np.hypot(sel[:, 1], sel[:, 2]).mean()), 5) if len(sel) else 0.0})
    return {"L_quantiles": [round(float(v), 4) for v in np.percentile(L, qs)], "bands": bands}


def fit(src_lab, ref_lab):
    s, r = stats(src_lab), stats(ref_lab)
    return {"src_q": _monotone(s["L_quantiles"]), "ref_q": _monotone(r["L_quantiles"]),
            "src_bands": s["bands"], "ref_bands": r["bands"]}


def apply(model, lab, strength=1.0):
    import numpy as np
    L, a, b = lab[:, 0], lab[:, 1], lab[:, 2]
    sq = model["src_q"] + np.arange(QN) * 1e-7  # strictly increasing for interp
    L2 = np.interp(L, sq, model["ref_q"])
    w = _band_w(L)
    sb, rb = model["src_bands"], model["ref_bands"]
    gain_a = np.array([(r["a_std"] / s["a_std"]) if s["a_std"] > 1e-4 else 1.0 for s, r in zip(sb, rb)])
    gain_b = np.array([(r["b_std"] / s["b_std"]) if s["b_std"] > 1e-4 else 1.0 for s, r in zip(sb, rb)])
    gain_a, gain_b = np.clip(gain_a, 0.3, 2.5), np.clip(gain_b, 0.3, 2.5)
    sa, sbm = np.array([x["a_mean"] for x in sb]), np.array([x["b_mean"] for x in sb])
    ra, rbm = np.array([x["a_mean"] for x in rb]), np.array([x["b_mean"] for x in rb])
    a2 = (w * ((a[:, None] - sa) * gain_a + ra)).sum(axis=1)
    b2 = (w * ((b[:, None] - sbm) * gain_b + rbm)).sum(axis=1)
    out = np.stack([L2, a2, b2], axis=1)
    return lab + (out - lab) * strength


def bake(model, size=33, strength=1.0):
    """[size^3, 3] RGB in .cube order (red fastest)."""
    import numpy as np
    g = np.linspace(0, 1, size)
    b, gg, r = np.meshgrid(g, g, g, indexing="ij")
    rgb = np.stack([r.ravel(), gg.ravel(), b.ravel()], axis=1)
    return oklab_to_rgb(apply(model, rgb_to_oklab(rgb), strength))


def write_cube(path, table, size, title="style-lab grade"):
    lines = [f'TITLE "{title}"', f"LUT_3D_SIZE {size}", "DOMAIN_MIN 0.0 0.0 0.0", "DOMAIN_MAX 1.0 1.0 1.0"]
    lines += [f"{r:.6f} {g:.6f} {b:.6f}" for r, g, b in table]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def distance(a, b):
    """Mean of |L quantile differences| and band mean colour differences, Oklab x 100."""
    import numpy as np
    dq = np.abs(np.array(a["L_quantiles"]) - np.array(b["L_quantiles"])).mean()
    dc = np.mean([np.hypot(x["a_mean"] - y["a_mean"], x["b_mean"] - y["b_mean"]) for x, y in zip(a["bands"],
                                                                                                 b["bands"])])
    return {"L": round(float(dq) * 100, 3), "colour": round(float(dc) * 100, 3)}


def main(argv=None):
    store.print_utf8()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", action="append", required=True, help="a reference video or still (repeatable)")
    ap.add_argument("--source", action="append", required=True, help="our footage to grade (repeatable)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=33)
    ap.add_argument("--frames", type=int, default=24)
    ap.add_argument("--strength", type=float, default=1.0)
    ap.add_argument("--report")
    a = ap.parse_args(argv)
    if importlib.util.find_spec("numpy") is None or not shutil.which("ffmpeg"):
        print("missing: numpy and ffmpeg are required", file=sys.stderr)
        return 3
    if not (2 <= a.size <= 65) or not (0 <= a.strength <= 1) or a.frames < 1:
        print("error: --size 2-65, --strength 0-1, --frames 1+", file=sys.stderr)
        return 2
    for p in a.ref + a.source:
        if not Path(p).is_file():
            print(f"error: no such file: {p}", file=sys.stderr)
            return 2
    try:
        ref = rgb_to_oklab(sample(a.ref, a.frames))
        src = rgb_to_oklab(sample(a.source, a.frames))
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    model = fit(src, ref)
    write_cube(a.out, bake(model, a.size, a.strength), a.size)
    rs, before = stats(ref), stats(src)
    after = stats(apply(model, src, a.strength))
    rep = {"schema": "grade/1", "cube": str(a.out), "size": a.size, "strength": a.strength,
           "refs": [str(p) for p in a.ref], "sources": [str(p) for p in a.source], "ref": rs, "source_before": before,
           "source_after": after, "distance_before": distance(before, rs), "distance_after": distance(after, rs)}
    if a.report:
        store.write_json(a.report, rep)
    db, da = rep["distance_before"], rep["distance_after"]
    print(f"wrote {a.out} ({a.size}^3): distance to the references L {db['L']} -> {da['L']}, "
          f"colour {db['colour']} -> {da['colour']} (Oklab x 100)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
