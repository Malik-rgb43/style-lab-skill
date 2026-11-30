#!/usr/bin/env python3
"""Prove a pattern: a HyperFrames component built from it (the pack's kit/<pattern>/, written by Claude with the
hyperframes skill: slots + skin tokens + structure params) is rendered with a reference's OWN content at the
reference's timing, then measured with the same tools as the reference and compared with the reference layer.
Understanding = being able to rebuild: what is off is exactly what the analysis missed.

    pattern_proof.py run <pack> --pattern P3 --ref V03@12.4 --render kit/P3/proof.mp4 [--at 0.5]
                     [--ref-video refs/V03.mp4]
    pattern_proof.py show <pack> [--pattern P3]

run measures the render (layers.py and keyframes.py into kit/<P>/proof_run/), takes the render's layer of the
pattern's type nearest the instance's place that enters closest to --at (the render time of the reference
instance's entrance; default: the reference time itself), and scores it against the reference track of
analysis/<id>/timeline.json:
  anchor_err   distance between the rest centres, share of the frame       (tolerance 0.03)
  size_err     |h - h_ref| / h_ref                                        (0.10)
  start_err_f  entrance start, frames                                     (2)
  dur_err_f    entrance length, frames                                    (2)
  curve_rmse   the entrance progress curves against each other            (0.05)
  ssim         the layer's crop in both videos at 3 moments (end of the entrance, mid hold, before the exit),
               reported, not gated (a different source frame under the layer changes it)
A pattern is `proven` when every gated number is inside its tolerance. Writes kit/<P>/proof.json and sets the
pattern's "proven" in patterns.json. For a whole shot use the reverse-any-video skill and score its render the same.

Exit codes: 0 proven (show: ok), 1 measured but not proven, 2 bad input, 3 a measuring tool failed.
"""
import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import store  # noqa: E402

TOL = {"anchor_err": 0.03, "size_err": 0.10, "start_err_f": 2, "dur_err_f": 2, "curve_rmse": 0.05}


def parse_ref(s):
    vid, _, t = s.partition("@")
    return vid, float(t)


def ref_track(pack, vid, t, pattern):
    tl = store.read_json(Path(pack) / "analysis" / vid / "timeline.json", None)
    if not tl:
        raise ValueError(f"no analysis/{vid}/timeline.json")
    fps = tl["video"]["fps"]
    cand = [x for x in tl["tracks"] if x["type"] == pattern["kind"]]
    if not cand:
        raise ValueError(f"no {pattern['kind']} track in {vid}")
    return min(cand, key=lambda x: abs(x["in_f"] / fps - t)), tl


def measure(render, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    for args in (["layers.py", str(render), "--out", str(out_dir / "layers.json")],
                 ["keyframes.py", str(out_dir / "layers.json"), "--out", str(out_dir / "keyframes.json")]):
        r = subprocess.run([sys.executable, str(HERE / args[0]), *args[1:]], capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"{args[0]} failed: {(r.stderr or r.stdout)[-300:]}")
    import timeline
    return timeline.build(out_dir)


def curve_rmse(a, b):
    import numpy as np
    import track_motion as tm
    if not a or not b or not a.get("bezier") or not b.get("bezier"):
        return None
    x = np.linspace(0, 1, 41)
    return float(np.sqrt(np.mean((tm.bezier_y(x, a["bezier"]) - tm.bezier_y(x, b["bezier"])) ** 2)))


def ssim(a, b):
    import cv2
    import numpy as np
    a = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(np.float64)
    b = cv2.cvtColor(cv2.resize(b, (a.shape[1], a.shape[0])), cv2.COLOR_RGB2GRAY).astype(np.float64)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    mu_a, mu_b = cv2.GaussianBlur(a, (7, 7), 1.5), cv2.GaussianBlur(b, (7, 7), 1.5)
    va = cv2.GaussianBlur(a * a, (7, 7), 1.5) - mu_a ** 2
    vb = cv2.GaussianBlur(b * b, (7, 7), 1.5) - mu_b ** 2
    cov = cv2.GaussianBlur(a * b, (7, 7), 1.5) - mu_a * mu_b
    m = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (va + vb + c2))
    return float(m.mean())


def crop_at(video, t, box, width=360):
    import video_kind as vk
    rgb, fps = vk.decode_rgb(video, width)
    f = min(len(rgb) - 1, max(0, int(round(t * fps))))
    h, w = rgb.shape[1:3]
    x, y, bw, bh = box
    return rgb[f, int(y * h):int((y + bh) * h) + 1, int(x * w):int((x + bw) * w) + 1]


def moments(tr, fps):
    en = tr.get("enter") or {}
    a = (en.get("f0", tr["in_f"]) + en.get("dur_f", 0)) / fps
    ex = (tr.get("exit") or {}).get("f0", tr["out_f"]) / fps
    return [a + 0.05, (a + ex) / 2, max(a, ex - 0.1)]


def run(pack, pid, ref, render, at=None, ref_video=None):
    pack = Path(pack)
    doc = store.read_json(pack / "patterns.json", None) or {}
    p = next((x for x in doc.get("patterns") or [] if x["id"] == pid or x.get("name") == pid), None)
    if not p:
        raise ValueError(f"no pattern {pid} in {pack / 'patterns.json'}")
    vid, t = parse_ref(ref)
    rt, rtl = ref_track(pack, vid, t, p)
    rfps = rtl["video"]["fps"]
    out_dir = pack / "kit" / p["id"] / "proof_run"
    mt = measure(render, out_dir)
    mfps = mt["video"]["fps"]
    at = t if at is None else at
    cands = [x for x in mt["tracks"] if x["type"] == p["kind"]] or mt["tracks"]
    if not cands:
        raise RuntimeError("the render has no layer at all")

    def centre(x):
        b = x.get("rest_box") or [0, 0, 0, 0]
        return b[0] + b[2] / 2, b[1] + b[3] / 2
    rc = centre(rt)
    got = min(cands, key=lambda x: abs(x["in_f"] / mfps - at) * 2 + abs(centre(x)[0] - rc[0]) + abs(centre(x)[1] - rc[1]))
    gc = centre(got)
    re, ge = rt.get("enter") or {}, got.get("enter") or {}
    res = {"anchor_err": round(((gc[0] - rc[0]) ** 2 + (gc[1] - rc[1]) ** 2) ** 0.5, 4),
           "size_err": round(abs((got.get("size_h") or 0) - (rt.get("size_h") or 0)) / max(1e-6, rt.get("size_h") or 1), 4),
           "start_err_f": round(abs((ge.get("f0", got["in_f"]) / mfps - at) - (re.get("f0", rt["in_f"]) / rfps - t)) * rfps, 2),
           "dur_err_f": abs((ge.get("dur_f") or 0) - (re.get("dur_f") or 0)),
           "curve_rmse": None if curve_rmse(re, ge) is None else round(curve_rmse(re, ge), 4)}
    inside = {k: (res[k] is not None and res[k] <= TOL[k]) for k in TOL}
    ss = []
    rv = Path(ref_video) if ref_video else next((x for x in (pack / "refs").glob(f"{vid}.*")
                                                 if x.suffix.lower() in (".mp4", ".mov", ".webm", ".mkv")), None)
    if rv and rv.is_file():
        for k, m in enumerate(moments(rt, rfps)):
            try:
                a = crop_at(rv, m, rt["rest_box"])
                b = crop_at(render, at + (m - t), got["rest_box"])
                if a.size and b.size:
                    ss.append(round(ssim(a, b), 4))
            except Exception:
                continue
    proven = all(inside.values())
    out = {"schema": "pattern_proof/1", "pattern": p["id"], "ref": ref, "render": str(render), "at": at,
           "numbers": res, "tolerance": TOL, "inside": inside, "ssim": ss, "proven": proven,
           "ref_track": rt["id"], "render_track": got["id"]}
    store.write_json(pack / "kit" / p["id"] / "proof.json", out)
    p["proven"] = proven
    store.write_json(pack / "patterns.json", doc)
    return out


def main(argv=None):
    store.print_utf8()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("pack")
    r.add_argument("--pattern", required=True)
    r.add_argument("--ref", required=True)
    r.add_argument("--render", required=True)
    r.add_argument("--at", type=float)
    r.add_argument("--ref-video")
    s = sub.add_parser("show")
    s.add_argument("pack")
    s.add_argument("--pattern")
    a = ap.parse_args(argv)
    if a.cmd == "show":
        for p in sorted((Path(a.pack) / "kit").glob("*/proof.json")):
            d = store.read_json(p, None) or {}
            if a.pattern and d.get("pattern") != a.pattern:
                continue
            print(f"{d.get('pattern')}: {'proven' if d.get('proven') else 'not proven'} {d.get('numbers')} ssim {d.get('ssim')}")
        return 0
    if not Path(a.render).is_file():
        print(f"error: no such render: {a.render}", file=sys.stderr)
        return 2
    try:
        out = run(a.pack, a.pattern, a.ref, a.render, a.at, a.ref_video)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except RuntimeError as e:
        print(f"error: {e}", file=sys.stderr)
        return 3
    bad = [k for k, v in out["inside"].items() if not v]
    print(f"{out['pattern']}: {'PROVEN' if out['proven'] else 'not proven (' + ', '.join(bad) + ')'}; "
          f"{out['numbers']}; ssim {out['ssim']}")
    return 0 if out["proven"] else 1


if __name__ == "__main__":
    sys.exit(main())
