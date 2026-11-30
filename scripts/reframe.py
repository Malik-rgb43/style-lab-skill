#!/usr/bin/env python3
"""Reframe a wide clip (16:9) to a tall one (9:16 by default) that keeps the speaker's face centred.

Runs in B1 after the precise cut (or on any edit-ready clip) when the source is horizontal and the
edit is vertical. The face is tracked (YuNet, else Haar, else mediapipe, the same detectors as
measure_video.py), and the crop window follows the face's horizontal centre (about the nose) so
it stays on the vertical centre line of the new frame. The path is calm, never jittery:
  - gaps where no face is found hold the last centre (the first face fills the start);
  - a dead zone (--deadzone, share of the source width) ignores small head moves;
  - a moving average of --smooth-s seconds smooths what is left;
  - a jump larger than --jump (share of the width) between two samples is a shot change: the
    smoothing restarts there, so the crop cuts with the picture instead of sliding across it.
The crop keeps the full source height (or the full width when the source is already narrower than
the target aspect) and is clamped inside the frame.

    reframe.py <clip.mp4> --out <dir>/<stem> [--aspect 9:16] [--width 1080] [--smooth-s 0.6]
               [--deadzone 0.03] [--jump 0.15] [--every 3] [--track track.json] [--no-render]

Outputs: <stem>.reframe.json {source, src_w, src_h, fps, crop_w, crop_h, crop_y, faces_found,
samples, keys: [{t, x}]} (x = the crop's left edge in source pixels, one key per frame) and, unless
--no-render, <stem>.mp4 (crop through ffmpeg sendcmd, scaled to --width, audio copied).
--track takes an existing face track ([{t, box: [x, y, w, h]}] in fractions, as measure_video.py
face_track writes it) instead of detecting faces.

Exit: 0 ok, 1 no face found (nothing written), 2 bad input, 3 ffmpeg or a face detector is missing.
"""
import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import store  # noqa: E402


class BadInput(Exception):
    pass


def parse_aspect(s):
    try:
        a, b = (float(x) for x in str(s).split(":"))
        if a <= 0 or b <= 0:
            raise ValueError
        return a / b
    except ValueError:
        raise BadInput(f"bad --aspect {s!r} (use W:H, e.g. 9:16)")


def crop_size(src_w, src_h, aspect):
    """(crop_w, crop_h) even pixels of the target aspect inside the source."""
    cw, ch = src_h * aspect, float(src_h)
    if cw > src_w:
        cw, ch = float(src_w), src_w / aspect
    even = lambda v: max(2, int(v) // 2 * 2)  # noqa: E731
    return even(cw), even(ch)


def centres(track, n_frames, fps):
    """Per-frame face centre x (0..1) from sparse samples: linear between samples, held at the ends.
    Returns (list, samples used)."""
    pts = sorted((float(s["t"]), float(s["box"][0]) + float(s["box"][2]) / 2.0) for s in track
                 if isinstance(s, dict) and isinstance(s.get("box"), (list, tuple)) and len(s["box"]) == 4)
    if not pts:
        return None, 0
    out, j = [], 0
    for i in range(n_frames):
        t = i / fps
        while j + 1 < len(pts) and pts[j + 1][0] <= t:
            j += 1
        t0, x0 = pts[j]
        if t <= t0 or j + 1 >= len(pts):
            out.append(x0)
            continue
        t1, x1 = pts[j + 1]
        # a gap longer than 1 s (no face) holds the last centre instead of sliding
        out.append(x0 if t1 - t0 > 1.0 else x0 + (x1 - x0) * (t - t0) / (t1 - t0))
    return out, len(pts)


def calm_path(xs, fps, smooth_s=0.6, deadzone=0.03, jump=0.15):
    """Dead zone, then a moving average that restarts at shot changes (a jump > `jump`)."""
    if not xs:
        return []
    held, cur = [], xs[0]
    seg_starts = [0]
    for i, x in enumerate(xs):
        if i and abs(x - xs[i - 1]) > jump:
            seg_starts.append(i)
            cur = x
        elif abs(x - cur) > deadzone:
            cur = x - deadzone if x > cur else x + deadzone
        held.append(cur)
    half = max(0, int(round(smooth_s * fps / 2)))
    out = []
    bounds = seg_starts + [len(held)]
    for a, b in zip(bounds, bounds[1:]):
        seg = held[a:b]
        for i in range(len(seg)):
            lo, hi = max(0, i - half), min(len(seg), i + half + 1)
            out.append(sum(seg[lo:hi]) / (hi - lo))
    return out


def plan_crop(track, src_w, src_h, fps, n_frames, aspect=9 / 16, smooth_s=0.6, deadzone=0.03, jump=0.15):
    cw, ch = crop_size(src_w, src_h, aspect)
    xs, n = centres(track, n_frames, fps)
    if xs is None:
        return None
    path = calm_path(xs, fps, smooth_s, deadzone, jump)
    keys = []
    for i, c in enumerate(path):
        left = int(round(c * src_w - cw / 2.0))
        keys.append({"t": round(i / fps, 4), "x": max(0, min(src_w - cw, left))})
    return {"src_w": src_w, "src_h": src_h, "fps": fps, "crop_w": cw, "crop_h": ch,
            "crop_y": max(0, (src_h - ch) // 2), "faces_found": n, "samples": n, "keys": keys}


def sendcmd_text(keys):
    """ffmpeg sendcmd lines: one crop x command each time x changes."""
    lines, last = [], None
    for k in keys:
        if k["x"] != last:
            lines.append(f"{k['t']:.4f} crop x {k['x']};")
            last = k["x"]
    return "\n".join(lines) + "\n"


def render(src, plan, out_mp4, width):
    if not shutil.which("ffmpeg"):
        raise FileNotFoundError("ffmpeg")
    h = int(round(width * plan["crop_h"] / plan["crop_w"] / 2.0)) * 2
    with tempfile.TemporaryDirectory() as td:
        cmd_file = Path(td) / "crop.cmd"
        cmd_file.write_text(sendcmd_text(plan["keys"]), encoding="utf-8")
        x0 = plan["keys"][0]["x"] if plan["keys"] else 0
        # sendcmd wants a path without a drive colon problem: run with cwd=td and a bare name
        vf = (f"sendcmd=f=crop.cmd,crop={plan['crop_w']}:{plan['crop_h']}:{x0}:{plan['crop_y']},"
              f"scale={width}:{h}:flags=lanczos,setsar=1")
        tmp = Path(td) / "out.mp4"
        r = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", str(Path(src).resolve()), "-vf", vf,
                            "-c:v", "libx264", "-crf", "18", "-preset", "medium", "-pix_fmt", "yuv420p",
                            "-c:a", "copy", "-movflags", "+faststart", str(tmp)],
                           cwd=td, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if r.returncode != 0:
            raise RuntimeError("ffmpeg failed: " + (r.stderr.strip().splitlines() or ["?"])[-1])
        Path(out_mp4).parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(tmp), str(out_mp4))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clip")
    ap.add_argument("--out", required=True, help="output stem: <stem>.mp4 and <stem>.reframe.json")
    ap.add_argument("--aspect", default="9:16")
    ap.add_argument("--width", type=int, default=1080)
    ap.add_argument("--smooth-s", type=float, default=0.6)
    ap.add_argument("--deadzone", type=float, default=0.03)
    ap.add_argument("--jump", type=float, default=0.15)
    ap.add_argument("--every", type=int, default=3, help="detect a face on every Nth frame")
    ap.add_argument("--track", help="an existing face track json instead of detecting")
    ap.add_argument("--no-render", action="store_true")
    a = ap.parse_args(argv)
    store.print_utf8()
    try:
        import measure_video as mv
        clip = Path(a.clip)
        if not clip.is_file():
            raise BadInput(f"no such clip: {clip}")
        if not shutil.which("ffprobe"):
            print("error: ffprobe/ffmpeg not found on PATH", file=sys.stderr)
            return 3
        try:
            info = mv.probe(clip)
        except mv.InputError as e:
            raise BadInput(str(e))
        aspect = parse_aspect(a.aspect)
        if info["width"] / info["height"] <= aspect + 1e-6:
            raise BadInput(f"the clip is {info['width']}x{info['height']}: already as narrow as {a.aspect}")
        n = int(round((info["duration_s"] or 0) * info["fps"]))
        if a.track:
            track = json.loads(Path(a.track).read_text(encoding="utf-8"))
            if isinstance(track, dict):
                track = track.get("tracks") or track.get("faces") or []
        else:
            det = mv._face_detector()
            if det is None:
                print("error: no face detector (install opencv-python, or fetch_model.py yunet --yes)",
                      file=sys.stderr)
                return 3
            frames, fps = mv.decode_gray(clip, width=480)
            n = len(frames)
            track = mv.face_track(frames, fps, every=a.every, det=det)
        plan = plan_crop(track, info["width"], info["height"], info["fps"], max(1, n), aspect,
                         a.smooth_s, a.deadzone, a.jump)
        if plan is None:
            print("no face found: nothing reframed (crop by hand, or pass --track)", file=sys.stderr)
            return 1
        plan["source"] = str(clip)
        stem = Path(a.out)
        stem.parent.mkdir(parents=True, exist_ok=True)
        store.write_json(Path(str(stem) + ".reframe.json"), plan)
        if not a.no_render:
            render(clip, plan, Path(str(stem) + ".mp4"), a.width)
        xs = [k["x"] for k in plan["keys"]]
        print(f"reframe: {plan['crop_w']}x{plan['crop_h']} window, {plan['faces_found']} face samples, "
              f"x {min(xs)}-{max(xs)} px" + ("" if a.no_render else f" -> {stem}.mp4"))
        return 0
    except BadInput as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except FileNotFoundError:
        print("error: ffmpeg not found on PATH", file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(main())
