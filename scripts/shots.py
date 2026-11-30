#!/usr/bin/env python3
"""Shot boundaries of one video with TransNetV2 (a trained shot-boundary network): hard cuts and gradual
transitions (dissolves, wipes, fades), frame-exact. On the GPU through DirectML when the gpu venv exists
(gpu.py), else on the CPU; without the model, the signal-based cuts of measure_video.py are used.

    shots.py <video> --out <dir>/shots.json [--measure <dir>/measure.json] [--threshold 0.5] [--engine auto|model|signal]

Writes shots.json (schema "shots/1"): {engine, provider, fps, frames, threshold, cuts: [{t, frame, kind hard|gradual,
dur_f, p}], shots: [{t0, t1, dur_s}], agreement}. With --measure it also writes measure.json "cuts_model" {engine,
cuts} (the measured "cuts" stay as they were) and reports how many cuts the two agree on (within 2 frames).

How: every frame is decoded at 48x27 RGB through one ffmpeg pipe and fed in windows of 100 frames (25 frames of
context each side, 50 new per window), as the TransNetV2 reference code does. A frame whose single-frame transition
probability passes the threshold starts a run; a run of 1-2 frames is a hard cut at its peak frame, a longer run
(also seen by the many-hot head) is a gradual transition from its first to its last frame.
The model is fetched with `fetch_model.py transnetv2 --yes` (31 MB, MIT).

Exit codes: 0 ok, 2 bad input, 3 a tool or the model is missing (with --engine model).
"""
import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import store  # noqa: E402

W, H, WIN, CTX = 48, 27, 100, 25
MODEL_FILE = "transnetv2.onnx"
AGREE_F = 2


class BadInput(ValueError):
    pass


def model_path():
    p = store.path("models", MODEL_FILE)
    return p if p.is_file() else None


def video_info(video):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "stream=avg_frame_rate,r_frame_rate:format=duration", "-of", "json", str(video)],
                       stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf-8")
    if r.returncode:
        raise BadInput(f"not a readable video: {video}")
    d = json.loads(r.stdout or "{}")
    s = (d.get("streams") or [{}])[0]

    def frac(x):
        try:
            a, b = str(x).split("/")
            return float(a) / float(b) if float(b) else 0.0
        except ValueError:
            return 0.0
    fps = frac(s.get("avg_frame_rate")) or frac(s.get("r_frame_rate")) or 25.0
    return {"fps": fps if fps <= 120 else 30.0, "duration_s": float((d.get("format") or {}).get("duration") or 0)}


def decode_small(video):
    """Every frame as uint8 [n, 27, 48, 3] (RGB)."""
    import numpy as np
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", str(video), "-vf", f"scale={W}:{H}", "-f", "rawvideo",
                        "-pix_fmt", "rgb24", "-"], stdin=subprocess.DEVNULL, capture_output=True)
    if r.returncode:
        raise BadInput("ffmpeg could not decode the video")
    a = np.frombuffer(r.stdout, dtype=np.uint8)
    n = a.size // (W * H * 3)
    return a[:n * W * H * 3].reshape(n, H, W, 3)


def windows(n):
    """(start index into the padded array, keep slice) per window; the padded array has CTX frames of the first
    frame before and enough copies of the last frame after."""
    step = WIN - 2 * CTX
    pad_end = CTX + step - (n % step if n % step else step)
    total = CTX + n + pad_end
    return list(range(0, total - WIN + 1, step)), pad_end


def _sigmoid(x):
    import numpy as np
    return 1.0 / (1.0 + np.exp(-x))


def predict(frames, sess):
    """Per-frame (single, many_hot) probabilities 0..1, each of length n."""
    import numpy as np
    n = len(frames)
    starts, pad_end = windows(n)
    padded = np.concatenate([np.repeat(frames[:1], CTX, 0), frames, np.repeat(frames[-1:], pad_end, 0)])
    name = sess.get_inputs()[0].name
    single, many = [], []
    for s in starts:
        x = padded[s:s + WIN].astype(np.float32)[None]
        o1, o2 = sess.run(None, {name: x})
        single.append(o1[0, CTX:WIN - CTX, 0])
        many.append(o2[0, CTX:WIN - CTX, 0])
    single, many = np.concatenate(single)[:n], np.concatenate(many)[:n]
    if single.min() < 0 or single.max() > 1:  # logits: the export has no sigmoid at the end
        single, many = _sigmoid(single), _sigmoid(many)
    return single.astype(float), many.astype(float)


def transitions(single, many, fps, threshold=0.5):
    """[{t, frame, kind, dur_f, p}] from the probabilities (see the module docstring)."""
    out, i, n = [], 0, len(single)
    while i < n:
        if single[i] < threshold:
            i += 1
            continue
        j = i
        while j + 1 < n and (single[j + 1] >= threshold or many[j + 1] >= threshold):
            j += 1
        run = list(range(i, j + 1))
        peak = max(run, key=lambda k: single[k])
        if len(run) <= 2:
            f = peak if peak > 0 else 1
            out.append({"t": round(f / fps, 3), "frame": int(f), "kind": "hard", "dur_f": 1,
                        "p": round(float(single[peak]), 3)})
        else:
            out.append({"t": round(i / fps, 3), "frame": int(i), "kind": "gradual", "dur_f": len(run),
                        "t_end": round((j + 1) / fps, 3), "p": round(float(single[peak]), 3)})
        i = j + 1
    return [c for c in out if c["frame"] > 0]


def shots_of(cuts, dur):
    edges = [0.0]
    for c in cuts:
        edges.append(c["t_end"] if c["kind"] == "gradual" else c["t"])
    edges.append(dur)
    return [{"t0": round(a, 3), "t1": round(b, 3), "dur_s": round(b - a, 3)} for a, b in zip(edges, edges[1:]) if b > a]


def signal_cuts(video, fps):
    import measure_video
    frames = measure_video.decode_gray(video, 160) if hasattr(measure_video, "decode_gray") else None
    if isinstance(frames, tuple):
        frames = frames[0]
    cuts = measure_video.detect_cuts(frames, fps)
    out = []
    for c in cuts:
        if c.get("kind") == "jump":
            continue
        kind = "gradual" if c.get("kind") == "gradual" else "hard"
        d = {"t": round(float(c["t"]), 3), "frame": int(round(c["t"] * fps)), "kind": kind,
             "dur_f": int(c.get("dur_f") or 1), "p": None}
        if kind == "gradual":
            d["t_end"] = round(float(c["t"]) + d["dur_f"] / fps, 3)
        out.append(d)
    return out


def agreement(model_cuts, measured, fps):
    mt = [float(c["t"]) for c in measured if isinstance(c, dict) and c.get("kind") != "jump"
          and isinstance(c.get("t"), (int, float))]
    used, both = set(), 0
    for c in model_cuts:
        k = next((k for k, t in enumerate(mt) if k not in used and abs(t - c["t"]) * fps <= AGREE_F), None)
        if k is not None:
            used.add(k)
            both += 1
    return {"model": len(model_cuts), "measured": len(mt), "both": both,
            "model_only": [c["t"] for c in model_cuts if not any(abs(t - c["t"]) * fps <= AGREE_F for t in mt)],
            "measured_only": [t for k, t in enumerate(mt) if k not in used]}


def run(video, engine="auto", threshold=0.5):
    info = video_info(video)
    fps = info["fps"]
    mp = model_path()
    if engine == "model" and not mp:
        raise FileNotFoundError("the TransNetV2 model is missing: fetch_model.py transnetv2 --yes (after a yes)")
    doc = {"schema": "shots/1", "fps": round(fps, 3), "threshold": threshold, "not_run": []}
    use_model = engine in ("auto", "model") and mp
    if use_model:
        try:
            import gpu
            sess, provider = gpu.session(mp)
        except ImportError as e:  # no onnxruntime in this Python
            if engine == "model":
                raise FileNotFoundError(f"onnxruntime is missing ({e})")
            use_model = False
            doc["not_run"].append("model (no onnxruntime)")
    if use_model:
        frames = decode_small(video)
        single, many = predict(frames, sess)
        doc.update(engine="transnetv2", provider=provider, frames=len(frames),
                   cuts=transitions(single, many, fps, threshold))
        dur = len(frames) / fps
    else:
        if engine == "auto" and not mp:
            doc["not_run"].append("model (transnetv2 not downloaded)")
        doc.update(engine="signal", provider=None, frames=None, cuts=signal_cuts(video, fps))
        dur = info["duration_s"]
    doc["shots"] = shots_of(doc["cuts"], dur or info["duration_s"])
    return doc


def main(argv=None):
    store.print_utf8()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--out", required=True)
    ap.add_argument("--measure")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--engine", choices=["auto", "model", "signal"], default="auto")
    raw = sys.argv[1:] if argv is None else argv
    a = ap.parse_args(raw)
    if a.engine != "signal" and model_path():
        import gpu
        rc = gpu.reexec(__file__, raw)
        if rc is not None:
            return rc
    if not Path(a.video).is_file():
        print(f"error: no such video: {a.video}", file=sys.stderr)
        return 2
    if not 0 < a.threshold < 1:
        print("error: --threshold must be between 0 and 1", file=sys.stderr)
        return 2
    try:
        doc = run(a.video, a.engine, a.threshold)
    except BadInput as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except FileNotFoundError as e:
        print(str(e), file=sys.stderr)
        return 3
    if a.measure:
        mpath = Path(a.measure)
        m = store.read_json(mpath, None)
        if isinstance(m, dict):
            doc["agreement"] = agreement(doc["cuts"], m.get("cuts") or [], doc["fps"])

            def fn(d):
                d["cuts_model"] = {"engine": doc["engine"], "cuts": doc["cuts"]}
            store.update_json(mpath, {}, fn)
    store.write_json(a.out, doc)
    hard = sum(c["kind"] == "hard" for c in doc["cuts"])
    msg = (f"wrote {a.out}: {hard} hard cuts, {len(doc['cuts']) - hard} gradual, {len(doc['shots'])} shots "
           f"({doc['engine']}" + (f", {doc['provider']}" if doc.get("provider") else "") + ")")
    if doc.get("agreement"):
        g = doc["agreement"]
        msg += f"; agrees with measure.json on {g['both']} of {g['model']} / {g['measured']}"
    print(msg)
    return 0


if __name__ == "__main__":
    sys.exit(store.exit_on_lock_timeout(main))
