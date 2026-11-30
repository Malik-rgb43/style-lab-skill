#!/usr/bin/env python3
"""What kind of video this is (and each of its shots), so the analysis runs the tools that matter for it and no
tool assumes a speaker, speech, text or cuts.

    video_kind.py <video> --out <dir>/kind.json [--measure measure.json] [--motion motion.json]
                  [--listen listen.json] [--no-model]
    video_kind.py profile <kind>            print the analysis profile of a kind (assets/analysis-profiles.json)
    video_kind.py labels --rebuild          re-make the label embeddings (needs `fetch_model.py siglip2_text`)

Kinds: talking_head, talking_head_graphics, motion_graphics, live_action, product_brand, screen_recording,
ai_generated, animation_2d, animation_3d, podcast, montage, kinetic_type, slideshow.

How (measured signals first, a zero-shot picture embedding second):
  - from the frames (12 per shot at most, 160 px wide, decoded here): grain (the temporal noise of still pixels:
    filmed footage has it, rendered graphics do not), flat share (pixels in perfectly uniform 5x5 patches: flat
    graphics and UI), colour count (distinct 5-bit colours), brightness, rectangle edges (long straight rows and
    columns: UI), stillness inside shots (change between frames after the first, a slideshow is still), stepped
    animation (held pictures between changes);
  - from measure.json when given: cuts per second and shot lengths, face share and size (YuNet), text boxes per
    frame; from motion.json: animated elements, camera moves, non-rigid regions; from listen.json: speech share,
    main speakers, music share;
  - each kind has a rule score 0..1 from those signals (the rules are in RULES below, one line each);
  - SigLIP 2 (Apache-2.0, ONNX, `fetch_model.py siglip2 --yes`) embeds the sampled frames and compares them with
    a text label per kind (embeddings shipped in assets/video-kind-labels.json): a softmax over the kinds;
  - final = 0.7 x rules + 0.3 x zero-shot (rules alone with --no-model or without the model). The top kind wins;
    under a margin of 0.08 over the second the read is "mixed" and both are named.
Writes kind.json (schema "kind/1"): {kind, confidence, second, scores, signals, shots: [{t0, t1, kind, scores}],
profile (the analysis profile of the kind), not_applicable}. decompose.py and the docs say which profile ran.

Exit codes: 0 ok, 2 bad input, 3 numpy or opencv missing.
"""
import argparse
import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import store  # noqa: E402

SCHEMA = "kind/1"
KINDS = ["talking_head", "talking_head_graphics", "motion_graphics", "live_action", "product_brand",
         "screen_recording", "ai_generated", "animation_2d", "animation_3d", "podcast", "montage", "kinetic_type",
         "slideshow"]
PROMPTS = {
    "talking_head": "a person talking to the camera, a vlog selfie video",
    "talking_head_graphics": "a person talking to the camera with text captions and graphics over the video",
    "motion_graphics": "a motion graphics animation with flat shapes, icons and bold text",
    "live_action": "a cinematic live action film shot with a camera",
    "product_brand": "a product commercial, a brand advertisement with a product shot",
    "screen_recording": "a screen recording of an app or website user interface",
    "ai_generated": "an AI generated video, surreal smooth synthetic imagery",
    "animation_2d": "a 2D cartoon animation, hand drawn illustration",
    "animation_3d": "a 3D rendered animation, CGI render",
    "podcast": "a podcast recording with two people and microphones in a studio",
    "montage": "a fast montage of many different short clips",
    "kinetic_type": "kinetic typography, animated words on a plain background",
    "slideshow": "a slideshow of still photos",
}
W_RULES, W_MODEL = 0.7, 0.3
MIXED_MARGIN = 0.08
FRAMES_PER_SHOT = 12
WIDTH = 160
SIG_TEMP = 50.0


def clamp(x, a=0.0, b=1.0):
    return max(a, min(b, x))


def ramp(x, lo, hi):
    """0 at lo, 1 at hi (either direction)."""
    if x is None:
        return 0.0
    if hi == lo:
        return float(x >= hi)
    return clamp((x - lo) / (hi - lo))


# ------------------------------------------------------------------ frame signals

def probe(video):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "stream=width,height,r_frame_rate:format=duration", "-of", "json", str(video)],
                       capture_output=True, text=True)
    if r.returncode:
        return None
    d = json.loads(r.stdout or "{}")
    s = (d.get("streams") or [{}])[0]
    num, den = (s.get("r_frame_rate") or "30/1").split("/")
    return {"w": s.get("width"), "h": s.get("height"), "fps": float(num) / float(den or 1),
            "dur": float((d.get("format") or {}).get("duration") or 0)}


def decode_rgb(video, width=WIDTH):
    import numpy as np
    info = probe(video)
    if not info or not info["w"]:
        raise ValueError("cannot read the video")
    h = int(round(info["h"] * width / info["w"] / 2)) * 2
    r = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-i", str(video), "-vf", f"scale={width}:{h}",
                        "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True)
    if r.returncode:
        raise ValueError("ffmpeg could not decode the video")
    n = len(r.stdout) // (width * h * 3)
    return np.frombuffer(r.stdout[:n * width * h * 3], np.uint8).reshape(n, h, width, 3), info["fps"]


def frame_signals(rgb):
    """Signals of a run of RGB frames (uint8, n x h x w x 3)."""
    import cv2
    import numpy as np
    n = len(rgb)
    if n == 0:
        return {}
    gray = rgb.mean(axis=3).astype(np.float32)
    pick = np.linspace(0, n - 1, min(n, FRAMES_PER_SHOT)).astype(int)
    flat, colours, rect, bright, sat = [], [], [], [], []
    for i in pick:
        f = rgb[i].astype(np.float32)
        g = gray[i]
        mean = cv2.blur(f, (5, 5))
        var = cv2.blur(f * f, (5, 5)) - mean * mean
        flat.append(float((var.max(axis=2) < 1.5).mean()))
        q = (rgb[i] >> 3).reshape(-1, 3).astype(np.int32)
        colours.append(len(np.unique(q[:, 0] * 1024 + q[:, 1] * 32 + q[:, 2])))
        gx = np.abs(np.diff(g, axis=1)) > 18
        gy = np.abs(np.diff(g, axis=0)) > 18
        rows = (gy.mean(axis=1) > 0.5).sum() + (gx.mean(axis=0) > 0.5).sum()
        rect.append(float(rows) / (g.shape[0] + g.shape[1]))
        bright.append(float(g.mean()) / 255.0)
        hsv = cv2.cvtColor(rgb[i], cv2.COLOR_RGB2HSV)
        sat.append(float(hsv[..., 1].mean()) / 255.0)
    grain, change, held = [], [], 0
    for i in range(1, n):
        d = gray[i] - gray[i - 1]
        ad = np.abs(d)
        change.append(float((ad > 8).mean()))
        still = ad < 6
        if still.mean() > 0.2:
            hp = d - cv2.blur(d, (5, 5))
            grain.append(float(np.median(np.abs(hp[still]))))
        if ad.mean() < 0.25 and i + 1 < n and np.abs(gray[i + 1] - gray[i]).mean() > 1.0:
            held += 1
    return {"grain": round(float(np.median(grain)), 4) if grain else 0.0,
            "flat_share": round(float(np.median(flat)), 4), "colours": int(np.median(colours)),
            "rect_edges": round(float(np.median(rect)), 4), "brightness": round(float(np.median(bright)), 4),
            "saturation": round(float(np.median(sat)), 4),
            "change": round(float(np.median(change)), 4) if change else 0.0,
            "still_share": round(float(np.mean(np.asarray(change) < 0.003)), 4) if change else 1.0,
            "held_share": round(held / max(1, n - 1), 4)}


def doc_signals(measure, motion, listen, dur):
    s = {}
    if measure:
        cuts = [c for c in measure.get("cuts") or [] if c.get("kind") != "jump"]
        s["cuts_per_s"] = round(len(cuts) / max(0.5, dur), 3)
        shots = measure.get("shots") or []
        if shots:
            lens = sorted(x.get("dur_s", x["t1"] - x["t0"]) for x in shots)
            s["shot_median_s"] = round(lens[len(lens) // 2], 3)
        fs = measure.get("faces_summary") or {}
        if fs.get("ran"):
            s["face_share"] = fs.get("share") or 0.0
            bm = fs.get("box_median")
            s["face_size"] = round(bm[2] * bm[3], 4) if isinstance(bm, list) and len(bm) == 4 else (
                bm if isinstance(bm, (int, float)) else 0.0)
        t = measure.get("text") or {}
        boxes = t.get("boxes") or []
        frames = {round(b.get("t", 0), 1) for b in boxes}
        s["text_frames_per_s"] = round(len(frames) / max(0.5, dur), 3)
        s["text_boxes_per_s"] = round(len(boxes) / max(0.5, dur), 3)
        s["on_twos"] = bool((measure.get("cadence") or {}).get("on_twos"))
    if motion:
        s["elements_per_s"] = round(len(motion.get("elements") or []) / max(0.5, dur), 3)
        s["camera_moves_per_s"] = round(len(motion.get("camera_moves") or []) / max(0.5, dur), 3)
        s["nonrigid_share"] = round(((motion.get("nonrigid_regions") or {}).get("time_s") or 0) / max(0.5, dur), 3)
    if listen:
        s["speech_share"] = ((listen.get("speech") or {}).get("share")) or 0.0
        s["speakers"] = ((listen.get("speakers") or {}).get("n_main")) or 0
        cl = listen.get("classes") or {}
        s["music_share"] = round((cl.get("music") or 0) + (cl.get("speech+music") or 0), 3)
    return s


# one line per kind: the rule score from the signals (0..1). g = signals (missing ones count as 0).
RULES = {
    "talking_head": lambda g: ramp(g.get("face_share"), 0.4, 0.8) * ramp(g.get("face_size"), 0.02, 0.08)
    * (0.5 + 0.5 * ramp(g.get("speech_share"), 0.2, 0.6)) * (1 - 0.6 * ramp(g.get("text_frames_per_s"), 0.3, 1.5)),
    "talking_head_graphics": lambda g: ramp(g.get("face_share"), 0.25, 0.6)
    * (0.5 + 0.5 * ramp(g.get("speech_share"), 0.2, 0.6))
    * max(ramp(g.get("text_frames_per_s"), 0.3, 1.2), ramp(g.get("elements_per_s"), 0.1, 0.5),
          ramp(g.get("flat_share"), 0.05, 0.25)),
    "motion_graphics": lambda g: (1 - ramp(g.get("face_share"), 0.1, 0.4)) * ramp(g.get("flat_share"), 0.2, 0.55)
    * (1 - ramp(g.get("grain"), 0.6, 1.5)) * max(ramp(g.get("elements_per_s"), 0.05, 0.4), ramp(g.get("change"), 0.01, 0.05))
    * (1 - 0.6 * ramp(g.get("rect_edges"), 0.05, 0.15)),
    "kinetic_type": lambda g: (1 - ramp(g.get("face_share"), 0.05, 0.3)) * ramp(g.get("flat_share"), 0.4, 0.75)
    * ramp(g.get("text_frames_per_s"), 0.5, 1.5) * (1 - ramp(g.get("colours"), 120, 400)),
    "screen_recording": lambda g: ramp(g.get("brightness"), 0.55, 0.85) * ramp(g.get("rect_edges"), 0.03, 0.12)
    * ramp(g.get("flat_share"), 0.3, 0.6) * (1 - ramp(g.get("grain"), 0.5, 1.2)),
    "slideshow": lambda g: ramp(g.get("still_share"), 0.3, 0.8) * (1 - ramp(g.get("flat_share"), 0.3, 0.6))
    * (1 - ramp(g.get("face_share"), 0.3, 0.7)) * (0.6 + 0.4 * ramp(g.get("shot_median_s"), 1.0, 2.5)),
    "live_action": lambda g: ramp(g.get("grain"), 0.4, 1.0) * (1 - ramp(g.get("flat_share"), 0.15, 0.4))
    * (1 - 0.5 * ramp(g.get("text_frames_per_s"), 0.5, 1.5)) * (1 - 0.5 * ramp(g.get("cuts_per_s"), 0.8, 1.6)),
    "montage": lambda g: ramp(g.get("cuts_per_s"), 0.4, 1.0) * (1 - ramp(g.get("flat_share"), 0.2, 0.5))
    * (0.5 + 0.5 * ramp(g.get("music_share"), 0.2, 0.6)) * (1 - 0.7 * ramp(g.get("speech_share"), 0.3, 0.6)),
    "podcast": lambda g: ramp(g.get("speakers"), 1.5, 2.0) * ramp(g.get("speech_share"), 0.4, 0.7)
    * ramp(g.get("face_share"), 0.3, 0.7),
    "product_brand": lambda g: (1 - ramp(g.get("face_share"), 0.3, 0.6)) * (1 - ramp(g.get("speech_share"), 0.3, 0.6))
    * ramp(g.get("music_share"), 0.3, 0.7) * (1 - ramp(g.get("flat_share"), 0.3, 0.6)) * 0.8,
    "animation_2d": lambda g: ramp(g.get("flat_share"), 0.3, 0.6) * (1 - ramp(g.get("grain"), 0.4, 1.0))
    * max(ramp(g.get("held_share"), 0.1, 0.4), float(bool(g.get("on_twos")))) * (1 - ramp(g.get("text_frames_per_s"), 0.5, 1.5)),
    "animation_3d": lambda g: (1 - ramp(g.get("grain"), 0.3, 0.8)) * (1 - ramp(g.get("flat_share"), 0.2, 0.45))
    * ramp(g.get("colours"), 200, 600) * (1 - ramp(g.get("face_share"), 0.2, 0.5)) * 0.7,
    "ai_generated": lambda g: (1 - ramp(g.get("grain"), 0.3, 0.8)) * (1 - ramp(g.get("flat_share"), 0.2, 0.45))
    * ramp(g.get("colours"), 200, 600) * 0.6,
}


def rule_scores(sig):
    return {k: round(float(clamp(RULES[k](sig))), 4) for k in KINDS}


# ------------------------------------------------------------------ zero-shot

def labels_path():
    return HERE.parent / "assets" / "video-kind-labels.json"


def siglip_dir():
    return store.home() / "models" / "siglip2"


def image_embeds(frames):
    import cv2
    import numpy as np
    import gpu
    p = siglip_dir() / "vision_model_quantized.onnx"
    sess, _prov = gpu.session(p, prefer_gpu=False)
    x = np.stack([cv2.resize(f, (224, 224), interpolation=cv2.INTER_LINEAR) for f in frames]).astype(np.float32)
    x = (x / 255.0 - 0.5) / 0.5
    x = x.transpose(0, 3, 1, 2)
    out = []
    for i in range(0, len(x), 8):
        res = sess.run(None, {"pixel_values": x[i:i + 8]})
        out.append(res[1])
    e = np.concatenate(out)
    return e / np.linalg.norm(e, axis=1, keepdims=True)


def zero_shot(frames):
    import numpy as np
    lab = store.read_json(labels_path(), None)
    if not lab or not (siglip_dir() / "vision_model_quantized.onnx").is_file():
        return None
    te = np.asarray([lab["embeds"][k] for k in KINDS], np.float32)
    te = te / np.linalg.norm(te, axis=1, keepdims=True)
    ie = image_embeds(frames)
    cos = (ie @ te.T).mean(axis=0)
    z = (cos - cos.max()) * SIG_TEMP
    p = np.exp(z) / np.exp(z).sum()
    return {k: round(float(v), 4) for k, v in zip(KINDS, p)}


def rebuild_labels():
    import numpy as np
    import onnxruntime as ort
    from tokenizers import Tokenizer
    d = siglip_dir()
    tok = Tokenizer.from_file(str(d / "tokenizer.json"))
    sess = ort.InferenceSession(str(d / "text_model_quantized.onnx"), providers=["CPUExecutionProvider"])
    embeds = {}
    for k in KINDS:
        ids = tok.encode("this is a photo of " + PROMPTS[k].lower()).ids[:64]
        ids = ids + [0] * (64 - len(ids))  # SigLIP pads to 64 with the pad id 0
        e = sess.run(None, {"input_ids": np.asarray([ids], np.int64)})[1][0]
        embeds[k] = [round(float(v), 6) for v in e / np.linalg.norm(e)]
    store.write_json(labels_path(), {"schema": "kind_labels/1", "model": "siglip2-base-patch16-224 (quantized)",
                                     "prompts": PROMPTS, "embeds": embeds})
    return labels_path()


# ------------------------------------------------------------------ the read

def combine(rules, zs):
    if not zs:
        return dict(rules)
    return {k: round(W_RULES * rules[k] + W_MODEL * zs[k], 4) for k in KINDS}


def decide(scores):
    order = sorted(scores, key=lambda k: -scores[k])
    a, b = order[0], order[1]
    mixed = scores[a] - scores[b] < MIXED_MARGIN
    return a, b, mixed


def profile(kind):
    prof = store.read_json(HERE.parent / "assets" / "analysis-profiles.json", None) or {}
    return (prof.get("kinds") or {}).get(kind)


def shot_spans(measure, n, fps):
    import numpy as np
    cuts = sorted(c["t"] for c in (measure or {}).get("cuts") or [] if c.get("kind") != "jump")
    edges = [0.0] + [c for c in cuts if 0 < c < n / fps] + [n / fps]
    return [(a, b) for a, b in zip(edges, edges[1:]) if b - a >= 0.3] or [(0.0, n / fps)]


def run(video, measure=None, motion=None, listen=None, use_model=True):
    import numpy as np
    rgb, fps = decode_rgb(video)
    n = len(rgb)
    if n < 2:
        raise ValueError("the video has fewer than 2 frames")
    dur = n / fps
    spans = shot_spans(measure, n, fps)
    if measure is None:
        import measure_video as mv
        cuts = [c for c in mv.detect_cuts(rgb.mean(axis=3).astype(np.uint8), fps) if c["kind"] != "jump"]
        spans = shot_spans({"cuts": cuts}, n, fps)
        measure_lite = {"cuts": cuts, "shots": [{"t0": a, "t1": b, "dur_s": b - a} for a, b in spans]}
    else:
        measure_lite = measure
    shots, picks, fsig_all = [], [], []
    for a, b in spans:
        f0, f1 = int(a * fps), max(int(a * fps) + 1, min(n, int(b * fps)))
        fsig = frame_signals(rgb[f0:f1])
        fsig_all.append((f1 - f0, fsig))
        idx = np.linspace(f0, f1 - 1, 3).astype(int)
        picks.append(idx)
        shots.append({"t0": round(a, 3), "t1": round(b, 3), "signals": fsig})
    sig = {}
    for k in fsig_all[0][1]:
        vals = [s[k] for _, s in fsig_all]
        wts = [w for w, _ in fsig_all]
        sig[k] = round(float(np.average([float(v) for v in vals], weights=wts)), 4)
    sig.update(doc_signals(measure_lite, motion, listen, dur))
    na = {}
    zs = None
    if use_model:
        try:
            frames = rgb[np.unique(np.concatenate(picks))]
            zs = zero_shot(frames)
            if zs is None:
                na["zero_shot"] = "model missing: fetch_model.py siglip2 --yes"
        except Exception as e:  # the second opinion only: never fatal
            na["zero_shot"] = f"failed: {str(e)[:120]}"
    else:
        na["zero_shot"] = "skipped (--no-model)"
    for k, why in (("face_share", "no measure.json faces (run measure_video.py)"),
                   ("speech_share", "no listen.json (run listen.py)"),
                   ("elements_per_s", "no motion.json (run track_motion.py)")):
        if k not in sig:
            na[k] = why
    rules = rule_scores(sig)
    scores = combine(rules, zs)
    kind, second, mixed = decide(scores)
    for sh, idx in zip(shots, picks):
        g = dict(sig, **sh["signals"])
        r = rule_scores(g)
        sz = None
        if zs is not None:
            try:
                sz = zero_shot(rgb[idx])
            except Exception:
                sz = None
        sc = combine(r, sz)
        sh["kind"] = max(sc, key=sc.get)
        sh["top3"] = [[k, sc[k]] for k in sorted(sc, key=lambda k: -sc[k])[:3]]
    return {"schema": SCHEMA, "kind": kind, "confidence": scores[kind], "second": second, "mixed": mixed,
            "scores": dict(sorted(scores.items(), key=lambda kv: -kv[1])), "rules": rules, "zero_shot": zs,
            "signals": sig, "shots": shots, "profile": profile(kind) and {"kind": kind, **profile(kind)},
            "not_applicable": na}


def bench_score(acc, truth, doc, rd):
    vk = truth.get("video_kind")
    if not doc or not vk:
        return
    acc.ratio("video_kind.kind_acc", int(doc["kind"] == vk), 1)
    acc.ratio("video_kind.top2_acc", int(vk in (doc["kind"], doc["second"])), 1)


def main(argv=None):
    store.print_utf8()
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["profile"]:
        p = profile(argv[1]) if len(argv) > 1 else None
        if not p:
            print(f"error: no profile for {argv[1:] or '?'} (kinds: {', '.join(KINDS)})", file=sys.stderr)
            return 2
        print(json.dumps(p, ensure_ascii=False, indent=1))
        return 0
    if argv[:1] == ["labels"]:
        if "--rebuild" not in argv:
            print(json.dumps(PROMPTS, indent=1))
            return 0
        if not (siglip_dir() / "text_model_quantized.onnx").is_file():
            print("missing: fetch_model.py siglip2_text --yes", file=sys.stderr)
            return 3
        print(f"wrote {rebuild_labels()}")
        return 0
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--out", required=True)
    ap.add_argument("--measure")
    ap.add_argument("--motion")
    ap.add_argument("--listen")
    ap.add_argument("--no-model", action="store_true")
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
        doc = run(a.video, rd(a.measure), rd(a.motion), rd(a.listen), not a.no_model)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    store.write_json(a.out, doc)
    mixed = f" (mixed with {doc['second']})" if doc["mixed"] else ""
    print(f"wrote {a.out}: {doc['kind']}{mixed}, confidence {doc['confidence']}; "
          f"{len(doc['shots'])} shots; not applicable: {', '.join(doc['not_applicable']) or 'none'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
