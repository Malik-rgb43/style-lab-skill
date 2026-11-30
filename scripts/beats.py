#!/usr/bin/env python3
"""Beats and downbeats of a video's music with Beat This! (a trained beat tracker; final0 checkpoint, ONNX), on the
GPU through DirectML when the gpu venv exists, else on the CPU.

    beats.py <video|audio> --out <dir>/beats.json [--sound <dir>/sound.json]

Feed it the music: a reference's stems/rest.wav (stems.py) when it exists, since speech over the music moves beats.
Writes beats.json (schema "beats/1"): {engine, provider, bpm, beats [s], downbeats [s], meter (beats per bar, the
median), beat_interval_s {median, p10, p90}, n_beats}. With --sound it also writes sound.json "beats_model" (the same
fields); sound_events.py's own tempo stays as it was.

Feature contract (from the export's config.json, exact): 22050 Hz, channels averaged (not ffmpeg's -ac 1, which is
louder by sqrt 2), STFT n_fft 1024, hop 441 (50 frames a second), periodic Hann, centred with reflect padding,
magnitude / sqrt(1024), the shipped mel filterbank, log1p(1000 x). Windows of 1500 frames with 6-frame borders,
the last window moved back to end at the piece's end, overlaps keep the first window (the reference split_piece /
aggregate_prediction). Peaks: logit above 0 and the maximum of a 7-frame neighbourhood; neighbours merged; each
downbeat snapped to the nearest beat.
The model is fetched with `fetch_model.py beat_this --yes` (191 MB, MIT).

Exit codes: 0 ok (no music = no beats, still 0), 2 bad input, 3 the model or onnxruntime is missing.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import store  # noqa: E402

SR, NFFT, HOP, MELS, FPS = 22050, 1024, 441, 128, 50.0
CHUNK, BORDER, KERNEL = 1500, 6, 7


def model_dir():
    return store.path("models", "beat_this")


def load_audio(path):
    """Mono float32 at 22050 Hz, channels averaged."""
    import numpy as np
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "2", "-ar", str(SR), "-f", "f32le",
                        "-"], stdin=subprocess.DEVNULL, capture_output=True)
    if r.returncode:
        raise ValueError("ffmpeg could not read the audio")
    a = np.frombuffer(r.stdout, dtype=np.float32)
    if a.size < 2:
        return np.zeros(0, np.float32)
    return a[: a.size // 2 * 2].reshape(-1, 2).mean(axis=1).astype(np.float32)


def log_mel(x, fb):
    import numpy as np
    pad = NFFT // 2
    if x.size < 2:
        return np.zeros((0, MELS), np.float32)
    xp = np.pad(x, (pad, pad), mode="reflect") if x.size > pad else np.pad(x, (pad, pad))
    n = 1 + (xp.size - NFFT) // HOP
    win = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(NFFT) / NFFT)).astype(np.float32)  # periodic Hann
    idx = np.arange(NFFT)[None, :] + HOP * np.arange(n)[:, None]
    mag = np.abs(np.fft.rfft(xp[idx] * win, axis=1)) / np.sqrt(NFFT)
    return np.log1p(1000.0 * (mag.astype(np.float32) @ fb)).astype(np.float32)


def split_piece(spect):
    import numpy as np
    n = len(spect)
    starts = list(range(-BORDER, n - BORDER, CHUNK - 2 * BORDER))
    if n > CHUNK - 2 * BORDER:
        starts[-1] = n - (CHUNK - BORDER)
    chunks = []
    for s in starts:
        part = spect[max(s, 0):min(s + CHUNK, n)]
        left = max(0, -s)
        c = np.zeros((CHUNK, spect.shape[1]), np.float32)
        c[left:left + len(part)] = part
        chunks.append(c)
    return chunks, starts


def aggregate(preds, starts, n):
    """keep_first: earlier windows win where windows overlap."""
    import numpy as np
    out = np.full(n, -1000.0, np.float32)
    for s, p in reversed(list(zip(starts, preds))):
        a, b = s + BORDER, s + CHUNK - BORDER
        lo, hi = max(a, 0), min(b, n)
        if hi > lo:
            out[lo:hi] = p[lo - s:hi - s]
    return out


def peaks(logits):
    import numpy as np
    n = len(logits)
    if n == 0:
        return []
    half = KERNEL // 2
    padded = np.pad(logits, half, constant_values=-np.inf)
    mx = np.max(np.stack([padded[k:k + n] for k in range(KERNEL)]), axis=0)
    idx = np.where((logits == mx) & (logits > 0))[0]
    groups, cur = [], []
    for i in idx:
        if cur and i - cur[-1] > 1:
            groups.append(cur)
            cur = []
        cur.append(int(i))
    if cur:
        groups.append(cur)
    return [round(sum(g) / len(g) / FPS, 3) for g in groups]


def snap(downs, beats):
    out = []
    for d in downs:
        if beats:
            b = min(beats, key=lambda x: abs(x - d))
            if b not in out:
                out.append(b)
    return out


def _stat(v):
    import numpy as np
    if not v:
        return {"median": None, "p10": None, "p90": None}
    a = np.asarray(v, float)
    return {"median": round(float(np.median(a)), 4), "p10": round(float(np.percentile(a, 10)), 4),
            "p90": round(float(np.percentile(a, 90)), 4)}


def summary(beats, downs):
    import numpy as np
    iv = list(np.diff(beats)) if len(beats) > 1 else []
    med = _stat(iv)["median"]
    meter = None
    if len(downs) > 1:
        counts = [sum(1 for b in beats if a <= b < z) for a, z in zip(downs, downs[1:])]
        meter = int(np.median(counts)) if counts else None
        meter = meter if meter and meter >= 2 else None  # a downbeat on (almost) every beat is no bar
    return {"bpm": round(60.0 / med, 2) if med else None, "beats": beats, "downbeats": downs, "meter": meter,
            "beat_interval_s": _stat(iv), "n_beats": len(beats)}


def run(path):
    import numpy as np
    import gpu
    d = model_dir()
    fb = np.fromfile(d / "mel-filterbank.bin", dtype=np.float32).reshape(513, MELS)
    sess, provider = gpu.session(d / "beat_this.onnx")
    spect = log_mel(load_audio(path), fb)
    n = len(spect)
    if n < 2 * KERNEL:
        return dict(summary([], []), engine="beat_this", provider=provider, schema="beats/1")
    chunks, starts = split_piece(spect)
    name = sess.get_inputs()[0].name
    bl, dl = [], []
    for c in chunks:
        b, dn = sess.run(None, {name: c[None]})
        bl.append(b[0])
        dl.append(dn[0])
    beats = peaks(aggregate(bl, starts, n))
    downs = snap(peaks(aggregate(dl, starts, n)), beats)
    return dict(summary(beats, downs), engine="beat_this", provider=provider, schema="beats/1")


def main(argv=None):
    store.print_utf8()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("audio")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sound")
    raw = sys.argv[1:] if argv is None else argv
    a = ap.parse_args(raw)
    d = model_dir()
    if not all((d / f).is_file() for f in ("beat_this.onnx", "mel-filterbank.bin")):
        print("missing: the Beat This! model: fetch_model.py beat_this --yes (191 MB, MIT; after a yes). "
              "Without it sound.json keeps sound_events.py's tempo.", file=sys.stderr)
        return 3
    import gpu
    rc = gpu.reexec(__file__, raw)
    if rc is not None:
        return rc
    if not Path(a.audio).is_file():
        print(f"error: no such file: {a.audio}", file=sys.stderr)
        return 2
    try:
        doc = run(a.audio)
    except ImportError as e:
        print(f"missing: {e.name or e} (onnxruntime or numpy)", file=sys.stderr)
        return 3
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    store.write_json(a.out, doc)
    if a.sound:
        store.update_json(Path(a.sound), {}, lambda s: s.update(beats_model={k: v for k, v in doc.items()
                                                                              if k != "schema"}))
    print(f"wrote {a.out}: {doc['n_beats']} beats, {len(doc['downbeats'])} downbeats, bpm {doc['bpm']}, "
          f"meter {doc['meter']} ({doc['provider']})")
    return 0


if __name__ == "__main__":
    sys.exit(store.exit_on_lock_timeout(main))
