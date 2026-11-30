#!/usr/bin/env python3
"""Open-vocabulary labels for the SFX of a video with CLAP (audio-text embeddings, LAION htsat-unfused, ONNX): each
SFX onset gets the nearest of a list of sound names (whoosh, impact hit, riser, click, pop, ding ...) and the next two.

    sfx_detect.py <video|audio> --sound <dir>/sound.json [--labels "whoosh,riser,..."] [--window 0.9] [--out sfx.json]

The onsets are sound.json "sfx" (sound_events.py found them and guessed a class from rules); this tool names each one
by listening with a trained model. Feed it stems/rest.wav (stems.py) when it exists: without the voice the SFX are
clean. Writes sound.json "sfx_clap" [{t, label, p, top3: [{label, p}], cosine}] (one per sound.json sfx, same order)
and "sfx_clap_labels"; the rule-based class_guess stays as it was. fingerprint.py uses the CLAP label for an
event's class when its p is at least 0.35.

How: a window from 50 ms before the onset to --window s after it, at 48 kHz mono, repeated to 10 s as CLAP's
feature extractor does ("repeatpad"), log-mel (64 Slaney bands, 50-14000 Hz, n_fft 1024, hop 480, power dB) -> the
audio encoder; each label as "the sound of a <label>" -> the text encoder; cosine similarity of the normalised
embeddings, softmax at temperature 33 over the labels (p). Runs on the CPU (the quantized encoders are small).
Needs numpy, onnxruntime, tokenizers and the model (`fetch_model.py clap --yes`, 163 MB, Apache-2.0).

Exit codes: 0 ok, 2 bad input, 3 the model or a package is missing.
"""
import argparse
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import store  # noqa: E402

SR, NFFT, HOP, MELS, FMIN, FMAX = 48000, 1024, 480, 64, 50.0, 14000.0
MAX_SAMPLES = 480000
TEMPERATURE = 33.0
LABELS = ["whoosh", "swoosh", "impact hit", "boom", "riser", "downlifter", "click", "mouse click", "pop",
          "bubble pop", "ding", "chime", "bell", "camera shutter", "keyboard typing", "glitch", "cash register",
          "notification", "record scratch", "applause", "laughter", "drum roll", "bass drop", "reverse cymbal",
          "sub drop", "heartbeat", "paper rustle", "glass clink", "beep", "swipe", "zap", "punch", "snap",
          "string pluck", "piano note"]
USE_P = 0.35


def model_dir():
    return store.path("models", "clap")


def _hz_to_mel(f):
    import numpy as np
    f = np.asarray(f, float)
    lin = f / (200.0 / 3)
    log = 15.0 + np.log(np.maximum(f, 1e-10) / 1000.0) / (np.log(6.4) / 27.0)
    return np.where(f >= 1000.0, log, lin)


def _mel_to_hz(m):
    import numpy as np
    m = np.asarray(m, float)
    lin = m * (200.0 / 3)
    log = 1000.0 * np.exp((np.log(6.4) / 27.0) * (m - 15.0))
    return np.where(m >= 15.0, log, lin)


def mel_filters():
    """Slaney mel filterbank [n_fft/2+1, 64] with Slaney area normalisation."""
    import numpy as np
    freqs = np.linspace(0, SR / 2, NFFT // 2 + 1)
    mpts = np.linspace(_hz_to_mel(FMIN), _hz_to_mel(FMAX), MELS + 2)
    hz = _mel_to_hz(mpts)
    fb = np.zeros((NFFT // 2 + 1, MELS))
    for i in range(MELS):
        lo, c, hi = hz[i], hz[i + 1], hz[i + 2]
        up = (freqs - lo) / (c - lo)
        down = (hi - freqs) / (hi - c)
        fb[:, i] = np.maximum(0, np.minimum(up, down)) * (2.0 / (hi - lo))
    return fb.astype(np.float32)


def features(x, fb):
    """[1, 1, 1001, 64] log-mel of one window, repeated to 10 s then zero padded."""
    import numpy as np
    x = np.asarray(x, np.float32)
    if x.size == 0:
        x = np.zeros(1, np.float32)
    if x.size < MAX_SAMPLES:
        x = np.tile(x, MAX_SAMPLES // x.size)
        x = np.pad(x, (0, MAX_SAMPLES - x.size))
    else:
        x = x[:MAX_SAMPLES]
    xp = np.pad(x, (NFFT // 2, NFFT // 2), mode="reflect")
    n = 1 + (xp.size - NFFT) // HOP
    win = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(NFFT) / NFFT)).astype(np.float32)
    idx = np.arange(NFFT)[None, :] + HOP * np.arange(n)[:, None]
    power = np.abs(np.fft.rfft(xp[idx] * win, axis=1)) ** 2
    mel = power.astype(np.float32) @ fb
    db = 10.0 * np.log10(np.maximum(mel, 1e-10))
    return db.astype(np.float32)[None, None]


def load_mono(path):
    import numpy as np
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "2", "-ar", str(SR), "-f", "f32le",
                        "-"], stdin=subprocess.DEVNULL, capture_output=True)
    if r.returncode:
        raise ValueError("ffmpeg could not read the audio")
    a = np.frombuffer(r.stdout, dtype=np.float32)
    return a[: a.size // 2 * 2].reshape(-1, 2).mean(axis=1)


def _norm(v):
    import numpy as np
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


class Clap:
    def __init__(self, d=None):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        d = Path(d or model_dir())
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        self.audio = ort.InferenceSession(str(d / "audio_model_quantized.onnx"), opts,
                                          providers=["CPUExecutionProvider"])
        self.text = ort.InferenceSession(str(d / "text_model_quantized.onnx"), opts,
                                         providers=["CPUExecutionProvider"])
        self.tok = Tokenizer.from_file(str(d / "tokenizer.json"))
        self.fb = mel_filters()

    def text_embeds(self, labels):
        import numpy as np
        enc = [self.tok.encode(f"the sound of a {lb}").ids for lb in labels]
        n = max(len(e) for e in enc)
        ids = np.ones((len(enc), n), np.int64)  # RoBERTa pad id is 1
        mask = np.zeros((len(enc), n), np.int64)
        for i, e in enumerate(enc):
            ids[i, :len(e)] = e
            mask[i, :len(e)] = 1
        names = [i.name for i in self.text.get_inputs()]
        feed = {"input_ids": ids}
        if "attention_mask" in names:
            feed["attention_mask"] = mask
        return _norm(self.text.run(None, feed)[0])

    def audio_embed(self, x):
        return _norm(self.audio.run(None, {self.audio.get_inputs()[0].name: features(x, self.fb)})[0])[0]


def label(clap, y, times, labels, window=0.9):
    import numpy as np
    te = clap.text_embeds(labels)
    out = []
    for t in times:
        a, b = max(0, int((t - 0.05) * SR)), min(len(y), int((t + window) * SR))
        cos = te @ clap.audio_embed(y[a:b])
        z = (cos - cos.max()) * TEMPERATURE
        p = np.exp(z) / np.exp(z).sum()
        order = np.argsort(-p)
        out.append({"t": round(float(t), 4), "label": labels[order[0]], "p": round(float(p[order[0]]), 3),
                    "cosine": round(float(cos[order[0]]), 4),
                    "top3": [{"label": labels[k], "p": round(float(p[k]), 3)} for k in order[:3]]})
    return out


def main(argv=None):
    store.print_utf8()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("audio")
    ap.add_argument("--sound", required=True, help="sound.json with the sfx onsets; receives sfx_clap")
    ap.add_argument("--labels", help="comma list of sound names (default: a list of common edit SFX)")
    ap.add_argument("--window", type=float, default=0.9)
    ap.add_argument("--out", help="also write the labels to this JSON file")
    a = ap.parse_args(argv)
    gone = [m for m in ("numpy", "onnxruntime", "tokenizers") if importlib.util.find_spec(m) is None]
    if gone:
        print(f"missing: {', '.join(gone)} (pip install {' '.join(gone)})", file=sys.stderr)
        return 3
    d = model_dir()
    need = ("audio_model_quantized.onnx", "text_model_quantized.onnx", "tokenizer.json")
    if not all((d / f).is_file() for f in need):
        print("missing: the CLAP model: fetch_model.py clap --yes (163 MB, Apache-2.0; after a yes)", file=sys.stderr)
        return 3
    if not Path(a.audio).is_file():
        print(f"error: no such file: {a.audio}", file=sys.stderr)
        return 2
    snd = store.read_json(Path(a.sound), None)
    if not isinstance(snd, dict):
        print(f"error: {a.sound} is missing or not an object (run sound_events.py first)", file=sys.stderr)
        return 2
    times = [float(s["t"]) for s in snd.get("sfx") or [] if isinstance(s, dict) and isinstance(s.get("t"),
                                                                                              (int, float))]
    labels = [x.strip() for x in a.labels.split(",") if x.strip()] if a.labels else LABELS
    if len(labels) < 2:
        print("error: give at least two labels", file=sys.stderr)
        return 2
    try:
        y = load_mono(a.audio)
        got = label(Clap(), y, times, labels, a.window) if times else []
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    store.update_json(Path(a.sound), {}, lambda s: s.update(sfx_clap=got, sfx_clap_labels=labels))
    if a.out:
        store.write_json(a.out, {"schema": "sfx_clap/1", "labels": labels, "sfx": got})
    counts = {}
    for g in got:
        if g["p"] >= USE_P:
            counts[g["label"]] = counts.get(g["label"], 0) + 1
    top = ", ".join(f"{k} x{v}" for k, v in sorted(counts.items(), key=lambda kv: -kv[1])[:6]) or "none sure"
    print(f"labelled {len(got)} SFX in {a.sound}: {top}")
    return 0


if __name__ == "__main__":
    sys.exit(store.exit_on_lock_timeout(main))
