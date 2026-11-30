#!/usr/bin/env python3
"""Voice and the rest (music + SFX + room) of a video as two stems, with Mel-Band RoFormer (vocals, ONNX), on the GPU
on the CPU by default (about 10 s per 8 s of audio). DirectML hung an 8 GB Radeon on this 464 MB graph (the
driver resets, the screen can flicker), so the GPU is tried only with STYLE_LAB_STEMS_GPU=1, and a GPU failure is
redone on the CPU (stems.json "note" says so).

    stems.py <video|audio> --out-dir <dir>/stems [--sound <dir>/sound.json]

Writes <out-dir>/voice.wav and <out-dir>/rest.wav (44.1 kHz stereo, 16-bit; rest = the mix minus the voice) and
stems.json (schema "stems/1": engine, provider, duration_s, files, voice_db, rest_db, rest_share). With --sound it
writes sound.json "stems" (the same fields). Then run beats.py and sfx_detect.py on rest.wav: speech no longer moves
the beats or hides the SFX. The model separates voice from everything else; music and SFX stay together in rest.

Contract of the export (exact): 44.1 kHz stereo, segments of 352,800 samples (8 s), STFT n 2048, hop 441, Hann 2048,
unnormalised, centred with reflect padding, input [1, 4, 1025, 801] = L re, L im, R re, R im; segments every 4 s with
a 0.8 s linear fade, the input reflected out at the ends (the training repo's demix()). The model is fetched with
`fetch_model.py mel_roformer --yes` (464 MB, MIT).

Exit codes: 0 ok, 2 bad input, 3 the model or onnxruntime is missing.
"""
import argparse
import os
import subprocess
import sys
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import store  # noqa: E402

SR, NFFT, HOP = 44100, 2048, 441
CHUNK = 352800
STEP = CHUNK // 2
FADE = CHUNK // 10
MODEL_FILE = "mel-roformer.fp16.onnx"


def model_path():
    return store.path("models", MODEL_FILE)


def load_stereo(path):
    import numpy as np
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "2", "-ar", str(SR), "-f", "f32le",
                        "-"], stdin=subprocess.DEVNULL, capture_output=True)
    if r.returncode:
        raise ValueError("ffmpeg could not read the audio")
    a = np.frombuffer(r.stdout, dtype=np.float32)
    return a[: a.size // 2 * 2].reshape(-1, 2).T.copy()


def _win():
    import numpy as np
    return (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(NFFT) / NFFT)).astype(np.float32)


def stft(x):
    """x [samples] -> complex [1025, frames], centred, reflect padded."""
    import numpy as np
    xp = np.pad(x, (NFFT // 2, NFFT // 2), mode="reflect")
    n = 1 + (xp.size - NFFT) // HOP
    idx = np.arange(NFFT)[None, :] + HOP * np.arange(n)[:, None]
    return np.fft.rfft(xp[idx] * _win(), axis=1).T


def istft(spec, length):
    import numpy as np
    w = _win()
    frames = np.fft.irfft(spec.T, n=NFFT, axis=1) * w
    n = frames.shape[0]
    total = NFFT + HOP * (n - 1)
    out, norm = np.zeros(total), np.zeros(total)
    for k in range(n):
        out[k * HOP:k * HOP + NFFT] += frames[k]
        norm[k * HOP:k * HOP + NFFT] += w * w
    out = out / np.where(norm > 1e-8, norm, 1.0)
    return out[NFFT // 2:NFFT // 2 + length].astype(np.float32)


def separate_chunk(part, sess, name):
    """part [2, CHUNK] -> voice [2, CHUNK]."""
    import numpy as np
    L, R = stft(part[0]), stft(part[1])
    x = np.stack([L.real, L.imag, R.real, R.imag])[None].astype(np.float32)
    y = sess.run(None, {name: x})[0][0]
    return np.stack([istft(y[0] + 1j * y[1], CHUNK), istft(y[2] + 1j * y[3], CHUNK)])


def window_array():
    import numpy as np
    w = np.ones(CHUNK, np.float32)
    w[:FADE] = np.linspace(0, 1, FADE)
    w[-FADE:] = np.linspace(1, 0, FADE)
    return w


def demix(mix, sess):
    import numpy as np
    name = sess.get_inputs()[0].name
    border = CHUNK - STEP
    n0 = mix.shape[1]
    padded = n0 > 2 * border
    if padded:
        mix = np.pad(mix, ((0, 0), (border, border)), mode="reflect")
    n = mix.shape[1]
    res, cnt = np.zeros_like(mix), np.zeros(n, np.float32)
    wa = window_array()
    i = 0
    while i < n:
        part = mix[:, i:i + CHUNK]
        length = part.shape[1]
        if length < CHUNK:
            mode = "reflect" if length > CHUNK // 2 + 1 else "constant"
            part = np.pad(part, ((0, 0), (0, CHUNK - length)), mode=mode)
        y = separate_chunk(part, sess, name)
        w = wa.copy()
        if i == 0:
            w[:FADE] = 1
        elif i + CHUNK >= n:
            w[-FADE:] = 1
        res[:, i:i + length] += y[:, :length] * w[:length]
        cnt[i:i + length] += w[:length]
        i += STEP
    out = np.nan_to_num(res / np.where(cnt > 0, cnt, 1.0))
    return out[:, border:-border] if padded else out


def write_wav(path, x):
    import numpy as np
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = (np.clip(x.T, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())


def _db(x):
    import numpy as np
    r = float(np.sqrt(np.mean(np.square(x)))) if x.size else 0.0
    return round(20 * np.log10(r), 2) if r > 1e-9 else None


def run(path, out_dir):
    import numpy as np
    import gpu
    mix = load_stereo(path)
    if mix.shape[1] < SR // 2:
        raise ValueError("under half a second of audio")
    sess, provider = gpu.session(model_path(), prefer_gpu=bool(os.environ.get("STYLE_LAB_STEMS_GPU")))
    note = None
    try:
        voice = demix(mix, sess)
    except Exception as e:  # DirectML can hang on this big graph (device hung / removed): redo it on the CPU
        if provider != gpu.GPU_PROVIDER:
            raise
        note = f"GPU failed ({str(e).splitlines()[0][:120]}), ran on the CPU"
        sess, provider = gpu.session(model_path(), prefer_gpu=False)
        voice = demix(mix, sess)
    rest = mix - voice
    out_dir = Path(out_dir)
    write_wav(out_dir / "voice.wav", voice)
    write_wav(out_dir / "rest.wav", rest)
    e_v, e_r = float(np.sum(voice ** 2)), float(np.sum(rest ** 2))
    return {"schema": "stems/1", "engine": "mel_roformer", "provider": provider,
            "duration_s": round(mix.shape[1] / SR, 3),
            "files": {"voice": str(out_dir / "voice.wav"), "rest": str(out_dir / "rest.wav")},
            "voice_db": _db(voice), "rest_db": _db(rest),
            "rest_share": round(e_r / (e_v + e_r), 4) if e_v + e_r > 0 else None, "note": note}


def main(argv=None):
    store.print_utf8()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("audio")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--sound")
    raw = sys.argv[1:] if argv is None else argv
    a = ap.parse_args(raw)
    if not model_path().is_file():
        print("missing: the Mel-RoFormer model: fetch_model.py mel_roformer --yes (464 MB, MIT; after a yes). "
              "Without it, sound_events.py --allow-download separates with demucs.", file=sys.stderr)
        return 3
    if os.environ.get("STYLE_LAB_STEMS_GPU"):
        import gpu
        rc = gpu.reexec(__file__, raw)
        if rc is not None:
            return rc
    if not Path(a.audio).is_file():
        print(f"error: no such file: {a.audio}", file=sys.stderr)
        return 2
    try:
        doc = run(a.audio, a.out_dir)
    except ImportError as e:
        print(f"missing: {e.name or e} (onnxruntime or numpy)", file=sys.stderr)
        return 3
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    store.write_json(Path(a.out_dir) / "stems.json", doc)
    if a.sound:
        store.update_json(Path(a.sound), {}, lambda s: s.update(stems={k: v for k, v in doc.items() if k != "schema"}))
    print(f"wrote {a.out_dir}: voice {doc['voice_db']} dB, rest {doc['rest_db']} dB "
          f"(rest share {doc['rest_share']}, {doc['provider']})")
    return 0


if __name__ == "__main__":
    sys.exit(store.exit_on_lock_timeout(main))
