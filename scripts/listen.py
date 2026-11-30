#!/usr/bin/env python3
"""The hearing layer: what the voice does word by word, who speaks when, how clean the voice is, and what kind of
sound plays at every moment (speech, music, SFX, ambience, silence), with the music's character in words.

    listen.py <video|audio> --out <dir>/listen.json [--voice stems/voice.wav] [--rest stems/rest.wav]
              [--words words.json] [--no-speakers] [--no-music]

Feed it the stems of stems.py when they exist: the voice stem for the voice, the rest stem for music and SFX.
Without them the mix is used for both and listen.json "stems" says so.

What it writes (schema "listen/1"); a part that cannot apply writes `not_applicable` with the reason, never empty
or invented numbers (no speech = no words, no pitch; no music = no genre):
  speech      spans of speech from Silero VAD (no transcript needed), share of the video that is speech
  speakers    who speaks when (sherpa-onnx diarization: pyannote segmentation 3.0 + a CAM++ voice embedding),
              number of speakers, turns, overlapped seconds
  pitch       the voice's pitch line (librosa pYIN, 10 ms) summarised: median Hz, range in semitones (p10-p90)
  words       with words.json: per word the pitch against the speaker's own median (semitones), the level against
              the median (dB), lengthening (duration per letter against the median), the pause before it, and
              `emphasis` (true for a stressed word) with its score; `power` words of the content read are not
              needed: stress is heard, not guessed from the text
  sentences   words split at pauses of 0.35 s or more: pace (words per second), pitch range, pauses, the end
              contour (rise, fall, flat)
  quality     DNSMOS P.835 on the voice (1-5: signal, background, overall)
  processing  crest factor (compression), sibilance (de-essing) and the room's rt60, reusing sound_events.py
  timeline    every 0.5 s: the class (speech, music, sfx, ambience, silence) from CED audio tagging (527
              AudioSet classes) on 1 s windows, with the top labels and their probabilities
  music       when music plays: genre, mood and instruments by zero-shot (LAION CLAP trained on music and
              speech, labels with p), the energy curve every 0.5 s, builds and drops, the key (chroma against
              the Krumhansl profiles, with its correlation; under 0.6 the key is "unsure")

Everything runs on the CPU (the models are small). Models: `fetch_model.py silero_vad ced_mini diarization dnsmos
clap_music --yes`; each missing model leaves its part `not_applicable` with the fetch command.

Exit codes: 0 ok, 2 bad input, 3 numpy, librosa or onnxruntime missing.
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

SCHEMA = "listen/1"
SR = 16000
STEP_S = 0.5
WIN_S = 1.0
PAUSE_SENT_S = 0.35
EMPH_SCORE = 1.0
KEY_MIN_R = 0.6
GENRES = ["pop", "hip hop", "electronic dance", "rock", "cinematic orchestral", "lo-fi", "ambient", "jazz",
          "acoustic folk", "corporate upbeat", "trap", "r&b", "classical piano", "middle eastern"]
MOODS = ["energetic", "uplifting", "calm", "dark", "tense", "emotional", "playful", "epic", "inspiring", "sad"]
INSTRUMENTS = ["piano", "acoustic guitar", "electric guitar", "synthesizer", "drums", "bass", "strings", "brass",
               "vocals", "808 bass", "hand claps", "pads"]
SPEECH_IDX = range(0, 7)          # Speech, male / female / child speech, conversation, narration, babbling
VOICE_IDX = range(7, 72)          # the rest of the human voice and body sounds
MUSIC_IDX = range(137, 283)
AMBIENCE_IDX = set(range(283, 300)) | set(range(500, 527))  # natural sounds; silence, room, noise
DNSMOS_LEN = 144160
P_SIG = (-0.08397278, 1.22083953, 0.0052439)
P_BAK = (-0.13166888, 1.60915514, -0.39604546)
P_OVR = (-0.06766283, 1.11546468, 0.04602535)
KS_MAJOR = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]
KS_MINOR = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]
NOTES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


class BadInput(Exception):
    pass


def models_dir():
    return store.home() / "models"


def load_mono(path, sr=SR):
    import numpy as np
    r = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-vn", "-ac", "1", "-ar", str(sr),
                        "-f", "f32le", "-"], capture_output=True)
    if r.returncode != 0:
        raise BadInput("ffmpeg could not read the audio of " + str(path))
    return np.frombuffer(r.stdout, dtype=np.float32).copy()


def _r(x, n=3):
    return None if x is None or (isinstance(x, float) and not math.isfinite(x)) else round(float(x), n)


def words_of(doc):
    ws = (doc or {}).get("words") if isinstance(doc, dict) else doc if isinstance(doc, list) else []
    out = []
    for x in ws or []:
        if not isinstance(x, dict):
            continue
        s = x.get("start", x.get("s", x.get("t0")))
        e = x.get("end", x.get("e", x.get("t1")))
        if s is None and x.get("start_ms") is not None:
            s, e = x["start_ms"] / 1000.0, (x.get("end_ms") or x["start_ms"] + 250) / 1000.0
        txt = x.get("word") or x.get("w") or x.get("text")
        if s is not None and txt:
            out.append({"w": str(txt).strip(), "t0": float(s), "t1": float(e if e is not None else float(s) + 0.25)})
    return sorted(out, key=lambda w: w["t0"])


def _db(x):
    import numpy as np
    return 20 * np.log10(max(float(np.sqrt(np.mean(np.square(x)))) if len(x) else 0.0, 1e-9))


# ------------------------------------------------------------------ speech, speakers

def speech_spans(y, model):
    import sherpa_onnx
    cfg = sherpa_onnx.VadModelConfig()
    cfg.silero_vad.model = str(model)
    cfg.silero_vad.threshold = 0.5
    cfg.silero_vad.min_silence_duration = 0.12
    cfg.silero_vad.min_speech_duration = 0.08
    cfg.sample_rate = SR
    vad = sherpa_onnx.VoiceActivityDetector(cfg, buffer_size_in_seconds=len(y) / SR + 5)
    win = cfg.silero_vad.window_size
    for i in range(0, len(y), win):
        vad.accept_waveform(y[i:i + win])
    vad.flush()
    spans = []
    while not vad.empty():
        seg = vad.front
        spans.append([round(seg.start / SR, 3), round((seg.start + len(seg.samples)) / SR, 3)])
        vad.pop()
    return spans


def speakers(y, d):
    import sherpa_onnx
    cfg = sherpa_onnx.OfflineSpeakerDiarizationConfig(
        segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
            pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(model=str(d / "segmentation.onnx"))),
        embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(d / "embedding.onnx")),
        clustering=sherpa_onnx.FastClusteringConfig(num_clusters=-1, threshold=0.6),
        min_duration_on=0.3, min_duration_off=0.5)
    if not cfg.validate():
        raise RuntimeError("diarization config is not valid")
    sd = sherpa_onnx.OfflineSpeakerDiarization(cfg)
    res = sd.process(y).sort_by_start_time()
    turns = [{"t0": round(r.start, 3), "t1": round(r.end, 3), "speaker": int(r.speaker)} for r in res]
    overlap = 0.0
    for i, a in enumerate(turns):
        for b in turns[i + 1:]:
            if b["t0"] >= a["t1"]:
                break
            if b["speaker"] != a["speaker"]:
                overlap += min(a["t1"], b["t1"]) - b["t0"]
    by = {}
    for t in turns:
        by[t["speaker"]] = by.get(t["speaker"], 0.0) + t["t1"] - t["t0"]
    total = sum(by.values()) or 1.0
    return {"n": len(by), "n_main": sum(1 for v in by.values() if v / total >= 0.15 and v >= 1.0),
            "turns": turns, "overlap_s": _r(overlap, 2),
            "talk_s": {str(k): _r(v, 2) for k, v in sorted(by.items())}}


# ------------------------------------------------------------------ pitch and words

def pitch_line(y, spans=None):
    """(times, f0 Hz with NaN where unvoiced, rms dB) every 10 ms; pYIN runs inside the speech spans only."""
    import librosa
    import numpy as np
    hop = 160
    rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=hop)[0]
    n = len(rms)
    f0 = np.full(n, np.nan)
    for a, b in (spans or [(0.0, len(y) / SR)]):
        i0, i1 = max(0, int(a * SR / hop) - 2), min(n, int(b * SR / hop) + 2)
        seg = y[i0 * hop:i1 * hop + 1024]
        if len(seg) < 2048:
            continue
        f, v, _ = librosa.pyin(seg, fmin=65.0, fmax=500.0, sr=SR, frame_length=1024, hop_length=hop, center=True)
        m = min(len(f), i1 - i0)
        f0[i0:i0 + m] = np.where(v[:m], f[:m], np.nan)
    t = np.arange(n) * hop / SR
    return t, f0, 20 * np.log10(np.maximum(rms, 1e-6))


def st(a, b):
    return 12.0 * math.log2(a / b) if a and b and a > 0 and b > 0 else None


def word_prosody(words, t, f0, lvl):
    import numpy as np
    voiced = f0[np.isfinite(f0)]
    if len(voiced) < 10 or not words:
        return None, None
    med_f0 = float(np.median(voiced))
    med_lvl = float(np.median(lvl[np.isfinite(f0)]))
    per_letter = [max(0.02, w["t1"] - w["t0"]) / max(1, len(w["w"])) for w in words]
    med_pl = float(np.median(per_letter))
    out = []
    for i, w in enumerate(words):
        m = (t >= w["t0"]) & (t < w["t1"])
        fw = f0[m & np.isfinite(f0)]
        p = st(float(np.percentile(fw, 90)), med_f0) if len(fw) >= 3 else None
        if p is not None and abs(p) > 12:  # an octave error of the tracker, not a stressed word
            p = None
        lv = float(np.max(lvl[m])) - med_lvl if m.any() else None
        lengthen = per_letter[i] / med_pl
        pause = w["t0"] - words[i - 1]["t1"] if i else None
        score = 0.0
        score += max(0.0, (p or 0.0) / 2.5) * 0.45
        score += max(0.0, (lv or 0.0) / 4.0) * 0.35
        score += max(0.0, (lengthen - 1.0) / 0.6) * 0.2
        score += 0.25 if pause is not None and pause >= 0.25 else 0.0
        out.append({"w": w["w"], "t0": _r(w["t0"]), "t1": _r(w["t1"]), "pitch_st": _r(p, 2), "level_db": _r(lv, 2),
                    "lengthen": _r(lengthen, 2), "pause_before_s": _r(pause), "score": _r(score, 2),
                    "emphasis": bool(score >= EMPH_SCORE)})
    return out, {"median_hz": _r(med_f0, 1), "median_level_db": _r(med_lvl, 1)}


def sentences(words, t, f0):
    import numpy as np
    if not words:
        return []
    groups, cur = [], [words[0]]
    for a, b in zip(words, words[1:]):
        if b["t0"] - a["t1"] >= PAUSE_SENT_S or a["w"][-1:] in ".?!":
            groups.append(cur)
            cur = []
        cur.append(b)
    groups.append(cur)
    out = []
    for g in groups:
        t0, t1 = g[0]["t0"], g[-1]["t1"]
        m = (t >= t0) & (t < t1) & np.isfinite(f0)
        fs = f0[m]
        rng = st(float(np.percentile(fs, 90)), float(np.percentile(fs, 10))) if len(fs) >= 5 else None
        end = None
        tail = (t >= t0 + 0.7 * (t1 - t0)) & (t < t1) & np.isfinite(f0)
        if tail.sum() >= 5:
            slope = np.polyfit(t[tail], 12 * np.log2(f0[tail]), 1)[0]  # semitones per second
            end = "rise" if slope > 4 else "fall" if slope < -4 else "flat"
        pauses = [b["t0"] - a["t1"] for a, b in zip(g, g[1:]) if b["t0"] - a["t1"] > 0.08]
        out.append({"t0": _r(t0), "t1": _r(t1), "text": " ".join(w["w"] for w in g), "words": len(g),
                    "words_per_s": _r(len(g) / max(0.1, t1 - t0), 2), "pitch_range_st": _r(rng, 2),
                    "pauses": len(pauses), "end": end})
    return out


# ------------------------------------------------------------------ quality

def dnsmos(y, model):
    import numpy as np
    import onnxruntime as ort
    s = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
    x = y
    while len(x) < DNSMOS_LEN:
        x = np.concatenate([x, y])
    rows = []
    for a in range(0, max(1, len(x) - DNSMOS_LEN + 1), SR):
        seg = x[a:a + DNSMOS_LEN].astype(np.float32)[None]
        rows.append(s.run(None, {s.get_inputs()[0].name: seg})[0][0])
    raw = np.mean(np.asarray(rows), axis=0)
    pol = lambda c, v: c[0] * v * v + c[1] * v + c[2]  # noqa: E731
    return {"sig": _r(pol(P_SIG, raw[0]), 2), "bak": _r(pol(P_BAK, raw[1]), 2), "ovr": _r(pol(P_OVR, raw[2]), 2),
            "segments": len(rows)}


def processing(y, spans):
    import sound_events as se
    import numpy as np
    sel = np.concatenate([y[int(a * SR):int(b * SR)] for a, b in spans]) if spans else y
    out = {"crest_db": None, "de_ess_db": None, "rt60_s": None}
    try:
        out["crest_db"] = _r(se.crest_db(sel), 2)
        out["de_ess_db"] = _r(se.de_ess(sel, SR), 2)
        out["rt60_s"] = _r(se.rt60_estimate(y, SR, [(a, b) for a, b in spans]), 3)
    except Exception as e:  # a reuse that does not fit this audio: say so
        out["note"] = f"sound_events reuse failed: {str(e)[:100]}"
    return out


# ------------------------------------------------------------------ the sound timeline

AMBIENCE_WORDS = ("silence", "room", "public space", "outside", "reverberation", "echo", "noise", "static", "hum",
                  "wind", "rain", "crowd", "traffic", "hubbub", "babble", "rustl", "stream", "ocean", "waves")


def coarse(idx, name=""):
    if idx in SPEECH_IDX:
        return "speech"
    if idx in MUSIC_IDX:
        return "music"
    low = name.lower()
    if idx in AMBIENCE_IDX and any(w in low for w in AMBIENCE_WORDS) or any(w in low for w in AMBIENCE_WORDS[:9]):
        return "ambience"
    if idx in VOICE_IDX:
        return "voice"
    return "sfx"


def timeline(y, d):
    import numpy as np
    import sherpa_onnx
    cfg = sherpa_onnx.AudioTaggingConfig(model=sherpa_onnx.AudioTaggingModelConfig(
        ced=str(d / "model.int8.onnx"), num_threads=2), labels=str(d / "class_labels_indices.csv"), top_k=5)
    tagger = sherpa_onnx.AudioTagging(cfg)
    out = []
    n = len(y) / SR
    t = 0.0
    while t < n:
        a, b = int(max(0.0, t + STEP_S / 2 - WIN_S / 2) * SR), int(min(n, t + STEP_S / 2 + WIN_S / 2) * SR)
        seg = y[a:b]
        lvl = _db(seg)
        if lvl < -55:
            out.append({"t": _r(t, 2), "cls": "silence", "level_db": _r(lvl, 1), "top": []})
            t += STEP_S
            continue
        s = tagger.create_stream()
        s.accept_waveform(sample_rate=SR, waveform=seg)
        ev = tagger.compute(s)
        top = [{"label": e.name, "p": _r(e.prob, 3), "cls": coarse(int(e.index), e.name)} for e in ev]
        score = {}
        for e in top:
            score[e["cls"]] = max(score.get(e["cls"], 0.0), e["p"])
        cls = max(score, key=score.get) if score else "ambience"
        if cls == "voice":
            cls = "speech" if score.get("speech", 0) > 0.2 else "sfx"
        if cls in ("speech", "music") and min(score.get("speech", 0), score.get("music", 0)) >= 0.2:
            cls = "speech+music"
        out.append({"t": _r(t, 2), "cls": cls, "level_db": _r(lvl, 1), "top": top[:3]})
        t += STEP_S
    shares = {}
    for r in out:
        shares[r["cls"]] = shares.get(r["cls"], 0) + 1
    return out, {k: _r(v / max(1, len(out)), 3) for k, v in sorted(shares.items(), key=lambda kv: -kv[1])}


# ------------------------------------------------------------------ music

def energy_curve(y):
    import numpy as np
    hop = int(STEP_S * SR)
    vals = [_db(y[i:i + hop]) for i in range(0, len(y), hop)]
    return [_r(v, 1) for v in vals]


def builds_drops(curve):
    """Builds: the level climbs 6 dB or more over 1.5-4 s without a dip; drops: it falls 6 dB or more in 0.5 s."""
    import numpy as np
    c = np.asarray([v if v is not None else -90 for v in curve], float)
    builds, drops = [], []
    for i in range(1, len(c)):
        if c[i - 1] - c[i] >= 6 and c[i - 1] > -45:
            drops.append({"t": _r(i * STEP_S, 2), "db": _r(c[i - 1] - c[i], 1)})
    i = 0
    while i < len(c) - 3:
        j = i
        while j + 1 < len(c) and c[j + 1] >= c[j] - 0.5:
            j += 1
        span = (j - i) * STEP_S
        if 1.5 <= span <= 4.0 and c[j] - c[i] >= 6:
            builds.append({"t0": _r(i * STEP_S, 2), "t1": _r(j * STEP_S, 2), "db": _r(c[j] - c[i], 1)})
        i = max(j, i + 1)
    return builds, drops


def key_of(y):
    import librosa
    import numpy as np
    chroma = librosa.feature.chroma_cqt(y=y, sr=SR, hop_length=1024)
    prof = chroma.mean(axis=1)
    if not np.isfinite(prof).all() or prof.std() < 1e-6:
        return None
    best = None
    for mode, ks in (("major", KS_MAJOR), ("minor", KS_MINOR)):
        for k in range(12):
            r = float(np.corrcoef(prof, np.roll(ks, k))[0, 1])
            if best is None or r > best[0]:
                best = (r, f"{NOTES[k]} {mode}")
    return {"key": best[1] if best[0] >= KEY_MIN_R else "unsure", "best": best[1], "r": _r(best[0], 3)}


def music_words(y48, d, top_n=3):
    """Zero-shot genre / mood / instruments with CLAP (music and speech) on up to three 10 s windows."""
    import numpy as np
    import sfx_detect as sx
    clap = sx.Clap(d)
    shape = clap.audio.get_inputs()[0].shape
    fusion = isinstance(shape[1], int) and shape[1] == 4

    def embed(x):
        f = sx.features(x, clap.fb)
        if fusion:
            f = np.repeat(f, 4, axis=1)
        return sx._norm(clap.audio.run(None, {clap.audio.get_inputs()[0].name: f})[0])[0]

    n = len(y48)
    w = sx.MAX_SAMPLES
    starts = [0] if n <= w else [0, max(0, n // 2 - w // 2), max(0, n - w)]
    embs = np.mean([embed(y48[a:a + w]) for a in starts], axis=0)
    embs = embs / max(1e-9, np.linalg.norm(embs))
    out = {}
    for name, labels, prompt in (("genre", GENRES, "{} music"), ("mood", MOODS, "{} music"),
                                 ("instruments", INSTRUMENTS, "music with {}")):
        enc = [clap.tok.encode(prompt.format(lb)).ids for lb in labels]
        m = max(len(e) for e in enc)
        ids = np.ones((len(enc), m), np.int64)
        mask = np.zeros((len(enc), m), np.int64)
        for i, e in enumerate(enc):
            ids[i, :len(e)] = e
            mask[i, :len(e)] = 1
        feed = {"input_ids": ids}
        if "attention_mask" in [i.name for i in clap.text.get_inputs()]:
            feed["attention_mask"] = mask
        te = sx._norm(clap.text.run(None, feed)[0])
        cos = te @ embs
        z = (cos - cos.max()) * sx.TEMPERATURE
        p = np.exp(z) / np.exp(z).sum()
        order = np.argsort(-p)[:top_n]
        out[name] = [{"label": labels[k], "p": _r(p[k], 3)} for k in order]
    out["windows"] = len(starts)
    out["note"] = "zero-shot names: under p 0.4 treat as a guess and check by ear"
    return out


# ------------------------------------------------------------------ main

def run(src, voice=None, rest=None, words=None, do_speakers=True, do_music=True):
    import numpy as np
    md = models_dir()
    mix = load_mono(src)
    if len(mix) < SR // 4:
        raise BadInput("the audio is shorter than 0.25 s or silent")
    yv = load_mono(voice) if voice else mix
    yr = load_mono(rest) if rest else mix
    dur = len(mix) / SR
    na = {}
    doc = {"schema": SCHEMA, "duration_s": _r(dur), "stems": "voice + rest" if voice and rest else "mix only",
           "speech": None, "speakers": None, "pitch": None, "words": None, "sentences": None, "quality": None,
           "processing": None, "timeline": None, "classes": None, "music": None, "not_applicable": na}
    vad = md / "silero_vad.onnx"
    spans = []
    if vad.is_file():
        spans = speech_spans(yv, vad)
        sp_s = sum(b - a for a, b in spans)
        doc["speech"] = {"engine": "silero-vad", "spans": spans, "speech_s": _r(sp_s, 2), "share": _r(sp_s / dur, 3)}
    else:
        na["speech"] = "model missing: fetch_model.py silero_vad --yes"
    speech_s = sum(b - a for a, b in spans)
    has_speech = speech_s >= 0.5
    if not has_speech and vad.is_file():
        for k in ("speakers", "pitch", "words", "sentences", "quality", "processing"):
            na[k] = "no speech (under 0.5 s of voice found)"
    if has_speech:
        dd = md / "diarization"
        if not do_speakers:
            na["speakers"] = "skipped (--no-speakers)"
        elif (dd / "segmentation.onnx").is_file() and (dd / "embedding.onnx").is_file():
            try:
                doc["speakers"] = speakers(yv, dd)
            except Exception as e:
                na["speakers"] = f"diarization failed: {str(e)[:120]}"
        else:
            na["speakers"] = "model missing: fetch_model.py diarization --yes"
        t, f0, lvl = pitch_line(yv, spans)
        voiced = f0[np.isfinite(f0)]
        if len(voiced) >= 10:
            doc["pitch"] = {"engine": "librosa pyin", "median_hz": _r(float(np.median(voiced)), 1),
                            "range_st": _r(st(float(np.percentile(voiced, 90)), float(np.percentile(voiced, 10))), 2),
                            "voiced_s": _r(len(voiced) * 0.01, 2)}
        else:
            na["pitch"] = "too little voiced audio for a pitch line"
        ws = words_of(words) if words is not None else []
        if ws:
            doc["words"], base = word_prosody(ws, t, f0, lvl)
            if doc["words"] is None:
                na["words"] = "too little voiced audio under the words"
            else:
                doc["pitch"].update(base or {})
                doc["sentences"] = sentences(ws, t, f0)
                em = [w for w in doc["words"] if w["emphasis"]]
                doc["delivery"] = {"words_per_s": _r(len(ws) / max(0.1, ws[-1]["t1"] - ws[0]["t0"]), 2),
                                   "emphasised": len(em), "emphasis_share": _r(len(em) / len(ws), 3),
                                   "ends": {k: sum(1 for s in doc["sentences"] if s["end"] == k)
                                            for k in ("rise", "fall", "flat")}}
        else:
            na["words"] = na["sentences"] = "no words.json: per-word stress needs word times"
        if (md / "dnsmos_sig_bak_ovr.onnx").is_file():
            sel = np.concatenate([yv[int(a * SR):int(b * SR)] for a, b in spans])
            doc["quality"] = dict(dnsmos(sel, md / "dnsmos_sig_bak_ovr.onnx"), engine="dnsmos p835")
        else:
            na["quality"] = "model missing: fetch_model.py dnsmos --yes"
        doc["processing"] = processing(yv, spans)
    cd = md / "ced_mini"
    if (cd / "model.int8.onnx").is_file():
        doc["timeline"], doc["classes"] = timeline(yr if rest else mix, cd)
    else:
        na["timeline"] = "model missing: fetch_model.py ced_mini --yes"
    music_share = ((doc["classes"] or {}).get("music", 0.0) + (doc["classes"] or {}).get("speech+music", 0.0)) if doc["classes"] else None
    if music_share is None:
        na["music"] = "no sound timeline to say whether music plays (fetch_model.py ced_mini --yes)"
    elif music_share < 0.2:
        na["music"] = f"music in {music_share:.0%} of the timeline (under 20 %)"
    elif not do_music:
        na["music"] = "skipped (--no-music)"
    else:
        curve = energy_curve(yr)
        b, dr = builds_drops(curve)
        doc["music"] = {"energy_db": curve, "builds": b, "drops": dr, "key": key_of(yr)}
        cm = md / "clap_music"
        if (cm / "audio_model_quantized.onnx").is_file():
            import sfx_detect as sx
            y48 = load_mono(rest or src, sx.SR)
            doc["music"].update(music_words(y48, cm))
        else:
            doc["music"]["genre"] = None
            na["music_words"] = "model missing: fetch_model.py clap_music --yes"
    return doc


def bench_score(acc, truth, doc, rd):
    """Benchmark: the synthetic cases have no speech (any speech found is a false alarm), beat clicks (music) and
    SFX at known times (the timeline should not call those windows silence)."""
    if not doc:
        return
    tl = doc.get("timeline") or []
    if tl:
        acc.ratio("listen.speech_false_alarm", sum(1 for r in tl if r["cls"] == "speech"), len(tl))
        for s in truth["audio"]["sfx"]:
            r = min(tl, key=lambda r: abs(r["t"] + STEP_S / 2 - s["t"] - 0.15))
            acc.ratio("listen.sfx_heard", int(r["cls"] not in ("silence",)), 1)
            acc.ratio("listen.sfx_named_sfx", int(r["cls"] == "sfx"), 1)
    sp = (doc.get("speech") or {}).get("share")
    acc.add("listen.vad_speech_share_no_speech", sp)


def main(argv=None):
    store.print_utf8()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source")
    ap.add_argument("--out", required=True)
    ap.add_argument("--voice")
    ap.add_argument("--rest")
    ap.add_argument("--words")
    ap.add_argument("--no-speakers", action="store_true")
    ap.add_argument("--no-music", action="store_true")
    a = ap.parse_args(argv)
    for mod in ("numpy", "librosa", "onnxruntime", "sherpa_onnx"):
        if importlib.util.find_spec(mod) is None:
            print(f"missing: {mod} (pip install {mod.replace('_', '-')})", file=sys.stderr)
            return 3
    for p in (a.source, a.voice, a.rest, a.words):
        if p and not Path(p).is_file():
            print(f"error: no such file: {p}", file=sys.stderr)
            return 2
    words = json.loads(Path(a.words).read_text(encoding="utf-8-sig")) if a.words else None
    try:
        doc = run(a.source, a.voice, a.rest, words, not a.no_speakers, not a.no_music)
    except BadInput as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    store.write_json(a.out, doc)
    sp = doc["speech"] or {}
    print(f"wrote {a.out}: speech {sp.get('share')}, speakers {(doc['speakers'] or {}).get('n')}, "
          f"classes {doc['classes']}, not applicable: {', '.join(doc['not_applicable']) or 'none'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
