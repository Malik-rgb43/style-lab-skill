#!/usr/bin/env python3
"""Content read of one reference video: what it says and shows, beat by beat, never a score.

The measurements (measure, motion, sound, look) say how the video is made. This layer says what is in it: the
script in sections (hook, setup, body, payoff, cta) with the power words, the three hooks (text, visual, verbal),
an inventory (people, settings, on-screen text, graphics, props, borrowed interest, calls to action), the beats,
a read of the frames (what is on screen, with boxes on what pulls the eye), the type on screen (a font guess per
text) and the motion a viewer notices. It feeds the board, creator.py candidates, track_elements.py (boxes) and
font_id.py (texts and font guesses). It describes; it never scores, rates or advises.

Two ways to read, both writing <pack>/analysis/<id>/content.json (schema "content/1"):

  gemini  Gemini reads the video natively (pictures at --fps 2-5 plus the audio) in one call. The video leaves the
          machine, so it runs only with --yes, given after the owner saw the price for THIS run (`estimate`) and
          said yes. Needs GEMINI_API_KEY. The upload is deleted from Google's file store after the call.
  local   free and private: writes the frames (one every --every s) and contact sheets to
          analysis/<id>/content/, and a content.json skeleton (source "claude", status "to_fill") that Claude fills
          by looking at the sheets and reading words.json, then sets status "done".

Usage:
  content_read.py estimate <video> [--fps 2]                         print the price of a gemini read (no call)
  content_read.py gemini <video> --pack <pack> --id V01 [--fps 2] [--every 0.5] [--words words.json] --yes
  content_read.py local <video> --pack <pack> --id V01 [--every 0.5] [--words words.json]
  content_read.py check <pack> [--id V01]                            validate every content.json

The words of words.json (when given or found in the analysis folder) go into the gemini prompt so the times of the
sections and power words follow the real word times.

Exit codes: 0 ok, 1 the call or a check failed, 2 bad input (no --yes, bad fps), 3 a tool or key is missing.
"""
import argparse
import base64
import datetime as dt
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import store  # noqa: E402

SCHEMA = "content/1"
MODEL = os.environ.get("STYLE_LAB_GEMINI_MODEL", "gemini-3.8-flash")
# USD per 1M tokens (input, output incl. thinking), ai.google.dev/gemini-api/docs/pricing, read 2026-11-22.
PRICES = {"gemini-3.8-flash": (0.75, 3.75)}
# Tokens Gemini counts for a video part: about 258 per sampled frame at the default media resolution, 32 per
# second of audio (ai.google.dev/gemini-api/docs/video-understanding).
TOKENS_PER_FRAME, TOKENS_PER_AUDIO_S = 258, 32
PROMPT_TOKENS, OUTPUT_TOKENS = (3500, 9000), (6000, 20000)  # low / high bounds of one call
FPS_RANGE = (2.0, 5.0)
INLINE_MAX = 18 * 1024 * 1024
API = "https://generativelanguage.googleapis.com"
ROLES = ["hook", "setup", "body", "payoff", "cta"]
KINDS = ["face", "text_hook", "prop", "graphic", "borrowed_interest", "text", "product", "person"]
LISTS = ["people", "settings", "text", "graphics", "props", "borrowed_interest", "cta"]
BANNED = re.compile(r"\b(score|scores|rating|rated|\d+\s*/\s*10|strong|weak|good|great|bad|effective|"
                    r"ineffective|works well|powerful|compelling|engaging|best|worst)\b", re.I)


class BadInput(ValueError):
    pass


class Missing(RuntimeError):
    pass


# ------------------------------------------------------------------ media

def probe(video):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration:stream=codec_type,width,height",
                        "-of", "json", str(video)], stdin=subprocess.DEVNULL, capture_output=True, text=True,
                       encoding="utf-8")
    if r.returncode:
        raise BadInput(f"not a readable video: {video}")
    d = json.loads(r.stdout or "{}")
    vs = [s for s in d.get("streams", []) if s.get("codec_type") == "video"]
    if not vs:
        raise BadInput(f"no video stream: {video}")
    return {"duration_s": round(float(d.get("format", {}).get("duration") or 0), 3),
            "width": vs[0].get("width"), "height": vs[0].get("height"),
            "has_audio": any(s.get("codec_type") == "audio" for s in d.get("streams", []))}


def frame_times(dur, every=0.5):
    """One time every `every` s from 0 to the end; none in the last quarter second (a seek there can miss)."""
    n = int(dur / every) + 1
    return [round(i * every, 3) for i in range(n) if i == 0 or i * every < dur - 0.25]


def _sh(cmd):
    r = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf-8",
                       errors="replace")
    if r.returncode:
        raise RuntimeError(f"{Path(cmd[0]).name} failed: {(r.stderr or '').strip()[-300:]}")
    return r.stdout


def grab_frames(video, times, folder, height=640):
    folder.mkdir(parents=True, exist_ok=True)
    out = []
    for i, t in enumerate(times):
        p = folder / f"{i:03d}_{t:07.2f}s.jpg"
        if not p.exists():
            _sh(["ffmpeg", "-v", "error", "-y", "-ss", f"{t:.3f}", "-i", str(video), "-frames:v", "1",
                 "-vf", f"scale=-2:{height}", "-q:v", "3", str(p)])
        out.append(p)
    return out


def contact_sheets(frames, folder, cols=6, rows=3):
    """Sheets of cols x rows frames in time order (sheet_01.jpg ...). Returns [(path, [frame index ...])]."""
    per = cols * rows
    sheets = []
    for s in range(0, len(frames), per):
        chunk = frames[s:s + per]
        p = folder / f"sheet_{s // per + 1:02d}.jpg"
        lst = folder / f".sheet_{s // per + 1:02d}.txt"
        lst.write_text("".join(f"file '{f.resolve().as_posix()}'\n" for f in chunk), encoding="utf-8")
        _sh(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-vf",
             f"scale=-2:320,tile={cols}x{rows}:padding=6:color=white", "-frames:v", "1", "-q:v", "3", str(p)])
        lst.unlink()
        sheets.append((p, list(range(s, s + len(chunk)))))
    return sheets


def proxy(video, tmpdir):
    """A small copy for the upload (720 px high, crf 30, mono 64k audio): smaller and cheaper to send."""
    p = Path(tmpdir) / "proxy.mp4"
    _sh(["ffmpeg", "-v", "error", "-y", "-i", str(video), "-vf", "scale=-2:'min(720,ih)'", "-c:v", "libx264",
         "-preset", "veryfast", "-crf", "30", "-c:a", "aac", "-ac", "1", "-b:a", "64k", "-movflags", "+faststart",
         str(p)])
    return p


# ------------------------------------------------------------------ price

def estimate(duration_s, fps=2.0, has_audio=True, model=MODEL):
    frames = int(duration_s * fps) + 1
    vin = frames * TOKENS_PER_FRAME + (int(duration_s * TOKENS_PER_AUDIO_S) if has_audio else 0)
    p = PRICES.get(model)
    lo_in, hi_in = vin + PROMPT_TOKENS[0], vin + PROMPT_TOKENS[1]
    usd = None
    if p:
        usd = [round((lo_in * p[0] + OUTPUT_TOKENS[0] * p[1]) / 1e6, 4),
               round((hi_in * p[0] + OUTPUT_TOKENS[1] * p[1]) / 1e6, 4)]
    return {"model": model, "fps": fps, "duration_s": duration_s, "video_tokens": vin,
            "input_tokens": [lo_in, hi_in], "output_tokens": list(OUTPUT_TOKENS), "usd": usd,
            "price_source": "ai.google.dev/gemini-api/docs/pricing (read 2026-11-22)"}


def cost_of(usage, model=MODEL):
    tin = int(usage.get("promptTokenCount") or 0)
    tout = int(usage.get("candidatesTokenCount") or 0) + int(usage.get("thoughtsTokenCount") or 0)
    p = PRICES.get(model)
    return {"model": model, "tokens_in": tin, "tokens_out": tout,
            "usd": round((tin * p[0] + tout * p[1]) / 1e6, 5) if p else None}


# ------------------------------------------------------------------ schema

def _obj(**props):
    return {"type": "OBJECT", "properties": props, "required": list(props)}


S, N, I = {"type": "STRING"}, {"type": "NUMBER"}, {"type": "INTEGER"}


def _arr(item):
    return {"type": "ARRAY", "items": item}


def _enum(v):
    return {"type": "STRING", "enum": v}


ITEM = _obj(what=S, start=N, end=N)
RESPONSE_SCHEMA = _obj(
    format=S, captions=S,
    sections=_arr(_obj(role=_enum(ROLES), start=N, end=N, text=S, job=S)),
    power_words=_arr(_obj(word=S, t=N, why=S)),
    spoken_hook=_obj(text=S, pattern=S, end=N),
    hooks=_obj(text=ITEM, visual=ITEM, verbal=_obj(text=S, pattern=S, end=N)),
    inventory=_obj(**{k: _arr(ITEM) for k in LISTS}),
    beats=_arr(ITEM),
    frames=_arr(_obj(t=N, on_screen_text=S, focus=S, read=S,
                     elements=_arr(_obj(kind=_enum(KINDS), label=S, box_2d=_arr(I))))),
    type=_arr(_obj(text=S, t=N, font_guess=S, weight=S, style=S, colour=S, effects=S)),
    motion_notes=_arr(_obj(t0=N, t1=N, element=S, move=S, speed_feel=S)),
)

PROMPT = """You watch one vertical short-form video ({dur:.1f} s) and list what is in it, with times in seconds.
Describe, never judge: no scores, ratings, levels, praise or advice ("strong", "good", "effective", "works").
Word for word for any text or speech. Every time is the second it starts (and ends) in the video.

{words}

- format: what kind of video this is (who is on screen, where, how it is shot and edited), 1-2 sentences.
- captions: how the speech captions look (font, colour, position, highlighted words), "" if none.
- sections: the speech, all of it, in order, as consecutive sections. Roles: hook (the opening line), setup
  (stakes or context), body (the content), payoff (the result or reveal), cta (an ask). A role can repeat;
  skip roles the video lacks. text = the exact words; job = what the section does, <= 12 words.
- power_words: words that name curiosity, unease, surprise or greed (money, big numbers, never, secret, free,
  stop ...), with the second they are said and the feeling each names (<= 8 words).
- spoken_hook: the exact opening line, the second it ends, its pattern in 2-5 words (e.g. escalation ladder,
  viewer question, result + tiny change, number + promise, blunt warning, problem + promise, secret resource,
  authority + mistake, gift framing).
- hooks: text = the words an editor put on screen at the start (not the speech captions), what "" if none;
  visual = what the eye sees in the first 2 s, <= 20 words; verbal = the spoken hook again.
- inventory: people (name if known, else role), settings (each place or shot type, in order), text (every
  on-screen text an editor placed, word for word, not the captions), graphics (logo, icon, emoji, overlay,
  highlight, zoom, effect), props (physical objects that matter), borrowed_interest (what the audience already
  knows: a famous person, a brand, a big number, a known format), cta (every ask, word for word). One item per
  thing: merge the same thing across time into one span.
- beats: the video beat by beat from 0 s to the end, consecutive, each what happens in <= 15 words.
- frames: one entry every {every} s from 0 s to the end. on_screen_text: every word on screen exactly ("" if
  none); focus: the one thing the eye goes to first; read: one plain sentence; elements: what pulls the eye,
  biggest first, at most 6, each with a tight box_2d [ymin, xmin, ymax, xmax] normalised 0-1000, a kind
  (face, text_hook, text, prop, product, graphic, person, borrowed_interest) and a short label (exact words for text).
- type: every distinct on-screen text style an editor placed (not the platform UI): the text, the second it
  first shows, the closest font family you recognise (font_guess, e.g. "Heebo", "Montserrat", "a rounded sans"),
  weight (thin..black), style (upright, italic, script, condensed ...), colour (hex if you can), effects
  (stroke, shadow, glow, highlight box, none).
- motion_notes: every move a viewer notices (camera push, zoom punch, a card sliding in, text building word by
  word, a whip transition): t0, t1, the element, the move, and how its speed feels (snaps in and settles,
  slow drift, accelerates out, bounces, constant) in <= 10 words."""


def words_block(words):
    ws = (words or {}).get("words") if isinstance(words, dict) else words
    if not ws:
        return "No transcript is given: transcribe the speech yourself for the sections."
    rows = []
    for w in ws:
        if not isinstance(w, dict):
            continue
        txt = w.get("w") or w.get("word") or w.get("text")
        t = w.get("s", w.get("start", w.get("t0")))
        if txt is not None and isinstance(t, (int, float)):
            rows.append(f"[{float(t):.2f}] {str(txt).strip()}")
    return ("Word-timed transcript (use these times):\n" + " ".join(rows)) if rows else words_block(None)


# ------------------------------------------------------------------ gemini

def _req(url, data=None, headers=None, method=None, timeout=300):
    req = urllib.request.Request(url, data=data, headers=headers or {}, method=method)
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.headers, r.read()
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504) or attempt == 3:
                raise RuntimeError(f"{url.split('?')[0]} -> HTTP {e.code}: {e.read()[:300]!r}")
        except (urllib.error.URLError, TimeoutError) as e:
            if attempt == 3:
                raise RuntimeError(f"{url.split('?')[0]} -> {e}")
        time.sleep(3 * 2 ** attempt)
    raise RuntimeError("unreachable")


def upload(path, key, mime="video/mp4"):
    """Files API resumable upload. Returns {uri, name}; waits until the file is ACTIVE."""
    size = Path(path).stat().st_size
    h, _ = _req(f"{API}/upload/v1beta/files", json.dumps({"file": {"display_name": "reference"}}).encode(),
                {"x-goog-api-key": key, "X-Goog-Upload-Protocol": "resumable", "X-Goog-Upload-Command": "start",
                 "X-Goog-Upload-Header-Content-Length": str(size), "X-Goog-Upload-Header-Content-Type": mime,
                 "Content-Type": "application/json"}, "POST")
    url = h.get("x-goog-upload-url") or h.get("X-Goog-Upload-URL")
    if not url:
        raise RuntimeError("the upload did not start (no upload url)")
    _, body = _req(url, Path(path).read_bytes(), {"X-Goog-Upload-Offset": "0",
                                                  "X-Goog-Upload-Command": "upload, finalize",
                                                  "Content-Length": str(size)}, "POST")
    f = json.loads(body)["file"]
    for _ in range(60):
        if f.get("state") in (None, "ACTIVE"):
            return {"uri": f["uri"], "name": f["name"]}
        if f.get("state") == "FAILED":
            raise RuntimeError("Gemini could not process the video")
        time.sleep(2)
        _, body = _req(f"{API}/v1beta/{f['name']}", headers={"x-goog-api-key": key})
        f = json.loads(body)
    raise RuntimeError("the uploaded video never became ACTIVE")


def delete_upload(name, key):
    try:
        _req(f"{API}/v1beta/{name}", headers={"x-goog-api-key": key}, method="DELETE", timeout=60)
        return True
    except RuntimeError:
        return False


def gemini_call(video_part, prompt, key, model=MODEL):
    body = {"contents": [{"parts": [video_part, {"text": prompt}]}],
            "generationConfig": {"responseMimeType": "application/json", "responseSchema": RESPONSE_SCHEMA}}
    _, raw = _req(f"{API}/v1beta/models/{model}:generateContent", json.dumps(body).encode(),
                  {"Content-Type": "application/json", "x-goog-api-key": key}, "POST", timeout=600)
    d = json.loads(raw)
    usage = d.get("usageMetadata") or {}
    try:
        text = "".join(p.get("text", "") for p in d["candidates"][0]["content"]["parts"] if not p.get("thought"))
        return json.loads(text), usage
    except (KeyError, IndexError, ValueError):
        raise RuntimeError(f"Gemini gave no JSON ({str(d)[:200]})")


# ------------------------------------------------------------------ document

def skeleton(vid, info, times, source, words=None):
    return {"schema": SCHEMA, "id": vid, "source": source, "status": "to_fill" if source == "claude" else "done",
            "model": None, "fps": None, "duration_s": info["duration_s"], "created": dt.datetime.now().isoformat(
                timespec="seconds"), "not_scored": True,
            "format": "", "captions": "", "sections": [], "power_words": [],
            "spoken_hook": {"text": "", "pattern": "", "end": 0.0},
            "hooks": {"text": {"what": "", "start": 0.0, "end": 0.0}, "visual": {"what": "", "start": 0.0, "end": 0.0},
                      "verbal": {"text": "", "pattern": "", "end": 0.0}},
            "inventory": {k: [] for k in LISTS}, "beats": [],
            "frames": [{"t": t, "on_screen_text": "", "focus": "", "read": "", "elements": []} for t in times],
            "type": [], "motion_notes": [], "warnings": [],
            "has_words": bool(words)}


def _round(x):
    return round(float(x), 3) if isinstance(x, (int, float)) else x


def normalise(doc, dur):
    """Clamp times into 0..dur, drop elements with bad boxes, round, sort frames and lists by time."""
    clamp = lambda v: _round(min(max(float(v), 0.0), dur)) if isinstance(v, (int, float)) else 0.0  # noqa: E731
    for k in ("sections", "beats"):
        for it in doc.get(k) or []:
            it["start"], it["end"] = clamp(it.get("start", 0)), clamp(it.get("end", 0))
        doc[k] = sorted(doc.get(k) or [], key=lambda it: it["start"])
    for k in LISTS:
        for it in doc["inventory"].get(k) or []:
            it["start"], it["end"] = clamp(it.get("start", 0)), clamp(it.get("end", 0))
    for it in doc.get("power_words") or []:
        it["t"] = clamp(it.get("t", 0))
    for f in doc.get("frames") or []:
        f["t"] = clamp(f.get("t", 0))
        f["elements"] = [e for e in f.get("elements") or [] if valid_box(e.get("box_2d"))]
    doc["frames"] = sorted(doc.get("frames") or [], key=lambda f: f["t"])
    for it in doc.get("type") or []:
        it["t"] = clamp(it.get("t", 0))
    for it in doc.get("motion_notes") or []:
        it["t0"], it["t1"] = clamp(it.get("t0", 0)), clamp(it.get("t1", 0))
    return doc


def valid_box(b):
    return (isinstance(b, list) and len(b) == 4 and all(isinstance(v, (int, float)) for v in b)
            and 0 <= b[0] < b[2] <= 1000 and 0 <= b[1] < b[3] <= 1000)


def _texts(doc):
    """Free-text fields that describe (job, why, read, focus, what of beats, format): where a verdict could hide."""
    yield "format", doc.get("format", "")
    for i, s in enumerate(doc.get("sections") or []):
        yield f"sections[{i}].job", s.get("job", "")
    for i, s in enumerate(doc.get("power_words") or []):
        yield f"power_words[{i}].why", s.get("why", "")
    for i, s in enumerate(doc.get("beats") or []):
        yield f"beats[{i}].what", s.get("what", "")
    for i, f in enumerate(doc.get("frames") or []):
        yield f"frames[{i}].read", f.get("read", "")


def validate(doc, dur=None):
    """Problems as strings ([] = valid)."""
    errs = []
    if not isinstance(doc, dict):
        return ["not an object"]
    if doc.get("schema") != SCHEMA:
        errs.append(f"schema must be {SCHEMA}")
    if doc.get("source") not in ("gemini", "claude"):
        errs.append("source must be gemini or claude")
    if doc.get("status") not in ("to_fill", "done"):
        errs.append("status must be to_fill or done")
    dur = dur if dur is not None else doc.get("duration_s")
    for key in ("sections", "power_words", "beats", "frames", "type", "motion_notes"):
        if not isinstance(doc.get(key), list):
            errs.append(f"{key} must be a list")
    if not isinstance(doc.get("inventory"), dict) or any(not isinstance(doc["inventory"].get(k), list) for k in LISTS):
        errs.append("inventory must have the lists " + ", ".join(LISTS))
    if errs:
        return errs
    for i, s in enumerate(doc["sections"]):
        if s.get("role") not in ROLES:
            errs.append(f"sections[{i}].role must be one of {', '.join(ROLES)}")
    spans = [("sections", s) for s in doc["sections"]] + [("beats", s) for s in doc["beats"]]
    for k in LISTS:
        spans += [(f"inventory.{k}", s) for s in doc["inventory"][k]]
    for name, s in spans:
        a, b = s.get("start"), s.get("end")
        if not (isinstance(a, (int, float)) and isinstance(b, (int, float)) and a <= b):
            errs.append(f"{name}: start/end must be numbers with start <= end")
        elif isinstance(dur, (int, float)) and b > dur + 0.5:
            errs.append(f"{name}: ends at {b} s, after the video ({dur} s)")
    for i, f in enumerate(doc["frames"]):
        for e in f.get("elements") or []:
            if not valid_box(e.get("box_2d")):
                errs.append(f"frames[{i}]: box_2d must be [ymin, xmin, ymax, xmax] in 0..1000")
                break
    for where, txt in _texts(doc):
        m = BANNED.search(str(txt or ""))
        if m:
            errs.append(f"{where}: a judgement word ({m.group(0)!r}); describe, never score")
    if doc["status"] == "done" and not (doc["beats"] and any(f.get("read") for f in doc["frames"])):
        errs.append("status done needs the beats and the frame reads")
    return errs


def scrub(doc):
    """Gemini output: judgement words found in free text are listed under warnings (the text is kept)."""
    warns = [f"{w}: {m}" for w, t in _texts(doc) for m in [BANNED.search(str(t or ""))] if m]
    doc["warnings"] = sorted(set(doc.get("warnings") or []) | {f"judgement word in {w}" for w in warns})
    return doc


# ------------------------------------------------------------------ commands

def _analysis_dir(pack, vid):
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", vid or ""):
        raise BadInput(f"bad id {vid!r}")
    return Path(pack) / "analysis" / vid


def _load_words(path, adir):
    p = Path(path) if path else adir / "words.json"
    if p.is_file():
        try:
            return json.loads(p.read_text(encoding="utf-8-sig"))
        except ValueError:
            raise BadInput(f"words file is not JSON: {p}")
    if path:
        raise BadInput(f"no such words file: {path}")
    return None


def _need_tools():
    gone = [t for t in ("ffmpeg", "ffprobe") if not shutil.which(t)]
    if gone:
        raise Missing("missing: " + ", ".join(gone))


def cmd_estimate(a):
    _need_tools()
    info = probe(a.video)
    e = estimate(info["duration_s"], a.fps, info["has_audio"])
    usd = e["usd"]
    print(json.dumps(e, indent=2))
    if usd:
        print(f"Gemini read of {info['duration_s']:.1f} s at {a.fps:g} fps: about ${usd[0]:.3f}-${usd[1]:.3f} "
              f"({e['model']}). The video is uploaded to Google for this one call, then deleted.", file=sys.stderr)
    return 0


def cmd_gemini(a):
    if not FPS_RANGE[0] <= a.fps <= FPS_RANGE[1]:
        raise BadInput(f"--fps must be {FPS_RANGE[0]:g}-{FPS_RANGE[1]:g}")
    _need_tools()
    info = probe(a.video)
    e = estimate(info["duration_s"], a.fps, info["has_audio"])
    if not a.yes:
        price = f"${e['usd'][0]:.3f}-${e['usd'][1]:.3f}" if e["usd"] else "unknown"
        print(f"this uploads the video to Google Gemini for one read (about {price}). Show the owner the price, "
              "ask for a yes for this run, then add --yes. Without a yes: content_read.py local.", file=sys.stderr)
        return 2
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise Missing("missing: GEMINI_API_KEY (or use content_read.py local)")
    adir = _analysis_dir(a.pack, a.id)
    words = _load_words(a.words, adir)
    prompt = PROMPT.format(dur=info["duration_s"], every=a.every, words=words_block(words))
    t0 = time.time()
    uploaded = None
    with tempfile.TemporaryDirectory() as td:
        px = proxy(a.video, td)
        meta = {"fps": a.fps}
        if px.stat().st_size <= INLINE_MAX:
            part = {"inline_data": {"mime_type": "video/mp4", "data": base64.b64encode(px.read_bytes()).decode()},
                    "video_metadata": meta}
        else:
            uploaded = upload(px, key)
            part = {"file_data": {"mime_type": "video/mp4", "file_uri": uploaded["uri"]}, "video_metadata": meta}
        try:
            got, usage = gemini_call(part, prompt, key)
        finally:
            if uploaded:
                delete_upload(uploaded["name"], key)
    doc = skeleton(a.id, info, [], "gemini", words)
    for k in RESPONSE_SCHEMA["properties"]:
        if k in got:
            doc[k] = got[k]
    doc.update(model=MODEL, fps=a.fps, every_s=a.every, seconds=round(time.time() - t0, 1), cost=cost_of(usage),
               upload_deleted=bool(uploaded) or None)
    doc = scrub(normalise(doc, info["duration_s"]))
    store.write_json(adir / "content.json", doc)
    c = doc["cost"]
    print(f"wrote {adir / 'content.json'}: {len(doc['beats'])} beats, {len(doc['frames'])} frame reads, "
          f"{len(doc['sections'])} sections, ${c['usd']} ({c['tokens_in']:,} in / {c['tokens_out']:,} out)")
    for w in doc["warnings"]:
        print(f"  warning: {w}")
    return 0


def cmd_local(a):
    _need_tools()
    info = probe(a.video)
    adir = _analysis_dir(a.pack, a.id)
    words = _load_words(a.words, adir)
    times = frame_times(info["duration_s"], a.every)
    folder = adir / "content"
    frames = grab_frames(a.video, times, folder / "frames")
    sheets = contact_sheets(frames, folder)
    target = adir / "content.json"
    if target.exists() and not a.force:
        print(f"kept {target} (it exists; --force writes a new skeleton)")
    else:
        doc = skeleton(a.id, info, times, "claude", words)
        store.write_json(target, doc)
    idx = ["# Content read: frames to fill", "",
           f"Video {a.id}, {info['duration_s']:.1f} s, one frame every {a.every:g} s. Fill content.json "
           "(schema in scripts/content_read.py: sections, power_words, spoken_hook, hooks, inventory, beats, "
           "frames[].read/focus/on_screen_text/elements with box_2d 0-1000, type with font_guess, motion_notes), "
           "describe and never score, then set status to done and run `content_read.py check <pack>`.", ""]
    for p, ids in sheets:
        idx.append(f"- {p.name}: " + ", ".join(f"#{i} {times[i]:.1f}s" for i in ids))
    (folder / "SHEETS.md").write_text("\n".join(idx) + "\n", encoding="utf-8")
    print(f"wrote {len(frames)} frames and {len(sheets)} sheets to {folder}; fill {target}")
    return 0


def cmd_check(a):
    root = Path(a.pack) / "analysis"
    ids = [a.id] if a.id else sorted(p.name for p in root.iterdir() if (p / "content.json").exists()) \
        if root.is_dir() else []
    bad = 0
    for vid in ids:
        p = root / vid / "content.json"
        try:
            doc = json.loads(p.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError) as e:
            print(f"{vid}/content.json: cannot read ({e})")
            bad += 1
            continue
        for err in validate(doc):
            print(f"{vid}/content.json: {err}")
            bad += 1
    print(f"checked {len(ids)} content.json file(s), {bad} problem(s)")
    return 1 if bad else 0


def main(argv=None):
    store.print_utf8()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("estimate")
    e.add_argument("video")
    e.add_argument("--fps", type=float, default=2.0)
    for name in ("gemini", "local"):
        s = sub.add_parser(name)
        s.add_argument("video")
        s.add_argument("--pack", required=True)
        s.add_argument("--id", required=True)
        s.add_argument("--every", type=float, default=0.5, help="seconds between frame reads (default 0.5)")
        s.add_argument("--words", help="words.json (default: analysis/<id>/words.json when it exists)")
        if name == "gemini":
            s.add_argument("--fps", type=float, default=2.0, help="frames per second Gemini samples (2-5)")
            s.add_argument("--yes", action="store_true", help="the owner said yes to this run and its price")
        else:
            s.add_argument("--force", action="store_true", help="overwrite an existing content.json")
    c = sub.add_parser("check")
    c.add_argument("pack")
    c.add_argument("--id")
    a = ap.parse_args(argv)
    try:
        if getattr(a, "every", 1) <= 0:
            raise BadInput("--every must be above 0")
        return {"estimate": cmd_estimate, "gemini": cmd_gemini, "local": cmd_local, "check": cmd_check}[a.cmd](a)
    except BadInput as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except Missing as e:
        print(str(e), file=sys.stderr)
        return 3
    except RuntimeError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(store.exit_on_lock_timeout(main))
