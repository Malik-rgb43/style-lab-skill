#!/usr/bin/env python3
"""B7 sound: the cue sheet first, then the sound effects, then a music shortlist the owner picks from.

A cue sheet lists every visible event of the approved draft, when it happens and which kind of sound
effect it gets, before any sound is placed. The kinds come from the style's own references: for each
reference sound effect (sound.json) the nearest visible event (a cut, an element entrance, a camera move)
within --window seconds is counted, so "entrances get a click, cuts get a whoosh" is measured, not
guessed. The density and the level come from the fingerprint (sound layer: sfx_per_min,
sfx_level_vs_voice_db). The owner sees the sheet, then the files are chosen and placed.

    cues.py draft --measure <draft measure.json> --motion <draft motion.json> --out cues.json
                  [--pack <style pack>] [--window 0.25] [--per-min N] [--level-db -18]
    cues.py check cues.json            the sound rules (craft-rules §7), one problem per line
    cues.py sheet cues.json [--out cues.md]      the sheet as a Markdown table (Hebrew headers)
    cues.py previews --video <draft.mp4> --tracks a.mp3 b.mp3 ... --out <dir>
                  [--start 0] [--len 10] [--music-db -18]

Run measure_video.py and track_motion.py on the approved draft first; they give the events.
cues.json: {"schema": "cues/1", "duration_s", "per_min", "level_db", "map": {event: class},
"cues": [{"n", "t", "event", "class", "level_db", "file": null, "why"}]}. Claude fills `file` from the
owner's sound libraries (assets_log.py sound-lib list) and runs `check` again before mixing.
Rules in `check`: every cue sits on an event; a file at most twice per video and never twice within 4 s;
level between -20 and -15 dB under the voice; a cue without a file is listed.
`previews` mixes each candidate music track under the draft's voice for --len seconds (from --start),
so the owner listens to 3-5 options and picks one. Only tracks the owner is licensed to use.

Exit: 0 ok, 1 a check failed, 2 bad input, 3 ffmpeg missing.
"""
import argparse
import json
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import store  # noqa: E402

SCHEMA = "cues/1"
LEVEL_MIN, LEVEL_MAX = -20.0, -15.0
MAX_USES, MIN_GAP_S = 2, 4.0
DEFAULT_MAP = {"cut": "whoosh", "entrance": "pop", "camera": "whoosh"}
PRIORITY = {"cut": 0, "entrance": 1, "camera": 2}


class BadInput(Exception):
    pass


def _read(p):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise BadInput(f"cannot read {p}: {e}")


def visible_events(measure, motion):
    """[{t, event}] from a measure.json (cuts) and a motion.json (element entrances, camera moves)."""
    ev = []
    for c in (measure or {}).get("cuts") or []:
        if isinstance(c, dict) and isinstance(c.get("t"), (int, float)):
            ev.append({"t": float(c["t"]), "event": "cut"})
    mo = motion if isinstance(motion, dict) else {}
    for e in mo.get("elements") or []:
        if isinstance(e, dict) and isinstance(e.get("t0"), (int, float)):
            ev.append({"t": float(e["t0"]), "event": "entrance"})
    for c in mo.get("camera_moves") or []:
        if isinstance(c, dict) and isinstance(c.get("t0"), (int, float)):
            ev.append({"t": float(c["t0"]), "event": "camera"})
    return sorted(ev, key=lambda x: (x["t"], PRIORITY.get(x["event"], 9)))


def learn_map(pack, window=0.25):
    """{event: class} measured from the references: the most common SFX class near each event kind."""
    counts = defaultdict(Counter)
    for d in sorted((Path(pack) / "analysis").glob("*")) if pack else []:
        try:
            so = json.loads((d / "sound.json").read_text(encoding="utf-8"))
            me = json.loads((d / "measure.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        mo = {}
        if (d / "motion.json").is_file():
            try:
                mo = json.loads((d / "motion.json").read_text(encoding="utf-8"))
            except ValueError:
                mo = {}
        ev = visible_events(me, mo)
        for s in so.get("sfx") or []:
            if not isinstance(s, dict) or not isinstance(s.get("t"), (int, float)):
                continue
            cls = s.get("class_guess")
            if not cls or cls == "unknown":
                continue
            near = [e for e in ev if abs(e["t"] - s["t"]) <= window]
            if near:
                e = min(near, key=lambda e: abs(e["t"] - s["t"]))
                counts[e["event"]][cls] += 1
    out = dict(DEFAULT_MAP)
    out.update({k: c.most_common(1)[0][0] for k, c in counts.items() if c})
    return out, {k: dict(c) for k, c in counts.items()}


def style_sound(pack):
    fp = store.read_json(Path(pack) / "fingerprint.json", {}) if pack else {}
    m = (((fp.get("layers") or {}).get("sound") or {}).get("metrics") or {})
    med = lambda k: (m.get(k) or {}).get("median")  # noqa: E731
    return med("sfx_per_min"), med("sfx_level_vs_voice_db")


def draft(measure, motion, pack=None, window=0.25, per_min=None, level_db=None):
    dur = ((measure or {}).get("video") or {}).get("duration_s")
    if not isinstance(dur, (int, float)) or dur <= 0:
        raise BadInput("measure.json has no video.duration_s")
    mapping, evidence = learn_map(pack, window)
    fp_rate, fp_level = style_sound(pack)
    rate = per_min if per_min is not None else (fp_rate if fp_rate is not None else 20.0)
    level = level_db if level_db is not None else (fp_level if fp_level is not None else -18.0)
    level = max(LEVEL_MIN, min(LEVEL_MAX, float(level)))
    ev = visible_events(measure, motion)
    # one event per 0.3 s (the first kind by priority), then keep the budget, cuts first
    merged = []
    for e in ev:
        if merged and e["t"] - merged[-1]["t"] < 0.3:
            continue
        merged.append(e)
    budget = max(1, int(round(rate * dur / 60.0)))
    keep = sorted(merged, key=lambda e: (PRIORITY.get(e["event"], 9), e["t"]))[:budget]
    keep.sort(key=lambda e: e["t"])
    cues = [{"n": i + 1, "t": round(e["t"], 3), "event": e["event"], "class": mapping.get(e["event"], "pop"),
             "level_db": round(level, 1), "file": None,
             "why": "measured in the references" if e["event"] in evidence else "default (no reference evidence)"}
            for i, e in enumerate(keep)]
    return {"schema": SCHEMA, "duration_s": dur, "per_min": rate, "level_db": round(level, 1),
            "map": mapping, "evidence": evidence, "events_seen": len(ev), "cues": cues}


def check(doc):
    probs = []
    cues = doc.get("cues") if isinstance(doc, dict) else None
    if not isinstance(cues, list):
        return ["cues.json has no cues list"]
    uses = defaultdict(list)
    for c in cues:
        n = c.get("n")
        if not c.get("event"):
            probs.append(f"cue {n}: no visible event (a sound effect only on something the viewer sees)")
        lv = c.get("level_db")
        if not isinstance(lv, (int, float)) or not LEVEL_MIN <= lv <= LEVEL_MAX:
            probs.append(f"cue {n}: level {lv} dB is outside {LEVEL_MIN:g}..{LEVEL_MAX:g} under the voice")
        if not c.get("file"):
            probs.append(f"cue {n}: no file chosen yet")
        else:
            uses[c["file"]].append(float(c.get("t") or 0))
    for f, ts in uses.items():
        if len(ts) > MAX_USES:
            probs.append(f"{f}: used {len(ts)} times (at most {MAX_USES} per video)")
        ts = sorted(ts)
        for a, b in zip(ts, ts[1:]):
            if b - a < MIN_GAP_S:
                probs.append(f"{f}: twice within {b - a:.1f} s at {a:.1f} and {b:.1f} (at least {MIN_GAP_S:g} s apart)")
    return probs


def sheet(doc):
    rows = ["| # | זמן | מה רואים | סוג סאונד | עוצמה מתחת לקול | קובץ |", "|---|---|---|---|---|---|"]
    names = {"cut": "קאט", "entrance": "אלמנט נכנס", "camera": "תנועת מצלמה"}
    for c in doc.get("cues") or []:
        rows.append(f"| {c.get('n')} | {float(c.get('t') or 0):.2f} | {names.get(c.get('event'), c.get('event'))} | "
                    f"{c.get('class')} | {c.get('level_db')} dB | {c.get('file') or '-'} |")
    return "\n".join(rows) + "\n"


def previews(video, tracks, out_dir, start=0.0, length=10.0, music_db=-18.0):
    if not shutil.which("ffmpeg"):
        raise FileNotFoundError("ffmpeg")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    made = []
    for i, tr in enumerate(tracks, 1):
        if not Path(tr).is_file():
            raise BadInput(f"no such track: {tr}")
        out = out_dir / f"music-{i:02d}-{Path(tr).stem}.mp4"
        fc = (f"[1:a]volume={music_db}dB,afade=t=in:d=0.5,afade=t=out:st={max(0.0, length - 0.8)}:d=0.8[m];"
              f"[0:a][m]amix=inputs=2:duration=first:normalize=0[a]")
        r = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-y", "-ss", str(start), "-t", str(length),
                            "-i", str(video), "-t", str(length), "-i", str(tr), "-filter_complex", fc,
                            "-map", "0:v:0", "-map", "[a]", "-c:v", "libx264", "-crf", "28", "-preset", "fast",
                            "-c:a", "aac", "-b:a", "128k", "-shortest", str(out)],
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        if r.returncode != 0:
            raise BadInput(f"ffmpeg failed on {tr}: " + (r.stderr.strip().splitlines() or ["?"])[-1])
        made.append({"n": i, "track": str(tr), "preview": str(out)})
    store.write_json(out_dir / "music-previews.json", {"video": str(video), "start": start, "len": length,
                                                       "music_db": music_db, "previews": made})
    return made


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("draft")
    d.add_argument("--measure", required=True); d.add_argument("--motion"); d.add_argument("--pack")
    d.add_argument("--out", required=True); d.add_argument("--window", type=float, default=0.25)
    d.add_argument("--per-min", type=float); d.add_argument("--level-db", type=float)
    c = sub.add_parser("check"); c.add_argument("cues")
    s = sub.add_parser("sheet"); s.add_argument("cues"); s.add_argument("--out")
    p = sub.add_parser("previews")
    p.add_argument("--video", required=True); p.add_argument("--tracks", nargs="+", required=True)
    p.add_argument("--out", required=True); p.add_argument("--start", type=float, default=0.0)
    p.add_argument("--len", type=float, default=10.0); p.add_argument("--music-db", type=float, default=-18.0)
    a = ap.parse_args(argv)
    store.print_utf8()
    try:
        if a.cmd == "draft":
            doc = draft(_read(a.measure), _read(a.motion) if a.motion else {}, a.pack, a.window, a.per_min, a.level_db)
            store.write_json(Path(a.out), doc)
            print(f"cues: {len(doc['cues'])} of {doc['events_seen']} events, {doc['per_min']:g}/min, "
                  f"{doc['level_db']} dB; map {doc['map']}")
            return 0
        if a.cmd == "check":
            probs = check(_read(a.cues))
            for x in probs:
                print(x)
            return 1 if probs else 0
        if a.cmd == "sheet":
            txt = sheet(_read(a.cues))
            if a.out:
                Path(a.out).write_text(txt, encoding="utf-8")
            print(txt, end="")
            return 0
        for m in previews(a.video, a.tracks, a.out, a.start, a.len, a.music_db):
            print(f"{m['n']}: {m['preview']}")
        return 0
    except BadInput as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except FileNotFoundError:
        print("error: ffmpeg not found on PATH", file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(main())
