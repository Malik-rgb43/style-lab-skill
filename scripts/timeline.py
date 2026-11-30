#!/usr/bin/env python3
"""The recovered timeline of one video: one document with every track (layer) and its keyframes, the transitions,
the camera, the sound, the beats, the words and the content sections, as an editor's project would hold them.

    timeline.py build <pack> --id V01        writes <pack>/analysis/V01/timeline.json and TIMELINE.md
    timeline.py build --dir <analysis dir>   the same for any folder of analysis files (a draft, a benchmark case)
    timeline.py check <timeline.json>        validates the schema

Reads what exists in the folder (a missing file leaves its part empty and is listed in "missing" with the command
that makes it): layers.json + keyframes.json (tracks), shots.json or measure.json (cuts and transitions; vocab.json
labels when present), motion.json (camera moves), depth.json (per-shot depth order), sound.json (SFX with names),
listen.json (speech, stress, sound classes, music), beats.json (beats, downbeats), words.json, content.json
(sections, beats, hooks), kind.json (video kind and profile), text.json (words shown in time), sync.json
(triggers).

Schema "timeline/1" (made to be read by tools and turned into the edit score of score.py without loss):
  video     {fps, frames, duration_s, w, h, kind, profile}
  shots     [{i, f0, f1, t0, t1, section, said, depth_layers}]
  transitions [{f, t, kind, coarse, dur_f, p, label_from}]
  tracks    [{id, shot, type, z, in_f, out_f, anchor, size_h, rest_box, text, opacity, edge_soft_px, shadow,
              radius_px, colours, keyframes: {prop: {keys: [{f, v, ease}], stepped_fps, raw?}},
              enter: {label, f0, dur_f, curve, family, props, conf}, exit, trigger, conf}]
  camera    [{shot, prop, f0, dur_f, delta, curve}]
  audio     {sfx: [{t, f, name, p}], beats, downbeats, bpm, speech: {spans, emphasis: [{w, t}]}, music}
  words     [{w, t0, t1, emphasis}]
  sections  [{role, t0, t1, text}]
  text      per-word shown frames (text_timeline.py), when present
  skin_hints {colours: [hex, share], fonts: [...] (fonts.json), radius_px, shadow}  (the raw material of a skin)
  missing   {part: command}
Confidence: every curve carries `conf` (1 - its fit RMSE / 0.1, clipped); a value with conf under 0.6 is marked
uncertain (`?` in TIMELINE.md and in the score).

Exit codes: 0 ok, 2 bad input.
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import store  # noqa: E402

SCHEMA = "timeline/1"
FILES = {
    "layers": ("layers.json", "layers.py <video> --measure measure.json --out layers.json"),
    "keyframes": ("keyframes.json", "keyframes.py layers.json --out keyframes.json"),
    "shots": ("shots.json", "shots.py <video> --out shots.json"),
    "measure": ("measure.json", "measure_video.py <video> --out <dir>"),
    "motion": ("motion.json", "track_motion.py <video> --measure measure.json --out motion.json"),
    "depth": ("depth.json", "depth.py <video> --out depth.json"),
    "sound": ("sound.json", "sound_events.py <video> --out sound.json"),
    "listen": ("listen.json", "listen.py <video> --out listen.json"),
    "beats": ("beats.json", "beats.py stems/rest.wav --out beats.json"),
    "words": ("words.json", "transcribe_words.py (or the cut pipeline's words)"),
    "content": ("content.json", "content_read.py local <video> --pack <pack> --id <id>"),
    "kind": ("kind.json", "video_kind.py <video> --out kind.json"),
    "vocab": ("vocab.json", "vocab.py label-video <video> --out vocab.json"),
    "text": ("text.json", "text_timeline.py <video> --layers layers.json --out text.json"),
    "sync": ("sync.json", "sync.py --dir <analysis dir> --out sync.json"),
    "fonts": ("fonts.json", "font_id.py"),
}


def load(adir):
    adir = Path(adir)
    d, missing = {}, {}
    for k, (f, cmd) in FILES.items():
        p = adir / f
        d[k] = store.read_json(p, None) if p.is_file() else None
        if d[k] is None:
            missing[k] = cmd
    return d, missing


def _r(x, n=4):
    return None if x is None else round(float(x), n)


def conf_of(rmse):
    return None if rmse is None else _r(max(0.0, min(1.0, 1.0 - float(rmse) / 0.1)), 2)


def words_of(w):
    ws = (w or {}).get("words") if isinstance(w, dict) else w if isinstance(w, list) else []
    out = []
    for x in ws or []:
        if not isinstance(x, dict):
            continue
        s = x.get("start", x.get("s"))
        if s is None and x.get("start_ms") is not None:
            s = x["start_ms"] / 1000.0
        e = x.get("end", x.get("e"))
        if e is None and x.get("end_ms") is not None:
            e = x["end_ms"] / 1000.0
        t = x.get("w") or x.get("word") or x.get("text")
        if s is not None and t:
            out.append({"w": str(t).strip().strip("‫‬"), "t0": _r(s, 3), "t1": _r(e if e is not None else s + 0.25, 3)})
    return out


def transitions(d, fps):
    vocab = {round(x["t"], 2): x for x in ((d.get("vocab") or {}).get("transitions") or [])}
    src = (d.get("shots") or {}).get("cuts")
    label_from = "shots.py"
    if src is None:
        src = [c for c in (d.get("measure") or {}).get("cuts") or [] if c.get("kind") != "jump"]
        label_from = "measure_video.py"
    out = []
    for c in src or []:
        f = int(c.get("frame", round(c["t"] * fps)))
        v = vocab.get(round(c["t"], 2))
        out.append({"f": f, "t": _r(c["t"]), "coarse": "gradual" if c.get("kind") == "gradual" else "hard",
                    "kind": (v or {}).get("label") or ("hard" if c.get("kind") != "gradual" else "gradual?"),
                    "p": (v or {}).get("p"), "dur_f": int(c.get("dur_f") or 0),
                    "label_from": "vocab.py" if v else label_from})
    return out


def shot_spans(d, n, fps, trans):
    edges = [0] + [t["f"] for t in trans] + [n]
    return [(a, b - 1) for a, b in zip(edges, edges[1:]) if b - 1 >= a]


def build(adir):
    d, missing = load(adir)
    lay = d.get("layers") or {}
    fps = lay.get("fps") or ((d.get("measure") or {}).get("video") or {}).get("fps") or \
        (d.get("shots") or {}).get("fps") or 30.0
    n = lay.get("frames") or ((d.get("measure") or {}).get("video") or {}).get("frames") or \
        (d.get("shots") or {}).get("frames") or 0
    if not n and not lay:
        raise ValueError("no layers.json, measure.json or shots.json in the folder: nothing to build from")
    trans = transitions(d, fps)
    spans = shot_spans(d, n, fps, trans)
    words = words_of(d.get("words"))
    listen = d.get("listen") or {}
    stress = {(w["w"], round(w["t0"] or 0, 2)) for w in listen.get("words") or [] if w.get("emphasis")}
    for w in words:
        w["emphasis"] = (w["w"], round(w["t0"] or 0, 2)) in stress or None
    sections = []
    for s in (d.get("content") or {}).get("script", {}).get("sections") or (d.get("content") or {}).get("sections") or []:
        sections.append({"role": s.get("role"), "t0": s.get("start"), "t1": s.get("end"), "text": s.get("text")})
    shots = []
    for i, (a, b) in enumerate(spans):
        t0, t1 = a / fps, (b + 1) / fps
        sec = next((s["role"] for s in sections if s["t0"] is not None and s["t0"] <= t0 + 0.2 < (s["t1"] or 1e9)), None)
        said = " ".join(w["w"] for w in words if t0 <= (w["t0"] or 0) < t1)
        shots.append({"i": i, "f0": a, "f1": b, "t0": _r(t0), "t1": _r(t1), "section": sec, "said": said or None})
    kf = {k["id"]: k for k in (d.get("keyframes") or {}).get("layers") or []}
    sync = d.get("sync") or {}
    trig = {t["id"]: t for t in sync.get("triggers") or []}
    tracks = []
    for L in lay.get("layers") or []:
        K = kf.get(L["id"]) or {}
        keys = {}
        for p, v in (K.get("props") or {}).items():
            row = {"keys": v["keys"], "stepped_fps": v.get("stepped_fps")}
            if v.get("raw"):
                row["raw"] = True
            row["conf"] = conf_of(max([m.get("bezier_rmse") or 0 for m in v.get("moves") or []] or [0]))
            keys[p] = row
        enter = K.get("enter")
        if enter:
            mv = [m for v in (K.get("props") or {}).values() for m in v.get("moves") or [] if m["f0"] == enter["f0"]]
            enter = dict(enter, conf=conf_of(min([m.get("bezier_rmse") or 0 for m in mv] or [0])))
        tracks.append({"id": L["id"], "shot": L.get("shot"), "type": L["type"], "type_why": L.get("type_why"),
                       "z": L.get("z"), "in_f": L["in_f"], "out_f": L["out_f"], "t0": L.get("t0"), "t1": L.get("t1"),
                       "anchor": K.get("anchor"), "size_h": K.get("size_h"), "rest_box": L.get("rest_box"),
                       "text": L.get("text"), "opacity": L.get("opacity"), "edge_soft_px": L.get("edge_soft_px"),
                       "shadow": L.get("shadow"), "radius_px": L.get("radius_px"), "colours": L.get("colours"),
                       "keyframes": keys, "enter": enter, "exit": K.get("exit"),
                       "trigger": trig.get(L["id"]), "found_by": L.get("from")})
    cam = []
    for m in (d.get("motion") or {}).get("camera_moves") or []:
        cam.append({"shot": m.get("shot"), "prop": m.get("prop"), "f0": int(round(m["t0"] * fps)),
                    "dur_f": m.get("dur_f"), "delta": m.get("delta"), "curve": m.get("ease_name"),
                    "bezier": m.get("bezier"), "conf": conf_of(m.get("rmse"))})
    snd = d.get("sound") or {}
    names = snd.get("sfx_clap") or []
    sfx = []
    for i, s in enumerate(snd.get("sfx") or []):
        c = names[i] if i < len(names) else {}
        name = c.get("label") if (c.get("p") or 0) >= 0.35 else s.get("class_guess")
        sfx.append({"t": _r(s["t"]), "f": int(round(s["t"] * fps)), "name": name,
                    "p": c.get("p") or s.get("confidence"), "level_vs_voice_db": s.get("level_vs_voice_db")})
    beats = d.get("beats") or {}
    audio = {"sfx": sfx, "beats": beats.get("beats") or [], "downbeats": beats.get("downbeats") or [],
             "bpm": beats.get("bpm") or ((snd.get("music") or {}).get("bpm")),
             "speech": {"spans": (listen.get("speech") or {}).get("spans"),
                        "emphasis": [{"w": w["w"], "t": w["t0"]} for w in listen.get("words") or [] if w.get("emphasis")]},
             "classes": listen.get("classes"), "music": {k: (listen.get("music") or {}).get(k)
                                                         for k in ("genre", "mood", "instruments", "key", "builds", "drops")}
             if listen.get("music") else None}
    depth = d.get("depth") or {}
    for sh in shots:
        ds = next((x for x in depth.get("shots") or [] if abs((x.get("t0") or 0) - sh["t0"]) < 0.2), None)
        sh["depth_layers"] = (ds or {}).get("layers")
    kind = d.get("kind") or {}
    fonts = d.get("fonts") or {}
    colours = {}
    rgb = lambda hx: tuple(int(hx[i:i + 2], 16) for i in (1, 3, 5))  # noqa: E731
    for t in tracks:
        for c in t.get("colours") or []:
            same = next((k for k in colours if max(abs(a - b) for a, b in zip(rgb(k), rgb(c["hex"]))) <= 30), None)
            k = same or c["hex"]  # near colours (codec noise, edges) are one swatch
            colours[k] = colours.get(k, 0) + c["share"]
    radii = sorted(t["radius_px"] for t in tracks if t.get("radius_px"))
    skin = {"colours": sorted(([k, _r(v, 3)] for k, v in colours.items()), key=lambda kv: -kv[1])[:8],
            "fonts": [f.get("family") or f.get("name") for f in (fonts.get("fonts") or fonts.get("texts") or [])][:6]
            if isinstance(fonts, dict) else [],
            "radius_px": radii[len(radii) // 2] if radii else None,
            "shadow": any(t.get("shadow") for t in tracks)}
    h = lay.get("height")
    w = lay.get("width")
    doc = {"schema": SCHEMA,
           "video": {"fps": _r(fps), "frames": n, "duration_s": _r(n / fps if fps else 0), "w": w, "h": h,
                     "kind": kind.get("kind"), "kind_mixed_with": kind.get("second") if kind.get("mixed") else None,
                     "profile": (kind.get("profile") or {}).get("kind")},
           "shots": shots, "transitions": trans, "tracks": tracks, "camera": cam, "audio": audio, "words": words,
           "sections": sections, "text": (d.get("text") or {}).get("layers"), "skin_hints": skin,
           "sync": sync.get("pairs") if sync else None, "missing": missing}
    return doc


def to_md(doc):
    v = doc["video"]
    L = [f"# Timeline ({v['duration_s']} s, {v['fps']} fps, {v['frames']} frames"
         + (f", {v['kind']}" if v.get("kind") else "") + ")", ""]
    if doc["missing"]:
        L += ["Missing parts: " + ", ".join(sorted(doc["missing"])), ""]
    for sh in doc["shots"]:
        tr = next((t for t in doc["transitions"] if t["f"] == sh["f0"]), None)
        head = f"## Shot {sh['i'] + 1}  {sh['t0']}-{sh['t1']} s"
        if tr:
            head += f"  (in by {tr['kind']}" + (f" {tr['dur_f']}f" if tr["dur_f"] else "") + ")"
        L.append(head)
        if sh.get("section") or sh.get("said"):
            L.append(f"{sh.get('section') or ''}  \"{sh.get('said') or ''}\"".strip())
        rows = sorted((t for t in doc["tracks"] if t["shot"] == sh["i"]), key=lambda t: (t["in_f"], -(t["z"] or 0)))
        for t in rows:
            en = t.get("enter") or {}
            q = "?" if (en.get("conf") is not None and en["conf"] < 0.6) else ""
            enter = f"{en.get('label')} {en.get('dur_f')}f {en.get('curve')}{q}" if en else "cut"
            ex = t.get("exit") or {}
            anc = t.get("anchor") or {}
            where = anc.get("place") or (f"attached {anc.get('to')}" if anc.get("kind") == "attached" else "")
            txt = f" \"{t['text']}\"" if t.get("text") else ""
            L.append(f"- {t['id']} {t['type']}{txt} z{t['z']}  f{t['in_f']}-{t['out_f']}  {where}  "
                     f"size {t.get('size_h')}  in: {enter}" + (f"  out: {ex.get('label')} {ex.get('dur_f')}f" if ex else ""))
        for c in doc["camera"]:
            if c["shot"] == sh["i"]:
                L.append(f"- camera {c['prop']} f{c['f0']} {c['dur_f']}f {c['curve']}")
        sf = [s for s in doc["audio"]["sfx"] if sh["t0"] <= (s["t"] or 0) < sh["t1"]]
        if sf:
            L.append("- sfx: " + ", ".join(f"{s['name']} @{s['t']}" for s in sf))
        L.append("")
    return "\n".join(L)


def validate(doc):
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA:
        return ["schema is not timeline/1"]
    errs = []
    for k in ("video", "shots", "transitions", "tracks", "camera", "audio", "words", "missing"):
        if k not in doc:
            errs.append(f"no {k}")
    for t in doc.get("tracks") or []:
        for k in ("id", "type", "in_f", "out_f", "keyframes"):
            if k not in t:
                errs.append(f"track {t.get('id')}: no {k}")
    return errs


def main(argv=None):
    store.print_utf8()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("pack", nargs="?")
    b.add_argument("--id")
    b.add_argument("--dir")
    c = sub.add_parser("check")
    c.add_argument("file")
    a = ap.parse_args(argv)
    if a.cmd == "check":
        doc = store.read_json(Path(a.file), None)
        errs = validate(doc)
        print("\n".join(errs) if errs else "ok")
        return 0 if not errs else 2
    adir = Path(a.dir) if a.dir else (Path(a.pack) / "analysis" / a.id if a.pack and a.id else None)
    if adir is None or not adir.is_dir():
        print("error: give <pack> --id <id>, or --dir <analysis dir>", file=sys.stderr)
        return 2
    try:
        doc = build(adir)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    store.write_json(adir / "timeline.json", doc)
    (adir / "TIMELINE.md").write_text(to_md(doc), encoding="utf-8")
    print(f"wrote {adir / 'timeline.json'}: {len(doc['shots'])} shots, {len(doc['tracks'])} tracks, "
          f"{len(doc['transitions'])} transitions; missing: {', '.join(sorted(doc['missing'])) or 'none'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
