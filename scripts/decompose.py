#!/usr/bin/env python3
"""Break a reference into its factors and lay each one out from the outside and from the inside.

Every measurement of style-lab looks at one layer. This tool puts them together per video, shot by shot and
element by element, so a style is learned as a set of factors and not as loose numbers:

  OUTSIDE = what the viewer gets and why: the content read (sections, beats, hooks, power words, what is on screen),
            the creator's visual ideas (creator.json: the line, the message, the translation, why this);
  INSIDE  = how it is made: cuts and their kind, camera moves, depth layers and depth of field, every element with
            its mask shape, depth order, speed curve per property, blur, arcs, parallax, follow-through, its font,
            the palette, the SFX (with their CLAP names), the beats and the words under the shot.

    decompose.py <pack> --id V01        write analysis/V01/factors.json and FACTORS.md
    decompose.py <pack> --all           every video, plus <pack>/factors-coverage.md (which factor is measured
                                        for which video, and the command that measures a missing one)

Reads what exists in analysis/<id>/ (measure, shots, motion, elements, masks, depth, sound, beats, look, content,
creator, fonts, words); a missing file leaves its factors empty and is listed under "missing" with its command.
Elements SAM marked as no real object (masks.json object false) are left out. Video-level rhythm factors:
cuts_on_beat (share of cuts within 2 frames of a beat) and cuts_on_word (share within 0.15 s of a word start).

Exit codes: 0 ok, 2 bad input (no pack, no such id).
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import store  # noqa: E402

SCHEMA = "factors/1"
SOURCES = {
    "measure": ("measure.json", "measure_video.py <video> --out analysis/<id>/measure.json --words words.json"),
    "shots": ("shots.json", "shots.py <video> --out analysis/<id>/shots.json --measure measure.json"),
    "motion": ("motion.json", "track_motion.py <video> --measure measure.json --out analysis/<id>/motion.json"),
    "elements": ("elements.json", "track_elements.py <video> --content content.json --measure measure.json "
                                  "--out analysis/<id>/elements.json"),
    "masks": ("masks.json", "masks.py <video> --elements elements.json --out analysis/<id>/masks.json"),
    "depth": ("depth.json", "depth.py <video> --out analysis/<id>/depth.json --measure measure.json "
                            "--elements elements.json --masks masks.json --content content.json"),
    "sound": ("sound.json", "sound_events.py <video> --out analysis/<id>/sound.json ..."),
    "beats": ("beats.json", "beats.py stems/rest.wav --out analysis/<id>/beats.json --sound sound.json"),
    "look": ("look.json", "look.py <video> --measure measure.json --out analysis/<id>/look.json"),
    "content": ("content.json", "content_read.py local|gemini <video> --pack <pack> --id <id>"),
    "creator": ("creator.json", "Claude writes it (references/creator-mind.md)"),
    "fonts": ("fonts.json", "font_id.py <video> --content content.json --out analysis/<id>/fonts.json"),
    "words": ("words.json", "transcribe_words.py <video> --out analysis/<id>/words.json"),
    "kind": ("kind.json", "video_kind.py <video> --measure measure.json --motion motion.json --listen listen.json "
                          "--out analysis/<id>/kind.json"),
    "listen": ("listen.json", "listen.py <video> --voice stems/voice.wav --rest stems/rest.wav --words words.json "
                              "--out analysis/<id>/listen.json"),
    "timeline": ("timeline.json", "layers.py, keyframes.py, then timeline.py build <pack> --id <id>"),
}
BEAT_TOL_F = 2
WORD_TOL_S = 0.15


class BadInput(ValueError):
    pass


def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def load(adir):
    out = {}
    for k, (fname, _) in SOURCES.items():
        v = store.read_json(adir / fname, None)
        if k == "content" and isinstance(v, dict) and v.get("status") != "done":
            v = None
        out[k] = v if isinstance(v, (dict, list)) else None
    return out


def _words(w):
    ws = (w or {}).get("words") if isinstance(w, dict) else w if isinstance(w, list) else []
    out = []
    for x in ws or []:
        if not isinstance(x, dict):
            continue
        s = x.get("s", x.get("start"))
        if not _num(s) and _num(x.get("start_ms")):
            s = x["start_ms"] / 1000.0
        txt = x.get("w") or x.get("word") or x.get("text")
        if _num(s) and txt:
            out.append((float(s), str(txt).strip()))
    return out


def _cuts(d):
    import fingerprint
    return [c for c in fingerprint.cuts_of(d.get("measure") or {}) if c.get("kind") != "jump"
            and _num(c.get("t"))]


def _duration(d):
    m = d.get("measure") or {}
    return float((m.get("video") or {}).get("duration_s") or 0.0)


def _fps(d):
    return float(((d.get("measure") or {}).get("video") or {}).get("fps") or 30.0)


def _overlap(a0, a1, b0, b1):
    return min(a1, b1) - max(a0, b0) > 0


def _beats(d):
    b = d.get("beats") or ((d.get("sound") or {}).get("beats_model") if isinstance(d.get("sound"), dict) else None)
    return [float(x) for x in (b or {}).get("beats") or [] if _num(x)] if isinstance(b, dict) else []


def element_rows(d, t0, t1, objects):
    el = d.get("elements") or {}
    masks = {m["id"]: m for m in (d.get("masks") or {}).get("elements") or [] if isinstance(m, dict)}
    fonts = (d.get("fonts") or {}).get("texts") or []
    depth_shots = (d.get("depth") or {}).get("shots") or []
    z = {}
    for s in depth_shots:
        if _overlap(s["t0"], s["t1"], t0, t1):
            for r in s.get("z_order") or []:
                z[r["id"]] = r
    rows = []
    for e in el.get("elements") or []:
        if not isinstance(e, dict) or not _num(e.get("t0")) or not _overlap(e["t0"], e.get("t1", e["t0"]), t0, t1):
            continue
        if objects.get(e["id"]) is False:
            continue
        mk = masks.get(e["id"]) or {}
        moves = [{"prop": m["prop"], "t0": m["t0"], "dur_f": m["dur_f"],
                  "curve": "custom" if m.get("custom_curve") else m.get("speed_curve") or m.get("ease_name"),
                  "nearest_library": m.get("speed_curve"), "ease": m.get("ease_name"),
                  **({"blur_drop": m["blur"]["sharpness_drop"]} if isinstance(m.get("blur"), dict) else {})}
                 for m in e.get("moves") or []]
        font = None
        if e.get("kind") in ("text", "text_hook"):
            near = [f for f in fonts if _num(f.get("t")) and t0 - 0.5 <= f["t"] <= t1 and f.get("results")]
            if near:
                font = {"closest": near[0]["results"][0]["family"], "guess": near[0].get("font_guess")}
        rows.append({"id": e["id"], "label": e.get("label", ""), "kind": e.get("kind", ""),
                     "on": [e["t0"], e.get("t1")], "entered_in_shot": e.get("entered_in_shot"),
                     "left_in_shot": e.get("left_in_shot"), "moves": moves, "arcs": e.get("arcs") or [],
                     "parallax": e.get("parallax"), "follow_through": e.get("follow_through") or [],
                     "mask": {k: mk.get(k) for k in ("fill", "shape_change", "occluded_at")} if mk else None,
                     "depth": z.get(e["id"]), "font": font})
    return rows


def shot_rows(d, objects):
    dur = _duration(d)
    cuts = _cuts(d)
    edges = [(0.0, None)] + [((c.get("t_end") or c["t"]), c) for c in cuts]
    fps = _fps(d)
    content = d.get("content") or {}
    creator = d.get("creator") or {}
    words = _words(d.get("words"))
    beats = _beats(d)
    sound = d.get("sound") if isinstance(d.get("sound"), dict) else {}
    clap = sound.get("sfx_clap") if isinstance(sound.get("sfx_clap"), list) else []
    shots_m = (d.get("measure") or {}).get("shots") or []
    motion = d.get("motion") if isinstance(d.get("motion"), dict) else {}
    depth_shots = (d.get("depth") or {}).get("shots") or []
    rows = []
    for k, (a, cut) in enumerate(edges):
        b = edges[k + 1][1]["t"] if k + 1 < len(edges) else dur
        if b - a <= 0.02:
            continue
        sec = next((s for s in content.get("sections") or [] if _num(s.get("start")) and s["start"] <= a + 0.05
                    and s.get("end", 1e9) > a), None)
        outside = {
            "section": sec.get("role") if sec else None,
            "beats": [x["what"] for x in content.get("beats") or [] if _num(x.get("start"))
                      and _overlap(x["start"], x.get("end", x["start"]), a, b)],
            "on_screen": next((f.get("read") for f in content.get("frames") or [] if _num(f.get("t"))
                               and a <= f["t"] < b and f.get("read")), None),
            "power_words": [w["word"] for w in content.get("power_words") or [] if _num(w.get("t")) and a <= w["t"] < b],
            "ideas": [{k2: v.get(k2) for k2 in ("line", "message", "translation", "principle", "why_this")}
                      for v in creator.get("visual_ideas") or [] if _num(v.get("t0"))
                      and _overlap(v["t0"], v.get("t1", v["t0"]), a, b)],
            "words": " ".join(w for s, w in words if a <= s < b)}
        pal = next((s.get("palette") for s in shots_m if _num(s.get("t0")) and abs(s["t0"] - a) < 0.1), None)
        dz = next((s for s in depth_shots if abs(s["t0"] - a) < 0.1 or _overlap(s["t0"], s["t1"], a, b)), None)
        inside = {
            "cut_in": None if cut is None else {"kind": cut.get("kind"), "dur_f": cut.get("dur_f")},
            "camera": [{"prop": c.get("prop"), "t0": c.get("t0"), "dur_f": c.get("dur_f"), "ease": c.get("ease_name")}
                       for c in motion.get("camera_moves") or [] if _num(c.get("t0")) and a <= c["t0"] < b],
            "depth": {k2: dz.get(k2) for k2 in ("layers", "dof_ratio", "depth_range", "person_depth")} if dz else None,
            "palette": [p.get("hex") for p in pal or []][:5],
            "elements": element_rows(d, a, b, objects),
            "sfx": [{"t": s["t"], "name": (clap[i].get("label") if i < len(clap) and (clap[i].get("p") or 0) >= 0.35
                                           else s.get("class_guess"))}
                    for i, s in enumerate(sound.get("sfx") or []) if _num(s.get("t")) and a <= s["t"] < b],
            "beats": sum(1 for x in beats if a <= x < b)}
        rows.append({"t0": round(a, 3), "t1": round(b, 3), "dur_s": round(b - a, 3),
                     "dur_f": int(round((b - a) * fps)), "outside": outside, "inside": inside})
    return rows


def rhythm(d):
    cuts = [c["t"] for c in _cuts(d)]
    beats = _beats(d)
    words = [s for s, _ in _words(d.get("words"))]
    fps = _fps(d)
    on_beat = (round(sum(1 for c in cuts if any(abs(c - b) * fps <= BEAT_TOL_F for b in beats)) / len(cuts), 3)
               if cuts and beats else None)
    on_word = (round(sum(1 for c in cuts if any(abs(c - w) <= WORD_TOL_S for w in words)) / len(cuts), 3)
               if cuts and words else None)
    dur = _duration(d)
    return {"cuts": len(cuts), "cuts_per_min": round(len(cuts) / dur * 60, 2) if dur else None,
            "cuts_on_beat": on_beat, "cuts_on_word": on_word, "bpm": (d.get("beats") or {}).get("bpm")
            if isinstance(d.get("beats"), dict) else None}


def timeline_summary(tl):
    """The recovered timeline in a few numbers: tracks by type, entrance labels, transitions by kind."""
    if not isinstance(tl, dict):
        return None
    types, enters, trans = {}, {}, {}
    for t in tl.get("tracks") or []:
        types[t["type"]] = types.get(t["type"], 0) + 1
        lab = (t.get("enter") or {}).get("label") or "cut"
        enters[lab] = enters.get(lab, 0) + 1
    for x in tl.get("transitions") or []:
        trans[x["kind"]] = trans.get(x["kind"], 0) + 1
    return {"tracks": len(tl.get("tracks") or []), "types": types, "enters": enters, "transitions": trans}


def decompose(adir):
    d = load(adir)
    if not isinstance(d.get("measure"), dict):
        raise BadInput(f"{adir.name}: measure.json is missing (run measure_video.py first)")
    objects = {m["id"]: m.get("object") for m in (d.get("masks") or {}).get("elements") or [] if isinstance(m, dict)}
    content = d.get("content") or {}
    creator = d.get("creator") or {}
    look = d.get("look") if isinstance(d.get("look"), dict) else {}
    sound = d.get("sound") if isinstance(d.get("sound"), dict) else {}
    doc = {"schema": SCHEMA, "id": adir.name, "duration_s": _duration(d),
           "outside": {"format": content.get("format"), "hooks": content.get("hooks"),
                       "spoken_hook": content.get("spoken_hook"),
                       "sections": [{k: s.get(k) for k in ("role", "start", "end", "text", "job")}
                                    for s in content.get("sections") or []],
                       "story": creator.get("story"), "inventory": content.get("inventory")},
           "inside": {"rhythm": rhythm(d), "loudness": ((d.get("measure") or {}).get("loudness") or {}).get("lufs"),
                      "music": {k: (sound.get("music") or {}).get(k) for k in ("present", "bpm", "ducking_db")}
                      if sound else None,
                      "look": (look.get("summary") or None),
                      "type": [{"text": t.get("text"), "closest": (t.get("results") or [{}])[0].get("family"),
                                "guess": t.get("font_guess")} for t in (d.get("fonts") or {}).get("texts") or []]},
           "shots": shot_rows(d, objects),
           "kind": {"kind": (d.get("kind") or {}).get("kind"), "mixed_with": (d.get("kind") or {}).get("second")
                    if (d.get("kind") or {}).get("mixed") else None,
                    "profile_ran": ((d.get("kind") or {}).get("profile") or {}).get("kind")} if d.get("kind") else None,
           "hearing": {k: (d.get("listen") or {}).get(k) for k in ("classes", "delivery", "quality", "speakers")}
           if d.get("listen") else None,
           "timeline": timeline_summary(d.get("timeline")),
           "measured": sorted(k for k, v in d.items() if v is not None),
           "missing": {k: SOURCES[k][1] for k, v in d.items() if v is None},
           "dropped_non_objects": sorted(k for k, v in objects.items() if v is False)}
    return doc


def to_md(doc):
    L = [f"# Factors of {doc['id']} ({doc['duration_s']:.1f} s)", "",
         "Outside = what the viewer gets and why. Inside = how it is made. Measured, never scored.", ""]
    o, i = doc["outside"], doc["inside"]
    if doc.get("kind"):
        k = doc["kind"]
        L.append(f"**Video kind:** {k['kind']}" + (f" (mixed with {k['mixed_with']})" if k.get("mixed_with") else "")
                 + f"; analysis profile that ran: {k.get('profile_ran') or 'none'}")
    if doc.get("timeline"):
        t = doc["timeline"]
        L.append(f"**Timeline:** {t['tracks']} tracks {t['types']}; entrances {t['enters']}; "
                 f"transitions {t['transitions']}")
    if o.get("format"):
        L.append(f"**Format:** {o['format']}")
    sh = o.get("spoken_hook") or {}
    if sh.get("text"):
        L.append(f"**Spoken hook:** \"{sh['text']}\" ({sh.get('pattern')}, ends {sh.get('end')} s)")
    r = i["rhythm"]
    L += [f"**Rhythm:** {r['cuts']} cuts ({r['cuts_per_min']}/min), on a beat {r['cuts_on_beat']}, "
          f"on a word start {r['cuts_on_word']}, bpm {r['bpm']}", ""]
    for k, s in enumerate(doc["shots"], 1):
        so, si = s["outside"], s["inside"]
        L.append(f"## Shot {k}: {s['t0']:.2f}-{s['t1']:.2f} s ({s['dur_f']} f)")
        L.append(f"- outside: {so.get('section') or '-'}; {'; '.join(so['beats']) or so.get('on_screen') or '-'}"
                 + (f"; power words {', '.join(so['power_words'])}" if so["power_words"] else ""))
        for idea in so["ideas"]:
            L.append(f"  - idea: {idea.get('message')} -> {idea.get('translation')} (why: {idea.get('why_this')})")
        cut = si.get("cut_in")
        dz = si.get("depth") or {}
        L.append(f"- inside: cut in {cut['kind'] if cut else 'start'}; camera "
                 f"{', '.join(c['prop'] or '?' for c in si['camera']) or 'still'}; depth layers {dz.get('layers')}, "
                 f"dof {dz.get('dof_ratio')}; palette {' '.join(si['palette'])}; beats {si['beats']}; sfx "
                 f"{', '.join(str(x['name']) for x in si['sfx']) or '-'}")
        for e in si["elements"]:
            mv = ", ".join(f"{m['prop']} {m['dur_f']}f {m['curve']}" for m in e["moves"][:6]) or "still"
            extra = []
            if e.get("depth"):
                extra.append(f"depth {e['depth']['depth']} ({e['depth'].get('vs_person') or '-'} vs person)")
            if e.get("mask") and e["mask"].get("shape_change"):
                extra.append(f"shape change {e['mask']['shape_change']}")
            if e.get("font"):
                extra.append(f"font {e['font']['closest']}")
            L.append(f"  - {e['kind'] or 'element'} \"{e['label']}\": {mv}" + (f"; {'; '.join(extra)}" if extra else ""))
        L.append("")
    if doc["missing"]:
        L += ["## Missing factors", ""] + [f"- {k}: `{v}`" for k, v in doc["missing"].items()]
    return "\n".join(L) + "\n"


def main(argv=None):
    store.print_utf8()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pack")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--id")
    g.add_argument("--all", action="store_true")
    a = ap.parse_args(argv)
    root = Path(a.pack) / "analysis"
    if not root.is_dir():
        print(f"error: no analysis folder in {a.pack}", file=sys.stderr)
        return 2
    ids = [a.id] if a.id else sorted(p.name for p in root.iterdir() if not p.name.startswith(("_", "."))
                                    and (p / "measure.json").is_file())
    cov = {}
    for vid in ids:
        adir = root / vid
        if not adir.is_dir():
            print(f"error: no analysis folder for {vid}", file=sys.stderr)
            return 2
        try:
            doc = decompose(adir)
        except BadInput as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
        store.write_json(adir / "factors.json", doc)
        (adir / "FACTORS.md").write_text(to_md(doc), encoding="utf-8")
        cov[vid] = doc
        n_el = sum(len(s["inside"]["elements"]) for s in doc["shots"])
        print(f"{vid}: {len(doc['shots'])} shots, {n_el} element appearances, missing: "
              f"{', '.join(doc['missing']) or 'none'}")
    if a.all:
        keys = list(SOURCES)
        L = ["# Factor coverage", "", "| video | " + " | ".join(keys) + " |", "|---|" + "---|" * len(keys)]
        for vid, doc in cov.items():
            L.append(f"| {vid} | " + " | ".join("✓" if k in doc["measured"] else "-" for k in keys) + " |")
        L += ["", "Commands for a missing factor:", ""] + [f"- {k}: `{v[1]}`" for k, v in SOURCES.items()]
        (Path(a.pack) / "factors-coverage.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(store.exit_on_lock_timeout(main))
