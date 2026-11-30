#!/usr/bin/env python3
"""The edit score: one edit written for a language model to read and write. timeline.json stays the full measured
record (per-frame data, for tools); the score is the same edit in a few hundred lines of plain text, built so a
model can understand it, change it and apply it to a new video.

    score.py from-timeline <pack> --id V01           analysis/V01/edit.score (+ edit.score.json)
    score.py from-timeline --dir <analysis dir>      the same for any analysis folder
    score.py check <file.score> [--style <pack>]     parse; every pattern, curve, anchor, trigger and skin role
                                                     must resolve; with --style also density, pattern mix and sync
                                                     offsets against the style's spread
    score.py to-json <file.score> [--out f.json]     the JSON form (lossless both ways)
    score.py from-json <f.json> [--out f.score]
    score.py diff <A.score> <B.score>                what differs ("planned X, built Y"; "the style does X, the
                                                     draft does Y")
    score.py new <pack> --words <our words.json> [--client slug] [--listen listen.json] [--beats beats.json]
                 --out plan.score                    the style's pattern definitions, the skin (mapped to the
                                                     client), our words, stress and beats as triggers; Claude
                                                     writes the calls (which pattern on which line, by its `when`)
    score.py compile <plan.score> --project <hyperframes project> [--pack <pack>] [--only 3]
                                                     every call to its kit component at the resolved time

Design rules (why a model can use it):
  - Patterns are functions, the score is calls: `def P3 ...` lines hold a pattern's structure; an event says
    `pattern=P3` and fills its slots. A reference and our video differ only in slots and triggers.
  - Relative, never absolute: time is a trigger plus frames (`on=word:"value"-2f`, `on=beat:3+0f`,
    `on=after:L2.in+4f`, `on=at:3.20s` only when nothing explains it); place is an anchor (`anchor="bottom left
    third"`, `anchor=attached:L1`, `anchor="above face"`) with size in % of the frame height; motion is a named
    curve of the motion-speeds library (or `custom#L3.y` pointing into timeline.json) and a length in frames.
  - Meaning beside mechanics: a shot line carries the section, the line said and `why` (Claude fills it from the
    content read); an event carries how it is made.
  - Uncertainty is written: `?` after a value measured with low confidence (conf under 0.6), `~` for approximate,
    a part the tools could not explain is a `raw` line with a pointer, never dropped or invented.
  - Skin is separate: a `skin` block (colours, fonts, radius, shadow) that events name by role (`colour=c1`), so
    applying to a client swaps one block.

Text grammar (one statement per line; `#` comments; values are bare tokens or "quoted" JSON strings):
  score 1 video=V01 aspect=9:16 fps=30 dur=7.40s kind=motion_graphics
  skin c1=#181213 c2=#C0ADB3 radius=16px shadow=yes font.big=? font.small=?
  def P1 kind=graphic slot=icon anchor="bottom centre" size=7.5%h enter=pop-overshoot/12f/back.out-2.2
      hold=2.10s exit=cut on=beat seen=3 when="?"
  shot 1 t=0.00-4.13 in=hard section=hook said="..." why="?"
    ev L0 pattern=P1 text="..." on=word:"price"-2f anchor="bottom left third" size=7.5%h
       enter=pop-overshoot/12f/back.out-2.2? out=fade/6f z=1 colour=c1
    cam scale 1->1.12 f=30 dur=20f curve=ease-out
    sfx whoosh t=1.18s p=0.62
    raw L7 see=timeline.json#tracks/L7 why="no entrance measured"
  words [w t stress] ... (in `new` plans: the triggers available)

Exit codes: 0 ok, 1 check found problems / diff found differences, 2 bad input.
"""
import argparse
import json
import re
import shlex
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import store  # noqa: E402

SCHEMA = "score/1"
UNSURE = 0.6
TRIGGERS = ("word", "stress", "beat", "downbeat", "sfx", "cut", "after", "at", "layer_in", "time")
PLACES = re.compile(r"^(top|middle|bottom) (left third|centre|right third)$|^(above|below|left of|right of|over) face$"
                    r"|^attached:\S+$|^full frame$|^\?$")


# ------------------------------------------------------------------ from a timeline

def _fmt_s(x):
    return f"{float(x):.2f}s"


def trigger_text(tr, fps, in_f):
    if not tr or tr.get("kind") in (None, "time"):
        return f"at:{_fmt_s(in_f / fps)}"
    off = int(tr.get("offset_f") or 0)
    ref = tr.get("ref")
    sign = "+" if off >= 0 else "-"
    if tr["kind"] in ("word", "stress"):
        return f"{tr['kind']}:{json.dumps(str(ref), ensure_ascii=False)}{sign}{abs(off)}f"
    if tr["kind"] == "layer_in":
        return f"after:{ref}.in{sign}{abs(off)}f"
    return f"{tr['kind']}:{ref}{sign}{abs(off)}f"


def move_text(m, fallback_id=None):
    if not m:
        return "cut"
    curve = m.get("curve") or "custom"
    if curve == "custom" and fallback_id:
        curve = f"custom#{fallback_id}"
    q = "?" if (m.get("conf") is not None and m["conf"] < UNSURE) else ""
    return f"{m.get('label') or 'cut'}/{m.get('dur_f')}f/{curve}{q}"


def from_timeline(adir, patterns=None):
    import patterns as PT
    adir = Path(adir)
    tl = store.read_json(adir / "timeline.json", None)
    if not tl:
        raise ValueError(f"no timeline.json in {adir} (timeline.py build)")
    v = tl["video"]
    fps = v.get("fps") or 30.0
    pats = (patterns or {}).get("patterns") or []
    by_key = {tuple(p["key"]): p for p in pats}
    skin = {}
    for i, (hx, _sh) in enumerate((tl.get("skin_hints") or {}).get("colours") or []):
        skin[f"c{i + 1}"] = hx
    sk = tl.get("skin_hints") or {}
    if sk.get("radius_px") is not None:
        skin["radius"] = f"{sk['radius_px']}px"
    skin["shadow"] = "yes" if sk.get("shadow") else "no"
    for i, f in enumerate(sk.get("fonts") or []):
        skin[f"font.{i + 1}"] = f
    colour_role = {hx: k for k, hx in skin.items() if k.startswith("c")}
    used = set()
    shots = []
    for sh in tl["shots"]:
        tr = next((t for t in tl["transitions"] if t["f"] == sh["f0"]), None)
        evs = []
        for t in sorted((t for t in tl["tracks"] if t["shot"] == sh["i"]), key=lambda t: t["in_f"]):
            k = tuple(PT.key_of(t))
            p = by_key.get(k)
            if p:
                used.add(p["id"])
            en = t.get("enter")
            if not t.get("keyframes") and not en and t["type"] != "overlay":
                evs.append({"raw": t["id"], "see": f"timeline.json#tracks/{t['id']}", "why": "no keyframes measured"})
                continue
            anc = t.get("anchor") or {}
            place = anc.get("place") if anc.get("kind") in ("frame", "face") else \
                f"attached:{anc.get('to')}" if anc.get("kind") == "attached" else "?"
            col = next((colour_role[c["hex"]] for c in t.get("colours") or [] if c["hex"] in colour_role), None)
            evs.append({"id": t["id"], "pattern": p["id"] if p else None, "type": t["type"], "text": t.get("text"),
                        "on": trigger_text(t.get("trigger"), fps, t["in_f"]), "anchor": place,
                        "size": f"{round(100 * (t.get('size_h') or 0), 1)}%h",
                        "enter": move_text(en, f"{t['id']}.enter"), "out": move_text(t.get("exit")),
                        "z": t.get("z"), "colour": col,
                        "hold": _fmt_s(((t.get("exit") or {}).get("f0", t["out_f"]) - (en or {}).get("f0", t["in_f"])
                                        - (en or {}).get("dur_f", 0)) / fps)})
        cams = [{"prop": c["prop"], "f": c["f0"], "dur": f"{c['dur_f']}f", "delta": c.get("delta"),
                 "curve": c.get("curve") or "?"} for c in tl.get("camera") or [] if c.get("shot") == sh["i"]]
        sfx = [{"name": s.get("name") or "?", "t": _fmt_s(s["t"]), "p": s.get("p")}
               for s in (tl.get("audio") or {}).get("sfx") or [] if sh["t0"] <= (s.get("t") or 0) < sh["t1"]]
        shots.append({"i": sh["i"] + 1, "t": f"{sh['t0']:.2f}-{sh['t1']:.2f}",
                      "in": (tr or {}).get("kind", "start") if sh["i"] else "start",
                      "section": sh.get("section") or "?", "said": sh.get("said") or "", "why": "?",
                      "events": evs, "cams": cams, "sfx": sfx})
    defs = []
    for p in pats:
        if p["id"] not in used:
            continue
        defs.append(pattern_def(p))
    return {"schema": SCHEMA, "video": {"id": adir.name, "aspect": aspect(v), "fps": fps,
                                        "dur": _fmt_s(v.get("duration_s") or 0), "kind": v.get("kind") or "?"},
            "skin": skin, "defs": defs, "shots": shots, "words": None}


def aspect(v):
    w, h = v.get("w") or 9, v.get("h") or 16
    from math import gcd
    g = gcd(int(w), int(h)) or 1
    a = f"{int(w) // g}:{int(h) // g}"
    return {"360:640": "9:16", "45:80": "9:16"}.get(a, a)


def pattern_def(p):
    s = p["structure"]
    en = s["enter"]
    curve = (en.get("curves") or [["?", 0]])[0][0]
    return {"id": p["id"], "name": p.get("name"), "kind": p["kind"],
            "slot": ",".join(x["name"] for x in p.get("slots") or []) or "-",
            "anchor": s["anchor"]["place"] if s["anchor"]["kind"] in ("frame", "face") else s["anchor"]["kind"],
            "size": f"{round(100 * ((s['size'].get('h') or {}).get('median') or 0), 1)}%h",
            "enter": f"{en['label']}/{int((en.get('dur_f') or {}).get('median') or 0)}f/{curve}",
            "hold": _fmt_s((s.get("hold_s") or {}).get("median") or 0),
            "exit": s["exit"]["label"], "on": s["trigger"]["kind"], "seen": len(p["seen_in"]),
            "proven": p.get("proven"), "when": p.get("when") or "?"}


# ------------------------------------------------------------------ text <-> json

def _val(v):
    if v is None:
        return "-"
    if isinstance(v, bool):
        return "yes" if v else "no"
    s = str(v)
    if s == "" or re.search(r"[\s\"=#]", s):
        return json.dumps(s, ensure_ascii=False)
    return s


def _pairs(d, order):
    return " ".join(f"{k}={_val(d.get(k))}" for k in order if k in d)


EV_KEYS = ["pattern", "type", "text", "on", "anchor", "size", "enter", "hold", "out", "z", "colour"]
DEF_KEYS = ["name", "kind", "slot", "anchor", "size", "enter", "hold", "exit", "on", "seen", "proven", "when"]
SHOT_KEYS = ["t", "in", "section", "said", "why"]
CAM_KEYS = ["f", "dur", "delta", "curve"]


def to_text(doc):
    v = doc["video"]
    L = [f"score 1 video={_val(v['id'])} aspect={v['aspect']} fps={v['fps']} dur={v['dur']} kind={_val(v['kind'])}",
         "skin " + " ".join(f"{k}={_val(x)}" for k, x in doc["skin"].items())]
    for d in doc["defs"]:
        L.append(f"def {d['id']} " + _pairs(d, DEF_KEYS))
    for sh in doc["shots"]:
        L.append(f"shot {sh['i']} " + _pairs(sh, SHOT_KEYS))
        for e in sh["events"]:
            if "raw" in e:
                L.append(f"  raw {e['raw']} see={_val(e['see'])} why={_val(e['why'])}")
            else:
                L.append(f"  ev {e['id']} " + _pairs(e, EV_KEYS))
        for c in sh.get("cams") or []:
            L.append(f"  cam {c['prop']} " + _pairs(c, CAM_KEYS))
        for s in sh.get("sfx") or []:
            L.append(f"  sfx {_val(s['name'])} t={s['t']} p={_val(s.get('p'))}")
    for w in doc.get("words") or []:
        L.append(f"word {_val(w['w'])} t={w['t']} stress={_val(w.get('stress'))}")
    return "\n".join(L) + "\n"


def _parse_val(s):
    if s == "-":
        return None
    if s.startswith('"'):
        return json.loads(s)
    if s in ("yes", "no"):
        return s == "yes"
    if re.fullmatch(r"-?\d+", s):
        return int(s)
    if re.fullmatch(r"-?\d+\.\d+", s):
        return float(s)
    return s


def _kv(tokens):
    out = {}
    for t in tokens:
        k, _, v = t.partition("=")
        out[k] = _parse_val(v)
    return out


def _split(line):
    """shlex with JSON-quoted values kept intact."""
    toks, cur, i, q = [], "", 0, False
    while i < len(line):
        c = line[i]
        if q:
            cur += c
            if c == "\\" and i + 1 < len(line):
                cur += line[i + 1]
                i += 1
            elif c == '"':
                q = False
        elif c == '"':
            q = True
            cur += c
        elif c.isspace():
            if cur:
                toks.append(cur)
                cur = ""
        else:
            cur += c
        i += 1
    if cur:
        toks.append(cur)
    return toks


def from_text(text):
    doc = {"schema": SCHEMA, "video": None, "skin": {}, "defs": [], "shots": [], "words": None}
    shot = None
    for ln, raw in enumerate(text.splitlines(), 1):
        line = raw.split(" #")[0].rstrip() if not raw.lstrip().startswith("#") else ""
        if not line.strip():
            continue
        t = _split(line.strip())
        head = t[0]
        if head == "score":
            kv = _kv(t[2:])
            doc["video"] = {"id": kv.get("video"), "aspect": kv.get("aspect"), "fps": kv.get("fps"),
                            "dur": kv.get("dur"), "kind": kv.get("kind")}
        elif head == "skin":
            doc["skin"] = {k: (v if not isinstance(v, bool) else ("yes" if v else "no")) for k, v in _kv(t[1:]).items()}
        elif head == "def":
            d = {"id": t[1]}
            d.update(_kv(t[2:]))
            doc["defs"].append(d)
        elif head == "shot":
            shot = {"i": int(t[1])}
            shot.update(_kv(t[2:]))
            shot.update(events=[], cams=[], sfx=[])
            doc["shots"].append(shot)
        elif head in ("ev", "raw", "cam", "sfx"):
            if shot is None:
                raise ValueError(f"line {ln}: {head} before any shot")
            if head == "ev":
                e = {"id": t[1]}
                e.update(_kv(t[2:]))
                shot["events"].append(e)
            elif head == "raw":
                kv = _kv(t[2:])
                shot["events"].append({"raw": t[1], "see": kv.get("see"), "why": kv.get("why")})
            elif head == "cam":
                c = {"prop": t[1]}
                c.update(_kv(t[2:]))
                shot["cams"].append(c)
            else:
                kv = _kv(t[2:])
                shot["sfx"].append({"name": _parse_val(t[1]), "t": kv.get("t"), "p": kv.get("p")})
        elif head == "word":
            kv = _kv(t[2:])
            doc["words"] = doc["words"] or []
            doc["words"].append({"w": _parse_val(t[1]), "t": kv.get("t"), "stress": kv.get("stress")})
        else:
            raise ValueError(f"line {ln}: unknown statement {head!r}")
    if doc["video"] is None:
        raise ValueError("no `score` header line")
    return doc


def normalise(doc):
    """The JSON form as the text form gives it back (for round-trip comparison)."""
    return from_text(to_text(doc))


# ------------------------------------------------------------------ check, diff

def curve_ids():
    try:
        import track_elements as te
        spd = te._speeds()
        return {c["id"] for c in spd[2]["curves"]} if spd else None
    except Exception:
        return None


def check(doc, style=None):
    errs, notes = [], []
    defs = {d["id"] for d in doc["defs"]}
    ids = curve_ids()
    roles = set(doc["skin"])
    seen = set()
    for sh in doc["shots"]:
        for e in sh["events"]:
            if "raw" in e:
                continue
            seen.add(e["id"])
            if e.get("pattern") and e["pattern"] not in defs:
                errs.append(f"shot {sh['i']} {e['id']}: pattern {e['pattern']} has no def")
            on = str(e.get("on") or "")
            kind = on.split(":")[0]
            if kind not in TRIGGERS:
                errs.append(f"shot {sh['i']} {e['id']}: unknown trigger {on!r}")
            if kind == "after":
                ref = on.split(":")[1].split(".")[0]
                if ref not in seen and not any(ref == x.get("id") for s in doc["shots"] for x in s["events"]):
                    errs.append(f"shot {sh['i']} {e['id']}: trigger refers to unknown event {ref}")
            anc = str(e.get("anchor") or "?")
            if not PLACES.match(anc):
                errs.append(f"shot {sh['i']} {e['id']}: unknown anchor {anc!r}")
            for k in ("enter", "out"):
                mv = str(e.get(k) or "cut")
                if mv == "cut":
                    continue
                parts = mv.rstrip("?~").split("/")
                if len(parts) != 3:
                    errs.append(f"shot {sh['i']} {e['id']}: {k} {mv!r} is not label/Nf/curve")
                    continue
                c = parts[2]
                if ids is not None and not c.startswith("custom") and c not in ids and c != "?":
                    errs.append(f"shot {sh['i']} {e['id']}: curve {c} is not in the motion-speeds library")
            col = e.get("colour")
            if col and col not in roles:
                errs.append(f"shot {sh['i']} {e['id']}: skin role {col} is not in the skin block")
            if str(e.get("enter") or "").endswith("?"):
                notes.append(f"shot {sh['i']} {e['id']}: entrance measured with low confidence")
    if style:
        errs += style_check(doc, style, notes)
    return errs, notes


def _secs(s):
    try:
        return float(str(s).rstrip("s"))
    except ValueError:
        return None


def style_check(doc, pack, notes):
    """Density, pattern mix and trigger offsets of a plan against the style's own scores."""
    import numpy as np
    errs = []
    refs = []
    for p in sorted((Path(pack) / "analysis").glob("*/edit.score")):
        try:
            refs.append(from_text(p.read_text(encoding="utf-8")))
        except ValueError:
            continue
    if not refs:
        notes.append("no analysis/*/edit.score in the style: run score.py from-timeline first")
        return errs

    def density(d):
        n = sum(1 for s in d["shots"] for e in s["events"] if "raw" not in e)
        return n / max(0.5, _secs(d["video"]["dur"]) or 1)
    dens = [density(r) for r in refs]
    lo, hi = np.percentile(dens, 10), np.percentile(dens, 90)
    me = density(doc)
    if me < lo * 0.85 or me > hi * 1.15:
        errs.append(f"density {me:.2f} events/s is outside the style's {lo:.2f}-{hi:.2f}")
    mix_ref = {}
    for r in refs:
        for s in r["shots"]:
            for e in s["events"]:
                if e.get("pattern"):
                    mix_ref[e["pattern"]] = mix_ref.get(e["pattern"], 0) + 1
    mine = [e.get("pattern") for s in doc["shots"] for e in s["events"] if "raw" not in e]
    unknown = sorted({m for m in mine if m and m not in mix_ref})
    if unknown:
        notes.append(f"patterns the style never used in its references: {', '.join(unknown)}")
    offs_ref = [int(m.group(2) + m.group(3)) for r in refs for s in r["shots"] for e in s["events"]
                for m in [re.search(r"^(word|stress):.*?([+-])(\d+)f$", str(e.get("on") or ""))] if m]
    if offs_ref:
        a, b = np.percentile(offs_ref, 10), np.percentile(offs_ref, 90)
        for s in doc["shots"]:
            for e in s["events"]:
                m = re.search(r"^(word|stress):.*?([+-])(\d+)f$", str(e.get("on") or ""))
                if m and not (a - 1 <= int(m.group(2) + m.group(3)) <= b + 1):
                    errs.append(f"shot {s['i']} {e['id']}: word offset {m.group(2)}{m.group(3)}f is outside the "
                                f"style's {a:.0f}..{b:.0f}f")
    return errs


def diff(a, b):
    out = []
    ea = {e["id"]: (s["i"], e) for s in a["shots"] for e in s["events"] if "raw" not in e}
    eb = {e["id"]: (s["i"], e) for s in b["shots"] for e in s["events"] if "raw" not in e}
    # match by pattern + order when ids differ (a plan and a draft name layers differently)
    pa = [(s["i"], e) for s in a["shots"] for e in s["events"] if "raw" not in e]
    pb = [(s["i"], e) for s in b["shots"] for e in s["events"] if "raw" not in e]
    used = set()
    for si, e in pa:
        cand = [k for k, (sj, f) in enumerate(pb) if k not in used and (f.get("pattern") == e.get("pattern") or
                                                                         f["id"] == e["id"])]
        if not cand:
            out.append(f"shot {si}: {e['id']} ({e.get('pattern') or e.get('type')}) is in A, not in B")
            continue
        k = min(cand, key=lambda k: abs(pb[k][0] - si))
        used.add(k)
        f = pb[k][1]
        for key in ("on", "anchor", "size", "enter", "out", "z", "colour", "text"):
            if str(e.get(key)) != str(f.get(key)):
                out.append(f"shot {si} {e['id']}->{f['id']}: {key} A {e.get(key)} / B {f.get(key)}")
    for k, (sj, f) in enumerate(pb):
        if k not in used:
            out.append(f"shot {sj}: {f['id']} ({f.get('pattern') or f.get('type')}) is in B, not in A")
    for k in sorted(set(a["skin"]) | set(b["skin"])):
        if a["skin"].get(k) != b["skin"].get(k):
            out.append(f"skin {k}: A {a['skin'].get(k)} / B {b['skin'].get(k)}")
    return out


# ------------------------------------------------------------------ new plan, compile

def new_plan(pack, words, client=None, listen=None, beats=None):
    import patterns as PT
    import timeline as TL
    pdoc = store.read_json(Path(pack) / "patterns.json", None)
    if not pdoc:
        raise ValueError(f"no patterns.json in {pack} (patterns.py mine)")
    skin = {}
    cols = {}
    for p in pdoc["patterns"]:
        for hx, sh in p["skin"].get("colours") or []:
            cols[hx] = cols.get(hx, 0) + sh
    for i, (hx, _v) in enumerate(sorted(cols.items(), key=lambda kv: -kv[1])[:6]):
        skin[f"c{i + 1}"] = hx
    if client:
        cs = PT.client_skin(client)
        skin = {f"c{i + 1}": hx for i, hx in enumerate(v for v in cs["colours"].values() if v)}
        for k, f in (cs.get("fonts") or {}).items():
            skin[f"font.{k}"] = f
    stress = {(w["w"], round(w["t0"], 2)) for w in (listen or {}).get("words") or [] if w.get("emphasis")}
    ws = [{"w": w["w"], "t": _fmt_s(w["t0"]), "stress": (w["w"], round(w["t0"], 2)) in stress}
          for w in TL.words_of(words)]
    dur = max([_secs(w["t"]) for w in ws] or [0]) + 0.6
    doc = {"schema": SCHEMA, "video": {"id": "plan", "aspect": "9:16", "fps": 30, "dur": _fmt_s(dur), "kind": "?"},
           "skin": skin, "defs": [pattern_def(p) for p in pdoc["patterns"]], "shots": [], "words": ws}
    text = to_text(doc)
    text += ("# Claude: write `shot` lines (section, said, why) and `ev` calls of the defs above on the words'\n"
             "# triggers (on=word:\"...\"+Nf / stress / beat), by each def's `when`; then score.py check --style.\n")
    if beats:
        text += "# beats: " + " ".join(f"{b:.2f}" for b in (beats.get("beats") or [])[:64]) + "\n"
    return text


def resolve_time(on, words, beats, done, fps):
    kind, _, rest = str(on).partition(":")
    m = re.search(r"([+-])(\d+)f$", rest)
    off = (int(m.group(2)) * (1 if m.group(1) == "+" else -1)) / fps if m else 0.0
    ref = rest[:m.start()] if m else rest
    if kind == "at":
        return _secs(ref)
    if kind in ("word", "stress"):
        target = json.loads(ref) if ref.startswith('"') else ref
        hit = next((w for w in words if w["w"] == target), None)
        return None if hit is None else (_secs(hit["t"]) or 0) + off
    if kind in ("beat", "downbeat"):
        try:
            return beats[int(ref)] + off
        except (ValueError, IndexError):
            return None
    if kind == "after":
        rid = ref.split(".")[0]
        return None if rid not in done else done[rid] + off
    return None


def compile_score(doc, project, pack=None, only=None, beats=None):
    fps = float(doc["video"].get("fps") or 30)
    words = doc.get("words") or []
    done, inst, todo = {}, [], []
    kit = Path(pack) / "kit" if pack else None
    pdoc = store.read_json(Path(pack) / "patterns.json", None) if pack else None
    for sh in doc["shots"]:
        if only and sh["i"] != only:
            continue
        t_shot = _secs(str(sh.get("t", "0-0")).split("-")[0]) or 0.0
        for e in sh["events"]:
            if "raw" in e:
                continue
            t = resolve_time(e.get("on"), words, beats or [], done, fps)
            t = t_shot if t is None else t
            done[e["id"]] = t
            comp = kit / e["pattern"] / "component.js" if (kit and e.get("pattern")) else None
            proven = next((p.get("proven") for p in (pdoc or {}).get("patterns") or [] if p["id"] == e.get("pattern")),
                          None)
            row = {"id": e["id"], "pattern": e.get("pattern"), "at_s": round(t, 3), "params": e,
                   "component": str(comp) if comp and comp.is_file() else None, "proven": proven}
            if row["component"] is None:
                d = next((x for x in doc["defs"] if x["id"] == e.get("pattern")), None)
                todo.append({"id": e["id"], "pattern": e.get("pattern"), "structure": d or e})
            inst.append(row)
    out = Path(project) / "score"
    out.mkdir(parents=True, exist_ok=True)
    store.write_json(out / "instances.json", {"schema": "score_instances/1", "instances": inst, "to_build": todo})
    js = ["// generated by score.py compile: one entry per call; each kit component exports build(root, params, tl, at)",
          "export function addScore(root, tl, kit) {"]
    for r in inst:
        if r["component"]:
            js.append(f"  kit[{json.dumps(r['pattern'])}].build(root, {json.dumps(r['params'], ensure_ascii=False)}, "
                      f"tl, {r['at_s']});")
        else:
            js.append(f"  // to build: {r['id']} ({r['pattern']}) at {r['at_s']}s - no component in the kit yet")
    js.append("}")
    (out / "score-timeline.js").write_text("\n".join(js) + "\n", encoding="utf-8")
    return inst, todo


# ------------------------------------------------------------------ cli

def _read_score(p):
    p = Path(p)
    if p.suffix == ".json":
        return store.read_json(p, None)
    return from_text(p.read_text(encoding="utf-8"))


def main(argv=None):
    store.print_utf8()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("from-timeline")
    f.add_argument("pack", nargs="?")
    f.add_argument("--id")
    f.add_argument("--dir")
    c = sub.add_parser("check")
    c.add_argument("file")
    c.add_argument("--style")
    tj = sub.add_parser("to-json")
    tj.add_argument("file")
    tj.add_argument("--out")
    fj = sub.add_parser("from-json")
    fj.add_argument("file")
    fj.add_argument("--out")
    d = sub.add_parser("diff")
    d.add_argument("a")
    d.add_argument("b")
    n = sub.add_parser("new")
    n.add_argument("pack")
    n.add_argument("--words", required=True)
    n.add_argument("--client")
    n.add_argument("--listen")
    n.add_argument("--beats")
    n.add_argument("--out", required=True)
    cp = sub.add_parser("compile")
    cp.add_argument("file")
    cp.add_argument("--project", required=True)
    cp.add_argument("--pack")
    cp.add_argument("--only", type=int)
    cp.add_argument("--beats")
    a = ap.parse_args(argv)
    rd = lambda p: store.read_json(Path(p), None) if p and Path(p).is_file() else None  # noqa: E731
    try:
        if a.cmd == "from-timeline":
            adir = Path(a.dir) if a.dir else (Path(a.pack) / "analysis" / a.id if a.pack and a.id else None)
            if adir is None or not adir.is_dir():
                print("error: give <pack> --id <id>, or --dir", file=sys.stderr)
                return 2
            pats = rd(Path(a.pack) / "patterns.json") if a.pack else None
            doc = from_timeline(adir, pats)
            text = to_text(doc)
            (adir / "edit.score").write_text(text, encoding="utf-8")
            store.write_json(adir / "edit.score.json", doc)
            back = from_text(text)
            same = back == normalise(doc)
            print(f"wrote {adir / 'edit.score'}: {len(text.splitlines())} lines, {len(doc['defs'])} pattern defs, "
                  f"{sum(len(s['events']) for s in doc['shots'])} events; round trip {'ok' if same else 'DIFFERS'}")
            return 0 if same else 1
        if a.cmd == "check":
            doc = _read_score(a.file)
            errs, notes = check(doc, a.style)
            for e in errs:
                print("error: " + e)
            for x in notes:
                print("note: " + x)
            rt = from_text(to_text(doc)) == normalise(doc)
            print(("ok" if not errs else f"{len(errs)} problems") + f"; round trip {'ok' if rt else 'DIFFERS'}")
            return 0 if not errs and rt else 1
        if a.cmd == "to-json":
            doc = _read_score(a.file)
            s = json.dumps(doc, ensure_ascii=False, indent=1)
            if a.out:
                Path(a.out).write_text(s, encoding="utf-8")
            else:
                print(s)
            return 0
        if a.cmd == "from-json":
            doc = rd(a.file)
            if not doc:
                print("error: not a score json", file=sys.stderr)
                return 2
            t = to_text(doc)
            if a.out:
                Path(a.out).write_text(t, encoding="utf-8")
            else:
                print(t, end="")
            return 0
        if a.cmd == "diff":
            out = diff(_read_score(a.a), _read_score(a.b))
            print("\n".join(out) if out else "same")
            return 0 if not out else 1
        if a.cmd == "new":
            text = new_plan(a.pack, rd(a.words), a.client, rd(a.listen), rd(a.beats))
            Path(a.out).write_text(text, encoding="utf-8")
            print(f"wrote {a.out}: pattern defs and triggers; Claude writes the calls, then score.py check --style")
            return 0
        if a.cmd == "compile":
            if not Path(a.project).is_dir():
                print(f"error: no such project: {a.project}", file=sys.stderr)
                return 2
            beats = (rd(a.beats) or {}).get("beats")
            inst, todo = compile_score(_read_score(a.file), a.project, a.pack, a.only, beats)
            print(f"compiled {len(inst)} calls into {Path(a.project) / 'score'}; to build: {len(todo)}")
            return 0
    except (ValueError, json.JSONDecodeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 2


if __name__ == "__main__":
    sys.exit(main())
