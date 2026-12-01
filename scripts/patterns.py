#!/usr/bin/env python3
"""Patterns: the reusable parts of a style, mined from the recovered timelines of its videos. A measured layer is
tied to one video; a pattern is what repeats across videos, with its STRUCTURE (where it sits, how big, how it
enters, holds and leaves, what triggers it, what it is attached to) and its SKIN (fonts, colours, radius, shadow)
kept apart, so it can be applied to our own video in the same style, or with another skin for a similar style.

    patterns.py mine <pack> [--exclude V03,V07]       analysis/*/timeline.json -> <pack>/patterns.json
    patterns.py show <pack> [--md]                    the patterns as text (the board's patterns section)
    patterns.py check <pack>                          validate patterns.json (names and `when` are Claude's)
    patterns.py apply <pack> --pattern P --slots slots.json [--client slug] [--skin-from <other pack>]
                      [--structure-from <other pack>:<pattern>] [--out params.json]

Mining: every track of every timeline gets a structure key (type, anchor kind and place, size band, entrance label
and curve family, exit label, trigger kind, attached or not); tracks with the same key are one candidate; a
candidate seen in 2 or more videos is a pattern, else a one-off (listed, not used). Per pattern: slots (text ->
a text slot, a picture -> image, a small square graphic -> icon), structure with spreads (median, p10, p90) of
the size, entrance length, hold length and trigger offset, the entrance keyframes in normalised time
(t 0..1, values relative to the rest value), stagger (members entering together within 0.6 s), z, the sound paired
with it (the SFX nearest its entrance within 0.3 s), the skin (colours, radius, shadow, edge softness), and the
evidence (`V03@12.4` per instance). Claude then names each pattern and writes `when` (which kind of line calls for
it) from the videos' OUTSIDE (decompose.py).

apply writes the component params for HyperFrames: the structure as it is, the skin mapped to the client's brand
tokens (clients.py: palette roles and fonts) or taken from a pattern of another pack (--skin-from), or the
structure from another pack's pattern with this skin (--structure-from).

Exit codes: 0 ok (check: valid), 1 check found problems, 2 bad input.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import store  # noqa: E402

SCHEMA = "patterns/1"
STAGGER_S = 0.6
SFX_WIN_S = 0.3


def size_band(h):
    if h is None:
        return "?"
    return "xs" if h < 0.04 else "s" if h < 0.08 else "m" if h < 0.16 else "l" if h < 0.35 else "xl"


def _stat(vals):
    import numpy as np
    v = [float(x) for x in vals if x is not None]
    if not v:
        return None
    return {"median": round(float(np.median(v)), 4), "p10": round(float(np.percentile(v, 10)), 4),
            "p90": round(float(np.percentile(v, 90)), 4), "n": len(v)}


def key_of(t):
    en, ex = t.get("enter") or {}, t.get("exit") or {}
    anc = t.get("anchor") or {}
    trig = (t.get("trigger") or {}).get("kind")
    place = anc.get("place") if anc.get("kind") in ("frame", "face") else anc.get("kind")
    return (t["type"], anc.get("kind") or "?", place or "?", size_band(t.get("size_h")),
            en.get("label") or "cut", en.get("family") or "-", ex.get("label") or "cut", trig or "time")


def slot_of(t):
    if t["type"] in ("text", "caption"):
        return {"name": "text", "type": "text"}
    if t["type"] == "footage":
        return {"name": "picture", "type": "image"}
    rb = t.get("rest_box") or [0, 0, 0, 0]
    if t["type"] == "graphic" and rb[2] and 0.7 <= (rb[3] / max(1e-6, rb[2])) <= 1.4 and rb[3] < 0.15:
        return {"name": "icon", "type": "icon"}
    if t["type"] == "ui":
        return {"name": "screen", "type": "image"}
    return None


def enter_keys(t):
    """The entrance keyframes in normalised time, values relative to the rest value."""
    en = t.get("enter") or {}
    if not en:
        return {}
    out = {}
    for p, row in (t.get("keyframes") or {}).items():
        keys = row.get("keys") or []
        if not keys:
            continue
        rest = keys[-1]["v"]
        f0, dur = en["f0"], max(1, en["dur_f"])
        seg = [k for k in keys if f0 - 1 <= k["f"] <= f0 + dur + 1]
        if len(seg) < 2:
            continue
        rel = (lambda v: round(v / rest, 4)) if p in ("scale", "opacity") and rest else (lambda v: round(v - rest, 4))
        out[p] = [{"t": round((k["f"] - f0) / dur, 3), "v": rel(k["v"]), "ease": k.get("ease")} for k in seg]
    return out


def stagger_groups(tracks, fps):
    groups = []
    for t in sorted(tracks, key=lambda t: t["in_f"]):
        g = next((g for g in groups if g["shot"] == t["shot"] and g["type"] == t["type"]
                  and (t["in_f"] - g["last"]) / fps <= STAGGER_S), None)
        if g:
            g["members"].append(t)
            g["last"] = t["in_f"]
        else:
            groups.append({"shot": t["shot"], "type": t["type"], "last": t["in_f"], "members": [t]})
    out = {}
    for g in groups:
        if len(g["members"]) >= 3:
            offs = [b["in_f"] - a["in_f"] for a, b in zip(g["members"], g["members"][1:])]
            for m in g["members"]:
                out[m["id"]] = {"size": len(g["members"]), "offset_f": offs}
    return out


def mine(pack, exclude=()):
    import numpy as np
    pack = Path(pack)
    cands = {}
    durations = {}
    for tl_path in sorted(p for p in (pack / "analysis").glob("*/timeline.json")
                         if not p.parent.name.startswith(("_", "."))):
        vid = tl_path.parent.name
        if vid in exclude:
            continue
        tl = store.read_json(tl_path, None)
        if not tl:
            continue
        fps = (tl.get("video") or {}).get("fps") or 30.0
        durations[vid] = (tl.get("video") or {}).get("duration_s") or 0
        st = stagger_groups(tl.get("tracks") or [], fps)
        sfx = (tl.get("audio") or {}).get("sfx") or []
        for t in tl.get("tracks") or []:
            k = key_of(t)
            near = [s for s in sfx if abs((s.get("t") or 0) - t["in_f"] / fps) <= SFX_WIN_S]
            snd = min(near, key=lambda s: abs(s["t"] - t["in_f"] / fps)) if near else None
            cands.setdefault(k, []).append({"vid": vid, "t": t, "fps": fps, "stagger": st.get(t["id"]), "sfx": snd})
    pats, one_offs = [], []
    for k, inst in sorted(cands.items(), key=lambda kv: -len(kv[1])):
        vids = sorted({i["vid"] for i in inst})
        ev = [f"{i['vid']}@{round(i['t']['in_f'] / i['fps'], 2)}" for i in inst]
        if len(vids) < 2:
            one_offs.append({"key": list(k), "seen_in": vids, "evidence": ev[:5]})
            continue
        ts = [i["t"] for i in inst]
        screen = sum((t["out_f"] - t["in_f"] + 1) / i["fps"] for t, i in zip(ts, inst))
        total = sum(durations.get(v, 0) for v in vids) or 1.0
        en = [t.get("enter") or {} for t in ts]
        ex = [t.get("exit") or {} for t in ts]
        holds = [((t.get("exit") or {}).get("f0", t["out_f"]) - ((t.get("enter") or {}).get("f0", t["in_f"])
                  + (t.get("enter") or {}).get("dur_f", 0))) / i["fps"] for t, i in zip(ts, inst)]
        curves = {}
        for e in en:
            if e.get("curve"):
                curves[e["curve"]] = curves.get(e["curve"], 0) + 1
        cols = {}
        for t in ts:
            for c in t.get("colours") or []:
                cols[c["hex"]] = cols.get(c["hex"], 0) + c["share"]
        rep = max(ts, key=lambda t: len(enter_keys(t)))
        sfx_names = {}
        for i in inst:
            if i["sfx"]:
                sfx_names[i["sfx"].get("name")] = sfx_names.get(i["sfx"].get("name"), 0) + 1
        stag = [i["stagger"] for i in inst if i["stagger"]]
        trig = [t.get("trigger") or {} for t in ts]
        rb = [t.get("rest_box") or [0, 0, 0, 0] for t in ts]
        pats.append({
            "id": f"P{len(pats) + 1}", "name": None, "when": None, "kind": k[0], "key": list(k), "seen_in": vids,
            "instances": len(inst), "share_of_screen_time": round(screen / total, 3),
            "slots": [s for s in [slot_of(ts[0])] if s],
            "structure": {
                "anchor": {"kind": k[1], "place": k[2],
                           "centre": {"x": _stat([b[0] + b[2] / 2 for b in rb]), "y": _stat([b[1] + b[3] / 2 for b in rb])}},
                "size": {"h": _stat([t.get("size_h") for t in ts]), "w": _stat([b[2] for b in rb])},
                "enter": {"label": k[4], "family": k[5], "curves": sorted(curves.items(), key=lambda kv: -kv[1])[:3],
                          "dur_f": _stat([e.get("dur_f") for e in en if e]), "keyframes": enter_keys(rep),
                          "overshoot": _stat([e.get("overshoot") for e in en if e])},
                "hold_s": _stat(holds),
                "exit": {"label": k[6], "dur_f": _stat([e.get("dur_f") for e in ex if e])},
                "stagger": {"share": round(len(stag) / len(inst), 3),
                            "offset_f": _stat([o for s in stag for o in s["offset_f"]])} if stag else None,
                "trigger": {"kind": k[7], "offset_f": _stat([x.get("offset_f") for x in trig if x.get("kind") == k[7]])},
                "z": _stat([t.get("z") for t in ts]),
                "attached": k[1] == "attached",
            },
            "skin": {"colours": sorted(([h, round(v / len(ts), 3)] for h, v in cols.items()), key=lambda kv: -kv[1])[:4],
                     "radius_px": _stat([t.get("radius_px") for t in ts]),
                     "shadow": round(sum(1 for t in ts if t.get("shadow")) / len(ts), 2),
                     "edge_soft_px": _stat([t.get("edge_soft_px") for t in ts]),
                     "fonts": None},
            "sound": {"sfx": sorted(sfx_names.items(), key=lambda kv: -kv[1])[:3],
                      "offset_f": _stat([round((i["sfx"]["t"] - i["t"]["in_f"] / i["fps"]) * i["fps"], 1)
                                         for i in inst if i["sfx"]])} if sfx_names else None,
            "evidence": ev[:12],
            "proven": None,
        })
    return {"schema": SCHEMA, "pack": pack.name, "videos": sorted(durations), "patterns": pats,
            "one_offs": one_offs[:60]}


def validate(doc):
    errs, warns = [], []
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA:
        return ["schema is not patterns/1"], []
    ids = [p.get("id") for p in doc.get("patterns") or []]
    if len(ids) != len(set(ids)):
        errs.append("pattern ids are not unique")
    for p in doc.get("patterns") or []:
        if len(p.get("seen_in") or []) < 2:
            errs.append(f"{p.get('id')}: seen in fewer than 2 videos (a one-off, not a pattern)")
        for k in ("structure", "skin", "evidence"):
            if not p.get(k):
                errs.append(f"{p.get('id')}: no {k}")
        if not p.get("name") or not p.get("when"):
            warns.append(f"{p.get('id')}: Claude has not named it or written `when` yet")
    return errs, warns


def to_md(doc):
    L = [f"# Patterns of {doc.get('pack')} ({len(doc['patterns'])} patterns, {len(doc.get('one_offs') or [])} one-offs)", ""]
    for p in doc["patterns"]:
        s = p["structure"]
        en = s["enter"]
        L.append(f"## {p['id']} {p.get('name') or '(unnamed)'}: {p['kind']}, seen in {len(p['seen_in'])} videos, "
                 f"{p['instances']}x, {p['share_of_screen_time']:.0%} of screen time")
        if p.get("when"):
            L.append(f"when: {p['when']}")
        L.append(f"- anchor {s['anchor']['kind']} {s['anchor']['place']}, size h {(s['size']['h'] or {}).get('median')}")
        L.append(f"- enter {en['label']} {(en['dur_f'] or {}).get('median')}f, curves {en['curves']}")
        L.append(f"- hold {(s['hold_s'] or {}).get('median')} s, exit {s['exit']['label']}; trigger {s['trigger']['kind']} "
                 f"{(s['trigger']['offset_f'] or {}).get('median')}f")
        if s.get("stagger"):
            L.append(f"- stagger in {s['stagger']['share']:.0%}, offset {(s['stagger']['offset_f'] or {}).get('median')}f")
        if p.get("sound"):
            L.append(f"- sound {p['sound']['sfx']} at {(p['sound']['offset_f'] or {}).get('median')}f")
        L.append(f"- skin colours {[c[0] for c in p['skin']['colours']]}, radius {(p['skin']['radius_px'] or {}).get('median')}, "
                 f"shadow {p['skin']['shadow']:.0%}")
        L.append(f"- evidence {', '.join(p['evidence'][:6])}" + (f"; proven: {p['proven']}" if p.get("proven") is not None else ""))
        L.append("")
    return "\n".join(L)


def client_skin(slug):
    import clients
    c = clients.load_client(slug)
    if not c:
        raise ValueError(f"no client {slug}")
    pal = c.get("palette") or {}
    roles = pal.get("roles") or {}
    return {"fonts": c.get("fonts"), "colours": roles or {"accent": (c.get("brand_colors") or [None])[0]},
            "from": f"client {slug}"}


def apply(pack, pid, slots, client=None, skin_from=None, structure_from=None):
    doc = store.read_json(Path(pack) / "patterns.json", None)
    if not doc:
        raise ValueError(f"no patterns.json in {pack} (patterns.py mine)")
    p = next((x for x in doc["patterns"] if x["id"] == pid or x.get("name") == pid), None)
    if not p:
        raise ValueError(f"no pattern {pid}")
    structure = p["structure"]
    if structure_from:
        op, opid = structure_from.rsplit(":", 1)
        od = store.read_json(Path(op) / "patterns.json", None) or {}
        q = next((x for x in od.get("patterns") or [] if x["id"] == opid or x.get("name") == opid), None)
        if not q:
            raise ValueError(f"no pattern {opid} in {op}")
        structure = q["structure"]
    skin = dict(p["skin"], from_=f"pattern {p['id']}")
    if skin_from:
        od = store.read_json(Path(skin_from) / "patterns.json", None) or {}
        q = next((x for x in od.get("patterns") or [] if x["kind"] == p["kind"]), None)
        if q:
            skin = dict(q["skin"], from_=f"{Path(skin_from).name}:{q['id']}")
    if client:
        cs = client_skin(client)
        skin = dict(skin, fonts=cs["fonts"], colours=cs["colours"], from_=cs["from"])
    need = {s["name"] for s in p.get("slots") or []}
    missing = sorted(need - set(slots or {}))
    return {"schema": "pattern_params/1", "pattern": p["id"], "name": p.get("name"), "slots": slots,
            "missing_slots": missing, "structure": structure, "skin": skin, "sound": p.get("sound"),
            "proven": p.get("proven")}


def main(argv=None):
    store.print_utf8()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("mine")
    m.add_argument("pack")
    m.add_argument("--exclude", default="")
    s = sub.add_parser("show")
    s.add_argument("pack")
    s.add_argument("--md", action="store_true")
    c = sub.add_parser("check")
    c.add_argument("pack")
    a2 = sub.add_parser("apply")
    a2.add_argument("pack")
    a2.add_argument("--pattern", required=True)
    a2.add_argument("--slots", required=True)
    a2.add_argument("--client")
    a2.add_argument("--skin-from")
    a2.add_argument("--structure-from")
    a2.add_argument("--out")
    a = ap.parse_args(argv)
    pack = Path(a.pack)
    if not pack.is_dir():
        print(f"error: no such pack: {pack}", file=sys.stderr)
        return 2
    if a.cmd == "mine":
        old = store.read_json(pack / "patterns.json", None) or {}
        named = {tuple(p["key"]): p for p in old.get("patterns") or []}
        doc = mine(pack, set(x for x in a.exclude.split(",") if x))
        for p in doc["patterns"]:  # keep Claude's names, `when` and proofs across re-mining
            o = named.get(tuple(p["key"]))
            if o:
                for k in ("name", "when", "proven"):
                    p[k] = o.get(k)
        if not doc["videos"]:
            print("error: no analysis/*/timeline.json in the pack (timeline.py build first)", file=sys.stderr)
            return 2
        store.write_json(pack / "patterns.json", doc)
        print(f"wrote {pack / 'patterns.json'}: {len(doc['patterns'])} patterns from {len(doc['videos'])} videos, "
              f"{len(doc['one_offs'])} one-offs")
        return 0
    doc = store.read_json(pack / "patterns.json", None)
    if not doc:
        print("error: no patterns.json (patterns.py mine)", file=sys.stderr)
        return 2
    if a.cmd == "show":
        print(to_md(doc) if a.md else json.dumps(doc["patterns"], ensure_ascii=False, indent=1))
        return 0
    if a.cmd == "check":
        errs, warns = validate(doc)
        for e in errs:
            print("error: " + e)
        for w in warns:
            print("note: " + w)
        print("ok" if not errs else f"{len(errs)} problems")
        return 0 if not errs else 1
    slots = store.read_json(Path(a.slots), None)
    if slots is None:
        print(f"error: cannot read {a.slots}", file=sys.stderr)
        return 2
    try:
        params = apply(pack, a.pattern, slots, a.client, a.skin_from, a.structure_from)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    out = Path(a.out) if a.out else pack / "kit" / params["pattern"] / "params.json"
    store.write_json(out, params)
    print(f"wrote {out}" + (f"; missing slots: {', '.join(params['missing_slots'])}" if params["missing_slots"] else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
