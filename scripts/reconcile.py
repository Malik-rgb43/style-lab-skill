#!/usr/bin/env python3
"""Reconcile a model's read of a video (named elements) with what the tools measured.

A model read (a Gemini read of the video, a content.json filled by hand) names every element, its exact text and
how it enters, but its times sit on a coarse grid and run early, and its durations and curves are guesses. The
measured layers (track_elements.py --layers) have exact frames, speeds and motion-speeds curves, but many of them
are noise (OCR fragments, a caption box that is really part of a card). This tool takes the best of both:

    names, text, entrance kind ........ from the read
    times, durations, speed curves .... from the measurements (snapped to frames)
    measured layers nobody named ...... listed as noise (kept out of patterns and the board)
    named elements nothing measured ... listed as "unmeasured" (times are the read's, shifted by its offset)
    read cuts with no measured cut .... listed as cuts the detector may have missed (check them by eye)

Usage:
    reconcile.py <pack> --id P01 --read P01.read.json [--out <pack>/analysis/P01/reconciled.json]
    reconcile.py <pack> --all [--reads <folder of <id>.*.json>]     every analysed id that has a read (default:
                                                                    analysis/<id>/gemini_read.json, gemini_read.py)
    reconcile.py summary <pack>                                     entrances across videos: kind -> duration,
                                                                    curve (the board's "entrances" panel)

The read is JSON with `elements` [{id, what, text, t_in, t_out, box [x, y, w, h] in % of the frame, enter {how}}],
optional `cuts` [{t, kind}] and `design_system` {palette {hex: role}, type_system}. Measured inputs come from
analysis/<id>/: elements_layers.json (or elements.json), shots.json, timeline.json (track colours).

Matching: the read's clock is shifted by the median offset of its cuts to the measured cuts (within 0.6 s). A
measured element joins the named element with the best score = box IoU (boxes padded 2 %) x time overlap, plus
a bonus when the OCR text resembles the named text; below 0.12 it is noise. Several measured fragments may join one
named element (a line OCR'd as two boxes). The entrance of a named element = the measured moves that start within
0.35 s of its measured first frame.

Design check: each palette colour of the read is compared (CIE76 dE in Lab) with the measured track colours;
dE <= 12 is "seen", else "not seen in the measured colours".

Exit codes: 0 ok, 2 bad input.
"""
import argparse
import difflib
import json
import re
import statistics
import sys
from pathlib import Path

MATCH_MIN = 0.12
CUT_WINDOW = 0.6
ENTER_WINDOW = 0.35
DE_SEEN = 12.0


class BadInput(Exception):
    pass


def _read(p):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise BadInput(f"cannot read {p}: {e}")


def _norm(s):
    return re.sub(r"[^\w]+", "", str(s or "").lower())


def text_sim(a, b):
    a, b = _norm(a), _norm(b)
    if not a or not b:
        return 0.0
    if a in b or b in a:
        return 1.0
    return difflib.SequenceMatcher(None, a, b).ratio()


def iou(a, b, pad=0.02):
    """Boxes [x, y, w, h] as fractions; each padded by `pad` on every side."""
    ax0, ay0, ax1, ay1 = a[0] - pad, a[1] - pad, a[0] + a[2] + pad, a[1] + a[3] + pad
    bx0, by0, bx1, by1 = b[0] - pad, b[1] - pad, b[0] + b[2] + pad, b[1] + b[3] + pad
    iw, ih = max(0.0, min(ax1, bx1) - max(ax0, bx0)), max(0.0, min(ay1, by1) - max(ay0, by0))
    inter = iw * ih
    union = (ax1 - ax0) * (ay1 - ay0) + (bx1 - bx0) * (by1 - by0) - inter
    return inter / union if union > 0 else 0.0


def contain(small, big, pad=0.02):
    """Share of `small` inside `big` (a fragment of a named element scores high even when the IoU is low)."""
    sx0, sy0, sx1, sy1 = small[0], small[1], small[0] + small[2], small[1] + small[3]
    bx0, by0, bx1, by1 = big[0] - pad, big[1] - pad, big[0] + big[2] + pad, big[1] + big[3] + pad
    iw, ih = max(0.0, min(sx1, bx1) - max(sx0, bx0)), max(0.0, min(sy1, by1) - max(sy0, by0))
    a = small[2] * small[3]
    return iw * ih / a if a > 0 else 0.0


def overlap(a0, a1, b0, b1):
    inter = max(0.0, min(a1, b1) - max(a0, b0))
    span = min(a1 - a0, b1 - b0)
    return inter / span if span > 0 else 0.0


def clock_offset(read_cuts, measured_cuts):
    """(median measured - read over the matched cuts, matched pairs, read cuts with no measured cut)."""
    pairs, missed = [], []
    ms = sorted(measured_cuts)
    for rc in sorted(read_cuts):
        best = min(ms, key=lambda m: abs(m - rc), default=None)
        if best is not None and abs(best - rc) <= CUT_WINDOW:
            pairs.append((rc, best))
        else:
            missed.append(rc)
    off = statistics.median([m - r for r, m in pairs]) if pairs else 0.0
    # a read cut far from every measured cut, even after the offset, is a cut the detector may have missed
    missed = [rc for rc in missed if not ms or min(abs(m - (rc + off)) for m in ms) > 0.25]
    return off, pairs, missed


def _measured_elements(adir):
    for name in ("elements_layers.json", "elements.json"):
        p = adir / name
        if p.is_file():
            d = _read(p)
            return d.get("elements") or [], d.get("fps") or 30.0
    raise BadInput(f"{adir.name}: no elements_layers.json / elements.json (run track_elements.py)")


def _el_times(e):
    t0 = e.get("t0", e.get("seed_t"))
    t1 = e.get("t1", t0)
    return float(t0 or 0.0), float(t1 or 0.0)


def _box_frac(b):
    return [v / 100.0 for v in b] if b and max(b) > 1.5 else list(b or [0, 0, 0, 0])


ENTER_MAX_S = 1.5  # a longer move from the first frame is the element's slow life (drift), not its entrance


def entrance(moves, t_first, life=False):
    """Measured moves that start within ENTER_WINDOW of the element's first frame: prop, duration, curve.
    life=True returns the long ones (drift that starts with the element) instead."""
    out = []
    for m in moves or []:
        long_move = float(m.get("dur_s") or 0) > ENTER_MAX_S
        if abs(float(m.get("t0", 1e9)) - t_first) <= ENTER_WINDOW and long_move == life:
            out.append({"prop": m.get("prop"), "t0": round(float(m["t0"]), 3), "dur_s": m.get("dur_s"),
                        "dur_f": m.get("dur_f"), "delta": m.get("delta"), "unit": m.get("unit"),
                        "ease": m.get("ease_name"), "speed_curve": m.get("speed_curve"),
                        "bezier": m.get("bezier"), "overshoot": m.get("overshoot")})
    return sorted(out, key=lambda x: x["t0"])


def _hex_lab(h):
    h = h.lstrip("#")
    rgb = [int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    x = (0.4124 * lin[0] + 0.3576 * lin[1] + 0.1805 * lin[2]) / 0.95047
    y = 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]
    z = (0.0193 * lin[0] + 0.1192 * lin[1] + 0.9505 * lin[2]) / 1.08883
    f = [t ** (1 / 3) if t > 0.008856 else 7.787 * t + 16 / 116 for t in (x, y, z)]
    return 116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])


def delta_e(a, b):
    la, lb = _hex_lab(a), _hex_lab(b)
    return sum((p - q) ** 2 for p, q in zip(la, lb)) ** 0.5


def design_check(read, timeline):
    pal = ((read.get("design_system") or {}).get("palette") or {})
    if isinstance(pal, str):  # a sentence with hex codes in it
        pal = {h: pal for h in re.findall(r"#[0-9A-Fa-f]{6}", pal)}
    elif isinstance(pal, list):
        pal = {str(x.get("hex", "")): x.get("role") or x.get("name") for x in pal if isinstance(x, dict)}
    seen = {}
    for tr in (timeline or {}).get("tracks") or []:
        for c in tr.get("colours") or []:
            hx = str(c.get("hex", "")).upper()
            if re.fullmatch(r"#[0-9A-F]{6}", hx):
                seen[hx] = seen.get(hx, 0.0) + float(c.get("share") or 0)
    rows = []
    for hx, role in pal.items():
        if not re.fullmatch(r"#[0-9A-Fa-f]{6}", str(hx)):
            continue
        near = min(seen, key=lambda m: delta_e(hx, m), default=None)
        de = round(delta_e(hx, near), 1) if near else None
        rows.append({"hex": hx.upper(), "role": role, "nearest_measured": near, "dE": de,
                     "status": "seen" if de is not None and de <= DE_SEEN else "not seen in the measured colours"})
    ts = (read.get("design_system") or {}).get("type_system")
    return {"palette": rows, "type_system_read": ts, "measured_colours": len(seen)}


def reconcile(read, adir):
    measured, fps = _measured_elements(adir)
    shots = _read(adir / "shots.json") if (adir / "shots.json").is_file() else {}
    mcuts = [float(c["t"]) for c in shots.get("cuts") or [] if "t" in c]
    rcuts = [float(c["t"]) for c in read.get("cuts") or [] if "t" in c]
    off, pairs, missed = clock_offset(rcuts, mcuts)

    named = []
    for e in read.get("elements") or []:
        if e.get("t_in") is None or not e.get("box"):
            continue
        named.append({"read": e, "box": _box_frac(e["box"]), "t0": float(e["t_in"]) + off,
                      "t1": float(e.get("t_out", e["t_in"])) + off, "parts": []})

    noise = []
    for m in measured:
        mb = m.get("seed_box") or m.get("rest_box")
        if not mb:
            noise.append({"id": m.get("id"), "why": "no box"})
            continue
        t0, t1 = _el_times(m)
        best, score = None, 0.0
        for n in named:
            ov = overlap(t0, t1, n["t0"] - 0.3, n["t1"] + 0.3)
            if ov <= 0:
                continue
            area_ratio = (n["box"][2] * n["box"][3]) / max(1e-6, mb[2] * mb[3])
            # a fragment inside a named element counts, but a full-frame background must not swallow everything
            geo = max(iou(mb, n["box"]), contain(mb, n["box"]) * 0.8 if area_ratio <= 6 else 0.0)
            s = geo * ov + 0.35 * text_sim(m.get("label"), n["read"].get("text")) * (geo > 0.05)
            if s > score:
                best, score = n, s
        if best is not None and score >= MATCH_MIN:
            best["parts"].append((score, m))
        else:
            noise.append({"id": m.get("id"), "kind": m.get("kind"), "label": m.get("label"),
                          "t0": round(t0, 3), "score": round(score, 3)})

    elements = []
    for n in named:
        r = n["read"]
        enter = r.get("enter") or {}
        row = {"read_id": r.get("id"), "what": r.get("what"), "text": r.get("text"),
               "enter_kind": enter.get("how"), "exit_kind": (r.get("exit") or {}).get("how"),
               "font_read": r.get("font"), "box": [round(v, 4) for v in n["box"]]}
        if n["parts"]:
            parts = sorted(n["parts"], key=lambda p: -p[0])
            t0 = min(_el_times(m)[0] for _, m in parts)
            t1 = max(_el_times(m)[1] for _, m in parts)
            moves = [mv for _, m in parts for mv in (m.get("moves") or [])]
            row.update(status="measured", measured_ids=[m.get("id") for _, m in parts],
                       t_in=round(t0, 3), f_in=round(t0 * fps), t_out=round(t1, 3),
                       entrance=entrance(moves, t0), life=entrance(moves, t0, life=True),
                       match=round(parts[0][0], 3))
        else:
            row.update(status="unmeasured", t_in=round(n["t0"], 3), t_out=round(n["t1"], 3), entrance=[], life=[])
        elements.append(row)

    timeline = _read(adir / "timeline.json") if (adir / "timeline.json").is_file() else {}
    return {"schema": "reconciled/1", "id": adir.name, "fps": fps, "clock_offset_s": round(off, 3),
            "cuts": {"matched": [[round(r, 3), round(m, 3)] for r, m in pairs],
                     "read_only_check_by_eye": [round(r + off, 3) for r in missed]},
            "elements": elements, "noise": noise,
            "counts": {"named": len(named), "measured_named": sum(e["status"] == "measured" for e in elements),
                       "measured_layers": len(measured), "noise": len(noise)},
            "design": design_check(read, timeline)}


ENTER_GROUPS = [("type", ("typ", "word", "letter", "character")), ("mask", ("mask", "wipe", "reveal", "clip")),
                ("scale", ("scale", "zoom", "pop", "grow")), ("slide", ("slide", "push", "fly", "move in")),
                ("fade", ("fade", "dissolve", "blur")), ("draw", ("draw", "stroke", "trace")),
                ("drop", ("drop", "fall", "land")), ("cut", ("cut on", "appear", "hard"))]


def enter_group(how):
    h = str(how or "").lower()
    for g, keys in ENTER_GROUPS:
        if any(k in h for k in keys):
            return g
    return "other"


KIND_PROPS = {"type": ("opacity", "y", "x"), "fade": ("opacity",), "scale": ("scale", "opacity"),
              "slide": ("x", "y"), "drop": ("y",), "mask": ("opacity", "scale"), "cut": ("opacity",)}


def main_move(group, moves):
    """The move that IS the entrance: the property the entrance kind animates (a slide = x/y, a pop = scale), else
    the longest one. Picking the longest move of any property picks camera drift on small text."""
    for prop in KIND_PROPS.get(group, ()):
        hit = [m for m in moves if m.get("prop") == prop]
        if hit:
            return max(hit, key=lambda m: m.get("dur_s") or 0)
    return max(moves, key=lambda m: m.get("dur_s") or 0, default=None)


def held_out(pack):
    """Hold-out ids (fingerprint.json held_out, prove.py holdout picks): never in a summary, the board or patterns,
    or the A7 proof leaks."""
    ids = set()
    for name, key in (("fingerprint.json", "held_out"), ("proof.json", "holdout")):
        p = Path(pack) / name
        if p.is_file():
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
            except ValueError:
                continue
            v = d.get(key)
            ids.update(v.get("ids", []) if isinstance(v, dict) else (v or []))
    return ids


def summary(pack, include_held_out=False):
    rows = {}
    skip = set() if include_held_out else held_out(pack)
    for p in sorted((Path(pack) / "analysis").glob("*/reconciled.json")):
        if p.parent.name.startswith(("_", ".")) or p.parent.name in skip:
            continue
        d = _read(p)
        for e in d.get("elements") or []:
            g = enter_group(e.get("enter_kind"))
            r = rows.setdefault(g, {"n": 0, "videos": set(), "durs": [], "curves": {}, "eases": {}, "examples": []})
            r["n"] += 1
            r["videos"].add(d["id"])
            main = main_move(g, e.get("entrance") or [])
            if main and main.get("dur_s"):
                r["durs"].append(float(main["dur_s"]))
                r["curves"][main.get("speed_curve")] = r["curves"].get(main.get("speed_curve"), 0) + 1
                r["eases"][main.get("ease")] = r["eases"].get(main.get("ease"), 0) + 1
                if len(r["examples"]) < 6:
                    r["examples"].append({"id": d["id"], "t": e["t_in"], "text": e.get("text"), "what": e.get("what"),
                                          "prop": main.get("prop"), "dur_s": main["dur_s"],
                                          "speed_curve": main.get("speed_curve"), "ease": main.get("ease")})
    out = {}
    for g, r in sorted(rows.items(), key=lambda kv: -kv[1]["n"]):
        d = sorted(r["durs"])
        q = (lambda f: round(d[min(len(d) - 1, int(f * len(d)))], 3)) if d else (lambda f: None)
        out[g] = {"elements": r["n"], "videos": sorted(r["videos"]), "with_measured_move": len(d),
                  "dur_s": {"median": round(statistics.median(d), 3) if d else None, "p10": q(0.1), "p90": q(0.9)},
                  "speed_curves": sorted(r["curves"].items(), key=lambda kv: -kv[1])[:4],
                  "eases": sorted(r["eases"].items(), key=lambda kv: -kv[1])[:4], "examples": r["examples"]}
    return out


def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]
    try:
        if argv[:1] == ["summary"]:
            ap = argparse.ArgumentParser(prog="reconcile.py summary")
            ap.add_argument("pack")
            ap.add_argument("--out")
            ap.add_argument("--include-held-out", action="store_true", help="only after the A7 proof")
            a = ap.parse_args(argv[1:])
            s = summary(a.pack, a.include_held_out)
            if not a.include_held_out and held_out(a.pack):
                print(f"left out (held out for the proof): {', '.join(sorted(held_out(a.pack)))}")
            out = Path(a.out) if a.out else Path(a.pack) / "entrances.json"
            out.write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")
            for g, r in s.items():
                print(f"{g:6s} {r['elements']:3d} el, {r['with_measured_move']:3d} measured, dur median "
                      f"{r['dur_s']['median']} s (p10 {r['dur_s']['p10']}, p90 {r['dur_s']['p90']}), "
                      f"curves {r['speed_curves'][:2]}")
            print(f"wrote {out}")
            return 0
        ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
        ap.add_argument("pack")
        g = ap.add_mutually_exclusive_group(required=True)
        g.add_argument("--id")
        g.add_argument("--all", action="store_true")
        ap.add_argument("--read", help="the read for --id")
        ap.add_argument("--reads", help="folder with <id>.*.json reads, for --all (default analysis/<id>/gemini_read.json)")
        ap.add_argument("--out")
        a = ap.parse_args(argv)
        root = Path(a.pack) / "analysis"
        jobs = []
        if a.id:
            if not a.read:
                raise BadInput("--id needs --read")
            jobs.append((a.id, Path(a.read)))
        else:
            for d in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith(("_", "."))):
                hit = sorted(Path(a.reads).glob(f"{d.name}.*json")) if a.reads else []
                if not hit and (d / "gemini_read.json").is_file():
                    hit = [d / "gemini_read.json"]
                if hit:
                    jobs.append((d.name, hit[0]))
        skipped = 0
        for vid, rp in jobs:
            try:
                res = reconcile(_read(rp), root / vid)
            except BadInput as e:
                if a.id:
                    raise
                print(f"{vid}: skipped ({e})")  # one video without measured elements never stops --all
                skipped += 1
                continue
            res["read_file"] = str(rp)
            out = Path(a.out) if a.out and a.id else root / vid / "reconciled.json"
            out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
            c = res["counts"]
            bad = [p["hex"] for p in res["design"]["palette"] if p["status"] != "seen"]
            print(f"{vid}: offset {res['clock_offset_s']:+.2f} s; {c['measured_named']}/{c['named']} named elements "
                  f"measured; {c['noise']}/{c['measured_layers']} measured layers are noise; cuts to check "
                  f"{res['cuts']['read_only_check_by_eye']}; palette not seen {bad}")
        return 0
    except BadInput as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
