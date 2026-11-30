#!/usr/bin/env python3
"""Close the loop: measure a draft with the same tools as the references and compare it with the style, number by
number, so "is it in the style?" is checked on every draft and not only by eye.

    compare_draft.py measure <draft.mp4> --out <dir> [--words words.json] [--no-deep]
    compare_draft.py compare <pack> <dir> [--md report.md] [--json report.json]

measure runs, into <dir> (an analysis folder for the draft): measure_video.py, shots.py, track_motion.py,
track_elements.py (seeded from the draft's text boxes), sound_events.py and look.py; with the deep layer also
depth.py. A step whose tool or model is missing is skipped and listed (exit 3 of that step), never fatal.

compare reads <pack>/fingerprint.json and computes the draft's values with the fingerprint's own functions
(fingerprint.ref_metrics per layer, motion craft, speed curves), so the draft is measured exactly like the
references. Per metric: the draft's value against the style's median and p10-p90 (a band of +-15 % of the median
when the spread is zero or from one video): "in", "low" or "high", with how far off. Speed curves: the share of the
draft's element moves whose curve family (the id before the first dot) the style uses at all, and the style's top
curves the draft never uses. The report lists what is off first, in plain words, with the number to aim for.
It never scores the draft as a whole.

Exit codes: 0 every metric in the style's spread, 1 something is off (listed), 2 bad input (no fingerprint, no
measure.json in <dir>).
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import store  # noqa: E402

HERE = Path(__file__).resolve().parent
LAYERS = ("structure", "motion", "sound", "look", "colour", "broll", "type")
MIN_BAND = 0.15
DEEP_STEPS = ("depth",)


class BadInput(ValueError):
    pass


def steps(draft, out, words=None, deep=True):
    o = Path(out)
    w = ["--words", str(words)] if words else []
    plan = [
        ("measure", ["measure_video.py", draft, "--out", o, *w]),
        ("shots", ["shots.py", draft, "--out", o / "shots.json", "--measure", o / "measure.json"]),
        ("motion", ["track_motion.py", draft, "--measure", o / "measure.json", "--out", o / "motion.json"]),
        ("elements", ["track_elements.py", draft, "--measure", o / "measure.json", "--out", o / "elements.json",
                      "--motion", o / "motion.json"]),
        ("sound", ["sound_events.py", draft, "--out", o / "sound.json", "--measure", o / "measure.json",
                   "--motion", o / "motion.json", *w]),
        ("look", ["look.py", draft, "--measure", o / "measure.json", "--out", o / "look.json"]),
    ]
    if deep:
        plan.append(("depth", ["depth.py", draft, "--out", o / "depth.json", "--measure", o / "measure.json",
                               "--elements", o / "elements.json"]))
    plan += [  # the recovered timeline of the draft, so its pattern use is checked like the references'
        ("layers", ["layers.py", draft, "--measure", o / "measure.json", "--out", o / "layers.json", *w]),
        ("keyframes", ["keyframes.py", o / "layers.json", "--out", o / "keyframes.json"]),
        ("timeline", ["timeline.py", "build", "--dir", o]),
    ]
    return plan


def pattern_use(pack, adir):
    """Each draft track that matches a pattern of the style (same structure key): its size, entrance length and
    trigger offset against the pattern's spread (p10-p90, or +-15 % of the median)."""
    import patterns as PT
    pdoc = store.read_json(Path(pack) / "patterns.json", None)
    tl = store.read_json(Path(adir) / "timeline.json", None)
    if not pdoc or not tl:
        return None
    by_key = {tuple(p["key"]): p for p in pdoc.get("patterns") or []}
    rows, unmatched = [], 0
    for t in tl.get("tracks") or []:
        p = by_key.get(tuple(PT.key_of(t)))
        if not p:
            unmatched += 1
            continue
        s = p["structure"]
        checks = [("size_h", t.get("size_h"), s["size"].get("h")),
                  ("enter_dur_f", (t.get("enter") or {}).get("dur_f"), s["enter"].get("dur_f")),
                  ("trigger_offset_f", (t.get("trigger") or {}).get("offset_f"), s["trigger"].get("offset_f"))]
        for name, v, st in checks:
            if v is None or not st:
                continue
            r = check(f"pattern.{p['id']}.{name}", v, {"median": st["median"], "p10": st["p10"], "p90": st["p90"]})
            if r:
                rows.append(dict(r, track=t["id"]))
    return {"rows": rows, "off": [r for r in rows if r["status"] != "in"], "tracks_without_pattern": unmatched}


def cmd_measure(a):
    if not Path(a.draft).is_file():
        raise BadInput(f"no such draft: {a.draft}")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    done, skipped = [], []
    for name, cmd in steps(a.draft, out, a.words, not a.no_deep):
        r = subprocess.run([sys.executable, str(HERE / cmd[0]), *map(str, cmd[1:])], stdin=subprocess.DEVNULL,
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        if r.returncode == 0:
            done.append(name)
        else:
            why = (r.stderr or r.stdout or "").strip().splitlines()[-1:] or [f"exit {r.returncode}"]
            skipped.append(f"{name} ({why[0][:160]})")
            if name == "measure":
                raise BadInput(f"measure_video.py failed on the draft: {why[0]}")
    store.write_json(out / "source.json", {"source": str(Path(a.draft).resolve())})
    print(f"measured the draft into {out}: {', '.join(done)}" + (f"; skipped: {'; '.join(skipped)}" if skipped else ""))
    return 0


def band(st):
    """(lo, mid, hi) of a {median, p10, p90} stat, widened to +-MIN_BAND of the median when it is too narrow."""
    if not isinstance(st, dict) or not isinstance(st.get("median"), (int, float)):
        return None
    mid = float(st["median"])
    lo = st.get("p10") if isinstance(st.get("p10"), (int, float)) else mid
    hi = st.get("p90") if isinstance(st.get("p90"), (int, float)) else mid
    half = abs(mid) * MIN_BAND
    return min(lo, mid - half), mid, max(hi, mid + half)


def check(name, value, st):
    b = band(st)
    if b is None or not isinstance(value, (int, float)):
        return None
    lo, mid, hi = b
    status = "in" if lo <= value <= hi else "low" if value < lo else "high"
    off = 0.0 if status == "in" else round((value - (lo if status == "low" else hi)), 4)
    return {"metric": name, "draft": round(float(value), 4), "style_median": round(mid, 4),
            "style_band": [round(lo, 4), round(hi, 4)], "status": status, "off_by": off}


def compare(pack, adir):
    import fingerprint as fp
    fpj = store.read_json(Path(pack) / "fingerprint.json", None)
    if not isinstance(fpj, dict) or "layers" not in fpj:
        raise BadInput(f"no fingerprint.json in {pack} (run fingerprint.py)")
    try:
        a = fp.load_analysis(adir)
    except fp.BadInput as e:
        raise BadInput(str(e))
    A, ids = {"draft": a}, ["draft"]
    rows = []
    for layer in LAYERS:
        style = (fpj["layers"].get(layer) or {})
        if style.get("source", "refs") != "refs":
            continue
        mine = fp.ref_metrics(layer, A, ids)
        for k, st in (style.get("metrics") or {}).items():
            v = (mine.get(k) or {}).get("median") if isinstance(mine.get(k), dict) else None
            r = check(f"{layer}.{k}", v, st)
            if r:
                rows.append(r)
    craft_style = (fpj["layers"].get("motion") or {}).get("craft") or {}
    craft_mine = fp.motion_craft(A, ids)
    for k, st in craft_style.items():
        r = check(f"motion.craft.{k}", (craft_mine.get(k) or {}).get("median"), st)
        if r:
            rows.append(r)
    curves = {}
    style_curves = (fpj["layers"].get("motion") or {}).get("speed_curves") or []
    if style_curves:
        fams = {c["id"].split(".")[0] for c in style_curves}
        mine_c = fp.speed_curves(A, ids)
        moves = sum(c["moves"] for c in mine_c)
        in_fam = sum(c["moves"] for c in mine_c if c["id"].split(".")[0] in fams)
        used = {c["id"] for c in mine_c}
        curves = {"draft_moves": moves, "share_in_style_families": round(in_fam / moves, 3) if moves else None,
                  "style_top_unused": [c["id"] for c in style_curves[:8] if c["id"] not in used],
                  "draft_top": [c["id"] for c in mine_c[:8]]}
    off = [r for r in rows if r["status"] != "in"]
    pu = pattern_use(pack, adir)
    if pu:
        off += pu["off"]
    return {"schema": "compare/1", "pack": str(pack), "draft": str(adir), "metrics": rows, "off": off,
            "speed_curves": curves, "patterns": pu,
            "in_style": sum(1 for r in rows if r["status"] == "in"), "checked": len(rows)}


def to_md(rep):
    L = ["# Draft against the style", "",
         f"{rep['in_style']} of {rep['checked']} measured numbers are inside the style's spread. Measured, not scored.",
         ""]
    if rep["off"]:
        L += ["## Off the style (fix these)", ""]
        for r in sorted(rep["off"], key=lambda r: -abs(r["off_by"]) / (abs(r["style_median"]) or 1)):
            L.append(f"- **{r['metric']}**: draft {r['draft']} is {r['status']} (style {r['style_median']}, "
                     f"spread {r['style_band'][0]}-{r['style_band'][1]})")
        L.append("")
    sc = rep.get("speed_curves") or {}
    if sc:
        L += ["## Speed curves", "",
              f"- {sc.get('draft_moves')} element moves; share in the style's curve families: "
              f"{sc.get('share_in_style_families')}",
              f"- the style's top curves the draft never uses: {', '.join(sc.get('style_top_unused') or []) or 'none'}",
              f"- the draft's top curves: {', '.join(sc.get('draft_top') or []) or 'none'}", ""]
    L += ["## Inside the spread", ""] + [f"- {r['metric']}: {r['draft']} (style {r['style_median']})"
                                          for r in rep["metrics"] if r["status"] == "in"]
    return "\n".join(L) + "\n"


def cmd_compare(a):
    rep = compare(a.pack, Path(a.dir))
    if a.json:
        store.write_json(a.json, rep)
    md = to_md(rep)
    if a.md:
        Path(a.md).write_text(md, encoding="utf-8")
    print(md)
    return 1 if rep["off"] else 0


def main(argv=None):
    store.print_utf8()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("measure")
    m.add_argument("draft")
    m.add_argument("--out", required=True)
    m.add_argument("--words")
    m.add_argument("--no-deep", action="store_true")
    c = sub.add_parser("compare")
    c.add_argument("pack")
    c.add_argument("dir")
    c.add_argument("--md")
    c.add_argument("--json")
    a = ap.parse_args(argv)
    try:
        return {"measure": cmd_measure, "compare": cmd_compare}[a.cmd](a)
    except BadInput as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(store.exit_on_lock_timeout(main))
