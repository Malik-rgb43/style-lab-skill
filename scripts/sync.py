#!/usr/bin/env python3
"""The sync graph: which events of a video are locked together and by how many frames ("the SFX leads the motion
peak by 2 frames", "cuts land on the downbeat", "the word is shown 3 frames before it is said").

    sync.py --dir <analysis dir> --out <dir>/sync.json [--words words.json]
    sync.py <pack> --id V01                    writes analysis/V01/sync.json

Events (each from the file that measures it; a missing file leaves its kind out, listed in "missing"):
  word        word starts (words.json)                    stress     emphasised words (listen.json)
  beat        beats (beats.json, else sound.json)         downbeat   downbeats (beats.json)
  sfx         SFX onsets (sound.json)                     cut        cuts and transition starts (shots / measure)
  layer_in    layer entrances (layers.json in_f)          layer_out  layer exits (out_f)
  motion_peak the frame of peak speed of each keyframed move (keyframes.json: the fitted curve's fastest point)
  text_word   a word of on-screen text appearing (text.json f_shown)
For every ordered pair of kinds (A, B): each A event is matched to the nearest B within 0.3 s; the pair gets the
share of A matched, and the offset t(B) - t(A) in frames: median, p10, p90 (positive = B after A).
Triggers: per layer, the event that best explains its entrance (stress, then word, beat / downbeat, sfx, cut, another
layer's entrance) within 0.3 s, with the offset in frames: the score of score.py writes "on word X -2f".
fingerprint.py pools the pairs of the training videos into its "sync" block.

Writes sync.json (schema "sync/1"). Exit codes: 0 ok, 2 bad input.
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import store  # noqa: E402

SCHEMA = "sync/1"
WIN_S = 0.3
KINDS = ["word", "stress", "beat", "downbeat", "sfx", "cut", "layer_in", "layer_out", "motion_peak", "text_word"]
TRIGGER_ORDER = ["stress", "word", "downbeat", "beat", "sfx", "cut", "layer_in"]


def _rd(adir, name):
    p = Path(adir) / name
    return store.read_json(p, None) if p.is_file() else None


def peak_frame(m):
    import numpy as np
    import track_motion as tm
    x = np.linspace(0, 1, 101)
    y = tm.bezier_y(x, m.get("bezier") or [0.25, 0.1, 0.25, 1])
    k = int(np.argmax(np.abs(np.diff(y))))
    return m["f0"] + k / 100.0 * m["dur_f"]


def events(adir, words=None):
    lay = _rd(adir, "layers.json") or {}
    fps = lay.get("fps") or ((_rd(adir, "measure.json") or {}).get("video") or {}).get("fps") or \
        (_rd(adir, "shots.json") or {}).get("fps") or 30.0
    ev = {k: [] for k in KINDS}
    missing = []
    import timeline as TL
    w = words if words is not None else _rd(adir, "words.json")
    if w:
        ev["word"] = [{"t": x["t0"], "ref": x["w"]} for x in TL.words_of(w)]
    else:
        missing.append("word")
    li = _rd(adir, "listen.json")
    if li and li.get("words"):
        ev["stress"] = [{"t": x["t0"], "ref": x["w"]} for x in li["words"] if x.get("emphasis")]
    else:
        missing.append("stress")
    be = _rd(adir, "beats.json")
    if be:
        ev["beat"] = [{"t": t, "ref": i} for i, t in enumerate(be.get("beats") or [])]
        ev["downbeat"] = [{"t": t, "ref": i} for i, t in enumerate(be.get("downbeats") or [])]
    else:
        missing += ["beat", "downbeat"]
    so = _rd(adir, "sound.json")
    if so:
        ev["sfx"] = [{"t": s["t"], "ref": s.get("class_guess")} for s in so.get("sfx") or []]
    else:
        missing.append("sfx")
    sh = _rd(adir, "shots.json")
    cuts = (sh or {}).get("cuts")
    if cuts is None:
        cuts = [c for c in (_rd(adir, "measure.json") or {}).get("cuts") or [] if c.get("kind") != "jump"]
        if not _rd(adir, "measure.json"):
            missing.append("cut")
    ev["cut"] = [{"t": c["t"], "ref": c.get("kind")} for c in cuts or []]
    if lay:
        ev["layer_in"] = [{"t": L["in_f"] / fps, "ref": L["id"]} for L in lay.get("layers") or []
                          if "vignette" not in (L.get("from") or []) and L["in_f"] > 0]
        ev["layer_out"] = [{"t": L["out_f"] / fps, "ref": L["id"]} for L in lay.get("layers") or []
                           if "vignette" not in (L.get("from") or []) and L["out_f"] < (lay.get("frames") or 1e9) - 1]
    else:
        missing += ["layer_in", "layer_out"]
    kf = _rd(adir, "keyframes.json")
    if kf:
        for L in kf.get("layers") or []:
            for p in (L.get("props") or {}).values():
                for m in p.get("moves") or []:
                    ev["motion_peak"].append({"t": peak_frame(m) / fps, "ref": f"{L['id']}.{m['prop']}"})
    else:
        missing.append("motion_peak")
    tx = _rd(adir, "text.json")
    if tx:
        for row in tx.get("layers") or []:
            for wd in row.get("words") or []:
                if wd.get("f_shown") is not None:
                    ev["text_word"].append({"t": wd["f_shown"] / fps, "ref": wd["w"]})
    else:
        missing.append("text_word")
    for k in ev:
        ev[k].sort(key=lambda e: e["t"])
    return ev, fps, missing


def pairs(ev, fps):
    import numpy as np
    out = []
    for a in KINDS:
        for b in KINDS:
            if a == b or not ev[a] or not ev[b]:
                continue
            tb = np.array([e["t"] for e in ev[b]])
            offs = []
            for e in ev[a]:
                k = int(np.argmin(np.abs(tb - e["t"])))
                d = tb[k] - e["t"]
                if abs(d) <= WIN_S:
                    offs.append(d * fps)
            if not offs:
                out.append({"a": a, "b": b, "n_a": len(ev[a]), "matched": 0, "share": 0.0})
                continue
            o = np.asarray(offs)
            out.append({"a": a, "b": b, "n_a": len(ev[a]), "matched": len(o), "share": round(len(o) / len(ev[a]), 3),
                        "median_f": round(float(np.median(o)), 2), "p10_f": round(float(np.percentile(o, 10)), 2),
                        "p90_f": round(float(np.percentile(o, 90)), 2)})
    return out


def triggers(ev, fps, adir):
    import numpy as np
    lay = _rd(adir, "layers.json") or {}
    out = []
    for L in lay.get("layers") or []:
        if "vignette" in (L.get("from") or []):
            continue
        t = L["in_f"] / fps
        best = None
        for k in TRIGGER_ORDER:
            cand = [e for e in ev[k] if abs(e["t"] - t) <= WIN_S and not (k == "layer_in" and e["ref"] == L["id"])]
            if not cand:
                continue
            e = min(cand, key=lambda e: abs(e["t"] - t))
            best = {"id": L["id"], "kind": k, "ref": e["ref"], "offset_f": int(round((t - e["t"]) * fps))}
            break
        out.append(best or {"id": L["id"], "kind": "time", "ref": round(t, 3), "offset_f": 0})
    return out


def run(adir, words=None):
    ev, fps, missing = events(adir, words)
    return {"schema": SCHEMA, "fps": fps, "counts": {k: len(v) for k, v in ev.items()},
            "pairs": [p for p in pairs(ev, fps) if p["matched"]], "triggers": triggers(ev, fps, adir),
            "missing": missing}


def pool(docs):
    """The style's sync block from the sync.json of its videos: per pair, the share and offsets across videos."""
    import numpy as np
    by = {}
    for d in docs:
        for p in (d or {}).get("pairs") or []:
            by.setdefault((p["a"], p["b"]), []).append(p)
    out = []
    for (a, b), ps in by.items():
        sh = [p["share"] for p in ps]
        med = [p["median_f"] for p in ps if p.get("median_f") is not None]
        if np.median(sh) < 0.3 or not med:
            continue
        out.append({"a": a, "b": b, "videos": len(ps), "share": round(float(np.median(sh)), 3),
                    "offset_f": round(float(np.median(med)), 2),
                    "spread_f": [round(float(np.percentile(med, 10)), 2), round(float(np.percentile(med, 90)), 2)]})
    out.sort(key=lambda p: -p["share"])
    return {"locked": out[:30], "videos": len(docs)}


def bench_score(acc, truth, doc, rd):
    if not doc:
        return
    pr = {(p["a"], p["b"]): p for p in doc.get("pairs") or []}
    leads = [s["lead_f"] for s in truth["audio"]["sfx"] if s.get("event") == "enter"]
    p = pr.get(("sfx", "layer_in"))
    if leads:
        acc.ratio("sync.sfx_to_enter_found", int(bool(p)), 1)
        if p:
            import numpy as np
            acc.add("sync.sfx_lead_err_f", abs(p["median_f"] - float(np.median(leads))))
    if truth["cuts"] and truth["audio"]["beats"]:
        on_beat = sum(1 for c in truth["cuts"] if any(abs(c["t"] - b) <= 0.05 for b in truth["audio"]["beats"]))
        if on_beat:
            q = pr.get(("cut", "beat"))
            acc.add("sync.cut_on_beat_share_err", abs((q or {}).get("share", 0.0) - on_beat / len(truth["cuts"])))


def main(argv=None):
    store.print_utf8()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pack", nargs="?")
    ap.add_argument("--id")
    ap.add_argument("--dir")
    ap.add_argument("--out")
    ap.add_argument("--words")
    a = ap.parse_args(argv)
    adir = Path(a.dir) if a.dir else (Path(a.pack) / "analysis" / a.id if a.pack and a.id else None)
    if adir is None or not adir.is_dir():
        print("error: give --dir <analysis dir>, or <pack> --id <id>", file=sys.stderr)
        return 2
    words = store.read_json(Path(a.words), None) if a.words else None
    doc = run(adir, words)
    out = Path(a.out) if a.out else adir / "sync.json"
    store.write_json(out, doc)
    top = sorted(doc["pairs"], key=lambda p: -p["share"])[:3]
    print(f"wrote {out}: {sum(doc['counts'].values())} events; tightest: "
          + ", ".join(f"{p['a']}->{p['b']} {p['share']:.0%} at {p.get('median_f')}f" for p in top))
    return 0


if __name__ == "__main__":
    sys.exit(main())
