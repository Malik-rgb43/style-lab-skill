#!/usr/bin/env python3
"""Text in time: for every text layer, when each word appears, in what order the line is built, and how far the
word on screen is from the same word being said.

    text_timeline.py <video> --layers layers.json --out text.json [--words words.json] [--lang he|en]

Per text or caption layer of layers.json:
  - the line's ink at rest (the difference from the plate: the frame just before the layer comes in, or just after
    it leaves) is split into word blobs at the gaps wider than a quarter of the line height;
  - rapidocr reads the words once at the rest frame (exit 3 without it); with RTL text (lang.py / --lang he) the
    blobs are read right to left; when OCR cannot read the script, words are named w1, w2 ... in reading order;
  - every frame of the entrance (and every 2nd frame after it) each blob's share of its final ink is measured; a
    word is SHOWN on the first frame half of its ink is there;
  - build order: the reading-order ranks of the shown frames ("in order", "all at once", "out of order");
  - with words.json: each shown word is matched to the same word said (same text, nearest in time; else the next
    said word in order inside the layer's time) and offset_f = shown frame - said frame (negative = shown first).
Writes text.json (schema "text/1") {layers: [{id, text, rtl, words: [{w, f_shown, said_f, offset_f}], build,
offset_f: {median, p10, p90}}]}; timeline.py folds it into timeline.json "text".

Exit codes: 0 ok, 2 bad input, 3 rapidocr missing.
"""
import argparse
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import store  # noqa: E402

SCHEMA = "text/1"
SHOWN = 0.5
THR = 30
GAP_K = 0.25
ENTRANCE_F = 45


def is_rtl(s):
    return any("֐" <= c <= "׿" or "؀" <= c <= "ۿ" for c in s or "")


def word_blobs(ink, line_h):
    """[(x0, x1)] of word columns in an ink mask, left to right."""
    import numpy as np
    col = ink.any(axis=0)
    xs = np.nonzero(col)[0]
    if len(xs) == 0:
        return []
    gap = max(2, int(GAP_K * line_h))
    out, start, last = [], xs[0], xs[0]
    for x in xs[1:]:
        if x - last > gap:
            out.append((int(start), int(last) + 1))
            start = x
        last = x
    out.append((int(start), int(last) + 1))
    return out


def words_list(w):
    ws = (w or {}).get("words") if isinstance(w, dict) else w if isinstance(w, list) else []
    out = []
    for x in ws or []:
        s = x.get("start", x.get("s"))
        if s is None and x.get("start_ms") is not None:
            s = x["start_ms"] / 1000.0
        t = x.get("word") or x.get("w") or x.get("text")
        if s is not None and t:
            out.append({"w": str(t).strip().strip("‫‬"), "t": float(s)})
    return out


def norm(s):
    return "".join(c for c in str(s).lower() if c.isalnum())


def read_layer(rgb, fps, L, ocr, rtl_hint):
    import numpy as np
    n, h, w = rgb.shape[:3]
    x, y, bw, bh = L["rest_box"]
    gx, gy = 0.08 * bw, 0.25 * bh
    X0, Y0 = max(0, int((x - gx) * w)), max(0, int((y - gy) * h))
    X1, Y1 = min(w, int((x + bw + gx) * w)), min(h, int((y + bh + gy) * h))
    if X1 - X0 < 8 or Y1 - Y0 < 6:
        return None, "box too small"
    f_in, f_out = L["in_f"], L["out_f"]
    if f_in - 2 >= 0 and f_in > 0:
        plate = rgb[f_in - 2]
    elif f_out + 2 < n:
        plate = rgb[f_out + 2]
    else:
        return None, "on screen for the whole video: no clean plate to measure against"
    rest = min(n - 1, max(L.get("rest_f", f_out), f_in))
    crop = lambda f: rgb[f, Y0:Y1, X0:X1]  # noqa: E731
    pl = plate[Y0:Y1, X0:X1].astype(np.int16)
    ink_of = lambda f: np.abs(crop(f).astype(np.int16) - pl).max(axis=2) > THR  # noqa: E731
    final = ink_of(rest)
    rows = np.nonzero(final.any(axis=1))[0]
    if len(rows) < 3:
        return None, "no ink at rest"
    line_h = rows[-1] - rows[0] + 1
    blobs = word_blobs(final, line_h)
    text = L.get("text") or ""
    if ocr is not None and not text:
        try:
            res, _ = ocr(crop(rest)[..., ::-1])
            text = " ".join(r[1] for r in res or [])
        except Exception:
            text = ""
    rtl = is_rtl(text) or rtl_hint
    names = text.split() if text else []
    while names and len(blobs) > len(names) >= 1:  # a wide letter gap split a word: close the smallest gap
        gaps = [blobs[i + 1][0] - blobs[i][1] for i in range(len(blobs) - 1)]
        i = gaps.index(min(gaps))
        blobs = blobs[:i] + [(blobs[i][0], blobs[i + 1][1])] + blobs[i + 2:]
    order = list(range(len(blobs)))[::-1] if rtl else list(range(len(blobs)))
    mass = [max(1, final[:, a:b].sum()) for a, b in blobs]
    shown = [None] * len(blobs)
    f = f_in
    while f <= min(f_out, f_in + 6 * ENTRANCE_F) and any(s is None for s in shown):
        ink = ink_of(f)
        for k, (a, b) in enumerate(blobs):
            if shown[k] is None and ink[:, a:b].sum() / mass[k] >= SHOWN:
                shown[k] = f
        f += 1 if f - f_in < ENTRANCE_F else 2
    words = []
    for rank, k in enumerate(order):
        nm = names[rank] if len(names) == len(blobs) else f"w{rank + 1}"
        words.append({"w": nm, "f_shown": shown[k], "blob": blobs[k], "rank": rank})
    fs = [wd["f_shown"] for wd in words if wd["f_shown"] is not None]
    if not fs:
        build = "unknown"
    elif max(fs) - min(fs) <= 1:
        build = "all at once"
    elif all(a <= b for a, b in zip(fs, fs[1:])):
        build = "in order"
    else:
        build = "out of order"
    return {"id": L["id"], "type": L["type"], "text": text or None, "rtl": rtl, "words": words, "build": build,
            "span_f": (max(fs) - min(fs)) if fs else None}, None


def match_said(row, said, fps):
    import numpy as np
    if not said:
        return
    t0 = (min(w["f_shown"] for w in row["words"] if w["f_shown"] is not None) / fps) if any(
        w["f_shown"] is not None for w in row["words"]) else None
    if t0 is None:
        return
    pool = [s for s in said if t0 - 2.0 <= s["t"] <= t0 + 4.0]
    used = set()
    for wd in row["words"]:
        if wd["f_shown"] is None:
            continue
        cand = [i for i, s in enumerate(pool) if i not in used and norm(s["w"]) == norm(wd["w"]) and norm(wd["w"])]
        if not cand:
            cand = [i for i, s in enumerate(pool) if i not in used]
        if not cand:
            break
        i = min(cand, key=lambda i: abs(pool[i]["t"] * fps - wd["f_shown"]))
        used.add(i)
        wd["said_f"] = int(round(pool[i]["t"] * fps))
        wd["offset_f"] = wd["f_shown"] - wd["said_f"]
    offs = [wd["offset_f"] for wd in row["words"] if wd.get("offset_f") is not None]
    if offs:
        row["offset_f"] = {"median": float(np.median(offs)), "p10": float(np.percentile(offs, 10)),
                           "p90": float(np.percentile(offs, 90)), "n": len(offs)}


def run(video, layers, words=None, lang=None, ocr=None):
    import video_kind as vk
    w = (layers or {}).get("width") or 360
    rgb, fps = vk.decode_rgb(video, w)
    said = words_list(words)
    rtl_hint = lang in ("he", "ar") or any(is_rtl(s["w"]) for s in said[:20])
    rows, skipped = [], []
    for L in (layers or {}).get("layers") or []:
        if L["type"] not in ("text", "caption"):
            continue
        row, why = read_layer(rgb, fps, L, ocr, rtl_hint)
        if row is None:
            skipped.append({"id": L["id"], "why": why})
            continue
        match_said(row, said, fps)
        rows.append(row)
    return {"schema": SCHEMA, "fps": round(fps, 4), "layers": rows, "skipped": skipped,
            "said": bool(said)}


def bench_score(acc, truth, doc, rd):
    import layers as LY
    lay = store.read_json(Path(rd) / "layers.json", None) if rd else None
    if not doc or not lay:
        return
    byid = {F["id"]: T for T, F, _ in LY.match(truth, lay)}
    for row in doc.get("layers") or []:
        T = byid.get(row["id"])
        if not T or not T.get("words"):
            continue
        tw = T["words"]
        got = [w for w in row["words"] if w["f_shown"] is not None]
        acc.ratio("text.word_count_acc", int(len(row["words"]) == len(tw)), 1)
        if len(row["words"]) == len(tw):
            for a, b in zip(row["words"], tw):
                if a["f_shown"] is not None and b["f_shown"] is not None:
                    acc.add("text.word_shown_err_f", abs(a["f_shown"] - b["f_shown"]))
        for wd in got:
            if wd.get("offset_f") is not None and truth.get("said_lead_f") is not None:
                acc.add("text.said_offset_err_f", abs(wd["offset_f"] - (-truth["said_lead_f"])))
        if T.get("reveal") in ("cut-on", "fade", "slide"):
            acc.ratio("text.build_acc", int(row["build"] == "all at once"), 1)
        elif T.get("reveal") in ("word-by-word", "typewriter", "mask-rise", "scale-pop"):
            acc.ratio("text.build_acc", int(row["build"] == "in order"), 1)


def main(argv=None):
    store.print_utf8()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--layers", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--words")
    ap.add_argument("--lang")
    a = ap.parse_args(argv)
    if importlib.util.find_spec("rapidocr_onnxruntime") is None:
        print("missing: rapidocr (pip install rapidocr-onnxruntime)", file=sys.stderr)
        return 3
    lay = store.read_json(Path(a.layers), None)
    if not Path(a.video).is_file() or not lay:
        print("error: give a video and a layers.json", file=sys.stderr)
        return 2
    from rapidocr_onnxruntime import RapidOCR
    words = store.read_json(Path(a.words), None) if a.words else None
    doc = run(a.video, lay, words, a.lang, RapidOCR())
    store.write_json(a.out, doc)
    print(f"wrote {a.out}: {len(doc['layers'])} text layers; skipped {len(doc['skipped'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
