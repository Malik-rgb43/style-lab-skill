#!/usr/bin/env python3
"""Which open font each on-screen text of a reference is closest to: every text style of content.json gets its crop
ranked against the fonts on this machine (font_match.py, chamfer distance on ink edges), next to the font the content
read recognised by eye (font_guess), so the style takes a font that is really there and has the glyphs.

    font_id.py <video> --content <dir>/content.json --out <dir>/fonts.json [--fonts-dir D ...] [--lang he] [--top 5]

Per content.json "type" entry {text, t, font_guess}: the box is the frame read nearest t whose element (kind text,
text_hook) has the same words, else the biggest text box of measure.json at that time (--measure). The frame is
grabbed at full size, the box cropped with a 6 % margin, and ranked. A font without every character of the text is
skipped, never chosen. Fonts: --fonts-dir (repeatable), <store>/fonts and the system font folders.

Writes fonts.json (schema "fonts/1"): {texts: [{text, t, font_guess, box, crop, results: [{family, file, score}],
guess_in_top: bool|null, guess_rank}], families: [{family, texts, best_score}]}. Local only: no network, no upload.
Exit codes: 0 ok, 2 bad input (no type entries), 3 a tool is missing (ffmpeg, Pillow, numpy).
"""
import argparse
import importlib.util
import re
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import store  # noqa: E402

MARGIN = 0.06


def _norm_text(s):
    return re.sub(r"\W+", "", str(s or "").lower())


def find_box(content, measure, text, t):
    """[x, y, w, h] fractions of the text near t, or None."""
    want = _norm_text(text)
    best = None
    for f in (content or {}).get("frames") or []:
        if not isinstance(f.get("t"), (int, float)) or abs(f["t"] - t) > 1.5:
            continue
        for e in f.get("elements") or []:
            if e.get("kind") not in ("text", "text_hook") or not isinstance(e.get("box_2d"), list):
                continue
            lab = _norm_text(e.get("label"))
            if want and lab and (want in lab or lab in want):
                d = abs(f["t"] - t)
                if best is None or d < best[0]:
                    y0, x0, y1, x1 = [v / 1000.0 for v in e["box_2d"]]
                    best = (d, [x0, y0, x1 - x0, y1 - y0])
    if best:
        return best[1]
    boxes = [b for b in ((measure or {}).get("text") or {}).get("boxes") or []
             if isinstance(b.get("t"), (int, float)) and abs(b["t"] - t) <= 0.5 and isinstance(b.get("box"), list)]
    if boxes:
        return list(max(boxes, key=lambda b: b.get("h_pct") or 0)["box"])
    return None


def crop(video, t, box, out):
    from PIL import Image
    full = out.with_suffix(".frame.png")
    r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{t:.3f}", "-i", str(video), "-frames:v", "1",
                        str(full)], stdin=subprocess.DEVNULL, capture_output=True)
    if r.returncode or not full.exists():
        raise ValueError(f"could not grab the frame at {t:.2f} s")
    with Image.open(full) as im:
        W, H = im.size
        x, y, w, h = box
        mx, my = w * MARGIN, h * MARGIN
        rect = (max(0, int((x - mx) * W)), max(0, int((y - my) * H)), min(W, int((x + w + mx) * W)),
                min(H, int((y + h + my) * H)))
        if rect[2] - rect[0] < 4 or rect[3] - rect[1] < 4:
            raise ValueError("the box is too small")
        im.crop(rect).save(out)
    full.unlink()
    return out


def font_dirs(extra):
    import font_match
    dirs = [Path(d) for d in extra] + [store.path("fonts")] + font_match._system_dirs()
    return [d for d in dirs if d.exists()]


def identify(video, content, measure, out_dir, dirs, lang="he", top=5):
    import font_match
    files = font_match.list_fonts(dirs)
    texts = []
    for k, ty in enumerate((content or {}).get("type") or []):
        text, t = ty.get("text"), ty.get("t")
        if not (isinstance(text, str) and text.strip() and isinstance(t, (int, float))):
            continue
        row = {"text": text, "t": t, "font_guess": ty.get("font_guess") or "", "box": None, "crop": None,
               "results": [], "guess_in_top": None, "guess_rank": None, "note": ""}
        box = find_box(content, measure, text, t)
        if not box:
            row["note"] = "no box for this text"
            texts.append(row)
            continue
        row["box"] = [round(v, 4) for v in box]
        try:
            c = crop(video, float(t), box, Path(out_dir) / f"text_{k:02d}.png")
            got = font_match.rank_full(c, text, files, lang, top)
            row["crop"] = str(c)
            row["results"] = [{k2: r[k2] for k2 in ("family", "file", "score")} for r in got["results"]]
            row["skipped_no_glyphs"] = len(got.get("skipped_no_glyphs") or [])
        except ValueError as e:
            row["note"] = str(e)
        g = _norm_text(row["font_guess"])
        if g and row["results"]:
            ranks = [i for i, r in enumerate(row["results"]) if g in _norm_text(r["family"])
                     or _norm_text(r["family"]) in g]
            row["guess_in_top"] = bool(ranks)
            row["guess_rank"] = ranks[0] + 1 if ranks else None
        texts.append(row)
    fam = {}
    for r in texts:
        if r["results"]:
            b = r["results"][0]
            f = fam.setdefault(b["family"], {"family": b["family"], "texts": 0, "best_score": b["score"]})
            f["texts"] += 1
            f["best_score"] = min(f["best_score"], b["score"])
    return {"schema": "fonts/1", "lang": lang, "fonts_checked": len(files), "texts": texts,
            "families": sorted(fam.values(), key=lambda f: (-f["texts"], f["best_score"]))}


def main(argv=None):
    store.print_utf8()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--content", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--measure")
    ap.add_argument("--fonts-dir", action="append", default=[])
    ap.add_argument("--lang", default="he")
    ap.add_argument("--top", type=int, default=5)
    a = ap.parse_args(argv)
    gone = [m for m in ("numpy", "PIL") if importlib.util.find_spec(m) is None] + \
        [t for t in ("ffmpeg",) if not shutil.which(t)]
    if gone:
        print(f"missing: {', '.join(gone)}", file=sys.stderr)
        return 3
    content = store.read_json(Path(a.content), None)
    if not isinstance(content, dict) or not content.get("type"):
        print("error: content.json has no type entries (fill them, or run content_read.py first)", file=sys.stderr)
        return 2
    if not Path(a.video).is_file():
        print(f"error: no such video: {a.video}", file=sys.stderr)
        return 2
    measure = store.read_json(Path(a.measure), None) if a.measure else None
    out_dir = Path(a.out).parent / "fonts"
    out_dir.mkdir(parents=True, exist_ok=True)
    doc = identify(a.video, content, measure, out_dir, font_dirs(a.fonts_dir), a.lang, a.top)
    store.write_json(a.out, doc)
    top = ", ".join(f"{f['family']} x{f['texts']}" for f in doc["families"][:4]) or "none"
    print(f"wrote {a.out}: {len(doc['texts'])} texts, {doc['fonts_checked']} fonts checked; closest: {top}")
    return 0


if __name__ == "__main__":
    sys.exit(store.exit_on_lock_timeout(main))
