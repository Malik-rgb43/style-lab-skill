#!/usr/bin/env python3
"""Gemini read of every reference video: names, exact text, entrance kinds, cuts, design system, transcript.

Gemini watches the whole video (pictures and sound) and names what is in it far better than the local tools; its
times sit on a coarse grid and run early and it gives no usable durations or curves. So its read is one input of
`reconcile.py`, which keeps the names and takes every time, duration and speed curve from the measurements.

Two routes, chosen once in the setup (`gemini_read.py setup`), both write <pack>/analysis/<id>/gemini_read.json:

  playwright  the Gemini website in the Playwright browser (the owner's Google account, normal chat, no API key).
              Always the same Playwright MCP server that keeps the owner's sign-ins (Higgsfield, ChatGPT, Gemini)
              in its persistent profile, never an isolated or new browser; open.js stops when Gemini is not
              signed in, and the owner signs in there himself.
              Claude drives it: `prep` makes small copies and two browser scripts, Claude runs them with the
              Playwright tools, saves the answer, then `ingest` checks it. Free with the account's plan; the free
              tier stops reading videos after a few a day (the answer is then "could not open the file").
  api         the Gemini API with GEMINI_API_KEY (paid per call). `api` prints the price without --yes.

A reference video leaves the machine on both routes: only with the owner's yes. The setup records a standing yes
(`--preapproved yes`) when the owner gives one; without it, ask before each run.

Usage:
  gemini_read.py setup --route playwright|api|off [--preapproved yes|no] [--upload-dir DIR]
  gemini_read.py show-setup
  gemini_read.py prep <pack> (--id ID [--id ID ...] | --all) [--upload-dir DIR] [--redo]
  gemini_read.py ingest <pack> --id ID [--txt FILE]       check the saved answer, write gemini_read.json
  gemini_read.py status <pack>
  gemini_read.py api <pack> (--id ID ... | --all) [--yes] [--redo]
  gemini_read.py prompt                                     print the prompt

The playwright loop, per id that `prep` lists (the paths are printed by prep):
  1. browser_run_code_unsafe  filename=<upload_dir>/open.js         new chat, opens the file chooser
  2. browser_file_upload      paths=[<upload_dir>/<id>.mp4]          attach the video
  3. browser_run_code_unsafe  filename=<upload_dir>/ask.js          sends the prompt, waits for the answer, asks
                                                                     once more when the upload was not ready yet
  4. browser_evaluate         function=<the SAVE_FN prep prints>, filename=<upload_dir>/<id>.gemini.txt
  5. gemini_read.py ingest <pack> --id <id>
ingest exit 3 = Gemini did not see the video (not processed yet, or the daily limit): try the id again later.

Checks in ingest (proof the video was attached and watched): valid JSON (stray quotes repaired), Gemini's
duration within 1.5 s of the real one, at least 3 elements, no "could not open". The first spoken words are
printed so a person can see they belong to this video.

Exit codes: 0 ok, 1 a check failed (wrong video), 2 bad input or no yes, 3 not read yet (retry later or missing key).
"""
import argparse
import datetime as dt
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import store  # noqa: E402

SCHEMA = "gemini_read/1"
VIDEO_EXT = {".mp4", ".mov", ".mkv", ".webm", ".m4v", ".avi"}
DUR_TOL = 1.5
MIN_ELEMENTS = 3
MAX_H = 720
BLOCKED = re.compile(r"(could not be opened|cannot open|can't open|unable to (open|access|view)|"
                     r"no video frames|not able to (view|watch))", re.I)

PROMPT = (
    'You are analysing a short edited video so that an editor can rebuild it exactly. Describe only what you see '
    'and hear. Do not rate, praise or give advice. Give every time in seconds with 2 decimals. If you are not sure '
    'of a value, write "unsure" instead of guessing. Return ONE JSON object with these keys: (1) "video": '
    'duration_s, aspect, what kind of video it is in 1 sentence. (2) "cuts": every cut or transition in order: '
    '[{"t", "kind": "hard cut | dissolve | whip | zoom | wipe | push | morph | flash | glitch | other", '
    '"dur_frames", "note": what carries across the cut}]. (3) "shots": for each shot: {"t0", "t1", "background": '
    'colours and look, "camera": "static | push in | pull out | pan | tilt | shake | drift" with times, "depth": '
    'how many depth layers and what is in front / behind, "why": what this shot tells the viewer in <= 12 words}. '
    '(4) "elements": EVERY separate visual element that appears (each text line, icon, card, button, cursor, logo, '
    'shape, image, photo, video inside a frame): [{"id", "what", "text": exact words if text, "t_in", "t_settled", '
    '"t_out", "t_gone", "box": [x, y, w, h] as % of the frame at rest, "enter": {"how": "cut on | fade | slide '
    'from left/right/top/bottom | scale up | pop with overshoot | typed | word by word | letter by letter | mask '
    'reveal | morph from <id> | draw on | focus pull", "dur_frames", "speed_feel": "starts fast and settles | slow '
    'then fast | constant | bounces | overshoots and returns"}, "while_on": any motion while on screen, "exit": '
    'same fields as enter, "motion_blur": true/false, "glow_or_shadow", "font": closest family, weight, colour hex '
    '(text only), "moves_with": ids that move together with it and which starts first by how many frames}]. (5) '
    '"text_timeline": for every on-screen text the time each word becomes visible: [{"element", "words": [{"w", '
    '"t"}]}]. (6) "sound": {"speech": [{"t0", "t1", "text", "stressed_words"}] or [], "music": {"present", '
    '"genre", "mood", "bpm", "changes": [{"t", "what": "drop | build | stop | new section"}]}, "sfx": [{"t", '
    '"name": "whoosh | click | pop | hit | riser | glitch | chime | typing | other", "synced_to": element id or '
    'cut, "offset_frames"}]}. (7) "sync": the 5 clearest cases where sound and picture are locked together: [{"t", '
    '"what_happens", "what_is_heard"}]. (8) "structure": [{"part": "hook | setup | turn | payoff | cta", "t0", '
    '"t1", "what"}]. (9) "design_system": the constants of the look: layout grid and margins in % of the frame, '
    'the card or frame shape (corner radius, shadow, border), the type system (families, weights, sizes as % of '
    'frame height, letter spacing), the palette as hex values with the role of each colour, textures and grain, '
    'and what never changes between shots. (10) "rebuild_notes": the 5 things an editor is most likely to get '
    'wrong when rebuilding this video, each with its time. Be exhaustive in "elements": do not merge separate '
    'elements and do not skip small ones. Output only the JSON.')
RETRY_PROMPT = ("The video is attached above. Watch it fully now, including the audio, and fill the same JSON with "
                "real values. Output only the JSON.")
SAVE_FN = ("() => [...document.querySelectorAll('message-content')].map(m => m.innerText)"
           ".reduce((a, b) => b.length > a.length ? b : a, '')")

OPEN_JS = r"""async (page) => {
  await page.goto('https://gemini.google.com/app');
  if (/accounts\.google\.com/.test(page.url())) return { signed_in: false, stop: 'sign-in page: the owner signs in in this browser' };
  await page.waitForSelector('.ql-editor', { timeout: 30000 });
  const guest = await page.getByRole('link', { name: /^(sign in|כניסה|התחברות)$/i }).count()
              + await page.getByRole('button', { name: /^(sign in|כניסה|התחברות)$/i }).count();
  if (guest > 0) return { signed_in: false, stop: 'Gemini is open as a guest: the owner signs in in this browser (never a new browser)' };
  await page.getByRole('button', { name: /העלאה וכלים|upload|tools/i }).first().click();
  await page.getByRole('menuitem', { name: /העלאת קבצים|upload files/i }).first().click({ noWaitAfter: true });
  return { signed_in: true, next: 'file chooser open: now browser_file_upload' };
}
"""

ASK_JS = """async (page) => {
  const PROMPT = __PROMPT__;
  const RETRY = __RETRY__;
  const count = () => page.evaluate(() => document.querySelectorAll('message-content').length);
  const longest = () => page.evaluate(() => [...document.querySelectorAll('message-content')]
    .map(m => m.innerText).reduce((a, b) => b.length > a.length ? b : a, ''));
  const attached = await page.evaluate(() => !!document.querySelector('uploader-file-preview, .file-preview, video, [data-test-id*="file"]'));
  async function send(text) {
    const before = await count();
    await page.locator('.ql-editor').fill(text);
    await page.waitForTimeout(1200);
    await page.locator('.ql-editor').press('Enter');
    for (let i = 0; i < 30 && (await count()) <= before; i++) await page.waitForTimeout(2000);
    let last = -1, same = 0, t = '';
    for (let i = 0; i < 90; i++) {
      await page.waitForTimeout(4000);
      t = await longest();
      if (t.length > 0 && t.length === last) { same++; if (same >= (t.length > 2000 ? 4 : 6)) break; } else same = 0;
      last = t.length;
    }
    return t;
  }
  await page.waitForTimeout(30000);  // let the upload finish processing
  let text = await send(PROMPT);
  let retried = false;
  if (text.length < 2000 || /"duration_s":\\s*"unsure"/.test(text)) { retried = true; text = await send(RETRY); }
  const empty = text.length < 2000 || /"duration_s":\\s*"unsure"/.test(text);
  return { attached_seen: attached, retried, chars: text.length, empty, url: page.url(),
           next: empty ? 'not read: ingest will say retry later' : 'save with browser_evaluate (SAVE_FN) then ingest' };
}
"""


# ------------------------------------------------------------------ helpers

def cfg():
    return store.settings()["gemini_read"]


def find_video(pack, vid):
    for p in sorted((Path(pack) / "refs").glob(f"{vid}.*")):
        if p.suffix.lower() in VIDEO_EXT:
            return p
    return None


def all_ids(pack):
    return sorted({p.stem for p in (Path(pack) / "refs").glob("*.*") if p.suffix.lower() in VIDEO_EXT})


def held_out(pack):
    out = set()
    for name, key in (("fingerprint.json", "held_out"), ("proof.json", "holdout")):
        try:
            v = json.loads((Path(pack) / name).read_text(encoding="utf-8")).get(key) or []
        except (OSError, ValueError, AttributeError):
            continue
        out |= {str(x) for x in v} if isinstance(v, list) else set()
    return out


def duration(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of",
                        "default=nw=1:nk=1", str(path)], capture_output=True, text=True)
    try:
        return float(r.stdout.strip())
    except ValueError:
        return None


def small_copy(src, dst):
    """A <=720p H.264/AAC copy with the index up front (uploads faster, Gemini opens it reliably)."""
    cmd = ["ffmpeg", "-v", "error", "-y", "-i", str(src), "-vf", f"scale=-2:'min({MAX_H},ih)'", "-c:v", "libx264",
           "-preset", "fast", "-crf", "23", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k",
           "-movflags", "+faststart", str(dst)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg failed on {src.name}: {r.stderr[-300:]}")


def parse_answer(raw):
    """The JSON object in Gemini's answer. Repairs the raw quotes it leaves inside text values."""
    try:
        s = json.loads(raw)
        if isinstance(s, str):
            raw = s
    except ValueError:
        pass
    a, b = raw.find("{"), raw.rfind("}")
    if a < 0 or b <= a:
        raise ValueError("no JSON object in the answer")
    body = raw[a:b + 1]
    try:
        return json.loads(body)
    except ValueError:
        pass
    fixed = []
    for line in body.splitlines():
        m = re.match(r'^(\s*"[^"]+":\s*)"(.*)"(,?)\s*$', line)
        if m:
            inner = m.group(2).replace('\\"', '"').replace('"', '\\"')
            line = f'{m.group(1)}"{inner}"{m.group(3)}'
        fixed.append(line)
    s = "\n".join(fixed)
    s = re.sub(r'(:\s*)""(?=[^\s,}\]])', r'\1"\\"', s)
    s = re.sub(r'(?<=[^:\s\[{,\\])""(\s*[,}\]])', r'\\""\1', s)
    return json.loads(s)


NUM = re.compile(r"^\s*-?\d+(\.\d+)?\s*$")
TEXT_KEYS = {"text", "w", "id", "element", "what", "note", "words"}


def numbers(o, key=None):
    """Gemini sometimes writes every number as a string ("46.92"): turn those into floats, except in text fields
    (a text line can be just a number on screen)."""
    if isinstance(o, dict):
        return {k: numbers(v, k) for k, v in o.items()}
    if isinstance(o, list):
        return [numbers(v, key) for v in o]
    if isinstance(o, str) and key not in TEXT_KEYS and NUM.match(o):
        return float(o)
    return o


def judge(raw, real_s):
    """-> (state, doc_or_None, note). state: ok | not_read | wrong_video | invalid."""
    if BLOCKED.search(raw[:3000]) and len(raw) < 4000:
        return "not_read", None, "Gemini could not open the video (daily limit or a failed upload): retry later"
    try:
        d = numbers(parse_answer(raw))
    except ValueError as e:
        return "invalid", None, f"no valid JSON ({str(e)[:80]})"
    g = (d.get("video") or {}).get("duration_s")
    els = d.get("elements") or []
    if not isinstance(g, (int, float)) or len(els) < MIN_ELEMENTS:
        return "not_read", d, "Gemini answered without watching (duration unsure or no elements): retry later"
    if real_s is not None and abs(float(g) - real_s) > DUR_TOL:
        return "wrong_video", d, f"Gemini's duration {g} s is not the video's {real_s:.2f} s: a different video?"
    return "ok", d, ""


def first_words(d):
    sp = ((d or {}).get("sound") or {}).get("speech") or []
    return (sp[0].get("text") or "")[:70] if sp and isinstance(sp[0], dict) else ""


def queue_path(pack):
    return Path(pack) / "analysis" / "_gemini_queue.json"


def load_queue(pack):
    try:
        return json.loads(queue_path(pack).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"upload_dir": None, "items": {}}


def save_queue(pack, q):
    queue_path(pack).parent.mkdir(parents=True, exist_ok=True)
    queue_path(pack).write_text(json.dumps(q, ensure_ascii=False, indent=1), encoding="utf-8")


def write_read(pack, vid, d, meta):
    out = Path(pack) / "analysis" / vid / "gemini_read.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    doc = dict(d)
    doc["_meta"] = dict(meta, schema=SCHEMA, read_at=dt.datetime.now().isoformat(timespec="seconds"))
    out.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


def need_yes(route):
    c = cfg()
    if c.get("route") == route and c.get("preapproved"):
        return False
    return True


def pick_ids(pack, a):
    ids = list(a.id or [])
    if a.all:
        ids = all_ids(pack)
    if not ids:
        raise SystemExit("give --id or --all")
    return ids


# ------------------------------------------------------------------ commands

def cmd_setup(a):
    def fn(d):
        g = d.get("gemini_read") if isinstance(d.get("gemini_read"), dict) else {}
        g["route"] = a.route
        if a.preapproved:
            g["preapproved"] = a.preapproved == "yes"
        if a.upload_dir:
            g["upload_dir"] = str(Path(a.upload_dir).expanduser())
        if a.browser:
            g["browser"] = a.browser
        d["gemini_read"] = g
    store.update_json(store.path("settings.json"), {}, fn)
    c = cfg()
    print(f"gemini_read: route {c['route']}, standing yes {'on' if c['preapproved'] else 'off'}, "
          f"upload dir {c['upload_dir'] or '(not set)'}, browser {c.get('browser') or 'playwright'}")
    if c["route"] == "playwright":
        print("next: open gemini.google.com in that Playwright browser, the owner signs in once, then "
              "`doctor.py session --set gemini-playwright=ok`. Use the same Playwright MCP server that keeps the "
              "owner's other sign-ins (a persistent profile: never started with --isolated, never a new browser, "
              "never sign out). The upload dir must be under that server's --output-dir or the working folder.")
    elif c["route"] == "api":
        print("next: set GEMINI_API_KEY (aistudio.google.com/apikey); `doctor.py` shows it under content_cloud.")
    return 0


def cmd_show(a):
    c = cfg()
    print(json.dumps(c, ensure_ascii=False, indent=1))
    print(f"GEMINI_API_KEY {'set' if os.environ.get('GEMINI_API_KEY') else 'not set'}")
    return 0


def cmd_prompt(a):
    print(PROMPT)
    return 0


def cmd_prep(a):
    pack = Path(a.pack)
    up = a.upload_dir or cfg().get("upload_dir")
    if not up:
        print("error: no upload dir: give --upload-dir or `gemini_read.py setup --upload-dir DIR`", file=sys.stderr)
        return 2
    if need_yes("playwright") and not a.yes:
        print("the reference videos go to Google Gemini: ask the owner first, then rerun with --yes "
              "(or record a standing yes with `setup --route playwright --preapproved yes`)", file=sys.stderr)
        return 2
    up = Path(up).expanduser()
    up.mkdir(parents=True, exist_ok=True)
    (up / "open.js").write_text(OPEN_JS, encoding="utf-8")
    (up / "ask.js").write_text(ASK_JS.replace("__PROMPT__", json.dumps(PROMPT))
                               .replace("__RETRY__", json.dumps(RETRY_PROMPT)), encoding="utf-8")
    q = load_queue(pack)
    q["upload_dir"] = str(up)
    ho = held_out(pack)
    todo = []
    for vid in pick_ids(pack, a):
        src = find_video(pack, vid)
        if src is None:
            print(f"{vid}: no video in refs/", file=sys.stderr)
            continue
        done = (pack / "analysis" / vid / "gemini_read.json").exists()
        if done and not a.redo:
            q["items"].setdefault(vid, {})["state"] = "ok"
            continue
        dst = up / f"{vid}.mp4"
        if not dst.exists() or a.redo:
            small_copy(src, dst)
        q["items"][vid] = {"state": "pending", "upload": str(dst), "duration_s": duration(dst),
                           "held_out": vid in ho}
        todo.append(vid)
    save_queue(pack, q)
    print(f"upload dir: {up}")
    print(f"to read ({len(todo)}): {' '.join(todo) or '-'}")
    if any(q["items"][v]["held_out"] for v in todo):
        print("held-out ids are read too; reconcile summary and the board leave them out until the A7 proof")
    print("\nper id, with the Playwright tools:")
    print(f"  1. browser_run_code_unsafe filename={up / 'open.js'}")
    print(f"  2. browser_file_upload paths=[{up / '<id>.mp4'}]")
    print(f"  3. browser_run_code_unsafe filename={up / 'ask.js'}")
    print(f"  4. browser_evaluate function={SAVE_FN}  filename={up / '<id>.gemini.txt'}")
    print(f"  5. gemini_read.py ingest {pack} --id <id>")
    print("ingest exit 3 twice in a row on different ids = the daily video limit: stop and continue tomorrow.")
    return 0


def cmd_ingest(a):
    pack = Path(a.pack)
    q = load_queue(pack)
    it = q["items"].get(a.id, {})
    txt = Path(a.txt) if a.txt else (Path(q.get("upload_dir") or ".") / f"{a.id}.gemini.txt")
    if not txt.is_file():
        print(f"error: no answer file {txt}", file=sys.stderr)
        return 2
    raw = txt.read_text(encoding="utf-8")
    src = Path(it["upload"]) if it.get("upload") and Path(it["upload"]).exists() else find_video(pack, a.id)
    real = it.get("duration_s") or (duration(src) if src else None)
    state, d, note = judge(raw, real)
    it.update({"state": state, "checked": dt.datetime.now().isoformat(timespec="seconds"), "note": note})
    q["items"][a.id] = it
    save_queue(pack, q)
    if state != "ok":
        print(f"{a.id}: {state.upper()}  {note}")
        return 3 if state == "not_read" else 1
    out = write_read(pack, a.id, d, {"source": "gemini-playwright", "real_duration_s": real,
                                     "gemini_duration_s": d["video"]["duration_s"], "answer_file": str(txt)})
    print(f"{a.id}: OK  real {real:.2f}s  gemini {d['video']['duration_s']}  elements {len(d.get('elements') or [])}"
          f"  cuts {len(d.get('cuts') or [])}  first words: {first_words(d)!r}  -> {out}")
    return 0


def cmd_status(a):
    pack = Path(a.pack)
    q = load_queue(pack)
    ho = held_out(pack)
    print("| id | read | state | note |\n|---|---|---|---|")
    for vid in all_ids(pack):
        have = (pack / "analysis" / vid / "gemini_read.json").exists()
        it = q["items"].get(vid, {})
        print(f"| {vid}{' (held out)' if vid in ho else ''} | {'yes' if have else 'no'} | "
              f"{'ok' if have else it.get('state', '-')} | {it.get('note', '')} |")
    return 0


def cmd_api(a):
    import content_read as cr  # noqa: E402  (shares the upload and the price table)
    pack = Path(a.pack)
    key = os.environ.get("GEMINI_API_KEY")
    ids = [v for v in pick_ids(pack, a)
           if a.redo or not (pack / "analysis" / v / "gemini_read.json").exists()]
    lo = hi = 0.0
    for vid in ids:
        src = find_video(pack, vid)
        secs = duration(src) if src else None
        if secs is None:
            continue
        pin, pout = cr.PRICES.get(cr.MODEL, (0.75, 3.75))
        toks = secs * (1 * cr.TOKENS_PER_FRAME + cr.TOKENS_PER_AUDIO_S)
        lo += ((toks + cr.PROMPT_TOKENS[0]) * pin + cr.OUTPUT_TOKENS[0] * pout) / 1e6
        hi += ((toks + cr.PROMPT_TOKENS[1]) * pin + cr.OUTPUT_TOKENS[1] * pout) / 1e6
    print(f"{len(ids)} video(s) by the Gemini API ({cr.MODEL}, 1 fps): about ${lo:.2f}-${hi:.2f}")
    if not ids:
        return 0
    if not a.yes:
        print("paid and the videos go to Google: show the owner the price; rerun with --yes on a yes", file=sys.stderr)
        return 2
    if not key:
        print("error: GEMINI_API_KEY is not set", file=sys.stderr)
        return 3
    import tempfile
    worst = 0
    for vid in ids:
        src = find_video(pack, vid)
        with tempfile.TemporaryDirectory() as td:
            small = Path(td) / f"{vid}.mp4"
            small_copy(src, small)
            real = duration(small)
            f = cr.upload(small, key)
            try:
                body = {"contents": [{"parts": [{"file_data": {"mime_type": "video/mp4", "file_uri": f["uri"]}},
                                                {"text": PROMPT}]}],
                        "generationConfig": {"responseMimeType": "application/json"}}
                _, raw = cr._req(f"{cr.API}/v1beta/models/{cr.MODEL}:generateContent", json.dumps(body).encode(),
                                 {"Content-Type": "application/json", "x-goog-api-key": key}, "POST", timeout=600)
                resp = json.loads(raw)
                text = "".join(p.get("text", "") for p in resp["candidates"][0]["content"]["parts"]
                               if not p.get("thought"))
            except (KeyError, IndexError, ValueError, RuntimeError) as e:
                print(f"{vid}: FAILED {str(e)[:200]}")
                worst = max(worst, 1)
                continue
            finally:
                cr.delete_upload(f["name"], key)
        state, d, note = judge(text, real)
        if state != "ok":
            print(f"{vid}: {state.upper()}  {note}")
            worst = max(worst, 1)
            continue
        out = write_read(pack, vid, d, {"source": "gemini-api", "model": cr.MODEL, "real_duration_s": real,
                                        "gemini_duration_s": d["video"]["duration_s"],
                                        "usage": resp.get("usageMetadata")})
        print(f"{vid}: OK  real {real:.2f}s  gemini {d['video']['duration_s']}  elements "
              f"{len(d.get('elements') or [])}  first words: {first_words(d)!r}  -> {out}")
    return worst


def main(argv=None):
    store.print_utf8() if hasattr(store, "print_utf8") else None
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("setup")
    s.add_argument("--route", required=True, choices=["playwright", "api", "off"])
    s.add_argument("--preapproved", choices=["yes", "no"])
    s.add_argument("--upload-dir")
    s.add_argument("--browser", help="the Playwright MCP server that keeps the owner's sign-ins (default playwright)")
    sub.add_parser("show-setup")
    sub.add_parser("prompt")
    for name in ("prep", "api"):
        s = sub.add_parser(name)
        s.add_argument("pack")
        s.add_argument("--id", action="append")
        s.add_argument("--all", action="store_true")
        s.add_argument("--redo", action="store_true", help="read again even when gemini_read.json exists")
        s.add_argument("--yes", action="store_true", help="the owner said yes for this run")
        if name == "prep":
            s.add_argument("--upload-dir")
    s = sub.add_parser("ingest")
    s.add_argument("pack")
    s.add_argument("--id", required=True)
    s.add_argument("--txt", help="the saved answer (default <upload_dir>/<id>.gemini.txt)")
    s = sub.add_parser("status")
    s.add_argument("pack")
    a = ap.parse_args(argv)
    try:
        return {"setup": cmd_setup, "show-setup": cmd_show, "prompt": cmd_prompt, "prep": cmd_prep,
                "ingest": cmd_ingest, "status": cmd_status, "api": cmd_api}[a.cmd](a)
    except RuntimeError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
