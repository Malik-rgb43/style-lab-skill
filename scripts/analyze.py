#!/usr/bin/env python3
"""analyze.py: run the whole A2 measuring chain on one video with one command.

    analyze.py <pack> --id <id> [--video <file>] [--words <words.json>] [--language he --model <ct2 dir>]
               [--steps all|a,b,...] [--skip a,b] [--fresh a,b|all] [--jobs 3] [--dry-run]
    analyze.py <pack> --all [...]          every refs/<id>.* that has no finished run yet
    analyze.py steps                       print the steps, what each needs and the command it runs

Why: A2 is ~20 commands in a fixed order with file names that must match. Done by hand, steps get skipped,
outputs land in the wrong place (a folder called measure.json), and every rerun starts from zero. This runner
knows the order (a small graph), runs independent steps side by side (--jobs), keeps every output that already
exists (rerun a step with --fresh <step>), and reads the video kind after `kind` to skip the tools the kind's
analysis profile (assets/analysis-profiles.json) leaves out, saying which and why. Every step's exit code, time
and the tail of its log go to analysis/<id>/analyze.run.json and a table on screen. A failed step never stops
the run: the steps that need it are marked "blocked" and everything else still runs.

Outputs: <pack>/analysis/<id>/{words,measure,shots,motion,look,stems/,sound,beats,listen,kind,layers,
elements_layers,keyframes,text,vocab,sync,timeline,edit.score,factors}.json, the names decompose.py,
timeline.py and score.py read. Paid or network steps are never run here (content_read gemini, cloud
transcription): run them yourself first; their files are picked up.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import store  # noqa: E402

VIDEO_EXT = (".mp4", ".mov", ".webm", ".mkv", ".m4v")


# step: (output relative to the analysis dir, needs, profile tool name or None = always, command builder)
# A builder gets ctx {video, dir, pack, id, words?, language, model} and returns argv for a script in HERE,
# or None when an input it cannot run without is missing (then the step is "skipped" with the reason).
def _opt(ctx, flag, name):
    p = ctx["dir"] / name
    return [flag, p] if p.exists() else []


def _words(ctx):
    p = ctx["dir"] / "words.json"
    return ["--words", p] if p.is_file() else []


STEPS = {
    "words": ("words.json", (), "transcribe_words",
              lambda c: ["transcribe_words.py", c["video"], "--out", c["dir"] / "words.json",
                         "--language", c["language"], "--model", c["model"]]),
    "measure": ("measure.json", (), None,
                lambda c: ["measure_video.py", c["video"], "--out", c["dir"]]),
    "shots": ("shots.json", ("measure",), "shots",
              lambda c: ["shots.py", c["video"], "--out", c["dir"] / "shots.json", *_opt(c, "--measure", "measure.json")]),
    "motion": ("motion.json", ("measure",), "track_motion",
               lambda c: ["track_motion.py", c["video"], "--measure", c["dir"] / "measure.json",
                          "--out", c["dir"] / "motion.json"]),
    "look": ("look.json", ("measure",), "look",
             lambda c: ["look.py", c["video"], "--measure", c["dir"] / "measure.json", "--out", c["dir"] / "look.json"]),
    "stems": ("stems/rest.wav", (), "stems",
              lambda c: ["stems.py", c["video"], "--out-dir", c["dir"] / "stems"]),
    "sound": ("sound.json", ("measure", "motion", "words"), "sound_events",
              lambda c: ["sound_events.py", c["video"], "--out", c["dir"] / "sound.json",
                         *_opt(c, "--measure", "measure.json"), *_opt(c, "--motion", "motion.json"), *_words(c)]),
    "beats": ("beats.json", ("stems",), "beats",
              lambda c: ["beats.py", c["dir"] / "stems" / "rest.wav", "--out", c["dir"] / "beats.json"]
              if (c["dir"] / "stems" / "rest.wav").is_file() else
              ["beats.py", c["video"], "--out", c["dir"] / "beats.json"]),
    "listen": ("listen.json", ("stems", "words"), "listen",
               lambda c: ["listen.py", c["video"], "--out", c["dir"] / "listen.json",
                          *_opt(c, "--voice", "stems/voice.wav"), *_opt(c, "--rest", "stems/rest.wav"), *_words(c)]),
    "kind": ("kind.json", ("measure", "motion", "listen"), None,
             lambda c: ["video_kind.py", c["video"], "--out", c["dir"] / "kind.json",
                        *_opt(c, "--measure", "measure.json"), *_opt(c, "--motion", "motion.json"),
                        *_opt(c, "--listen", "listen.json")]),
    "layers": ("layers.json", ("measure", "motion", "words"), "layers",
               lambda c: ["layers.py", c["video"], "--out", c["dir"] / "layers.json",
                          *_opt(c, "--measure", "measure.json"), *_opt(c, "--motion", "motion.json"),
                          *_opt(c, "--content", "content.json"), *_words(c)]),
    "elements": ("elements_layers.json", ("layers",), "layers",
                 lambda c: ["track_elements.py", c["video"], "--layers", c["dir"] / "layers.json",
                            "--out", c["dir"] / "elements_layers.json", *_opt(c, "--measure", "measure.json")]
                 if (c["dir"] / "layers.json").is_file() else None),
    "keyframes": ("keyframes.json", ("layers", "elements"), "keyframes",
                  lambda c: ["keyframes.py", c["dir"] / "layers.json", "--out", c["dir"] / "keyframes.json",
                             *_opt(c, "--elements", "elements_layers.json"), *_opt(c, "--faces", "measure.json")]
                  if (c["dir"] / "layers.json").is_file() else None),
    "text": ("text.json", ("layers", "words"), "text_timeline",
             lambda c: ["text_timeline.py", c["video"], "--layers", c["dir"] / "layers.json",
                        "--out", c["dir"] / "text.json", *_words(c)]
             if (c["dir"] / "layers.json").is_file() else None),
    "vocab": ("vocab.json", ("shots", "keyframes", "layers"), "vocab",
              lambda c: ["vocab.py", "label-video", c["video"], "--out", c["dir"] / "vocab.json",
                         *_opt(c, "--shots", "shots.json"), *_opt(c, "--keyframes", "keyframes.json"),
                         *_opt(c, "--layers", "layers.json")]),
    "sync": ("sync.json", ("sound", "beats", "keyframes", "text", "listen"), "sync",
             lambda c: ["sync.py", "--dir", c["dir"], "--out", c["dir"] / "sync.json", *_words(c)]),
    "timeline": ("timeline.json", ("kind", "shots", "look", "sync", "vocab", "text", "keyframes"), None,
                 lambda c: ["timeline.py", "build", "--dir", c["dir"]]),
    "score": ("edit.score", ("timeline",), None,
              lambda c: ["score.py", "from-timeline", "--dir", c["dir"]]),
    "decompose": ("factors.json", ("timeline",), None,
                  lambda c: ["decompose.py", c["pack"], "--id", c["id"]] if c["pack"] else None),
}

# steps whose tool every kind runs (the profile "base" names them by script)
PROFILE_NAMES = {"measure_video": "measure", "video_kind": "kind", "sound_events": "sound"}


def order():
    seen, out = set(), []

    def visit(s):
        if s in seen:
            return
        seen.add(s)
        for n in STEPS[s][1]:
            visit(n)
        out.append(s)
    for s in STEPS:
        visit(s)
    return out


def profile_tools(kind_doc):
    """Tool names the measured kind (and its second, when mixed) asks for, or None when unknown."""
    prof = store.read_json(HERE.parent / "assets" / "analysis-profiles.json", None) or {}
    kinds = prof.get("kinds") or {}
    names = [kind_doc.get("kind")]
    if kind_doc.get("mixed") or (kind_doc.get("confidence") or 1) < 0.6:
        names.append(kind_doc.get("second"))
    tools = set(prof.get("base") or [])
    hit = False
    for k in names:
        if k in kinds:
            hit = True
            tools.update(kinds[k].get("tools") or [])
    return tools if hit else None


def find_video(pack, vid):
    for p in sorted((Path(pack) / "refs").glob(f"{vid}.*")):
        if p.suffix.lower() in VIDEO_EXT:
            return p
    return None


def run_one(argv, timeout):
    t0 = time.time()
    try:
        r = subprocess.run([sys.executable, str(HERE / argv[0]), *map(str, argv[1:])], capture_output=True,
                           text=True, encoding="utf-8", errors="replace", timeout=timeout)
        code, log = r.returncode, (r.stdout + r.stderr)
    except subprocess.TimeoutExpired:
        code, log = "timeout", f"timed out after {timeout} s"
    return code, log[-800:], round(time.time() - t0, 1)


AUDIO_STEPS = {"words", "stems", "beats", "listen"}  # sound.json still runs: it writes an empty event list


def has_audio(video):
    """True / False from ffprobe; None when ffprobe cannot tell (then every step runs as before)."""
    try:
        r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index",
                            "-of", "csv=p=0", str(video)], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    return bool(r.stdout.strip()) if r.returncode == 0 else None


def _log(*a):
    print(*a, flush=True)


def analyze(ctx, steps=None, skip=(), fresh=(), jobs=3, dry=False, timeout=3600, log=_log):
    adir = ctx["dir"]
    adir.mkdir(parents=True, exist_ok=True)
    want = [s for s in order() if (steps is None or s in steps) and s not in skip]
    status = {}
    run_path = adir / "analyze.run.json"
    prev = store.read_json(run_path, {}) or {}

    def done(s):
        """Cached = its output exists and no input it needs was rewritten after it (a step re-run later, or
        one that failed and was fixed, makes every step built on it stale)."""
        out = adir / STEPS[s][0]
        if not out.exists() or s in fresh or "all" in fresh:
            return False
        t = out.stat().st_mtime
        return not any((adir / STEPS[n][0]).exists() and (adir / STEPS[n][0]).stat().st_mtime > t + 1e-3
                       for n in STEPS[s][1])

    def settle(s):
        """Decide what s is now: cached, skipped, blocked, ready (argv) or waiting."""
        out, needs, tool, build = STEPS[s]
        if any(n in want and status.get(n, {}).get("state") in (None, "running") for n in needs):
            return "waiting", None  # settle the needs first: one may be re-run and make s stale
        if done(s):
            return "cached", None
        for n in needs:
            st = status.get(n, {}).get("state")
            if st in ("failed", "blocked") and n in ("measure", "layers", "timeline"):
                return "blocked", f"needs {n} ({st})"
        if s in AUDIO_STEPS and ctx.get("has_audio") is False and not (s == "words" and ctx.get("words_src")):
            return "skipped", "the video has no audio stream"
        if tool and ctx.get("profile") is not None and tool not in ctx["profile"] and s not in (steps or ()):
            return "skipped", f"the {ctx.get('kind')} profile leaves out {tool}"
        if s == "words" and ctx.get("words_src"):
            return "copy", None
        argv = build(ctx)
        if argv is None:
            return "skipped", "an input it needs is missing"
        return "ready", argv

    pending = list(want)
    with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        running = {}
        while pending or running:
            progressed = False
            for s in list(pending):
                state, info = settle(s)
                if state == "waiting":
                    continue
                pending.remove(s)
                progressed = True
                if state == "ready" and dry:
                    status[s] = {"state": "would run", "cmd": " ".join(str(a) for a in info)}
                    log(f"  {s:10s} would run: {status[s]['cmd']}")
                    continue
                if state == "ready":
                    status[s] = {"state": "running", "cmd": " ".join(str(a) for a in info)}
                    log(f"  {s:10s} start")
                    running[pool.submit(run_one, info, timeout)] = s
                    continue
                if state == "copy":
                    shutil.copyfile(ctx["words_src"], adir / "words.json")
                    state, info = "done", f"copied from {ctx['words_src']}"
                status[s] = {"state": state, "why": info} if info else {"state": state}
                if s == "kind" and state in ("cached", "done"):
                    _read_kind(ctx, log)
            if running:
                fin, _ = wait(list(running), return_when=FIRST_COMPLETED, timeout=None if not progressed else 0.05)
                for f in fin:
                    s = running.pop(f)
                    code, tail, secs = f.result()
                    ok = code == 0 and (adir / STEPS[s][0]).exists()
                    status[s].update(state="done" if ok else "failed", code=code, secs=secs, log=tail)
                    log(f"  {s:10s} {'done' if ok else 'FAILED'} in {secs} s" + ("" if ok else f": {tail[-300:]}"))
                    if s == "kind" and ok:
                        _read_kind(ctx, log)
            elif pending and not progressed:
                for s in pending:  # a need outside `want` never arrives
                    status[s] = {"state": "blocked", "why": "its needs were not run"}
                pending = []
    if not dry:
        prev.update({k: v for k, v in status.items()})
        store.write_json(run_path, {**prev, "_video": str(ctx["video"]), "_kind": ctx.get("kind"),
                                    "_updated": time.strftime("%Y-%m-%d %H:%M")})
    return status


def _read_kind(ctx, log):
    doc = store.read_json(ctx["dir"] / "kind.json", None) or {}
    ctx["kind"] = doc.get("kind")
    if ctx.get("use_profile", True):
        ctx["profile"] = profile_tools(doc)
        if ctx["profile"] is not None:
            log(f"  kind: {doc.get('kind')} (second {doc.get('second')}); profile tools: "
                f"{', '.join(sorted(ctx['profile']))}")


def table(status):
    rows = ["| step | state | secs | note |", "|---|---|---|---|"]
    for s in order():
        if s not in status:
            continue
        st = status[s]
        note = st.get("why") or ("" if st.get("state") in ("done", "cached") else (st.get("log") or "")[-120:])
        rows.append(f"| {s} | {st.get('state')} | {st.get('secs', '')} | {str(note).replace('|', '/').strip()} |")
    return "\n".join(rows)


def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]
    if argv[:1] == ["steps"]:
        for s in order():
            out, needs, tool, _ = STEPS[s]
            print(f"{s:10s} -> {out:22s} needs {', '.join(needs) or '-':40s} profile tool {tool or '(always)'}")
        return 0
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pack", nargs="?", help="style pack folder (analysis/<id>/ inside it)")
    ap.add_argument("--id", help="video id (refs/<id>.* in the pack)")
    ap.add_argument("--all", action="store_true", help="every refs/<id>.* video of the pack")
    ap.add_argument("--video", help="video file (default refs/<id>.*)")
    ap.add_argument("--dir", help="analysis folder without a pack (default <pack>/analysis/<id>)")
    ap.add_argument("--words", help="an existing words.json (e.g. the cut pipeline's aligned words) to use")
    ap.add_argument("--language", default="auto")
    ap.add_argument("--model", default="small", help="faster-whisper size or local CT2 folder (Hebrew: ivrit-ai)")
    ap.add_argument("--steps", default="all", help="comma list of steps, or all")
    ap.add_argument("--skip", default="", help="comma list of steps to leave out")
    ap.add_argument("--fresh", default="", help="comma list of steps to rerun even when their output exists, or all")
    ap.add_argument("--no-profile", action="store_true", help="run every tool whatever the video kind")
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--timeout", type=int, default=3600, help="seconds per step")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    if not a.pack and not a.dir:
        ap.error("give a pack (with --id or --all) or --dir with --video")
    ids = [a.id] if a.id else []
    if a.all:
        ids = sorted({p.stem for p in (Path(a.pack) / "refs").glob("*.*") if p.suffix.lower() in VIDEO_EXT})
    if not ids and not a.dir:
        ap.error("give --id, --all or --dir")
    steps = None if a.steps == "all" else set(a.steps.split(","))
    bad = (steps or set()) | set(filter(None, a.skip.split(","))) | (set(filter(None, a.fresh.split(","))) - {"all"})
    unknown = bad - set(STEPS)
    if unknown:
        ap.error(f"unknown step(s): {', '.join(sorted(unknown))}; see `analyze.py steps`")
    worst = 0
    for vid in ids or [None]:
        video = Path(a.video) if a.video else find_video(a.pack, vid)
        if video is None or not video.is_file():
            print(f"error: no video for {vid} (refs/{vid}.* or --video)", file=sys.stderr)
            worst = 2
            continue
        adir = Path(a.dir) if a.dir else Path(a.pack) / "analysis" / vid
        if adir.joinpath("measure.json").is_dir():
            print(f"error: {adir / 'measure.json'} is a folder (an old run wrote into it); move it away first",
                  file=sys.stderr)
            worst = 2
            continue
        ctx = {"video": video, "dir": adir, "pack": a.pack, "id": vid, "language": a.language, "model": a.model,
               "words_src": a.words, "use_profile": not a.no_profile, "profile": None,
               "has_audio": has_audio(video)}
        print(f"analyze {vid or adir}: {video}" + ("" if ctx["has_audio"] else " (no audio stream)"), flush=True)
        st = analyze(ctx, steps, set(filter(None, a.skip.split(","))), set(filter(None, a.fresh.split(","))),
                     a.jobs, a.dry_run, a.timeout)
        print(table(st), flush=True)
        if any(v.get("state") == "failed" for v in st.values()):
            worst = max(worst, 1)
    return worst


if __name__ == "__main__":
    sys.exit(main())
