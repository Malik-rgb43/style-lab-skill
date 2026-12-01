#!/usr/bin/env python3
"""Connections check: which local tools exist, plus the MCP servers/skills Claude sees in its session.

Writes <store home>/capabilities.json; later steps pick tools only from this map.
Environment keys are checked for presence only; values are never read into output or files.

Commands:
    doctor.py                                    run local checks, print the table per stage
    doctor.py --deep                             also probe torch CUDA (slow)
    doctor.py --json                             same, print the capability map as JSON
    doctor.py --style <slug>                     check the connections the style requires (styles.py require);
                                                 exit 4 when a required one is missing
    doctor.py session --set name=ok|missing [--note ".."]   record an MCP server / skill seen in this session
    doctor.py session --clear                    forget the recorded session block
    doctor.py stages --markdown                  the connections table (for the README); runs no checks
"""
import argparse
import datetime as dt
import concurrent.futures
import glob
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import store  # noqa: E402

STAGES = {
    "train": ["ffmpeg", "ffprobe", "numpy"],
    "train_profile": ["yt-dlp"],
    "cut": ["ffmpeg", "torch", "torchaudio", "transformers", "faster_whisper",
            "model_wav2vec2_he", "model_whisper_he"],
    "cut_other_languages": ["ffmpeg", "torch", "torchaudio", "faster_whisper",
                            "model_mms_fa", "model_whisper_multi"],
    "frames": ["node", "hyperframes"],
    "motion": ["node", "hyperframes", "ffmpeg", "ffprobe"],
    "ideas": ["ffmpeg", "ffprobe"],
    "build": ["node", "hyperframes", "ffmpeg"],
    "3d": ["blender"],
    "cloud_asr": ["RUNPOD_API_KEY", "RUNPOD_ENDPOINT_ID"],
    "deep": ["ffmpeg", "numpy"],
    "content_cloud": ["GEMINI_API_KEY"],
    "publish": ["gh"],
}
PAID_STAGES = {"cloud_asr", "content_cloud"}
# Entries a stage works without: "recommended" (results are thinner without it) and "optional"
# (one measurement is skipped and reported as not_run). Neither counts as missing.
STAGE_EXTRAS = {
    "train_profile": {"optional": ["instaloader"]},
    "train": {"recommended": ["cv2"],
              "optional": ["librosa", "fontTools", "PIL", "ocr", "faster_whisper", "model_yunet"]},
    "deep": {"recommended": ["gpu", "onnxruntime"],
             "optional": ["model_transnetv2", "model_beat_this", "model_mel_roformer", "model_clap", "model_sam2",
                          "model_depth_anything", "model_silero_vad", "model_ced_mini", "model_diarization",
                          "model_dnsmos", "model_clap_music", "model_siglip2", "sherpa_onnx", "tokenizers", "cv2",
                          "PIL"]},
}
# Deep-analysis models (fetch_model.py names): presence by size only, never hashed or loaded here.
DEEP_MODELS = {"model_transnetv2": "transnetv2", "model_beat_this": "beat_this", "model_mel_roformer": "mel_roformer",
               "model_clap": "clap", "model_sam2": "sam2", "model_depth_anything": "depth_anything",
               "model_silero_vad": "silero_vad", "model_ced_mini": "ced_mini", "model_diarization": "diarization",
               "model_dnsmos": "dnsmos", "model_clap_music": "clap_music", "model_siglip2": "siglip2"}
YUNET_FILE = "face_detection_yunet_2023mar.onnx"

BINARIES = ["ffmpeg", "ffprobe", "node", "blender", "yt-dlp", "gh"]
MODULES = ["numpy", "cv2", "torch", "torchaudio", "transformers", "faster_whisper", "PIL", "librosa", "fontTools",
           "instaloader", "onnxruntime", "tokenizers", "sherpa_onnx"]
# Precise cut models: presence in the cache only (same rule as align.py); a model is never loaded here.
MODELS = {
    "model_wav2vec2_he": ("hf", "imvladikon/wav2vec2-large-xlsr-53-hebrew"),
    "model_whisper_he": ("hf", "ivrit-ai/whisper-large-v3-turbo-ct2"),
    "model_mms_fa": ("mms", ""),
    "model_whisper_multi": ("hf", "mobiuslabsgmbh/faster-whisper-large-v3-turbo"),
}
ENV_KEYS = ["RUNPOD_API_KEY", "RUNPOD_ENDPOINT_ID", "GEMINI_API_KEY"]

HINTS = {
    "ffmpeg": "winget install Gyan.FFmpeg / brew install ffmpeg",
    "ffprobe": "winget install Gyan.FFmpeg / brew install ffmpeg",
    "node": "winget install OpenJS.NodeJS.LTS / brew install node",
    "hyperframes": "npx hyperframes (no global install needed); needs Node 18+",
    "blender": "winget install BlenderFoundation.Blender / brew install --cask blender",
    "yt-dlp": "winget install yt-dlp.yt-dlp / brew install yt-dlp",
    "gh": "winget install GitHub.cli / brew install gh",
    "numpy": "pip install numpy",
    "cv2": "pip install opencv-python",
    "torch": "pip install torch",
    "torchaudio": "pip install torchaudio",
    "faster_whisper": "pip install faster-whisper",
    "transformers": "pip install transformers (about 10 MB; the Hebrew aligner loads through it)",
    "PIL": "pip install pillow",
    "librosa": "pip install librosa (optional: a second onset envelope for the tempo; numpy is used without it)",
    "fontTools": "pip install fonttools (optional: font matching and glyph coverage checks)",
    "instaloader": "pip install instaloader (only for Instagram when yt-dlp needs a login)",
    "ocr": "pip install rapidocr-onnxruntime, or install tesseract (optional: reads on-screen text; boxes are found without it)",
    "model_yunet": "YuNet face model, about 230 KB from the OpenCV model zoo: python scripts/fetch_model.py yunet "
                   "after the user says yes (faces fall back to Haar without it)",
    "model_wav2vec2_he": "Hebrew aligner, about 1.3 GB: run align.py with --allow-download after the user says yes",
    "model_whisper_he": "Hebrew check ASR, about 1.6 GB: run check_cut.py with --allow-download after the user says yes",
    "model_mms_fa": "aligner for other languages (torchaudio MMS_FA), about 1.2 GB: run align.py --lang en with --allow-download after the user says yes",
    "model_whisper_multi": "check ASR for other languages (large-v3-turbo), about 1.6 GB: run check_cut.py with --allow-download after the user says yes",
    "onnxruntime": "pip install onnxruntime (CPU; the GPU runs in the separate gpu venv, see gpu)",
    "tokenizers": "pip install tokenizers (CLAP labels in sfx_detect.py)",
    "gpu": "the DirectML venv for ONNX models on the GPU: python scripts/gpu.py create --yes after the user says yes "
           "(about 120 MB; the models then run on the CPU without it)",
    "model_transnetv2": "TransNetV2 shot boundaries, 31 MB, MIT: python scripts/fetch_model.py transnetv2 --yes "
                        "after the user says yes",
    "model_beat_this": "Beat This! beats, 191 MB, MIT: python scripts/fetch_model.py beat_this --yes after a yes",
    "model_mel_roformer": "Mel-RoFormer voice stem, 464 MB, MIT: python scripts/fetch_model.py mel_roformer --yes "
                          "after a yes",
    "model_clap": "CLAP SFX labels, 163 MB, Apache-2.0: python scripts/fetch_model.py clap --yes after a yes",
    "model_sam2": "SAM 2.1 tiny element masks, 155 MB, Apache-2.0: python scripts/fetch_model.py sam2 --yes after a yes",
    "model_depth_anything": "Depth Anything V2 Small depth maps, 99 MB, Apache-2.0: python scripts/fetch_model.py "
                            "depth_anything --yes after a yes",
    "model_silero_vad": "Silero VAD speech spans (listen.py), 2 MB, MIT: python scripts/fetch_model.py silero_vad "
                        "--yes after a yes",
    "model_ced_mini": "CED mini sound classes every 0.5 s (listen.py), 10 MB, Apache-2.0: python scripts/fetch_model.py "
                      "ced_mini --yes after a yes",
    "model_diarization": "who speaks when (listen.py), 36 MB, MIT + Apache-2.0: python scripts/fetch_model.py "
                         "diarization --yes after a yes",
    "model_dnsmos": "DNSMOS voice quality (listen.py), 1 MB, MIT: python scripts/fetch_model.py dnsmos --yes after a yes",
    "model_clap_music": "CLAP music and speech: genre, mood, instruments (listen.py), 207 MB, Apache-2.0: python "
                        "scripts/fetch_model.py clap_music --yes after a yes",
    "model_siglip2": "SigLIP 2 zero-shot video kind (video_kind.py), 95 MB, Apache-2.0: python scripts/fetch_model.py "
                     "siglip2 --yes after a yes",
    "sherpa_onnx": "pip install sherpa-onnx (speech spans, diarization and sound classes in listen.py)",
    "GEMINI_API_KEY": "set the GEMINI_API_KEY environment variable (paid content read; per-run yes and price first)",
    "RUNPOD_API_KEY": "set the RUNPOD_API_KEY environment variable (paid cloud ASR)",
    "RUNPOD_ENDPOINT_ID": "set the RUNPOD_ENDPOINT_ID environment variable (paid cloud ASR)",
}


def _kill_tree(proc):
    """Kill the process and everything it spawned (npx leaves node children holding the pipes)."""
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                           stdin=subprocess.DEVNULL, capture_output=True, timeout=10)
        else:
            os.killpg(os.getpgid(proc.pid), 9)
    except Exception:
        pass
    try:
        proc.kill()
    except Exception:
        pass


def _run(cmd, timeout=10):
    """Non-interactive, bounded run: stdin closed, whole process tree killed on timeout."""
    kw = {"stdin": subprocess.DEVNULL, "stdout": subprocess.PIPE, "stderr": subprocess.PIPE,
          "text": True, "encoding": "utf-8", "errors": "replace"}
    if os.name != "nt":
        kw["start_new_session"] = True
    proc = subprocess.Popen(cmd, **kw)
    try:
        out, _ = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        _kill_tree(proc)
        try:
            proc.communicate(timeout=5)
        except Exception:
            pass
        raise
    return proc.returncode, str(out or "")


def _first_line(text):
    lines = text.strip().splitlines()
    return lines[0].strip() if lines else ""


def _ver_key(path):
    m = re.search(r"(\d+(?:\.\d+)*)", Path(path).parent.name)
    return tuple(int(x) for x in m.group(1).split(".")) if m else ()


def find_binary(name):
    """PATH first; Blender also from BLENDER_PATH and the usual install folders."""
    exe = shutil.which(name)
    if exe or name != "blender":
        return exe
    env = os.environ.get("BLENDER_PATH")
    if env and os.path.isfile(env):
        return env
    pf = os.environ.get("ProgramFiles")
    if pf:
        hits = glob.glob(os.path.join(pf, "Blender Foundation", "Blender*", "blender.exe"))
        for h in sorted(hits, key=_ver_key, reverse=True):
            return h
    for c in ("/Applications/Blender.app/Contents/MacOS/Blender", "/usr/bin/blender", "/snap/bin/blender"):
        if os.path.isfile(c):
            return c
    return None


def check_binary(name):
    exe = find_binary(name)
    if not exe:
        return {"ok": False, "version": "", "path": "", "note": "not installed", "hint": HINTS[name]}
    version = ""
    flag = "-version" if name in ("ffmpeg", "ffprobe") else "--version"
    try:
        version = _first_line(_run([exe, flag], timeout=10)[1])
    except (subprocess.SubprocessError, OSError):
        pass
    return {"ok": True, "version": version, "path": str(exe), "note": "", "hint": ""}


NPX_NOT_CACHED = "not installed (the first `npx hyperframes` downloads it; ask the user first)"


def check_hyperframes():
    def bad(note):
        return {"ok": False, "version": "", "path": "", "note": note, "hint": HINTS["hyperframes"]}

    exe = shutil.which("hyperframes")
    cmd = [exe, "--version"] if exe else None
    if cmd is None:
        npx = shutil.which("npx")  # npx.cmd on Windows
        if not npx:
            return bad("not installed")
        # --no: never download during the automatic check; only a cached package runs.
        cmd = [npx, "--no", "hyperframes", "--version"]
    try:
        rc, out = _run(cmd, timeout=45)
    except subprocess.TimeoutExpired:
        return bad("check timed out")
    except (subprocess.SubprocessError, OSError):
        return bad("not installed")
    if rc != 0:
        if not exe:
            return bad(NPX_NOT_CACHED)
        return bad(f"check failed (exit {rc})")
    return {"ok": True, "version": _first_line(out), "path": cmd[0], "note": "", "hint": ""}


def check_module(name, deep=False):
    try:
        found = importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        found = False
    d = {"ok": found, "version": "", "hint": "" if found else HINTS[name]}
    if name == "torch" and found:
        d["cuda"] = "not probed"
        if deep:
            try:
                out = _run([sys.executable, "-c", "import torch;print(torch.cuda.is_available())"], timeout=60)[1]
                d["cuda"] = out.strip().endswith("True")
            except (subprocess.SubprocessError, OSError):
                d["cuda"] = False
    return d


def check_model(name):
    kind, model_id = MODELS[name]
    try:
        import align  # imported here: it needs numpy, and a missing numpy must not crash the check
    except ImportError as e:
        mod = getattr(e, "name", None) or "numpy"
        return {"ok": False, "version": "", "note": f"cannot check the cache: missing module {mod}",
                "hint": HINTS.get(mod, f"pip install {mod}")}
    found = align.mms_cached() if kind == "mms" else align.hf_model_cached(model_id)
    return {"ok": found, "version": "", "note": "" if found else "not in the local cache",
            "hint": "" if found else HINTS[name]}


def check_ocr():
    try:
        rapid = importlib.util.find_spec("rapidocr_onnxruntime") is not None
    except (ImportError, ValueError):
        rapid = False
    tess = shutil.which("tesseract")
    if rapid or tess:
        return {"ok": True, "version": "rapidocr" if rapid else "tesseract", "path": "" if rapid else str(tess),
                "hint": ""}
    return {"ok": False, "version": "", "note": "no OCR engine", "hint": HINTS["ocr"]}


def check_yunet():
    f = store.path("models", YUNET_FILE)
    ok = f.is_file() and f.stat().st_size > 0
    return {"ok": ok, "version": "", "path": str(f) if ok else "", "note": "" if ok else "not downloaded",
            "hint": "" if ok else HINTS["model_yunet"]}


def check_deep_model(name):
    import fetch_model
    ok = fetch_model.is_present(DEEP_MODELS[name])
    return {"ok": ok, "version": "", "path": str(fetch_model.target(DEEP_MODELS[name])) if ok else "",
            "note": "" if ok else "not downloaded", "hint": "" if ok else HINTS[name]}


def check_gpu():
    import gpu
    s = gpu.status()
    return {"ok": s["ok"], "version": s.get("version", ""), "path": s.get("python", ""),
            "providers": s.get("providers", []), "note": s.get("note", ""), "hint": HINTS["gpu"] if not s["ok"] else ""}


def check_env(name):
    ok = bool(os.environ.get(name))  # presence only, the value is never stored
    return {"ok": ok, "version": "", "hint": "" if ok else HINTS[name]}


def collect_local(deep=False):
    tasks = {n: (check_binary, n) for n in BINARIES}
    tasks["hyperframes"] = (check_hyperframes,)
    for n in MODULES:
        tasks[n] = (check_module, n, deep)
    for n in ENV_KEYS:
        tasks[n] = (check_env, n)
    for n in MODELS:
        tasks[n] = (check_model, n)
    tasks["ocr"] = (check_ocr,)
    tasks["model_yunet"] = (check_yunet,)
    tasks["gpu"] = (check_gpu,)
    for n in DEEP_MODELS:
        tasks[n] = (check_deep_model, n)
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        futs = {k: ex.submit(*v) for k, v in tasks.items()}
        res = {k: f.result() for k, f in futs.items()}
    local = {"python": {"ok": True, "version": sys.version.split()[0], "path": sys.executable, "hint": ""}}
    for n in BINARIES + ["hyperframes"] + MODULES + ENV_KEYS + list(MODELS) + ["ocr", "model_yunet", "gpu"] +             list(DEEP_MODELS):
        local[n] = res[n]
    return local


def build_stages(local):
    def gone(names):
        return [n for n in names if not local.get(n, {}).get("ok")]
    out = {}
    for stage, names in STAGES.items():
        ex = STAGE_EXTRAS.get(stage, {})
        rec, opt = ex.get("recommended", []), ex.get("optional", [])
        out[stage] = {"uses": list(names), "missing": gone(names),
                      "paid": list(names) if stage in PAID_STAGES else []}
        if rec or opt:
            out[stage].update({"recommended": list(rec), "recommended_missing": gone(rec),
                               "optional": list(opt), "optional_missing": gone(opt)})
    return out


def run_checks(deep=False):
    """Run local checks and write capabilities.json, keeping the existing session block."""
    local = collect_local(deep)
    stages = build_stages(local)
    checked = dt.datetime.now().isoformat(timespec="seconds")

    def fn(data):
        data["checked"] = checked
        data["local"] = local
        data["session"] = data.get("session") or {}
        data["stages"] = stages

    return store.update_json(store.path("capabilities.json"), {"session": {}}, fn)


def gemini_read_state(data):
    """The Gemini read route (gemini_read.py setup) and whether it can run: playwright needs the session entry
    gemini-playwright (the owner signed in to gemini.google.com in the Playwright browser), api needs GEMINI_API_KEY."""
    g = store.settings()["gemini_read"]
    route, yes = g.get("route", "off"), "standing yes" if g.get("preapproved") else "ask per run"
    if route == "playwright":
        ok = bool(((data.get("session") or {}).get("gemini-playwright") or {}).get("ok"))
        how = "ready" if ok else ("sign in to gemini.google.com in the Playwright browser, then "
                                  "`doctor.py session --set gemini-playwright=ok`")
        if not g.get("upload_dir"):
            ok, how = False, "set an upload dir: `gemini_read.py setup --route playwright --upload-dir DIR`"
    elif route == "api":
        ok = bool((data.get("local") or {}).get("GEMINI_API_KEY", {}).get("ok"))
        how = "ready (paid per call)" if ok else "set GEMINI_API_KEY"
    else:
        ok, how = False, "off: `gemini_read.py setup --route playwright|api` (names every element of a reference)"
    return {"route": route, "ok": ok, "line": f"{'✓' if ok else '-'} {route}, {yes}: {how}"}


def print_table(data):
    local = data["local"]
    g = local.get("gpu") or {}
    if g.get("ok"):
        print(f"[gpu]  ✓ DirectML  ({', '.join(g.get('providers') or [])})")
    else:
        print(f"[gpu]  אין GPU ({g.get('note') or 'not checked'})  ->  {g.get('hint', '')}")
    gr = gemini_read_state(data)
    print(f"[gemini_read]  {gr['line']}")
    for stage, s in data["stages"].items():
        paid = "  (בתשלום)" if s["paid"] else ""
        print(f"[{stage}]{paid}")
        rows = [(n, "") for n in s["uses"]] + [(n, "מומלץ") for n in s.get("recommended", [])] +             [(n, "רשות") for n in s.get("optional", [])]
        for n, level in rows:
            tag = f" [{level}]" if level else ""
            if local.get(n, {}).get("ok"):
                v = local[n].get("version", "")
                print(f"  ✓ {n}{tag}" + (f"  {v}" if v else ""))
            else:
                note = local.get(n, {}).get("note")
                print(f"  חסר {n}{tag}" + (f" ({note})" if note else "") + f"  ->  {local.get(n, {}).get('hint', '')}")
    if data.get("session"):
        print("[session]")
        for n, s in data["session"].items():
            print(f"  {'✓' if s.get('ok') else 'חסר'} {n}" + (f"  {s['note']}" if s.get("note") else ""))


# Generic capability -> tokens/aliases that satisfy it (whole-token match on the map's names).
ALIASES = {
    "image_generator": ["higgsfield", "nano_banana", "nanobanana", "gpt_image", "midjourney",
                        "flux", "seedream", "imagen", "firefly", "image_gen"],
    "video_generator": ["higgsfield", "seedance", "kling", "veo", "sora", "runway", "hailuo", "video_gen"],
    "stock_footage": ["pexels", "pixabay"],
}
# Names that cost money when used (generators and cloud ASR); tokens are matched whole.
PAID_NAMES = {"image_generator", "video_generator", "cloud_asr", "runpod_api_key", "runpod_endpoint_id",
              "content_cloud", "gemini_api_key"}
PAID_TOKENS = {"higgsfield", "seedance", "kling", "veo", "sora", "runway", "hailuo", "midjourney",
               "seedream", "imagen", "firefly", "runpod", "elevenlabs", "suno"}


def _tokens(name):
    return [t for t in re.split(r"[_\-. ]+", str(name).lower()) if t]


def is_paid(cap):
    return str(cap).lower() in PAID_NAMES or bool(set(_tokens(cap)) & PAID_TOKENS)


def resolve(cap, caps):
    """Is capability `cap` available in the map? Returns {ok, via}. Single source of truth for
    `doctor.py --style` and `assets_log.py recipe check`. Aliases match whole name tokens only."""
    c = str(cap).strip().lower()
    if c == "sound_libraries" and store.settings().get("sound_libraries"):
        return {"ok": True, "via": "settings"}
    ok = {}
    for blk in ("local", "session"):
        blkd = (caps or {}).get(blk)
        if not isinstance(blkd, dict):
            continue
        for n, v in blkd.items():
            if isinstance(v, dict) and v.get("ok"):
                ok[str(n).lower()] = str(n)
    if c in ok:
        return {"ok": True, "via": ok[c]}
    ctoks = _tokens(c)
    for al in ALIASES.get(c, []):
        atoks = _tokens(al)
        for low, orig in ok.items():
            ntoks = _tokens(low)
            if low == al.lower() or (atoks and all(t in ntoks for t in atoks)):
                return {"ok": True, "via": orig}
    return {"ok": False, "via": None}


def style_requirements(data, style_key):
    """Rows for the style's `requires` against the capability map. Returns (rows, style) or (None, None)."""
    import styles  # local import: styles.py reads the registry only
    st = styles.find(styles.load_registry(), style_key)
    if not st:
        return None, None
    rows = []
    for r in st.get("requires", []):
        n = r.get("name", "")
        rows.append({"name": n, "ok": resolve(n, data)["ok"], "level": r.get("level", "required"),
                     "why": r.get("why", ""), "fallback": r.get("fallback", "")})
    return rows, st


def print_style_table(st, rows):
    print(f"[style {st['slug']}]")
    if not rows:
        print("  no required connections recorded")
    for r in rows:
        print(f"  {'✓' if r['ok'] else 'חסר'} {r['name']}  ({r['level']})  {r['why']}"
              + ("" if r["ok"] or not r["fallback"] else f"  | fallback: {r['fallback']}"))
    missing = [r for r in rows if not r["ok"]]
    if missing and all(r["level"] == "recommended" for r in missing):
        print("  note: only recommended connections are missing; editing can go on")


def cmd_session(args):
    p = store.path("capabilities.json")
    if args.clear:
        store.update_json(p, {"session": {}}, lambda d: d.__setitem__("session", {}))
        print("session cleared")
        return 0
    if not args.set:
        print("session needs --set name=ok|missing or --clear", file=sys.stderr)
        return 1
    updates = {}
    for pair in args.set:
        name, _, val = pair.partition("=")
        if not name or val not in ("ok", "missing"):
            print(f"expected name=ok|missing, got {pair!r}", file=sys.stderr)
            return 1
        updates[name] = {"ok": val == "ok", "note": args.note or ""}
    store.update_json(p, {"session": {}}, lambda d: d.setdefault("session", {}).update(updates))
    print("recorded " + ", ".join(updates))
    return 0



def stages_markdown():
    """The connections table for the README: per stage what it needs, what is optional, what costs money."""
    rows = ["| Stage | Needs | Recommended / optional | Paid |", "|---|---|---|---|"]
    for stage, names in STAGES.items():
        ex = STAGE_EXTRAS.get(stage, {})
        extra = [f"{n} (recommended)" for n in ex.get("recommended", [])] + [f"{n} (optional)" for n in ex.get("optional", [])]
        rows.append(f"| {stage} | {', '.join(names)} | {', '.join(extra) or '-'} | {'yes' if stage in PAID_STAGES else 'no'} |")
    rows += ["", "| Entry | How to add it |", "|---|---|"]
    seen = []
    for stage, names in STAGES.items():
        ex = STAGE_EXTRAS.get(stage, {})
        for n in list(names) + ex.get("recommended", []) + ex.get("optional", []):
            if n not in seen and n in HINTS:
                seen.append(n)
                rows.append(f"| {n} | {HINTS[n].replace('|', '/')} |")
    return "\n".join(rows)

def main(argv=None):
    return store.exit_on_lock_timeout(_main, argv)


def _main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--json", action="store_true")
    p.add_argument("--deep", action="store_true", help="also probe torch CUDA (slow)")
    p.add_argument("--style", help="also check the connections this style requires (exit 4 if one is missing)")
    sub = p.add_subparsers(dest="cmd")
    s = sub.add_parser("session")
    s.add_argument("--set", action="append")
    s.add_argument("--note")
    s.add_argument("--clear", action="store_true")
    m = sub.add_parser("stages", help="print the connections table (runs no checks)")
    m.add_argument("--markdown", action="store_true")
    args = p.parse_args(argv)
    store.print_utf8()
    if args.cmd == "session":
        return cmd_session(args)
    if args.cmd == "stages":
        print(stages_markdown())
        return 0
    data = run_checks(args.deep)
    rows = st = None
    if args.style:
        rows, st = style_requirements(data, args.style)
        if st is None:
            print(f"no style {args.style!r}", file=sys.stderr)
            return 1
    if args.json:
        out = dict(data)
        if rows is not None:
            out["style"] = {"slug": st["slug"], "requires": rows}
        print(json.dumps(out, ensure_ascii=False, indent=2))
    else:
        print_table(data)
        if rows is not None:
            print_style_table(st, rows)
    if rows and any(not r["ok"] and r["level"] == "required" for r in rows):
        return 4
    return 0


if __name__ == "__main__":
    sys.exit(main())
