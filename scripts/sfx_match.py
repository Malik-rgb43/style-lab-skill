#!/usr/bin/env python3
"""Find, in the owner's own sound libraries, the files that SOUND like a reference's SFX (or music), by CLAP audio
embeddings: not "a whoosh" but the whoosh closest to the one in the reference.

    sfx_match.py index [--lib NAME]                      embed every audio file of the sound libraries (cached)
    sfx_match.py match <video|audio> --sound sound.json [--n 5] [--kind sfx|music]
                                                         the closest library files for each SFX of sound.json
    sfx_match.py query <clip.wav> [--n 5] [--kind sfx|music]   the closest files to one clip

The libraries are settings.json "sound_libraries" [{name, path, kinds}] (assets_log.py sound-lib add). The index
lives in <store>/sound-index/<name>.npz + <name>.json, one 512-d CLAP embedding per file, rebuilt only for files
whose size or modified time changed. An SFX is embedded from its first onset (the first 10 ms block within 30 dB of
its peak) for --window s (default 1.2); a music file from 30 % into it for 10 s. match feeds the reference's
window at each sound.json sfx time (stems/rest.wav is cleaner than the mix) and writes sound.json "sfx_match"
[{t, name (the CLAP label when there is one), files: [{lib, path, cosine}]}]. Local only; the library files are
read, never changed or copied.

Model: the CLAP model of sfx_detect.py (`fetch_model.py clap --yes`). Exit codes: 0 ok, 2 bad input (no
libraries, no index), 3 the model or a package is missing.
"""
import argparse
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import store  # noqa: E402

AUDIO_EXT = {".wav", ".mp3", ".ogg", ".flac", ".aif", ".aiff", ".m4a"}
SR = 48000
ONSET_DB = 30.0
MUSIC_AT, MUSIC_S = 0.3, 10.0


def libraries(kind=None, name=None):
    libs = [x for x in store.settings().get("sound_libraries") or [] if isinstance(x, dict) and x.get("path")]
    if name:
        libs = [x for x in libs if x.get("name") == name]
    if kind:
        libs = [x for x in libs if kind in (x.get("kinds") or ["sfx"])]
    return libs


def index_paths(name):
    d = store.path("sound-index")
    return d / f"{name}.npz", d / f"{name}.json"


def decode(path, start=0.0, dur=None):
    import numpy as np
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{start:.3f}", "-i", str(path)]
    if dur:
        cmd += ["-t", f"{dur:.3f}"]
    cmd += ["-vn", "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"]
    r = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True)
    if r.returncode:
        return None
    return np.frombuffer(r.stdout, np.float32)


def first_onset(x):
    """Index of the first 10 ms block within ONSET_DB of the clip's loudest block."""
    import numpy as np
    blk = SR // 100
    n = len(x) // blk
    if n == 0:
        return 0
    e = np.sqrt(np.mean(x[:n * blk].reshape(n, blk) ** 2, axis=1)) + 1e-9
    db = 20 * np.log10(e)
    k = int(np.argmax(db >= db.max() - ONSET_DB))
    return k * blk


def probe_dur(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1",
                        str(path)], stdin=subprocess.DEVNULL, capture_output=True, text=True)
    try:
        return float(r.stdout.strip())
    except ValueError:
        return None


def clip_for(path, kind, window):
    if kind == "music":
        d = probe_dur(path) or 0.0
        return decode(path, max(0.0, d * MUSIC_AT), MUSIC_S)
    x = decode(path, 0.0, 30.0)
    if x is None or x.size == 0:
        return x
    k = first_onset(x)
    return x[k:k + int(window * SR)]


def build_index(lib, clap, window=1.2, log=print):
    import numpy as np
    root = Path(lib["path"])
    kind = "music" if "music" in (lib.get("kinds") or []) and "sfx" not in (lib.get("kinds") or []) else "sfx"
    npz, js = index_paths(lib["name"])
    old = {}
    if npz.is_file() and js.is_file():
        meta = json.loads(js.read_text(encoding="utf-8"))
        emb = np.load(npz)["emb"]
        old = {m["path"]: (m, emb[i]) for i, m in enumerate(meta.get("files") or [])}
    files = sorted(p for p in root.rglob("*") if p.suffix.lower() in AUDIO_EXT and p.is_file())
    rows, vecs, new = [], [], 0
    for k, p in enumerate(files):
        st = p.stat()
        key = str(p)
        if key in old and old[key][0]["size"] == st.st_size and old[key][0]["mtime"] == int(st.st_mtime):
            rows.append(old[key][0])
            vecs.append(old[key][1])
            continue
        x = clip_for(p, kind, window)
        if x is None or x.size < SR // 50:
            continue
        rows.append({"path": key, "rel": p.relative_to(root).as_posix(), "size": st.st_size,
                     "mtime": int(st.st_mtime)})
        vecs.append(clap.audio_embed(x))
        new += 1
        if new % 100 == 0:
            log(f"  {lib['name']}: {k + 1}/{len(files)} files")
    npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(npz, emb=np.array(vecs, np.float32).reshape(-1, 512))
    js.write_text(json.dumps({"schema": "sound-index/1", "library": lib["name"], "root": str(root), "kind": kind,
                              "window_s": window, "files": rows}, ensure_ascii=False), encoding="utf-8")
    return len(rows), new


def load_indexes(kind):
    import numpy as np
    out = []
    for lib in libraries(kind):
        npz, js = index_paths(lib["name"])
        if npz.is_file() and js.is_file():
            meta = json.loads(js.read_text(encoding="utf-8"))
            out.append((lib["name"], meta["files"], np.load(npz)["emb"]))
    return out


def nearest(vec, idx, n=5):
    import numpy as np
    rows = []
    for name, files, emb in idx:
        if len(emb) == 0:
            continue
        cos = emb @ vec
        for k in np.argsort(-cos)[:n]:
            rows.append({"lib": name, "path": files[k]["path"], "rel": files[k]["rel"], "cosine": round(float(cos[k]), 4)})
    return sorted(rows, key=lambda r: -r["cosine"])[:n]


def _need():
    gone = [m for m in ("numpy", "onnxruntime", "tokenizers") if importlib.util.find_spec(m) is None]
    if gone:
        raise SystemExit(f"missing: {', '.join(gone)}")
    import sfx_detect
    d = sfx_detect.model_dir()
    if not (d / "audio_model_quantized.onnx").is_file():
        print("missing: the CLAP model: fetch_model.py clap --yes (after a yes)", file=sys.stderr)
        return None
    return sfx_detect.Clap()


def main(argv=None):
    store.print_utf8()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("index")
    i.add_argument("--lib")
    i.add_argument("--window", type=float, default=1.2)
    m = sub.add_parser("match")
    m.add_argument("audio")
    m.add_argument("--sound", required=True)
    m.add_argument("--n", type=int, default=5)
    m.add_argument("--kind", choices=["sfx", "music"], default="sfx")
    m.add_argument("--window", type=float, default=1.2)
    q = sub.add_parser("query")
    q.add_argument("clip")
    q.add_argument("--n", type=int, default=5)
    q.add_argument("--kind", choices=["sfx", "music"], default="sfx")
    q.add_argument("--window", type=float, default=1.2)
    a = ap.parse_args(argv)
    libs = libraries(name=getattr(a, "lib", None)) if a.cmd == "index" else libraries(a.kind)
    if not libs:
        print("error: no sound libraries in settings.json (assets_log.py sound-lib add NAME PATH --kind sfx)",
              file=sys.stderr)
        return 2
    clap = _need()
    if clap is None:
        return 3
    if a.cmd == "index":
        for lib in libs:
            if not Path(lib["path"]).is_dir():
                print(f"skip {lib['name']}: no folder {lib['path']}")
                continue
            total, new = build_index(lib, clap, a.window)
            print(f"{lib['name']}: {total} files indexed ({new} new or changed)")
        return 0
    idx = load_indexes(a.kind)
    if not idx:
        print("error: no index yet: sfx_match.py index", file=sys.stderr)
        return 2
    if a.cmd == "query":
        if not Path(a.clip).is_file():
            print(f"error: no such file: {a.clip}", file=sys.stderr)
            return 2
        x = clip_for(Path(a.clip), a.kind, a.window)
        if x is None or x.size == 0:
            print("error: no audio in the clip", file=sys.stderr)
            return 2
        for r in nearest(clap.audio_embed(x), idx, a.n):
            print(f"{r['cosine']:.3f}  {r['lib']}: {r['rel']}")
        return 0
    snd = store.read_json(Path(a.sound), None)
    if not isinstance(snd, dict):
        print(f"error: {a.sound} is missing or not an object", file=sys.stderr)
        return 2
    import sfx_detect
    y = sfx_detect.load_mono(a.audio)
    clap_lab = snd.get("sfx_clap") if isinstance(snd.get("sfx_clap"), list) else []
    out = []
    for k, s in enumerate(snd.get("sfx") or []):
        if not isinstance(s, dict) or not isinstance(s.get("t"), (int, float)):
            continue
        a0 = max(0, int((s["t"] - 0.02) * SR))
        win = y[a0:a0 + int(a.window * SR)]
        if win.size < SR // 50:
            continue
        lab = clap_lab[k].get("label") if k < len(clap_lab) and isinstance(clap_lab[k], dict) else None
        out.append({"t": s["t"], "name": lab or s.get("class_guess"), "files": nearest(clap.audio_embed(win), idx,
                                                                                      a.n)})
    store.update_json(Path(a.sound), {}, lambda d: d.update(sfx_match=out))
    for r in out:
        best = r["files"][0] if r["files"] else None
        print(f"{r['t']:7.2f}s {r['name'] or '?':<14} -> " + (f"{best['rel']} ({best['cosine']:.3f})" if best else "-"))
    return 0


if __name__ == "__main__":
    sys.exit(store.exit_on_lock_timeout(main))
