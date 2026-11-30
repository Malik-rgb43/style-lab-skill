#!/usr/bin/env python3
"""Download a model into the store (<store home>/models/), every file checked by size and sha256.

Never runs on its own: Claude names the model, its source, licence and size to the user and runs it only after a
yes (--yes is that yes). A file already in place with the right hash is left alone. Every download is recorded in
<store home>/models/MODELS.md (name, files, bytes, sha256, source, licence, what it is for).

    fetch_model.py list
    fetch_model.py yunet --yes          # YuNet face detector, OpenCV model zoo, 232,589 bytes
    fetch_model.py transnetv2 --yes     # shot boundaries for shots.py

A model is one file ("file", "url", "bytes", "sha256") or several ("dir" plus "files": [{file, url, bytes, sha256}]),
kept in models/<dir>/. Sizes and hashes are pinned here from the host's own listing; a changed upstream file fails
the check and leaves nothing behind.

Exit codes: 0 ok, 1 download or hash check failed, 2 bad input (unknown model, no --yes).
"""
import argparse
import datetime as dt
import hashlib
import os
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import store  # noqa: E402

HF = "https://huggingface.co"
MODELS = {
    "yunet": {
        "file": "face_detection_yunet_2023mar.onnx",
        "url": "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
               "face_detection_yunet_2023mar.onnx",
        "source": "OpenCV model zoo (github.com/opencv/opencv_zoo), MIT licence",
        "licence": "MIT",
        "bytes": 232589,
        "sha256": "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
        "use": "face boxes in measure_video.py (better than the Haar cascade on turned and small faces)",
    },
    "transnetv2": {
        "file": "transnetv2.onnx",
        "url": f"{HF}/elya5/transnetv2/resolve/main/transnetv2.onnx",
        "source": "TransNetV2 (Soucek and Lokoc 2020, github.com/soCzech/TransNetV2), ONNX export "
                  "huggingface.co/elya5/transnetv2, MIT licence",
        "licence": "MIT",
        "bytes": 31250929,
        "sha256": "c4d54a682bace32f25136ef83ca2c9d403e8f8193775efeb995172a0d95a8e0c",
        "use": "hard cuts and gradual transitions in shots.py (GPU through DirectML when the gpu venv exists)",
    },
    "beat_this": {
        "dir": "beat_this",
        "files": [
            {"file": "beat_this.onnx", "url": f"{HF}/musetric/beat-this-onnx/resolve/main/beat_this.onnx",
             "bytes": 190649026, "sha256": "1337dc6c21257ed6b803418efc320df42b5d8eb296ef16648ef60457cd4b9e55"},
            {"file": "mel-filterbank.bin", "url": f"{HF}/musetric/beat-this-onnx/resolve/main/mel-filterbank.bin",
             "bytes": 262656, "sha256": "1ee975d96f44ccf2c3bfe37825c1c1f0b089f5703c7a12a84b1f0a3bce004533"},
            {"file": "config.json", "url": f"{HF}/musetric/beat-this-onnx/resolve/main/config.json",
             "bytes": 1012, "sha256": "966f271e9a44c8f1b9e438622b34165ecdf6df9adedc8a9c0a6f7fd9d3458cc2"},
        ],
        "source": "Beat This! final0 (Foscarin, Schlueter, Widmer, ISMIR 2024, github.com/CPJKU/beat_this), ONNX "
                  "export huggingface.co/musetric/beat-this-onnx, MIT licence",
        "licence": "MIT",
        "use": "beats and downbeats in beats.py",
    },
    "mel_roformer": {
        "file": "mel-roformer.fp16.onnx",
        "url": f"{HF}/audiojs/mel-roformer/resolve/main/mel-roformer.fp16.onnx",
        "source": "Mel-Band RoFormer vocals (Wang et al. 2023; weights by Kimberley Jensen, "
                  "huggingface.co/KimberleyJSN/melbandroformer), ONNX huggingface.co/audiojs/mel-roformer, MIT licence",
        "licence": "MIT",
        "bytes": 464050097,
        "sha256": "adcbbb826f12453fbb86652b503242d565a9c81cdef1bca2fe0e54752eba91ef",
        "use": "voice and the rest (music + SFX) as separate stems in stems.py",
    },
    "clap": {
        "dir": "clap",
        "files": [
            {"file": "audio_model_quantized.onnx",
             "url": f"{HF}/Xenova/clap-htsat-unfused/resolve/main/onnx/audio_model_quantized.onnx",
             "bytes": 34301667, "sha256": "3fcff2c8824e7bcb83a983f2a49edab3b60cbcf4872ac70efee517355173bd1f"},
            {"file": "text_model_quantized.onnx",
             "url": f"{HF}/Xenova/clap-htsat-unfused/resolve/main/onnx/text_model_quantized.onnx",
             "bytes": 126603263, "sha256": "1a3df8b197e249816e08415fd040434c44762b2eea7eb7bf8a48a0f0bf3c14e5"},
            {"file": "tokenizer.json", "url": f"{HF}/Xenova/clap-htsat-unfused/resolve/main/tokenizer.json",
             "bytes": 2108774, "sha256": "dc239041d98de27ffc3975473a1a23e3db4c937b23c138c38bbc66588bd247e5"},
            {"file": "preprocessor_config.json",
             "url": f"{HF}/Xenova/clap-htsat-unfused/resolve/main/preprocessor_config.json",
             "bytes": 541, "sha256": "9739f58296aa6f9ac18008fd0150fb2649bc554985fbde86d0a4041c882ac753"},
        ],
        "source": "LAION CLAP htsat-unfused (Wu et al. 2023, huggingface.co/laion/clap-htsat-unfused), ONNX "
                  "huggingface.co/Xenova/clap-htsat-unfused, Apache-2.0 licence",
        "licence": "Apache-2.0",
        "use": "open-vocabulary SFX labels (whoosh, hit, riser, click ...) in sfx_detect.py",
    },
    "sam2": {
        "dir": "sam2",
        "files": [
            {"file": "vision_encoder.onnx",
             "url": f"{HF}/onnx-community/sam2.1-hiera-tiny-ONNX/resolve/main/onnx/vision_encoder.onnx",
             "bytes": 354238, "sha256": "4f30aacd3aaefbca81a0b7fe4c1fc96345570ea0a6f80ced599493d1b3be2e8c"},
            {"file": "vision_encoder.onnx_data",
             "url": f"{HF}/onnx-community/sam2.1-hiera-tiny-ONNX/resolve/main/onnx/vision_encoder.onnx_data",
             "bytes": 134084864, "sha256": "e83df9866a5afe68ea7f0f721f18f65137fc3acbf0da1c74e946d363e09c69cc"},
            {"file": "prompt_encoder_mask_decoder.onnx",
             "url": f"{HF}/onnx-community/sam2.1-hiera-tiny-ONNX/resolve/main/onnx/"
                    "prompt_encoder_mask_decoder.onnx",
             "bytes": 213114, "sha256": "874414704c5d686db7d206a35f6e15d26563d50c8c4468fccc6739bd7e491dcf"},
            {"file": "prompt_encoder_mask_decoder.onnx_data",
             "url": f"{HF}/onnx-community/sam2.1-hiera-tiny-ONNX/resolve/main/onnx/"
                    "prompt_encoder_mask_decoder.onnx_data",
             "bytes": 20958208, "sha256": "e9874d900dd4134ed60eab1e97910327c2419e0b2954485d8fd6e7f1a1470f47"},
        ],
        "source": "SAM 2.1 hiera-tiny (Meta, huggingface.co/facebook/sam2.1-hiera-tiny), ONNX "
                  "huggingface.co/onnx-community/sam2.1-hiera-tiny-ONNX, Apache-2.0 licence",
        "licence": "Apache-2.0",
        "use": "exact element masks along the tracks in masks.py (shape, true opacity, what is in front)",
    },
    "depth_anything": {
        "file": "depth_anything_v2_small.onnx",
        "url": f"{HF}/onnx-community/depth-anything-v2-small/resolve/main/onnx/model.onnx",
        "source": "Depth Anything V2 Small (Yang et al. 2024, huggingface.co/depth-anything/Depth-Anything-V2-Small), "
                  "ONNX huggingface.co/onnx-community/depth-anything-v2-small, Apache-2.0 licence (Small only)",
        "licence": "Apache-2.0",
        "bytes": 99060839,
        "sha256": "afb6a5c28f3b6bf1618c6e43f02073ef9dfdc70e937502d51603e57b0a1df10c",
        "use": "relative depth per frame in depth.py (depth layers, depth of field, what sits in front)",
    },
    "cotracker3": {
        "file": "cotracker3_scaled_offline.pth",
        "url": f"{HF}/facebook/cotracker3/resolve/main/scaled_offline.pth",
        "source": "CoTracker3 (Karaev et al. 2024, github.com/facebookresearch/co-tracker), "
                  "huggingface.co/facebook/cotracker3, CC-BY-NC 4.0 licence (non-commercial use only)",
        "licence": "CC-BY-NC-4.0",
        "bytes": 101890938,
        "sha256": "2670d4562ed69326dda775a26e54883925cd11b6fc9b24cb7aa9f8078bce7834",
        "use": "dense point tracks in track_elements.py --engine cotracker3 (needs the cotracker package and torch; "
               "non-commercial licence: training study only, the default engine is OpenCV)",
    },
}
TIMEOUT_S = 60


def _files(name):
    """[(path, spec)] of every file of one model."""
    m = MODELS[name]
    if "files" in m:
        return [(store.path("models", m["dir"], f["file"]), f) for f in m["files"]]
    return [(store.path("models", m["file"]), m)]


def target(name):
    """The main file of a model (its first file)."""
    return _files(name)[0][0]


def folder(name):
    m = MODELS[name]
    return store.path("models", m["dir"]) if "dir" in m else target(name).parent


def total_bytes(name):
    return sum(f["bytes"] for _, f in _files(name))


def _sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 16), b""):
            h.update(b)
    return h.hexdigest()


def _file_ready(p, spec):
    return p.is_file() and p.stat().st_size == spec["bytes"] and _sha(p) == spec["sha256"]


def is_ready(name):
    return all(_file_ready(p, f) for p, f in _files(name))


def is_present(name):
    """Cheap check (size only, no hashing): for doctor and the tools' own lookups."""
    return all(p.is_file() and p.stat().st_size == f["bytes"] for p, f in _files(name))


def _download(spec, p, opener):
    if _file_ready(p, spec):
        return
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".part")
    try:
        with opener(spec["url"], timeout=TIMEOUT_S) as r, open(tmp, "wb") as f:
            n = 0
            while True:
                b = r.read(1 << 16)
                if not b:
                    break
                n += len(b)
                if n > 4 * spec["bytes"]:
                    raise ValueError("download is much larger than expected")
                f.write(b)
        size, sha = tmp.stat().st_size, _sha(tmp)
        if size != spec["bytes"] or sha != spec["sha256"]:
            raise ValueError(f"hash check failed for {p.name} (got {size} bytes, sha256 {sha[:12]}...)")
        os.replace(tmp, p)
    finally:
        if tmp.exists():
            tmp.unlink()


def record(name):
    """Add or refresh the model's row in <store>/models/MODELS.md."""
    m = MODELS[name]
    md = store.path("models", "MODELS.md")
    head = ("# Models in this store\n\nWritten by fetch_model.py: every model, where it came from, its licence and "
            "the sha256 of each file.\n\n")
    lines = md.read_text(encoding="utf-8").splitlines() if md.is_file() else []
    keep, skip = [], False
    for ln in lines:
        if ln.startswith("## "):
            skip = ln[3:].strip() == name
        if not skip and not ln.startswith("# Models") and not ln.startswith("Written by fetch_model"):
            keep.append(ln)
    body = "\n".join(keep).strip()
    rows = [f"## {name}", "", f"- source: {m['source']}", f"- licence: {m.get('licence', '')}",
            f"- use: {m['use']}", f"- fetched: {dt.date.today().isoformat()}"]
    rows += [f"- `{p.relative_to(store.path('models')).as_posix()}`: {f['bytes']:,} bytes, sha256 {f['sha256']}"
             for p, f in _files(name)]
    md.parent.mkdir(parents=True, exist_ok=True)
    md.write_text(head + (body + "\n\n" if body else "") + "\n".join(rows) + "\n", encoding="utf-8")


def fetch(name, opener=urllib.request.urlopen):
    """Download every file of a model to a temp file beside its target, verify, then rename. Returns the main path."""
    for p, spec in _files(name):
        _download(spec, p, opener)
    record(name)
    return target(name)


def main(argv=None):
    store.print_utf8()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("model", help="model name, or 'list'")
    ap.add_argument("--yes", action="store_true", help="the user said yes to this download")
    a = ap.parse_args(argv)
    if a.model == "list":
        for k, m in MODELS.items():
            state = "ready" if is_present(k) else "not downloaded"
            print(f"{k}: {total_bytes(k):,} bytes from {m['source']}; {m['use']} [{state}]")
        return 0
    if a.model not in MODELS:
        print(f"unknown model {a.model!r}: one of {', '.join(MODELS)}", file=sys.stderr)
        return 2
    m = MODELS[a.model]
    if is_ready(a.model):
        record(a.model)
        print(f"already in place: {target(a.model)}")
        return 0
    if not a.yes:
        print(f"{a.model} downloads {total_bytes(a.model):,} bytes from {m['source']}. Ask the user, then add --yes.",
              file=sys.stderr)
        return 2
    try:
        p = fetch(a.model)
    except (OSError, ValueError) as e:
        print(f"download failed: {e}", file=sys.stderr)
        return 1
    print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
