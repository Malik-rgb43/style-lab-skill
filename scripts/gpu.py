#!/usr/bin/env python3
"""The GPU venv: ONNX models on the GPU through DirectML (Windows, any DirectX 12 GPU: AMD, Intel, NVIDIA).

The venv lives at <store home>/venvs/gpu and holds onnxruntime-directml, numpy and opencv-python-headless only.
It is separate on purpose: the system Python keeps its own onnxruntime (CPU), which other tools depend on, and the
two onnxruntime packages cannot share one environment. ROCm is not used: its Windows build does not list every
Radeon (gfx1102 and older are missing), while DirectML runs on all of them.

    gpu.py check [--json]        is the venv there, which providers it has (DmlExecutionProvider = GPU)
    gpu.py create --yes          make the venv and pip-install its three packages (asks first: about 120 MB)
    gpu.py run SCRIPT [ARGS...]  run a script of this folder with the venv's Python (exit code passed through)

Python:
    gpu.venv_python() -> Path | None      the venv's python when it exists
    gpu.status() -> {ok, python, providers, note}
    gpu.session(model_path, prefer_gpu=True) -> (onnxruntime.InferenceSession, provider)
        in whatever Python runs it: DirectML first when that onnxruntime has it, else CPU
    gpu.reexec(script_file, argv) -> exit code | None
        a model script calls this first: when this Python has no DirectML provider and the venv does, the script
        runs again inside the venv and its exit code is returned; None means "carry on here". Set
        STYLE_LAB_NO_GPU=1 to stay on the CPU.

Exit codes: 0 ok, 2 bad input (no --yes), 3 the venv is missing or broken.
"""
import argparse
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import store  # noqa: E402

HERE = Path(__file__).resolve().parent
PACKAGES = ["onnxruntime-directml", "numpy", "opencv-python-headless"]
GPU_PROVIDER = "DmlExecutionProvider"
INSIDE_FLAG = "STYLE_LAB_IN_GPU_VENV"


def venv_dir():
    return store.path("venvs", "gpu")


def venv_python():
    d = venv_dir()
    for p in (d / "Scripts" / "python.exe", d / "bin" / "python"):
        if p.is_file():
            return p
    return None


def _probe(py, timeout=60):
    code = "import json,onnxruntime as o;print(json.dumps({'v':o.__version__,'p':o.get_available_providers()}))"
    r = subprocess.run([str(py), "-c", code], stdin=subprocess.DEVNULL, capture_output=True, text=True,
                       timeout=timeout)
    if r.returncode:
        raise RuntimeError((r.stderr or "").strip().splitlines()[-1:] or ["probe failed"])
    return json.loads(r.stdout.strip().splitlines()[-1])


def status():
    py = venv_python()
    if not py:
        return {"ok": False, "python": "", "providers": [], "version": "",
                "note": "no gpu venv", "hint": "python scripts/gpu.py create --yes (after the user says yes)"}
    try:
        d = _probe(py)
    except (OSError, subprocess.SubprocessError, RuntimeError, ValueError) as e:
        return {"ok": False, "python": str(py), "providers": [], "version": "", "note": f"venv broken: {e}",
                "hint": "python scripts/gpu.py create --yes (rebuilds the venv)"}
    gpu = GPU_PROVIDER in d["p"]
    return {"ok": gpu, "python": str(py), "providers": d["p"], "version": d["v"],
            "note": "" if gpu else "onnxruntime has no DirectML provider (CPU only)",
            "hint": "" if gpu else "python scripts/gpu.py create --yes"}


def local_providers():
    """Providers of the onnxruntime in THIS Python ([] when it has none)."""
    if importlib.util.find_spec("onnxruntime") is None:
        return []
    import onnxruntime as ort
    return list(ort.get_available_providers())


def session(model_path, prefer_gpu=True):
    """An InferenceSession on DirectML when available here, else on the CPU. Returns (session, provider)."""
    import onnxruntime as ort
    avail = ort.get_available_providers()
    order = ([GPU_PROVIDER] if prefer_gpu and GPU_PROVIDER in avail else []) + ["CPUExecutionProvider"]
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    if order[0] == GPU_PROVIDER:
        opts.enable_mem_pattern = False  # required by the DirectML provider
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    try:
        s = ort.InferenceSession(str(model_path), sess_options=opts, providers=order)
    except Exception:
        if order[0] != GPU_PROVIDER:
            raise
        s = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    return s, s.get_providers()[0]


def reexec(script_file, argv):
    """Re-run a script inside the GPU venv when that gives a GPU and this Python does not. None = stay here."""
    if os.environ.get("STYLE_LAB_NO_GPU") or os.environ.get(INSIDE_FLAG):
        return None
    if GPU_PROVIDER in local_providers():
        return None
    py = venv_python()
    if not py:
        return None
    env = dict(os.environ, **{INSIDE_FLAG: "1"})
    r = subprocess.run([str(py), str(script_file), *argv], env=env)
    return r.returncode


def create(run=subprocess.run):
    d = venv_dir()
    py = venv_python()
    if not py:
        d.parent.mkdir(parents=True, exist_ok=True)
        r = run([sys.executable, "-m", "venv", str(d)])
        if r.returncode:
            raise RuntimeError("python -m venv failed")
        py = venv_python()
        if not py:
            raise RuntimeError("the venv has no python")
    r = run([str(py), "-m", "pip", "install", "--upgrade", *PACKAGES])
    if r.returncode:
        raise RuntimeError("pip install failed")
    return py


def main(argv=None):
    store.print_utf8()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--json", action="store_true")
    k = sub.add_parser("create")
    k.add_argument("--yes", action="store_true", help="the user said yes to the install (about 120 MB)")
    r = sub.add_parser("run")
    r.add_argument("script")
    r.add_argument("args", nargs=argparse.REMAINDER)
    a = ap.parse_args(argv)
    if a.cmd == "check":
        s = status()
        if a.json:
            print(json.dumps(s, ensure_ascii=False, indent=2))
        else:
            print(("GPU ready: " if s["ok"] else "no GPU: ") + (", ".join(s["providers"]) or s["note"])
                  + (f"  ->  {s['hint']}" if s["hint"] else ""))
        return 0 if s["ok"] else 3
    if a.cmd == "create":
        if not a.yes:
            print(f"creates {venv_dir()} and installs {', '.join(PACKAGES)} (about 120 MB from PyPI). "
                  "Ask the user, then add --yes.", file=sys.stderr)
            return 2
        try:
            py = create()
        except RuntimeError as e:
            print(f"error: {e}", file=sys.stderr)
            return 3
        print(f"venv ready: {py}")
        return 0
    py = venv_python()
    if not py:
        print("no gpu venv: python scripts/gpu.py create --yes (after the user says yes)", file=sys.stderr)
        return 3
    script = Path(a.script)
    if not script.is_absolute():
        script = HERE / script
    if not script.is_file():
        print(f"no such script: {a.script}", file=sys.stderr)
        return 2
    env = dict(os.environ, **{INSIDE_FLAG: "1"})
    return subprocess.run([str(py), str(script), *a.args], env=env).returncode


if __name__ == "__main__":
    sys.exit(main())
