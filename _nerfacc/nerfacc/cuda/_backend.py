"""
Copyright (c) 2022 Ruilong Li, UC Berkeley.
Modified by Camille Billouard, CNES, 2025.
"""

import glob
import hashlib
import json
import os
import shutil
from subprocess import DEVNULL, call

from rich.console import Console
from torch.utils.cpp_extension import _get_build_directory, load

PATH = os.path.dirname(os.path.abspath(__file__))


def cuda_toolkit_available():
    """Check if the nvcc is avaiable on the machine."""
    try:
        call(["nvcc"], stdout=DEVNULL, stderr=DEVNULL)
        return True
    except FileNotFoundError:
        return False


def cuda_toolkit_version():
    """Get the cuda toolkit version."""
    cuda_home = os.path.join(os.path.dirname(shutil.which("nvcc")), "..")
    if os.path.exists(os.path.join(cuda_home, "version.txt")):
        with open(os.path.join(cuda_home, "version.txt")) as f:
            cuda_version = f.read().strip().split()[-1]
    elif os.path.exists(os.path.join(cuda_home, "version.json")):
        with open(os.path.join(cuda_home, "version.json")) as f:
            cuda_version = json.load(f)["cuda"]["version"]
    else:
        raise RuntimeError("Cannot find the cuda version.")
    return cuda_version


def _sources_fingerprint(source_files):
    """Hash all source files content + mtime so the build dir is invalidated
    when any source changes. This avoids the classic 'I edited my .cu but
    PyTorch is still using the old cached build' trap."""
    h = hashlib.md5()
    for path in sorted(source_files):
        try:
            with open(path, "rb") as f:
                h.update(f.read())
            h.update(str(os.path.getmtime(path)).encode())
        except OSError:
            continue
    return h.hexdigest()[:12]


name = "nerfacc_cuda"
build_dir = _get_build_directory(name, verbose=False)

# C++17 is REQUIRED by the refactored gather_aois_outputs.cu kernel
# (uses structured bindings: `auto [a, b] = ...`).
# We pass it both to the host compiler (cxx) and to nvcc.
extra_include_paths = []
extra_cflags = ["-O3", "-std=c++17"]
extra_cuda_cflags = [
    "-O3",
    "--std=c++17",
    "-Xcompiler", "-O3",
    # Uncomment / adapt the gencode flags below for your target GPU(s).
    # JIT compile already targets the host GPU's compute capability, but
    # if you ship the build, listing them explicitly avoids surprises.
    # "-gencode=arch=compute_75,code=sm_75",  # Turing (RTX 20xx, T4)
    # "-gencode=arch=compute_80,code=sm_80",  # A100
    # "-gencode=arch=compute_86,code=sm_86",  # RTX 30xx, A40
    # "-gencode=arch=compute_89,code=sm_89",  # RTX 40xx, L40
    # "-gencode=arch=compute_90,code=sm_90",  # H100
]

_C = None
sources = list(glob.glob(os.path.join(PATH, "csrc/*.cu"))) + list(
    glob.glob(os.path.join(PATH, "csrc/*.cpp"))
)

# Compute a fingerprint of the current sources. If it differs from what is
# stored in the build directory, we wipe the build dir and recompile.
# This protects against the JIT loader silently reusing a stale binary
# when you edit a .cu file (e.g. gather_aois_outputs.cu).
_fingerprint_file = os.path.join(build_dir, ".sources_fingerprint")
_current_fingerprint = _sources_fingerprint(sources)


def _stale_build():
    if not os.path.isdir(build_dir):
        return False
    if not os.path.exists(_fingerprint_file):
        # No fingerprint yet but a build dir exists: assume stale on first run
        # after upgrading to this loader.
        return os.listdir(build_dir) != []
    try:
        with open(_fingerprint_file, "r") as f:
            return f.read().strip() != _current_fingerprint
    except OSError:
        return True


def _write_fingerprint():
    try:
        os.makedirs(build_dir, exist_ok=True)
        with open(_fingerprint_file, "w") as f:
            f.write(_current_fingerprint)
    except OSError:
        pass


try:
    # try to import the compiled module (via setup.py)
    from nerfacc import csrc as _C
except ImportError:
    # if failed, try with JIT compilation
    if cuda_toolkit_available():
        # Invalidate the build directory if any source has changed since
        # last compile. This is the fix for "I edited my .cu but it's
        # still running the old version".
        if _stale_build():
            Console().print(
                "[yellow]NerfAcc: source change detected, rebuilding CUDA extension.[/yellow]"
            )
            shutil.rmtree(build_dir, ignore_errors=True)

        if os.path.isdir(build_dir) and os.listdir(build_dir) != []:
            # If the build exists and is up-to-date, we assume the extension
            # has been built and we can load it.
            _C = load(
                name=name,
                sources=sources,
                extra_cflags=extra_cflags,
                extra_cuda_cflags=extra_cuda_cflags,
                extra_include_paths=extra_include_paths,
            )
            _write_fingerprint()
        else:
            # Build from scratch. Remove the build directory just to be safe:
            # pytorch jit might stuck if the build directory exists.
            shutil.rmtree(build_dir, ignore_errors=True)
            with Console().status(
                "[bold yellow]NerfAcc: Setting up CUDA (This may take a few minutes the first time)",
                spinner="bouncingBall",
            ):
                _C = load(
                    name=name,
                    sources=sources,
                    extra_cflags=extra_cflags,
                    extra_cuda_cflags=extra_cuda_cflags,
                    extra_include_paths=extra_include_paths,
                )
            _write_fingerprint()
    else:
        Console().print(
            "[yellow]NerfAcc: No CUDA toolkit found. NerfAcc will be disabled.[/yellow]"
        )


__all__ = ["_C"]