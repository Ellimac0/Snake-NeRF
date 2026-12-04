#!/usr/bin/env python
# Copyright 2025 Camille Billouard, CNES.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Environment check for Snake-NeRF.

Run it on a GPU node. Exit code 0 = usable, 1 = something is wrong.

Checks, in order:
  1. torch / CUDA runtime, and the compute capability the device reports
  2. that `nerfacc` resolves to the local modified tree, not a PyPI release
  3. that the JIT-compiled backend loaded, and which SASS architectures it
     actually contains (via cuobjdump) - this catches a cached binary left over
     from a different GPU before it crashes mid-training
  4. that the three custom symbols exist
  5. a device-side call to the RPC ray kernel
  6. tiny-cuda-nn and the geospatial imports
  7. that the methods load and that the DFC2019 data is in place
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

FAIL = []


def ok(msg):
    """Prints a passed check."""
    print(f"  [ok]   {msg}")


def bad(msg):
    """Prints a failed check and records the failure."""
    print(f"  [FAIL] {msg}")
    FAIL.append(msg)


def warn(msg):
    """Prints a warning."""
    print(f"  [warn] {msg}")


print("== 1. torch / CUDA ==")
import torch  # noqa: E402

print(f"  torch                 {torch.__version__}")
print(f"  torch.version.cuda    {torch.version.cuda}")
print(f"  TORCH_CUDA_ARCH_LIST  {os.environ.get('TORCH_CUDA_ARCH_LIST', '<unset>')}")
print(f"  TORCH_EXTENSIONS_DIR  {os.environ.get('TORCH_EXTENSIONS_DIR', '<unset>')}")

device_arch = None
if not torch.cuda.is_available():
    bad("torch.cuda.is_available() is False - run this on a GPU node")
else:
    major, minor = torch.cuda.get_device_capability(0)
    device_arch = f"{major}{minor}"
    print(f"  device                {torch.cuda.get_device_name(0)}  sm_{device_arch}")
    ok("CUDA visible")

if os.environ.get("TORCH_CUDA_ARCH_LIST") is None:
    print("  (unset is expected here: torch targets the visible GPU)")

print()
print("== 2. nerfacc provenance ==")
import nerfacc  # noqa: E402

nerfacc_dir = Path(nerfacc.__file__).resolve().parent
print(f"  nerfacc.__file__  {nerfacc.__file__}")
print(f"  version           {getattr(nerfacc, '__version__', 'n/a')}")

csrc = nerfacc_dir / "cuda" / "csrc"
custom_sources = ["rpc_rays.cu", "mask_seg_rays.cu", "sample_seg_order.cu"]
missing = [s for s in custom_sources if not (csrc / s).exists()]
if missing:
    bad(f"missing custom CUDA sources in {csrc}: {missing}")
else:
    ok(f"custom CUDA sources present in {csrc}")

print()
print("== 3. compiled backend ==")
backend_so = None
try:
    from nerfacc.cuda import _backend

    if _backend._C is None:
        bad(
            "nerfacc.cuda._backend._C is None - nvcc was not found at import time, "
            "so the CUDA backend was disabled silently"
        )
    else:
        backend_so = getattr(_backend._C, "__file__", None)
        print(f"  build directory   {_backend.build_dir}")
        print(f"  loaded module     {backend_so}")
        ok("backend loaded")
except Exception as exc:  # noqa: BLE001
    bad(f"could not load nerfacc CUDA backend: {exc!r}")

# Which architectures are actually inside the binary?
if backend_so and Path(backend_so).exists() and shutil.which("cuobjdump"):
    try:
        out = subprocess.run(
            ["cuobjdump", "-lelf", backend_so],
            capture_output=True,
            check=False,
            text=True,
            timeout=60,
        ).stdout
        archs = sorted({tok for tok in out.replace(".", " ").split() if tok.startswith("sm_")})
        print(f"  SASS in binary    {archs or '<none found>'}")
        if device_arch and archs:
            if f"sm_{device_arch}" in archs:
                ok(f"binary contains sm_{device_arch}, matching this GPU")
            else:
                bad(
                    f"binary contains {archs} but this GPU is sm_{device_arch} - "
                    "expect 'no kernel image is available for execution on the device'"
                )
    except Exception as exc:  # noqa: BLE001
        warn(f"cuobjdump inspection skipped: {exc!r}")
elif backend_so:
    warn("cuobjdump not on PATH - skipping the architecture check")

print()
print("== 4. custom entry points required by nerfstudio ==")
for fn in (
    "normalize_utm_rays_from_xyalt",
    "get_sample_seg_order",
    "gather_all_aois_outputs_autograd",
):
    if hasattr(nerfacc, fn):
        ok(f"nerfacc.{fn}")
    else:
        bad(f"nerfacc.{fn} is missing - this is vanilla nerfacc, not the modified one")

print()
print("== 5. RPC ray kernel smoke test ==")
if torch.cuda.is_available() and hasattr(nerfacc, "normalize_utm_rays_from_xyalt"):
    dev = "cuda"
    n_cam, n_ray = 2, 1024
    z20 = torch.zeros(n_cam, 20, device=dev, dtype=torch.float64)
    num = z20.clone()
    den = z20.clone()
    den[:, 0] = 1.0  # denominator constant term, avoids a 0/0
    ones = torch.ones(n_cam, device=dev, dtype=torch.float64)
    zeros = torch.zeros(n_cam, device=dev, dtype=torch.float64)
    try:
        origins, directions = nerfacc.normalize_utm_rays_from_xyalt(
            rpc_coefrow_num=num,
            rpc_coefrow_den=den,
            rpc_coefcol_num=num.clone(),
            rpc_coefcol_den=den.clone(),
            row_offset=zeros,
            col_offset=zeros,
            lat_offset=zeros,
            lon_offset=zeros,
            alt_offset=zeros,
            row_scale=ones,
            col_scale=ones,
            lat_scale=ones,
            lon_scale=ones,
            alt_scale=ones,
            utm_center=torch.zeros(3, device=dev, dtype=torch.float64),
            utm_range=torch.ones(3, device=dev, dtype=torch.float64),
            cols=torch.rand(n_ray, device=dev, dtype=torch.float64),
            rows=torch.rand(n_ray, device=dev, dtype=torch.float64),
            camera_ids=torch.zeros(n_ray, dtype=torch.int32, device=dev),
            min_alt=0,  # int: the binding declares `const int`
            max_alt=1,
        )
        torch.cuda.synchronize()
        if tuple(origins.shape) != (n_ray, 3) or tuple(directions.shape) != (n_ray, 3):
            bad(f"unexpected shapes {tuple(origins.shape)} {tuple(directions.shape)}")
        else:
            ok(f"kernel ran on device, shapes {tuple(origins.shape)}")
            if not (torch.isfinite(origins).all() and torch.isfinite(directions).all()):
                warn(
                    "non-finite values with these degenerate RPC coefficients. "
                    "The kernel launched, which is what this test is for; only "
                    "real RPCs prove numerical correctness."
                )
    except Exception as exc:  # noqa: BLE001
        bad(f"RPC ray kernel raised: {exc!r}")
else:
    warn("skipped (no CUDA or symbol missing)")

print()
print("== 6. other compiled and geospatial dependencies ==")
try:
    import tinycudann  # noqa: F401

    ok("tinycudann imports")
except Exception as exc:  # noqa: BLE001
    bad(f"tinycudann: {exc!r}")

for mod in ("rasterio", "rpcm", "utm", "cv2"):
    try:
        __import__(mod)
        ok(mod)
    except Exception as exc:  # noqa: BLE001
        bad(f"{mod}: {exc!r}")

print()
print("== 7. methods and data ==")
try:
    from nerfstudio.configs.method_configs import method_configs

    ok("methods: " + ", ".join(sorted(method_configs)))
    for name, config in sorted(method_configs.items()):
        parser = config.pipeline.datamanager.dataparser
        for folder in (parser.json_dir, parser.image_dir):
            if not Path(folder).is_dir():
                warn(f"{name}: {folder} not found (download and prepare the data, INSTALL.md)")
                break
        else:
            ok(f"{name}: data found")
except Exception as exc:  # noqa: BLE001
    bad(f"importing method_configs failed: {exc!r}")

print()
if FAIL:
    print(f"FAILED ({len(FAIL)} problem(s)):")
    for f in FAIL:
        print(f"  - {f}")
    sys.exit(1)
print("All checks passed.")
sys.exit(0)
