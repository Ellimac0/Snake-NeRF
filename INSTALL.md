# Installing Snake-NeRF

Snake-NeRF trains a satellite NeRF tile by tile with a sliding window. It is built on a reduced
`nerfstudio` 1.1.5 and on a modified `nerfacc` 0.5.3 that carries three custom CUDA kernels: RPC
ray generation (`rpc_rays.cu`), merging of the samples of the tiles crossed by a ray
(`mask_seg_rays.cu`) and ordering of those tiles along the ray (`sample_seg_order.cu`).

This file covers installation only. Training, evaluation, videos and analysis are in
[`USAGE.md`](USAGE.md).

Target setup: a terminal directly on a GPU machine, no scheduler, no sudo. Everything
below was actually run and fixed, in order, on a node behind a corporate
TLS-inspecting proxy, with its home directory on quota-limited NFS and its GPU exposed
through a Singularity/Apptainer wrapper. Steps tied to that specific environment are
marked **[cluster-specific]**; try skipping them first on a different machine, and come
back here if the matching symptom shows up.

---

## 0. Environment variables: what's permanent and what isn't

Two different lifetimes are involved. Getting this wrong either pollutes every future
shell with build-only settings, or silently drops a setting that training actually needs.

**Permanent, add to `~/.bashrc`:**

| Variable | Why |
| --- | --- |
| `PYTHONNOUSERSITE` | Conda environments don't disable Python user site-packages by default. If `~/.local/lib/python3.10/site-packages/` has any torch install (even a stray one from a past `pip install --user`), *any* script importing `torch`, not just the build, can load it instead of the environment's own, and crash with `cannot open shared object file: ... libtorch_global_deps.so`. Confirmed to break `ns-train` and `pixi run verify` directly, not just compilation. |
| `SSL_CERT_FILE` | TLS interception on this network presents a certificate signed by an internal CA. Needed by every tool that talks HTTPS: pixi, pip, git. The path depends on the distribution (see §4). **[cluster-specific]** |
| `LD_LIBRARY_PATH` | Without it, `rasterio`/`pyproj`/`gdal` load `libstdc++.so.6` from the Singularity container's system path instead of the pixi environment, and fail with `version 'CXXABI_1.3.15' not found`. This is read at *every* import, including by the dataparser during training, not just once at build time. The value is an absolute path into the repository, so it must be rewritten if the repository moves. **[cluster-specific: tied to the Singularity wrapper; confirm the container is why before assuming you need this elsewhere]** |

**Build-time only, export once per shell, only before `pixi run build`:**

| Variable | Why |
| --- | --- |
| `PKG_CONFIG_PATH` | Without it, `pkg-config` resolves `libtiff-4` from `/usr/include` instead of the pixi environment, and `srtm4`'s C++ build picks up a glibc header incompatible with the conda GCC 11 toolchain. |
| `LIBRARY_PATH` | `cuda-driver-dev` ships `libcuda.so` under `lib/stubs/`, deliberately outside the default library search path, so it never shadows a real driver. The linker needs the stub path added explicitly, only when linking tiny-cuda-nn. |

None of the build-time variables are needed for `pixi run verify` or `pixi run ns-train`
afterwards, the artifacts they produce are cached on disk.

---

## 1. Prerequisites

| | |
| --- | --- |
| OS | Linux x86-64, glibc ≥ 2.30 |
| GPU | NVIDIA, compute capability 7.0+ (V100, A100, H100 all work) |
| Network | `conda.anaconda.org`, `pypi.org`, `download.pytorch.org`, `github.com` |
| Disk | ~25 GB for the environment, plus imagery, plus ~1 GB CUDA build cache |

```bash
nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv
```

---

## 2. Clone

```bash
git clone <repository-url>
cd <repository-name>
```

Everything from here on (pixi itself, the TLS and cache fixes, the build) happens
inside this directory.

### 2.1 `pixi.lock` is gitignored, on purpose

`pixi.lock` pins exact `.conda`/`.whl` filenames. A lock committed from one machine or one
session can reference a specific build that later stops existing on the CDN (a channel
migration, a package rebuild, a retired build string), and every future `pixi install` on
any machine then fails trying to fetch that exact file, indefinitely, no matter how many
times you retry. Since this project gets installed fresh on different GPU nodes at
different times, always resolving against current channel state is safer here than
reproducing one machine's exact lock. If you see `failed to fetch <package>` errors that
never go away across retries, check first whether a `pixi.lock` got committed anyway
(`git log --oneline -- pixi.lock`) and delete it.

---

## 3. Install pixi (skip if `pixi --version` already works)

```bash
curl -fsSL https://pixi.sh/install.sh | bash
exec "$SHELL"
pixi --version
```

If `curl` fails with `A requested feature, protocol or option was not found built-in in this
libcurl`, the `curl` found first in the `PATH` (often the one shipped with an environment
module) was built without a needed feature. Use `wget` instead:

```bash
wget -qO- https://pixi.sh/install.sh | bash
```

That's the entire pixi install. Everything from here on is about this project's
environment, not about pixi itself.

---

## 4. Network setup: only if you hit these symptoms

Two independent, optional fixes. Both are cheap to check and safe to skip if the
matching symptom never shows up.

### TLS certificate **[cluster-specific]**

If `pixi install` fails with `invalid peer certificate: UnknownIssuer`, the network
intercepts TLS with an internal CA. Confirm before working around it:

```bash
openssl s_client -connect conda.anaconda.org:443 </dev/null 2>/dev/null | openssl x509 -noout -issuer
```

If the issuer is an internal CA rather than a public one, find which certificate bundle
exists on this machine:

```bash
ls -l /etc/ssl/certs/ca-certificates.crt /etc/pki/tls/certs/ca-bundle.crt 2>/dev/null
```

Only the existing file is listed. Export that one, and only that one:

```bash
# Debian / Ubuntu
LINE='export SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt'
# RHEL / CentOS / Rocky
LINE='export SSL_CERT_FILE=/etc/pki/tls/certs/ca-bundle.crt'

# keep only the assignment matching your system, then:
grep -qxF "$LINE" ~/.bashrc || echo "$LINE" >> ~/.bashrc
source ~/.bashrc
echo $SSL_CERT_FILE      # must point to a file that exists
```

A path that does not exist makes pixi fail at startup with
`No CA certificates were loaded from the system`. If you exported the wrong one, remove the
line from `~/.bashrc` (`sed -i '/SSL_CERT_FILE/d' ~/.bashrc`) and redo the step.

Every `pixi run` command below also passes `--tls-root-certs system` as a second layer:
this makes pixi use the system certificate store instead of its bundled Mozilla roots.
Drop it if your network doesn't intercept TLS; it's a no-op there.

### Cache location **[cluster-specific, do only if you hit it]**

Two independent problems, both about where pixi writes its cache:

- **Quota**: a build can fail with `Quota exceeded (os error 122)` while writing to
  `~/.cache/rattler/...` if your home directory has a low NFS quota, even with plenty of
  space shown by `df -h`. Check with `df -i ~` (inode usage) and `du -sh ~`.
- **Slow network filesystem**: pixi auto-redirects its cache to `/tmp` when it detects
  your home is on NFS/GPFS/etc., which is usually fine but not persistent.

To use a project-local cache instead of either:

```bash
mkdir -p .pixi-cache-tmp .pixi-cache
export PIXI_CACHE_DIR="$(pwd)/.pixi-cache-tmp"
pixi config set cache.root "$(pwd)/.pixi-cache"
pixi config set cache.netfs-redirect never
```

Both directories are already listed in the repository's `.gitignore`, nothing to add.

Skip this section entirely unless you actually see a quota or redirect warning: it adds
directories to clean up later for no benefit on a machine without these constraints.

---

## 5. Build

Set the build-time variables (§0), in the same shell as the build:

```bash
export PKG_CONFIG_PATH="$(pwd)/.pixi/envs/default/lib/pkgconfig"
export PYTHONNOUSERSITE=1
export LIBRARY_PATH="$(pwd)/.pixi/envs/default/lib/stubs:$LIBRARY_PATH"
```

Then add the permanent variables and reload **[cluster-specific for `LD_LIBRARY_PATH`]**:

```bash
LINE1='export PYTHONNOUSERSITE=1'
LINE2="export LD_LIBRARY_PATH=\"$(pwd)/.pixi/envs/default/lib:\$LD_LIBRARY_PATH\""
grep -qxF "$LINE1" ~/.bashrc || echo "$LINE1" >> ~/.bashrc
grep -qxF "$LINE2" ~/.bashrc || echo "$LINE2" >> ~/.bashrc
source ~/.bashrc
```

The `grep -qxF ... ||` guard adds each line only once, so repeating this step does not
stack duplicates in `~/.bashrc`.

If you reinstall in a different directory, delete the `LD_LIBRARY_PATH` line of the previous
clone from `~/.bashrc` first. Stale entries stay in front of the library path and can hide
a missing step. `echo $LD_LIBRARY_PATH` should list only the current clone's `.pixi` path.

The `LD_LIBRARY_PATH` line contains the absolute path of this repository and applies to every
new shell. If you move the repository or stop working on it, remove that line.

Then build:

```bash
pixi run --tls-root-certs system build
```

This single command resolves and installs the environment, installs `tiny-cuda-nn` from
its pinned commit, and compiles nerfacc's CUDA kernels. Expect 10 to 20 minutes on a cold
cache. Watch for `Obtained compute capability NN from PyTorch` in the output: that
confirms the build correctly detected your GPU without any `TORCH_CUDA_ARCH_LIST` /
`TCNN_CUDA_ARCHITECTURES` override.

---

## 6. Verify

```bash
pixi run --tls-root-certs system verify
```

`check_env.py` runs seven checks and prints `All checks passed.` on success. The one that
matters most:

```
== 4. custom entry points required by nerfstudio ==
  [ok]   nerfacc.normalize_utm_rays_from_xyalt
  [ok]   nerfacc.get_sample_seg_order
  [ok]   nerfacc.gather_all_aois_outputs_autograd
```

These three functions don't exist in public nerfacc. If reported missing, the environment
picked up the PyPI package instead of `_nerfacc/`.

If the rasterio check fails with `version 'CXXABI_1.3.15' not found`, `LD_LIBRARY_PATH`
from §0 isn't set in this shell: `source ~/.bashrc` or open a new terminal.

Section 7 of the check (`methods and data`) lists the three methods and looks for their data
folders. Before §7 it prints a `[warn]` per method (`... not found`): this is expected, run
`verify` again at the end of §7.2.

---

## 7. Data

The `scalesat_dfc_*` methods train on DFC2019 Track 3 (Jacksonville) and read it from
`data/satellite/dfc2019/`:

```
data/satellite/dfc2019/
├── Track3-RGB-1/                  full-size images, flat folder (JAX_214_001_RGB.tif, ...)
└── root_dir/
    ├── full_rpcs_ba/<scene>/      one json per view (bundle-adjusted RPC, altitudes, sun angles,
    │                              image name), train.txt, test.txt, val.txt and
    │                              big_scene_utm.loc (see below); read by the provided methods
    └── full_rpcs_raw/<scene>/     same without the RPC: the raw RPC is read from the tif
```

`<scene>` is `JAX_214` for the provided configs. When a run starts, the dataparser computes the area
of interest (the ground seen by every image) and the altitude range of the tiles from these jsons
and tifs.

`big_scene_utm.loc` (centre and scale of the normalised scene) is computed by the dataparser the
first time a method runs, then reused. Delete it to force a new computation.

The DFC2019 images and ground truth come from the
[IEEE DataPort page of the contest](https://ieee-dataport.org/open-access/data-fusion-contest-2019-dfc2019).

### 7.1 Download the SatNeRF archive

```bash
mkdir -p data/satellite/dfc2019 && cd data/satellite/dfc2019
wget -c https://github.com/centreborelli/satnerf/releases/download/EarthVision2022/dataset.zip
unzip -q dataset.zip && rm dataset.zip
cd ../../..
```

This 671 MB archive, released with SatNeRF, unpacks to:

```
data/satellite/dfc2019/
├── DFC2019/Track3-RGB/<scene>/    images, one sub-folder per scene
├── DFC2019/Track3-Truth/          reference DSMs
└── root_dir/crops_rpcs_raw/, root_dir/crops_rpcs_ba_v2/    jsons of image crops
```

### 7.2 Build the full-size inputs

```bash
pixi run python scripts/prepare_dfc.py
```

This links the tifs of `DFC2019/Track3-RGB/JAX_214/` into `Track3-RGB-1/` (add `--copy` to copy
them instead), then writes the jsons, `train.txt`, `test.txt` and `val.txt` (a copy of `test.txt`,
the split used for evaluation) in `full_rpcs_raw/JAX_214/` and `full_rpcs_ba/JAX_214/`, from
`root_dir/crops_rpcs_raw/JAX_214/` and `root_dir/crops_rpcs_ba_v2/JAX_214/`. Use `--scene` for
another scene.

The archive's bundle adjustment was computed on the crop images of
`DFC2019/Track3-RGB-crops/JAX_214/`. The script finds each crop in its full image by image
correlation, places the bundle-adjusted crop RPC there, and applies the resulting shift to the raw
RPC of the tif (printed as `BA shift row ... col ...`, between 0.2 and 2.4 px on JAX_214). It stops
if a correction is more than a shift. For view 016 it also prints that the raw crop RPC of the
archive is off by 39 rows: the crop image was cut elsewhere than that RPC says, which is why the
crop origin is taken from the images. The provided methods read `full_rpcs_ba`
(`use_ba_rpc=True`).

Check the environment and the data:

```bash
pixi run verify
```

`verify` must now end with `All checks passed.`, with `[ok] <method>: data found` for
`scalesat_dfc_jax214`, `scalesat_dfc_jax214_reco` and `scalesat_dfc_jax214_reco2`.

---

**Installation is complete.** To train, evaluate and render videos, continue with
[`USAGE.md`](USAGE.md) (start with `scalesat_dfc_jax214_reco2`).

---

## 8. Troubleshooting

Grouped by the error text, so you can search for it directly.

### `OSError: ... libtorch_global_deps.so: cannot open shared object file: No such file or directory`

`PYTHONNOUSERSITE` isn't set in this shell. A torch install under
`~/.local/lib/python3.10/site-packages/` (even a stray one from an old `pip install
--user`) is shadowing the environment's own torch. This breaks `ns-train`,
`pixi run verify`, and anything else that imports torch, not just the build.

```bash
export PYTHONNOUSERSITE=1
pixi run --tls-root-certs system verify
```

If it recurs across every new shell, confirm `PYTHONNOUSERSITE=1` is actually in
`~/.bashrc` (§0) and not just exported once by hand.

### `invalid peer certificate: UnknownIssuer`

See §4, TLS certificate.

### `No CA certificates were loaded from the system` / `ignoring invalid SSL_CERT_FILE`

`SSL_CERT_FILE` points to a file that doesn't exist on this machine. Check it with
`echo $SSL_CERT_FILE` and `ls -l $SSL_CERT_FILE`, then fix it as described in §4.

### `git clone` fails with `error setting certificate verify locations`

Same cause as the pixi error above: `SSL_CERT_FILE` points to a file that doesn't exist, and git
reads that variable too, so it fails before reaching the network. A variable exported in an
older shell is inherited by every shell started from it, even after the line is removed from
`~/.bashrc`: run `unset SSL_CERT_FILE` or start a new session, then check `echo $SSL_CERT_FILE`.

### `Quota exceeded (os error 122)` / slow `/tmp` redirect

See §4, cache location.

### `max concurrency reached` / `client error (SendRequest)`

Looks like network flakiness but is almost always a stale `pixi.lock`: it pins exact
`.conda`/`.whl` filenames resolved on another machine or at an earlier date, and some of
those specific files can stop existing on the CDN (a channel migration, a rebuild, a
retired build string). Every fetch of those exact files then fails the same way, on every
attempt, which looks identical to intermittent proxy trouble but never resolves no matter
how many times you retry.

```bash
rm pixi.lock
pixi install --tls-root-certs system
```

`pixi.lock` is gitignored in this repository for exactly this reason (see §2.1). If this
error still appears with a freshly generated lock, it's a genuine proxy issue: retry once
or twice, and if it persists, flag it to network/IT with the exact error. `max
concurrency reached` on HTTP/2 to `conda.anaconda.org` is specific enough for them to
trace on their TLS-inspection appliance.

### `mismatches the version that was used to compile PyTorch (11.8)`, or `undefined symbol: _ZN3c10...`

A system CUDA is shadowing pixi's. Don't `module load cuda/...` or activate a system CUDA
in your shell rc: `nvcc` is found via a bare `PATH` lookup.

```bash
pixi run which nvcc      # must be under .pixi/envs/default
pixi run nvcc --version  # 11.8
```

### `fatal error: <cusparse|cublas_v2|cufft|curand>.h: No such file or directory`

torch's own headers, or nerfacc's sources directly, include these. All four are already
in the provided `pixi.toml`'s `[dependencies]`
(`libcusparse-dev`, `libcublas-dev`, `libcufft-dev`, `libcurand-dev`). If a *different*
CUDA header goes missing after future changes, add the matching `lib<name>-dev` package
from `nvidia/label/cuda-11.8.0` the same way. Avoid the full `cuda` metapackage: it
reintroduces the multi-GB downloads that caused the network flakiness in the first place.

### `cannot find -lcuda`

The linker needs `cuda-driver-dev`'s stub, which lives outside the default search path on
purpose:

```bash
export LIBRARY_PATH="$(pwd)/.pixi/envs/default/lib/stubs:$LIBRARY_PATH"
```

### `ModuleNotFoundError: No module named 'pkg_resources'`

Either `PYTHONNOUSERSITE=1` isn't set (a stray `~/.local` pip is shadowing the
environment's), or `setuptools` in the environment is ≥ 82 (which removed `pkg_resources` in
February 2026). The provided `pixi.toml` pins `setuptools = "<82"` under `[dependencies]`.
If this recurs after editing the manifest, check that the pin is still there and still in
`[dependencies]`, not `[pypi-dependencies]` (the latter conflicts with conda's own
transitive resolution of setuptools).

### `error: '__fpclassify' has not been declared` (or similar glibc/cmath cascade)

`pkg-config` resolved a system library (commonly `libtiff-4` via `pkg-config --cflags`)
instead of the pixi environment's, mixing system glibc headers into a GCC 11 conda build.

```bash
export PKG_CONFIG_PATH="$(pwd)/.pixi/envs/default/lib/pkgconfig"
pkg-config --cflags libtiff-4   # must print a path under .pixi/envs/default/include
```

### `version 'CXXABI_1.3.15' not found (required by ... libgdal.so.36)`

See §0 / §6: `LD_LIBRARY_PATH` not set in this shell. On a Singularity/Apptainer node,
`echo $LD_LIBRARY_PATH` showing `/.singularity.d/libs` is the confirming symptom: the
container's older `libstdc++` is shadowing the pixi environment's.

### `no kernel image is available for execution on the device`

The cached nerfacc binary was compiled for a different GPU (hardware changed, or
`~/.cache` came from another machine):

```bash
pixi run cuobjdump -lelf ~/.cache/torch_extensions/py310_cu118/nerfacc_cuda/nerfacc_cuda.so
nvidia-smi --query-gpu=compute_cap --format=csv,noheader
rm -rf ~/.cache/torch_extensions/py310_cu118/nerfacc_cuda
pixi run --tls-root-certs system warmup-nerfacc
```

### `nerfacc` resolves to the public package, not `_nerfacc/`

```bash
pixi run python -c "import nerfacc; print(nerfacc.__file__)"
# must print a path under <repo>/_nerfacc/nerfacc/
```

The reliable test is the three symbols in §6, not the version string: the modified
package still reports `0.5.3`, same as public nerfacc.

---

