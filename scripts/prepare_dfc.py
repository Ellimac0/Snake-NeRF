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

"""Build the full-size DFC2019 inputs of the `scalesat_dfc_*` methods from the SatNeRF archive.

The SatNeRF archive (`dataset.zip`, INSTALL.md section 7.1) holds the full-size tifs and jsons of
image *crops*. The `scalesat_dfc_*` methods read full-size images, so this script creates, under
`<root>` (default `data/satellite/dfc2019`):

    Track3-RGB-1/                 flat folder, one symlink per tif of DFC2019/Track3-RGB/<scene>/
    root_dir/full_rpcs_raw/<scene>/
        <view>.json               img, height, width, min_alt, max_alt, sun angles, acquisition date
        train.txt, test.txt       copied from root_dir/crops_rpcs_raw/<scene>/
        val.txt                   copy of test.txt (the datamanager evaluates on the "val" split)
    root_dir/full_rpcs_ba/<scene>/
        same files, each json with an "rpc" entry: the RPC of the tif corrected by the bundle
        adjustment of root_dir/crops_rpcs_ba_v2/<scene>/

The raw RPC of a view is read from the tags of its tif at training time, so it is not copied into
full_rpcs_raw. The bundle adjustment of the archive was computed on the crop images of
DFC2019/Track3-RGB-crops/<scene>/. Each crop is located in its full image by image correlation, the
bundle-adjusted crop RPC is moved to full-image pixels with that origin, and the shift it makes
with respect to the raw RPC of the tif is applied to that raw RPC (valid over the whole image).
The script stops if the correction is more than a shift.

The crop origin is not taken from the RPC of crops_rpcs_raw: for JAX_214_016 that RPC places the
crop 39 rows below the crop image actually cut. The script prints such disagreements.

`big_scene_utm.loc` is not built here either: the dataparser computes it on first use.

Usage, from the repository root:

    pixi run python scripts/prepare_dfc.py                  # JAX_214
    pixi run python scripts/prepare_dfc.py --scene JAX_068 --copy
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import rasterio
import rpcm

# Keys copied from the crop json to the full-size json (the crop footprint and the crop RPC do
# not describe the full image, they are left out).
KEPT_KEYS = ("img", "min_alt", "max_alt", "sun_elevation", "sun_azimuth", "acquisition_date")
BA_MAX_RESIDUAL_PX = 0.05
RPC_SCALARS = (
    "row_offset",
    "col_offset",
    "lat_offset",
    "lon_offset",
    "alt_offset",
    "row_scale",
    "col_scale",
    "lat_scale",
    "lon_scale",
    "alt_scale",
)


def link_images(src_dir: Path, dst_dir: Path, copy: bool) -> None:
    """One entry per tif of `src_dir` in the flat folder `dst_dir`."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    for tif in sorted(src_dir.glob("*.tif")):
        dst = dst_dir / tif.name
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        if copy:
            shutil.copy2(tif, dst)
        else:
            dst.symlink_to(os.path.relpath(tif.resolve(), dst_dir.resolve()))


def crop_origin(tif_rpc: rpcm.RPCModel, crop_rpc: dict) -> tuple[float, float]:
    """(row, col) of the crop in the full image; fails if the two RPCs differ by more than that."""
    for key in RPC_SCALARS:
        if key in ("row_offset", "col_offset"):
            continue
        if abs(getattr(tif_rpc, key) - crop_rpc[key]) > 1e-9:
            raise ValueError(f"the crop RPC is not the tif RPC shifted: {key} differs")
    for key in ("row_num", "row_den", "col_num", "col_den"):
        if max(abs(a - b) for a, b in zip(getattr(tif_rpc, key), crop_rpc[key])) > 1e-9:
            raise ValueError(f"the crop RPC is not the tif RPC shifted: {key} differs")
    return (
        tif_rpc.row_offset - crop_rpc["row_offset"],
        tif_rpc.col_offset - crop_rpc["col_offset"],
    )


def locate_crop(tif: Path, crop_img: Path, row0: float, col0: float, margin: int = 64) -> tuple[int, int]:
    """(row, col) of the crop image in the full image, searched within margin px of (row0, col0)."""

    def gray(path: Path) -> np.ndarray:
        """Grayscale version of an image."""
        with rasterio.open(path) as src:
            return src.read().astype(np.float32).mean(axis=0)

    full, crop = gray(tif), gray(crop_img)
    r_lo, c_lo = max(int(row0) - margin, 0), max(int(col0) - margin, 0)
    r_hi = min(int(row0) + crop.shape[0] + margin, full.shape[0])
    c_hi = min(int(col0) + crop.shape[1] + margin, full.shape[1])
    score = cv2.matchTemplate(full[r_lo:r_hi, c_lo:c_hi], crop, cv2.TM_CCOEFF_NORMED)
    _, best, _, (dc, dr) = cv2.minMaxLoc(score)
    if best < 0.99:
        sys.exit(f"{crop_img.name}: crop not found in {tif.name} (best correlation {best:.3f})")
    return r_lo + dr, c_lo + dc


def ba_shift(tif_rpc: rpcm.RPCModel, crop_ba: dict, origin: tuple[int, int], name: str) -> tuple[float, float]:
    """(row, col) shift to add to the raw RPC of the tif so that it matches the bundle-adjusted
    crop RPC placed at `origin` in the full image."""
    ba = rpcm.RPCModel(crop_ba["rpc"], dict_format="rpcm")
    h, w = crop_ba["height"], crop_ba["width"]
    cols, rows = np.meshgrid(np.linspace(0, w - 1, 15), np.linspace(0, h - 1, 15))
    cols, rows = cols.ravel(), rows.ravel()
    shifts = []
    for z in np.linspace(float(crop_ba["min_alt"]), float(crop_ba["max_alt"]), 3):
        alt = np.full(cols.size, z)
        lon, lat = ba.localization(cols, rows, alt)
        c_raw, r_raw = tif_rpc.projection(lon, lat, alt)
        shifts.append(np.c_[rows + origin[0] - np.asarray(r_raw), cols + origin[1] - np.asarray(c_raw)])
    shifts = np.vstack(shifts)
    mean = shifts.mean(axis=0)
    residual = float(np.abs(shifts - mean).max())
    if residual > BA_MAX_RESIDUAL_PX:
        sys.exit(f"{name}: the bundle adjustment is not a shift (residual {residual:.3f} px)")
    return float(mean[0]), float(mean[1])


def build_jsons(
    crops_dir: Path, tif_dir: Path, out_dir: Path, ba_dir: Path | None, ba_out_dir: Path | None, crop_img_dir: Path
) -> None:
    """Writes the per-image json files (RPC, size, altitude range) of a scene."""
    out_dir.mkdir(parents=True, exist_ok=True)
    names = sorted(p.name for p in crops_dir.glob("*.json"))
    if not names:
        sys.exit(f"no json in {crops_dir}")

    for name in names:
        with open(crops_dir / name) as f:
            crop = json.load(f)
        tif = tif_dir / crop["img"]
        if not tif.exists():
            sys.exit(f"{tif} is missing")
        with rasterio.open(tif) as src:
            height, width = int(src.height), int(src.width)
            tags = src.tags(ns="RPC")
        if not tags:
            sys.exit(f"{tif} has no RPC tags")
        tif_rpc = rpcm.RPCModel(tags, dict_format="geotiff")
        row0, col0 = crop_origin(tif_rpc, crop["rpc"])
        if row0 < 0 or col0 < 0 or row0 + crop["height"] > height or col0 + crop["width"] > width:
            sys.exit(f"{name}: the crop (row {row0}, col {col0}) does not fit in the {width} x {height} tif")

        out = {k: crop[k] for k in KEPT_KEYS}
        out["height"], out["width"] = height, width
        with open(out_dir / name, "w") as f:
            json.dump(out, f, indent=2)
        msg = f"{name}: {width} x {height}, crop at row {row0:.0f} col {col0:.0f}"

        if ba_dir is not None:
            with open(ba_dir / name) as f:
                crop_ba = json.load(f)
            crop_img = crop_img_dir / crop["img"]
            if not crop_img.exists():
                sys.exit(f"{crop_img} is missing: it is needed to place the bundle adjustment")
            origin = locate_crop(tif, crop_img, row0, col0)
            if abs(origin[0] - row0) > 0.5 or abs(origin[1] - col0) > 0.5:
                msg += (
                    f" (crop image found at row {origin[0]} col {origin[1]}: the raw crop RPC "
                    f"is off by {row0 - origin[0]:+.0f}, {col0 - origin[1]:+.0f} px)"
                )
            d_row, d_col = ba_shift(tif_rpc, crop_ba, origin, name)
            rpc = dict(crop["rpc"])
            rpc["row_offset"] = tif_rpc.row_offset + d_row
            rpc["col_offset"] = tif_rpc.col_offset + d_col
            with open(ba_out_dir / name, "w") as f:
                json.dump({**out, "rpc": rpc}, f, indent=2)
            msg += f", BA shift row {d_row:+.2f} col {d_col:+.2f} px"
        print(msg)

    dirs = [out_dir] + ([ba_out_dir] if ba_dir is not None else [])
    for d in dirs:
        for split in ("train.txt", "test.txt"):
            shutil.copy2(crops_dir / split, d / split)
        shutil.copy2(crops_dir / "test.txt", d / "val.txt")
        print(f"{len(names)} jsons + train.txt + test.txt + val.txt written to {d}")


def main() -> None:
    """Prepares the DFC2019 data."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path("data/satellite/dfc2019"))
    parser.add_argument("--scene", default="JAX_214")
    parser.add_argument("--copy", action="store_true", help="copy the tifs instead of symlinking them")
    args = parser.parse_args()

    root, scene = args.root, args.scene
    src_dir = root / "DFC2019" / "Track3-RGB" / scene
    crops_dir = root / "root_dir" / "crops_rpcs_raw" / scene
    for p in (src_dir, crops_dir):
        if not p.is_dir():
            sys.exit(f"{p} not found: extract the SatNeRF archive first (INSTALL.md section 7.1)")

    flat_dir = root / "Track3-RGB-1"
    link_images(src_dir, flat_dir, args.copy)
    print(f"{len(list(flat_dir.glob('*.tif')))} tifs in {flat_dir}")
    ba_dir = root / "root_dir" / "crops_rpcs_ba_v2" / scene
    ba_out_dir = root / "root_dir" / "full_rpcs_ba" / scene
    if ba_dir.is_dir():
        ba_out_dir.mkdir(parents=True, exist_ok=True)
    else:
        print(f"{ba_dir} not found: full_rpcs_ba is not built")
        ba_dir = ba_out_dir = None
    build_jsons(
        crops_dir,
        flat_dir,
        root / "root_dir" / "full_rpcs_raw" / scene,
        ba_dir,
        ba_out_dir,
        root / "DFC2019" / "Track3-RGB-crops" / scene,
    )


if __name__ == "__main__":
    main()
