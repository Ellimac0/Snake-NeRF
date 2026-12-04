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

"""Geometry helpers for satellite images: RPC localization, UTM conversions, scene extent."""

from __future__ import annotations

import glob
import json
import os
from typing import Any, Dict, Sequence, Tuple

import numpy as np
import rasterio
import rpcm
import torch
import utm

from nerfstudio.utils.rich_utils import CONSOLE
from nerfstudio.utils.utm_conversion import from_latlon

# An area of interest is given by its four (lat, lon) corners: top-left, down-left, top-right,
# down-right (top = north, left = west).
LatLon = Tuple[float, float]
AOI = Tuple[LatLon, LatLon, LatLon, LatLon]


def read_dict_from_json(input_path) -> Dict[str, Any]:
    """Reads a JSON file."""
    with open(input_path) as f:
        return json.load(f)


def write_dict_to_json(d: Dict[str, Any], output_path) -> None:
    """Writes a JSON file."""
    with open(output_path, "w") as f:
        json.dump(d, f, indent=2)


def rpc_scaling_params(values) -> Tuple[float, float]:
    """Half-range and center of a set of float32 coordinates (as float64).

    The half-range is computed in float32 then halved in float64, and the center is
    min + half-range in float64.
    """
    vec = np.asarray(values, dtype=np.float32).ravel()
    scale = float(vec.max() - vec.min()) / 2
    offset = float(vec.min()) + scale
    return scale, offset


def localize_rays_utm(cols, rows, rpc, min_alt: float, max_alt: float) -> Tuple[np.ndarray, np.ndarray]:
    """Localizes image pixels at the highest and lowest altitudes, in UTM.

    Args:
        cols, rows: 1D image coordinates.
        rpc: rpcm model of the image.
        min_alt, max_alt: altitude range of the rays.

    Returns:
        (near, far) float32 (N, 3) points (east, north, altitude): near at max_alt, far at min_alt.
    """
    max_alts = float(max_alt) * np.ones(len(cols))
    min_alts = float(min_alt) * np.ones(len(cols))
    lons, lats = rpc.localization(cols, rows, max_alts)
    easts, norths, _, _ = from_latlon(lats, lons)
    near = np.vstack([easts, norths, max_alts]).T
    lons, lats = rpc.localization(cols, rows, min_alts)
    easts, norths, _, _ = from_latlon(lats, lons)
    far = np.vstack([easts, norths, min_alts]).T

    # The far point is recomputed from the unit direction and the distance, both in float32.
    d = far - near
    norm = np.linalg.norm(d, axis=1)[:, np.newaxis]
    rays = torch.from_numpy(np.hstack([near, d / norm, norm])).type(torch.FloatTensor)
    near_t, dirs, dist = rays[:, 0:3], rays[:, 3:6], rays[:, 6:7]
    return near_t.numpy(), (near_t + dist * dirs).numpy()


def tile_corners(aabb_utm: Sequence[float], zone_number: int, zone_letter: str) -> AOI:
    """(lat, lon) corners of a tile given by its UTM box (min_x, min_y, max_x, max_y)."""
    dl = utm.to_latlon(aabb_utm[0], aabb_utm[1], zone_number, zone_letter)
    tr = utm.to_latlon(aabb_utm[2], aabb_utm[3], zone_number, zone_letter)
    tl = (tr[0], dl[1])
    dr = (dl[0], tr[1])
    return tl, dl, tr, dr


def aoi_seen_by_all_images(json_dir, image_dir) -> AOI:
    """Area seen by every image: intersection of the footprints of the full images.

    The footprint of an image is the lat/lon box of its four corners localized at the lowest and
    highest altitudes of its json, using the raw RPC of the GeoTIFF.
    """
    json_paths = sorted(glob.glob(os.path.join(str(json_dir), "*.json")))
    if not json_paths:
        raise FileNotFoundError(f"no json in {json_dir}")

    lat_lo = lon_lo = -np.inf
    lat_hi = lon_hi = np.inf
    for json_path in json_paths:
        d = read_dict_from_json(json_path)
        with rasterio.open(os.path.join(str(image_dir), d["img"])) as src:
            height, width = int(src.height), int(src.width)
            rpc = rpcm.RPCModel(src.tags(ns="RPC"), dict_format="geotiff")
        lats, lons = [], []
        for col, row in ((0, 0), (width - 1, 0), (0, height - 1), (width - 1, height - 1)):
            for z in (float(d["min_alt"]), float(d["max_alt"])):
                lon, lat = rpc.localization(col, row, z)
                lats.append(float(lat))
                lons.append(float(lon))
        lat_lo, lat_hi = max(lat_lo, min(lats)), min(lat_hi, max(lats))
        lon_lo, lon_hi = max(lon_lo, min(lons)), min(lon_hi, max(lons))

    if lat_lo >= lat_hi or lon_lo >= lon_hi:
        raise ValueError(f"the images have no common footprint: lat [{lat_lo}, {lat_hi}] lon [{lon_lo}, {lon_hi}]")
    CONSOLE.print(
        f"[sat] area seen by the {len(json_paths)} images: lat {lat_lo:.5f}..{lat_hi:.5f} "
        f"lon {lon_lo:.5f}..{lon_hi:.5f}"
    )
    return (lat_hi, lon_lo), (lat_lo, lon_lo), (lat_hi, lon_hi), (lat_lo, lon_hi)


def json_altitude_bounds(json_dir) -> Tuple[float, float]:
    """Lowest min_alt and highest max_alt of the jsons of a folder."""
    mins, maxs = [], []
    for json_path in sorted(glob.glob(os.path.join(str(json_dir), "*.json"))):
        d = read_dict_from_json(json_path)
        if "min_alt" in d:
            mins.append(float(d["min_alt"]))
            maxs.append(float(d["max_alt"]))
    if not mins:
        raise ValueError(f"no min_alt / max_alt in the jsons of {json_dir}")
    return min(mins), max(maxs)


def generate_tiles(
    aoi: AOI,
    grid_size: Sequence[int],
    utm_center: torch.Tensor,
    utm_range: torch.Tensor,
    min_alt: float,
    max_alt: float,
) -> Dict[int, Dict[str, Any]]:
    """Splits the area of interest into a grid of tiles.

    Tiles are numbered column by column (west to east), and from south to north inside a column:
    ``tile_id = east_index * rows + north_index``. Every tile spans the altitude range
    [min_alt, max_alt] of the scene.

    Args:
        aoi: (tl, dl, tr, dr) corners of the area.
        grid_size: [rows, cols].
        utm_center, utm_range: float32 scene normalization.
        min_alt, max_alt: altitude range of the scene.

    Returns:
        tile_id -> {"aabb_utm": (min_x, min_y, max_x, max_y), "aabb_norm": normalized
        (min_x, min_y, min_z, max_x, max_y, max_z), "alt_min", "alt_max", "zone_number", "zone_letter"}.
    """
    _, dl, tr, _ = aoi
    x1, y1, zone_number, zone_letter = utm.from_latlon(dl[0], dl[1])
    x2, y2, zone_number, zone_letter = utm.from_latlon(tr[0], tr[1])
    n_rows, n_cols = int(grid_size[0]), int(grid_size[1])
    cell_width = (x2 - x1) / n_cols
    cell_height = (y2 - y1) / n_rows

    def norm(value, axis):
        """Normalized coordinate along an axis (float32 arithmetic, like the rays)."""
        return float((value - utm_center[axis]) / utm_range[axis])

    tiles: Dict[int, Dict[str, Any]] = {}
    tile_id = 0
    for i in range(n_cols):
        for j in range(n_rows):
            min_x, max_x = x1 + i * cell_width, x1 + (i + 1) * cell_width
            min_y, max_y = y1 + j * cell_height, y1 + (j + 1) * cell_height
            tiles[tile_id] = {
                "aabb_utm": (min_x, min_y, max_x, max_y),
                "aabb_norm": (
                    norm(min_x, 0),
                    norm(min_y, 1),
                    norm(min_alt, 2),
                    norm(max_x, 0),
                    norm(max_y, 1),
                    norm(max_alt, 2),
                ),
                "alt_min": min_alt,
                "alt_max": max_alt,
                "zone_number": zone_number,
                "zone_letter": zone_letter,
            }
            tile_id += 1
    return tiles
