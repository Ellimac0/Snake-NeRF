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

"""Virtual evaluation rays, in addition to the RPC rays of the evaluation image.

Modes (``eval_ray_modes`` of the model configuration, several at once):

* ``"rpc"``: rays of the evaluation image (GeoTIFFs in the image geometry), rendered by the model;
* ``"nadir"``: regular UTM grids, one vertical ray (0, 0, -1) per pixel, georeferenced GeoTIFFs
  (UTM CRS of the tiles). ``eval_nadir_resolution_m``: DSM grids, density only, only
  ``output_easts_norths_alts.tif`` (east, north, altitude) is written.
  ``eval_nadir_image_resolution_m``: grids rendered with colours. Band 3 is the altitude of the
  rendered surface, directly comparable to a LiDAR DSM without rasterizing a point cloud;
* ``"pinhole"``: virtual perspective camera looking at the centre of the tiles in memory, tilted
  by ``eval_pinhole_off_nadir_deg`` (0 = nadir) from the azimuth ``eval_pinhole_azimuth_deg``
  (position of the camera seen from the target, degrees from north, clockwise), at
  ``eval_pinhole_distance_m`` from the target.

Like the RPC rays, the virtual rays are only rendered inside the tiles in memory. A pinhole pixel is
kept only if its ray leaves the volume of the tiles in memory through the bottom (it reaches the
ground inside the window) and if its rendered point is inside the footprint: what a ray leaving
through a side face sees is outside the window, hence absent from the model.

Folders written under the evaluation folder::

    nadir_<res>m/output_<name>.tif, eval_windows.json (window of every tile, transform, CRS)
    pinhole/off<angle>_az<azimuth>/step<step>/output_<name>.tif, rgb.png, view.json
    pinhole/views.jsonl (one line per rendered view)

Conventions: normalized coordinates = (UTM - utm_center) / utm_range; unit directions in UTM
metres (like the RPC rays); z = altitude of the rays (dataparser altitude + geoid offset).
"""

from __future__ import annotations

import json
import math
import traceback
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Sequence, Tuple

import numpy as np
import torch

NODATA = -32768.0
GEOMETRY_OUTPUT = "easts_norths_alts"
"""Always written (band 3 is the DSM)."""
MAX_RAYS_PER_CALL = 2**22
"""Rays per call to the model (a 0.1 m grid is 25 M rays per tile)."""

_WARNED: set = set()


@contextmanager
def geometry_only(model: Any, enabled: bool = True):
    """Density-only rendering (no colour) of the model inside the block."""
    model._geometry_only = bool(enabled)
    try:
        yield model
    finally:
        model._geometry_only = False


def as_tuple(value: Any) -> Tuple[float, ...]:
    """Scalar or list -> tuple of floats."""
    if value is None:
        return ()
    if isinstance(value, (list, tuple)):
        return tuple(float(v) for v in value)
    return (float(value),)


# --------------------------------------------------------------------------- tile geometry


@dataclass
class Tile:
    """Footprint and vertical bounds of a tile."""

    tile_id: int
    x0: float
    """UTM footprint (m)."""
    y0: float
    x1: float
    y1: float
    z_lo: float
    """Normalized z of the bottom of the tile box."""
    z_hi: float
    """Normalized z of the top of the tile box."""
    ground_z: float
    """Normalized z of the ground (alt_min), used to aim the pinhole cameras."""
    roof_z: float
    """Normalized z of the highest roof (alt_max)."""


def to_vec3(t: Any) -> np.ndarray:
    """First 3-vector of a tensor or array, as float64 numpy."""
    return np.asarray(torch.as_tensor(t).detach().cpu().double().reshape(-1, 3)[0])


def tiles_from_metadata(
    meta: Dict[str, Any], center: np.ndarray, range_: np.ndarray, geoid_offset: float = 0.0
) -> Dict[int, Tile]:
    """UTM footprint and vertical bounds of every tile of the dataparser."""
    tiles = {}
    for key, t in meta["tiles"].items():
        nx0, ny0, nz0, nx1, ny1, nz1 = (float(v) for v in t["aabb_norm"])
        ground = (float(t["alt_min"]) + geoid_offset - center[2]) / range_[2]
        roof = (float(t["alt_max"]) + geoid_offset - center[2]) / range_[2]
        tiles[int(key)] = Tile(
            tile_id=int(key),
            x0=nx0 * range_[0] + center[0],
            y0=ny0 * range_[1] + center[1],
            x1=nx1 * range_[0] + center[0],
            y1=ny1 * range_[1] + center[1],
            z_lo=nz0,
            z_hi=nz1,
            ground_z=float(np.clip(ground, nz0, nz1)),
            roof_z=float(np.clip(roof, nz0, nz1)),
        )
    return tiles


def utm_zone(meta: Dict[str, Any]) -> Tuple[Optional[int], Optional[str]]:
    """UTM zone (number, letter) of the tiles."""
    for t in meta.get("tiles", {}).values():
        if "zone_number" in t:
            return int(t["zone_number"]), str(t.get("zone_letter", "N"))
    return None, None


def utm_epsg(meta: Dict[str, Any]) -> Optional[int]:
    """EPSG code of the UTM zone of the tiles, None if unknown."""
    number, letter = utm_zone(meta)
    if number is None:
        return None
    south = "C" <= str(letter).upper() <= "M"
    return (32700 if south else 32600) + number


def ray_template(camera: Any) -> Dict[str, torch.Tensor]:
    """Per-ray metadata shared by all the virtual rays (UTM normalization of the evaluation camera)."""
    return {
        "utm_center": torch.as_tensor(to_vec3(camera.utm_center)),
        "utm_range": torch.as_tensor(to_vec3(camera.utm_range)),
    }


# --------------------------------------------------------------------------- nadir


class NadirGrid:
    """Regular UTM grid that covers all the tiles (north up)."""

    def __init__(self, tiles: Dict[int, Tile], resolution: float):
        self.res = float(resolution)
        self.xmin = min(t.x0 for t in tiles.values())
        self.ymax = max(t.y1 for t in tiles.values())
        xmax = max(t.x1 for t in tiles.values())
        ymin = min(t.y0 for t in tiles.values())
        self.width = int(math.ceil((xmax - self.xmin) / self.res))
        self.height = int(math.ceil((self.ymax - ymin) / self.res))
        self.xs = self.xmin + (np.arange(self.width) + 0.5) * self.res
        self.ys = self.ymax - (np.arange(self.height) + 0.5) * self.res

    @property
    def transform(self) -> Tuple[float, ...]:
        """Affine transform (rasterio order)."""
        return (self.res, 0.0, self.xmin, 0.0, -self.res, self.ymax)

    def tile_window(self, tile: Tile) -> Optional[Tuple[int, int, int, int]]:
        """(col, row, w, h): pixels whose centre is inside the footprint of the tile."""
        cols = np.nonzero((self.xs >= tile.x0) & (self.xs < tile.x1))[0]
        rows = np.nonzero((self.ys >= tile.y0) & (self.ys < tile.y1))[0]
        if len(cols) == 0 or len(rows) == 0:
            return None
        return int(cols[0]), int(rows[0]), int(len(cols)), int(len(rows))

    def rays(self, window, center, range_, z_top: float, k: int = 1) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Vertical rays of the window (col, row, w, h).

        k > 1: k x k sub-rays per pixel at the centres of the sub-pixels; the (h k, w k) outputs are
        reduced with :func:`block_mean`.
        """
        c, r, w, h = window
        step = self.res / k
        xs = self.xmin + (c * k + np.arange(w * k) + 0.5) * step
        ys = self.ymax - (r * k + np.arange(h * k) + 0.5) * step
        x = (xs - center[0]) / range_[0]
        y = (ys - center[1]) / range_[1]
        yy, xx = np.meshgrid(y, x, indexing="ij")
        origins = np.stack([xx, yy, np.full_like(xx, z_top)], -1)
        directions = np.zeros_like(origins)
        directions[..., 2] = -1.0
        area = np.full(origins.shape[:2] + (1,), (step / range_[0]) ** 2)
        return torch.from_numpy(origins).float(), torch.from_numpy(directions).float(), torch.from_numpy(area).float()


def supersample_factor(res: float, step_m: Optional[float]) -> int:
    """Sub-rays per pixel side for a grid of pixel size res (m): round(res / step_m), at least 1."""
    if not step_m or step_m <= 0:
        return 1
    return max(1, int(round(float(res) / float(step_m))))


def block_mean(outputs: Dict[str, torch.Tensor], k: int) -> Dict[str, torch.Tensor]:
    """Reduces (h k, w k, C) outputs to (h, w, C): mean of every k x k block over its rendered sub-rays.

    A pixel without rendered sub-ray keeps accumulation = 0 (not written). The UTM surface is
    averaged in float64, the other outputs in their own type.
    """
    if k <= 1:
        return outputs
    acc = outputs["accumulation"][..., 0] if "accumulation" in outputs else outputs["rgb"].sum(-1)
    H, W = acc.shape[0] // k, acc.shape[1] // k
    valid = (acc > 0).double().reshape(H, k, W, k).permute(0, 2, 1, 3).reshape(H, W, k * k, 1)
    count = valid.sum(2)
    out = {}
    for name, val in outputs.items():
        if not isinstance(val, torch.Tensor) or val.dim() < 2 or val.shape[0] != H * k or val.shape[1] != W * k:
            out[name] = val
            continue
        v = val if val.dim() == 3 else val[..., None]
        C = v.shape[-1]
        blocks = v.double().reshape(H, k, W, k, C).permute(0, 2, 1, 3, 4).reshape(H, W, k * k, C)
        mean = (blocks * valid).sum(2) / count.clamp_min(1.0)
        mean = torch.where(count > 0, mean, torch.zeros_like(mean)).to(val.dtype)
        out[name] = mean if val.dim() == 3 else mean[..., 0]
    return out


# --------------------------------------------------------------------------- pinhole


def pinhole_view(
    tiles: Sequence[Tile],
    off_nadir_deg: float,
    azimuth_deg: float,
    distance_m: float,
    width_px: int,
    center: np.ndarray,
    range_: np.ndarray,
    margin: float = 1.05,
    max_height_px: int = 8192,
    gsd_m: Optional[float] = None,
    max_width_px: int = 8192,
) -> Dict[str, Any]:
    """Perspective camera that sees the whole footprint of the tiles (ground and roofs).

    gsd_m: ground pixel size at the target (m), it sets the focal length and the width follows the
    footprint. Otherwise the width is width_px. The image size is capped.
    """
    x0, y0 = min(t.x0 for t in tiles), min(t.y0 for t in tiles)
    x1, y1 = max(t.x1 for t in tiles), max(t.y1 for t in tiles)
    z_ground = float(np.median([t.ground_z for t in tiles])) * range_[2] + center[2]
    z_roof = max(t.z_hi for t in tiles) * range_[2] + center[2]
    target = np.array([(x0 + x1) / 2, (y0 + y1) / 2, z_ground])
    th, ph = math.radians(off_nadir_deg), math.radians(azimuth_deg)
    to_cam = np.array([math.sin(th) * math.sin(ph), math.sin(th) * math.cos(ph), math.cos(th)])
    cam = target + distance_m * to_cam
    fwd = -to_cam
    right = np.cross(fwd, [0.0, 0.0, 1.0])
    if np.linalg.norm(right) < 1e-6:  # Vertical view: north up.
        right = np.array([1.0, 0.0, 0.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    corners = np.array([[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (z_ground, z_roof)])
    v = corners - cam
    depth = v @ fwd
    if np.any(depth <= 0):
        raise ValueError(f"footprint behind the camera (distance {distance_m} m too small)")
    tx, ty = np.abs(v @ right / depth).max() * margin, np.abs(v @ up / depth).max() * margin
    if gsd_m:
        fx = distance_m / float(gsd_m)
        width = int(math.ceil(2 * tx * fx))
        if width > max_width_px:
            print(f"[virtual_cameras] pinhole gsd {gsd_m} m: {width} px wide, capped to {max_width_px}")
            width = max_width_px
            fx = (width / 2) / tx
    else:
        width = int(width_px)
        fx = (width / 2) / tx
    height = int(min(max_height_px, math.ceil(2 * ty * fx)))
    return {
        "off_nadir_deg": float(off_nadir_deg),
        "azimuth_deg": float(azimuth_deg),
        "distance_m": float(distance_m),
        "camera_utm": cam.tolist(),
        "target_utm": target.tolist(),
        "right": right.tolist(),
        "up": up.tolist(),
        "forward": fwd.tolist(),
        "fx": float(fx),
        "width": width,
        "height": height,
        "footprint_utm": [x0, y0, x1, y1],
        "tiles": [t.tile_id for t in tiles],
        "gsd_at_target_m": float(distance_m / fx),
        "gsd_requested_m": float(gsd_m) if gsd_m else None,
    }


def bottom_exit_mask(
    view: Dict[str, Any], origins: torch.Tensor, directions: torch.Tensor, center, range_, z_bottom: float
) -> np.ndarray:
    """Rays that leave the volume of the tiles in memory through its bottom (normalized z_bottom).

    The other rays leave through a side face: what they see is outside the window (ground beyond
    the grid, building of an absent tile) and their render is wrong (last opaque sample on the
    face). A band is lost on the side opposite to the camera, of width roof height x tan(off-nadir).
    """
    o = origins.double().numpy()
    d = directions.double().numpy()
    dz = np.where(np.abs(d[..., 2]) < 1e-9, -1e-9, d[..., 2])
    t = (z_bottom - o[..., 2]) / dz
    x = (o[..., 0] + t * d[..., 0]) * range_[0] + center[0]
    y = (o[..., 1] + t * d[..., 1]) * range_[1] + center[1]
    x0, y0, x1, y1 = view["footprint_utm"]
    return (t > 0) & (x > x0) & (x < x1) & (y > y0) & (y < y1)


def pinhole_rays(view: Dict[str, Any], center, range_) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(H, W, 3) origins and directions and (H, W, 1) pixel areas of a pinhole view."""
    w, h, fx = view["width"], view["height"], view["fx"]
    right, up, fwd = (np.asarray(view[k]) for k in ("right", "up", "forward"))
    u = ((np.arange(w) + 0.5) - w / 2) / fx
    v = ((np.arange(h) + 0.5) - h / 2) / fx
    vv, uu = np.meshgrid(v, u, indexing="ij")
    d = fwd[None, None] + uu[..., None] * right[None, None] - vv[..., None] * up[None, None]
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    o = (np.asarray(view["camera_utm"]) - center) / range_
    origins = np.broadcast_to(o, d.shape).copy()
    area = np.full((h, w, 1), (1.0 / fx) ** 2)
    return torch.from_numpy(origins).float(), torch.from_numpy(d).float(), torch.from_numpy(area).float()


# --------------------------------------------------------------------------- rendering and writing


def make_bundle(origins, directions, pixel_area, template: Dict[str, torch.Tensor]):
    """(H, W) RayBundle of virtual rays; the colour field uses the mean appearance embedding."""
    from nerfstudio.cameras.rays import RayBundle

    h, w = origins.shape[:2]

    def per_ray(t: torch.Tensor) -> torch.Tensor:
        """Repeats a per-scene vector for every ray."""
        t = t.reshape(-1).float()
        return t.view(1, 1, -1).expand(h, w, t.numel()).contiguous()

    return RayBundle(
        origins=origins.contiguous(),
        directions=directions.contiguous(),
        pixel_area=pixel_area.contiguous(),
        camera_indices=torch.zeros((h, w, 1), dtype=torch.long),
        metadata={"utm_center": per_ray(template["utm_center"]), "utm_range": per_ray(template["utm_range"])},
    )


def _valid_mask(outputs: Dict[str, torch.Tensor]) -> np.ndarray:
    """Pixels with a rendered sample."""
    if "accumulation" in outputs:
        return outputs["accumulation"][..., 0].cpu().numpy() > 0
    return outputs["rgb"].sum(-1).cpu().numpy() > 0


def _select(
    outputs: Dict[str, torch.Tensor], keep: Sequence[str], float64_geometry: bool = True
) -> Dict[str, np.ndarray]:
    """Outputs to write. easts_norths_alts is always written, in float64 when asked (in float32 a
    UTM northing, ~5.4e6 m, is quantised to 0.5 m)."""
    out = {}
    for name, val in outputs.items():
        if not isinstance(val, torch.Tensor):
            continue
        if keep and name not in keep and name != GEOMETRY_OUTPUT:
            continue
        arr = val.detach().cpu().numpy()
        if arr.ndim == 2:
            arr = arr[..., None]
        geo64 = name == GEOMETRY_OUTPUT and float64_geometry
        out[name] = arr.astype(np.float64 if geo64 else np.float32)
    return out


def write_georef(
    directory: Path,
    outputs: Dict[str, torch.Tensor],
    window,
    grid: NadirGrid,
    epsg: Optional[int],
    keep: Sequence[str] = (),
    float64_geometry: bool = True,
) -> None:
    """Writes a window of a nadir grid into its georeferenced GeoTIFFs (created on first write)."""
    import rasterio
    from affine import Affine
    from rasterio.windows import Window

    directory.mkdir(parents=True, exist_ok=True)
    mask = _valid_mask(outputs)
    c, r, w, h = window
    win = Window(c, r, w, h)
    for name, arr in _select(outputs, keep, float64_geometry).items():
        path = directory / f"output_{name}.tif"
        dtype = "float64" if arr.dtype == np.float64 else "float32"
        if not path.exists():
            profile = dict(
                driver="GTiff",
                width=grid.width,
                height=grid.height,
                count=arr.shape[-1],
                dtype=dtype,
                transform=Affine(*grid.transform),
                nodata=NODATA,
                tiled=True,
                blockxsize=256,
                blockysize=256,
                compress="deflate",
                sparse_ok=True,
                BIGTIFF="IF_SAFER",
            )
            if epsg:
                profile["crs"] = f"EPSG:{epsg}"
            with rasterio.open(path, "w", **profile):
                pass
        with rasterio.open(path, "r+") as dst:
            for b in range(arr.shape[-1]):
                old = dst.read(b + 1, window=win)
                dst.write(np.where(mask, arr[..., b], old).astype(dst.dtypes[b]), b + 1, window=win)


def footprint_mask(
    outputs: Dict[str, torch.Tensor], footprint: Sequence[float], eps: float = 0.01
) -> Optional[np.ndarray]:
    """Rendered points strictly inside the footprint of the tiles in memory.

    An oblique ray that leaves the window through a side face becomes opaque on that face: its point
    falls on the border of the footprint or beyond. The windows are squares of tiles, so the
    footprint is a rectangle.
    """
    if GEOMETRY_OUTPUT not in outputs:
        return None
    p = outputs[GEOMETRY_OUTPUT].detach().cpu().double().numpy()
    x0, y0, x1, y1 = footprint
    return (p[..., 0] > x0 + eps) & (p[..., 0] < x1 - eps) & (p[..., 1] > y0 + eps) & (p[..., 1] < y1 - eps)


def write_view(
    directory: Path,
    outputs: Dict[str, torch.Tensor],
    view: Dict[str, Any],
    keep: Sequence[str] = (),
    ray_mask: Optional[np.ndarray] = None,
    float64_geometry: bool = True,
) -> Dict[str, Any]:
    """Writes the GeoTIFFs, rgb.png and view.json of a pinhole view; returns the view record."""
    import rasterio

    directory.mkdir(parents=True, exist_ok=True)
    mask = _valid_mask(outputs)
    view = dict(view, rendered_fraction=float(mask.mean()))
    if ray_mask is not None:
        mask = mask & ray_mask
    inside = footprint_mask(outputs, view["footprint_utm"])
    if inside is not None:
        mask = mask & inside
    for name, arr in _select(outputs, keep, float64_geometry).items():
        arr = np.where(mask[..., None], arr, NODATA).astype(arr.dtype)
        with rasterio.open(
            directory / f"output_{name}.tif",
            "w",
            driver="GTiff",
            width=arr.shape[1],
            height=arr.shape[0],
            count=arr.shape[-1],
            dtype=str(arr.dtype),
            nodata=NODATA,
            compress="deflate",
        ) as dst:
            for b in range(arr.shape[-1]):
                dst.write(arr[..., b], b + 1)
    if "rgb" in outputs:
        from PIL import Image

        rgb = np.clip(outputs["rgb"].detach().cpu().numpy()[..., :3], 0, 1)
        rgb[~mask] = 0
        Image.fromarray((rgb * 255).astype(np.uint8)).save(directory / "rgb.png")
    view = dict(view, valid_fraction=float(mask.mean()))
    (directory / "view.json").write_text(json.dumps(view, indent=1))
    return view


def _warn(key: str, exc: BaseException) -> None:
    """Reports a failure (with its traceback the first time)."""
    if key not in _WARNED:
        _WARNED.add(key)
        print(f"[virtual_cameras] {key} failed, the run goes on\n{traceback.format_exc()}")
    else:
        print(f"[virtual_cameras] {key} failed ({exc!r})")


def _render_nadir(
    model: Any,
    tiles: Dict[int, Tile],
    window_tiles,
    center,
    range_,
    template,
    images_dir: Path,
    step: int,
    geo64: bool,
    keep: Sequence[str],
) -> None:
    """Nadir grids (DSM and images) over the tiles in memory."""
    from nerfstudio.utils import run_logs

    cfg = model.config
    dsm_res = as_tuple(cfg.eval_nadir_resolution_m)
    img_res = as_tuple(cfg.eval_nadir_image_resolution_m)
    epsg = utm_epsg(model.metadata)
    z_top = max(t.z_hi for t in tiles.values()) + 1e-3
    for res in sorted(set(dsm_res) | set(img_res), reverse=True):
        full = res in img_res  # Images: full render; otherwise density only.
        try:
            grid = NadirGrid(tiles, res)
            k = supersample_factor(res, cfg.eval_nadir_supersample_m)
            out_dir = images_dir / f"nadir_{res:g}m"
            written = {}
            for tile in window_tiles:
                win = grid.tile_window(tiles[tile])
                if win is None:
                    continue
                c, r0, w, h = win
                # Row bands: bounded memory on fine grids.
                rows = max(1, MAX_RAYS_PER_CALL // max(w * k * k, 1))
                for r in range(r0, r0 + h, rows):
                    sub = (c, r, w, min(rows, r0 + h - r))
                    o, d, area = grid.rays(sub, center, range_, z_top, k)
                    with geometry_only(model, enabled=not full):
                        outputs = model.get_outputs_for_camera_ray_bundle(make_bundle(o, d, area, template))
                    outputs = block_mean(outputs, k)
                    write_georef(out_dir, outputs, sub, grid, epsg, keep if full else (GEOMETRY_OUTPUT,), geo64)
                    del outputs
                written[tile] = win
            run_logs.update_eval_windows(
                out_dir,
                step,
                written,
                {
                    "mode": "nadir",
                    "resolution_m": res,
                    "images": full,
                    "supersample": k,
                    "value": "mean of k x k sub-rays" if k > 1 else "point at the pixel centre",
                    "grid_width": grid.width,
                    "grid_height": grid.height,
                    "transform": list(grid.transform),
                    "crs": f"EPSG:{epsg}" if epsg else None,
                    "dsm": "output_easts_norths_alts.tif, band 3",
                    "altitude": "datum of the dataparser altitudes (geoid offset removed)",
                },
            )
        except Exception as exc:  # noqa: BLE001  a failed evaluation must not stop the training
            _warn(f"nadir {res:g} m", exc)


def _render_pinhole(
    model: Any,
    tiles: Dict[int, Tile],
    window_tiles,
    center,
    range_,
    template,
    images_dir: Path,
    step: int,
    geo64: bool,
    keep: Sequence[str],
) -> None:
    """Pinhole views of the tiles in memory."""
    from nerfstudio.utils import run_logs

    cfg = model.config
    log = run_logs.JsonlLog(images_dir / "pinhole" / "views.jsonl")
    gsds = as_tuple(cfg.eval_pinhole_gsd_m) or (None,)
    for th in cfg.eval_pinhole_off_nadir_deg:
        for ph in cfg.eval_pinhole_azimuth_deg:
            for gsd in gsds:
                tag = f"pinhole off{th} az{ph}" + (f" gsd{gsd:g}" if gsd else "")
                try:
                    view = pinhole_view(
                        [tiles[t] for t in window_tiles],
                        float(th),
                        float(ph),
                        float(cfg.eval_pinhole_distance_m),
                        int(cfg.eval_pinhole_width_px),
                        center,
                        range_,
                        gsd_m=gsd,
                    )
                    o, d, area = pinhole_rays(view, center, range_)
                    z_bottom = min(tiles[t].z_lo for t in window_tiles)
                    ray_mask = bottom_exit_mask(view, o, d, center, range_, z_bottom)
                    outputs = model.get_outputs_for_camera_ray_bundle(make_bundle(o, d, area, template))
                    name = f"off{float(th):g}_az{float(ph):g}" + (f"_gsd{gsd:g}m" if gsd else "")
                    rel = Path("pinhole") / name / f"step{int(step):07d}"
                    view.update(step=int(step), dir=str(rel))
                    log.write(write_view(images_dir / rel, outputs, view, keep, ray_mask, geo64))
                except Exception as exc:  # noqa: BLE001
                    _warn(tag, exc)


@torch.no_grad()
def render_virtual(model: Any, camera: Any, images_dir: Path, step: int, modes: Iterable[str]) -> None:
    """Renders and writes the "nadir" and "pinhole" modes over the tiles in memory."""
    cfg = model.config
    modes = set(modes)
    center, range_ = to_vec3(camera.utm_center), to_vec3(camera.utm_range)
    template = ray_template(camera)
    tiles = tiles_from_metadata(model.metadata, center, range_, model.geoid_offset)
    window_tiles = [int(t) for t in model.active_tiles if int(t) in tiles]
    if not window_tiles:
        return
    keep = tuple(cfg.eval_virtual_outputs or ())
    images_dir = Path(images_dir)
    geo64 = bool(cfg.dsm_float64)
    if "nadir" in modes:
        _render_nadir(model, tiles, window_tiles, center, range_, template, images_dir, step, geo64, keep)
    if "pinhole" in modes:
        _render_pinhole(model, tiles, window_tiles, center, range_, template, images_dir, step, geo64, keep)
