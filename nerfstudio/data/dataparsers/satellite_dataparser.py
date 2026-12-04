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

"""Dataparser for satellite images with RPC cameras (DFC2019 layout).

Expected inputs:

* ``json_dir``: one json per view (``img``: image file name, ``min_alt`` / ``max_alt``: altitude
  range of the scene, optionally ``rpc``: bundle-adjusted RPC) and the split files
  ``train.txt``, ``val.txt``, ``test.txt`` listing json names;
* ``image_dir``: the full-size GeoTIFF images. Their RPC is used when the json has none.

The parser:

1. computes (once, cached in ``loc_dir/loc_name``) the normalization of the scene: center and
   half-range of the UTM points seen by the image corners;
2. splits the area of interest into a grid of tiles (:func:`nerfstudio.utils.sat_utils.generate_tiles`);
3. for every image, projects the tiles of the current window into the image to get the pixel
   window that sees each tile (``image_windows`` metadata).
"""

from __future__ import annotations

import glob
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Type

import numpy as np
import rasterio
import rpcm
import torch

from nerfstudio.cameras.cameras import SatelliteCameras
from nerfstudio.data.dataparsers.base_dataparser import DataParser, DataParserConfig, DataparserOutputs
from nerfstudio.data.scene_box import SceneBox
from nerfstudio.utils.rich_utils import CONSOLE
from nerfstudio.utils.sat_utils import (
    AOI,
    aoi_seen_by_all_images,
    generate_tiles,
    json_altitude_bounds,
    localize_rays_utm,
    read_dict_from_json,
    rpc_scaling_params,
    tile_corners,
    write_dict_to_json,
)

# The normalization uses max_alt * MAX_ALT_FACTOR as the top of the scene, which leaves room above
# the highest json altitude.
MAX_ALT_FACTOR = 1.5


@dataclass
class View:
    """One image: path, RPC model, size and altitude range."""

    image_path: str
    rpc: Any
    height: int
    width: int
    alt_min: float
    alt_max: float


@dataclass
class SatelliteDataParserConfig(DataParserConfig):
    """Satellite dataparser configuration."""

    _target: Type = field(default_factory=lambda: SatelliteDataParser)
    """Target class to instantiate."""
    json_dir: Path = Path("")
    """Folder of the view jsons and of the split files."""
    image_dir: Path = Path("")
    """Folder of the full-size GeoTIFF images."""
    loc_dir: Optional[Path] = None
    """Folder where the scene normalization is cached (default: json_dir)."""
    loc_name: str = "big_scene_utm.loc"
    """File name of the cached scene normalization. Delete it to force a new computation."""
    grid_size: Tuple[int, int] = (1, 1)
    """Number of tile rows and columns."""
    main_aoi: Optional[Tuple[Tuple[float, float], ...]] = None
    """(tl, dl, tr, dr) (lat, lon) corners of the area of interest. None: area seen by every image."""
    min_alt: Optional[float] = None
    """Lowest altitude of the scene (m). None: lowest min_alt of the jsons."""
    max_alt: Optional[float] = None
    """Highest altitude of the scene (m). None: highest max_alt of the jsons."""
    geoid_offset: float = 0.0
    """Offset (m) added to the json altitudes to express them in the vertical datum of the RPC."""
    eval_id: str = ""
    """Substring of the json name of the evaluation image. Empty: first image of the split file."""


class SatelliteDataParser(DataParser):
    """Satellite dataparser: tiles, scene normalization and per-image tile windows."""

    config: SatelliteDataParserConfig

    def __init__(self, config: SatelliteDataParserConfig):
        super().__init__(config=config)
        self.json_dir = Path(config.json_dir)
        self.image_dir = Path(config.image_dir)
        self.loc_dir = Path(config.loc_dir) if config.loc_dir is not None else self.json_dir

        self.alt_min, self.alt_max = self._scene_alt_bounds()
        self.main_aoi: AOI = (
            tuple(tuple(c) for c in config.main_aoi)
            if config.main_aoi is not None
            else aoi_seen_by_all_images(self.json_dir, self.image_dir)
        )

        loc_path = self.loc_dir / config.loc_name
        if not loc_path.exists():
            self._compute_scene_normalization(loc_path)
        loc = read_dict_from_json(loc_path)
        # float32, like the rays; the range is isotropic (largest half-range of the three axes)
        self.center = torch.tensor([float(loc["X_offset"]), float(loc["Y_offset"]), float(loc["Z_offset"])])
        scales = torch.tensor([float(loc["X_scale"]), float(loc["Y_scale"]), float(loc["Z_scale"])])
        self.range = torch.full((3,), scales.max().item())

        self.tiles = generate_tiles(
            aoi=self.main_aoi,
            grid_size=self._grid_size(config.grid_size),
            utm_center=self.center,
            utm_range=self.range,
            min_alt=self.alt_min,
            max_alt=self.alt_max,
        )

    # ------------------------------------------------------------------ inputs

    @staticmethod
    def _grid_size(grid_size: Sequence[int]) -> List[int]:
        """(rows, cols) of the tile grid."""
        rows_cols = [int(v) for v in grid_size]
        if len(rows_cols) != 2 or min(rows_cols) < 1:
            raise ValueError(f"grid_size must be [rows, cols] with rows, cols >= 1, got {grid_size}")
        return rows_cols

    def _scene_alt_bounds(self) -> Tuple[float, float]:
        """Altitude range of the scene: the config values, checked against the jsons."""
        json_lo, json_hi = json_altitude_bounds(self.json_dir)
        lo = json_lo if self.config.min_alt is None else float(self.config.min_alt)
        hi = json_hi if self.config.max_alt is None else float(self.config.max_alt)
        if lo > json_lo or hi < json_hi:
            CONSOLE.print(
                f"[yellow][sat] the altitude range {lo}..{hi} does not contain the json range "
                f"{json_lo}..{json_hi}[/yellow]"
            )
        return lo, hi

    def _all_json_files(self) -> List[str]:
        """Sorted json files of the scene (one per image)."""
        return sorted(glob.glob(os.path.join(self.json_dir, "*.json")))

    def _split_json_files(self, split: str) -> List[str]:
        """Jsons listed in ``{split}.txt``; with ``eval_id``, the evaluation image is removed from
        the training split and is the only image of the other splits."""
        split_file = self.json_dir / f"{split}.txt"
        names = [n for n in split_file.read_text().split("\n") if len(n) > 0]
        paths = [str(self.json_dir / n) for n in names]
        if self.config.eval_id:
            if split == "train":
                paths = [p for p in paths if self.config.eval_id not in p]
            else:
                paths = [p for p in paths if self.config.eval_id in p]
        if len(paths) == 0:
            raise RuntimeError(
                f"no view selected for split '{split}' in {split_file} (eval_id='{self.config.eval_id}')"
            )
        return paths

    def _load_view(self, json_path: str) -> View:
        """Reads a view: bundle-adjusted RPC of the json if present, raw GeoTIFF RPC otherwise."""
        d = read_dict_from_json(json_path)
        image_path = str(self.image_dir / d["img"])
        with rasterio.open(image_path) as src:
            height, width = int(src.meta["height"]), int(src.meta["width"])
            rpc = (
                rpcm.RPCModel(d["rpc"], dict_format="rpcm")
                if "rpc" in d
                else rpcm.RPCModel(src.tags(ns="RPC"), dict_format="geotiff")
            )
        return View(image_path, rpc, height, width, float(d["min_alt"]), float(d["max_alt"]))

    # ----------------------------------------------------------- normalization

    def _compute_scene_normalization(self, loc_path: Path) -> None:
        """Center and half-range of the UTM points seen by the corners and center of every image,
        localized between its lowest and highest altitudes."""
        CONSOLE.print(f"[sat] computing the scene normalization: {loc_path}")
        points = []
        geoid = self.config.geoid_offset
        for json_path in self._all_json_files():
            view = self._load_view(json_path)
            c1, r1 = max(view.width - 1, 0), max(view.height - 1, 0)
            cols = np.array([0, c1, 0, c1, c1 // 2])
            rows = np.array([0, r1, r1, 0, r1 // 2])
            near, far = localize_rays_utm(
                cols, rows, view.rpc, view.alt_min + geoid, view.alt_max * MAX_ALT_FACTOR + geoid
            )
            points += [near, far]
        points = np.concatenate(points, axis=0)
        loc = {}
        for axis, name in enumerate("XYZ"):
            loc[f"{name}_scale"], loc[f"{name}_offset"] = rpc_scaling_params(points[:, axis])
        os.makedirs(self.loc_dir, exist_ok=True)
        write_dict_to_json(loc, loc_path)
        CONSOLE.print(
            f"[sat] offset = {[loc[f'{n}_offset'] for n in 'XYZ']}, scale = {[loc[f'{n}_scale'] for n in 'XYZ']}"
        )

    # ------------------------------------------------------------ tile windows

    @staticmethod
    def pixel_window(aoi: AOI, rpc, z_min: float, z_max: float, height: int, width: int) -> Tuple[int, int, int, int]:
        """Image window (col, row, width, height) that sees an area between two altitudes.

        The four corners of the area are projected at both altitudes; the window is the bounding
        box of the projections, clipped to the image.
        """
        tl, dl, tr, dr = aoi
        proj = {}
        for z_name, z in (("min", z_min), ("max", z_max)):
            for name, corner in (("tl", tl), ("tr", tr), ("dr", dr), ("dl", dl)):
                proj[(z_name, name)] = rpc.projection(corner[1], corner[0], z)

        col_tl = int(min(proj[(z, c)][0] for z in ("min", "max") for c in ("tl", "dl")))
        row_tl = int(min(proj[(z, c)][1] for z in ("min", "max") for c in ("tl", "tr")))
        col_tr = int(max(proj[(z, c)][0] for z in ("min", "max") for c in ("tr", "dr")))
        row_dr = int(max(proj[(z, c)][1] for z in ("min", "max") for c in ("dl", "dr")))
        colsize, rowsize = col_tr - col_tl, row_dr - row_tl

        row_tl, col_tl = max(row_tl, 0), max(col_tl, 0)
        if row_tl + rowsize > height:
            rowsize += height - (row_tl + rowsize)
        if col_tl + colsize > width:
            colsize += width - (col_tl + colsize)
        if colsize <= 0 or rowsize <= 0:
            raise ValueError(
                f"empty pixel window (col {col_tl}, row {row_tl}, {colsize} x {rowsize}) in a {width} x {height} "
                f"image for altitudes {z_min}..{z_max}: the area does not project into the image. Check main_aoi "
                "and geoid_offset."
            )
        return col_tl, row_tl, colsize, rowsize

    def _image_windows(self, view: View, index: int, window_tiles: Sequence[int]) -> Dict[str, Any]:
        """Pixel window of every window tile in one image, and the altitude range of its rays."""
        geoid = self.config.geoid_offset
        windows = []
        for tile_id in window_tiles:
            tile = self.tiles[tile_id]
            corners = tile_corners(tile["aabb_utm"], tile["zone_number"], tile["zone_letter"])
            windows.append(
                self.pixel_window(
                    corners, view.rpc, view.alt_min + geoid, view.alt_max + geoid, view.height, view.width
                )
            )
        return {
            "image_index": index,
            "windows": windows,
            "alt_range": (int(math.floor(view.alt_min + geoid)), int(math.ceil(view.alt_max + geoid))),
            "height": view.height,
            "width": view.width,
        }

    # ------------------------------------------------------------------ output

    def get_dataparser_outputs(self, split: str = "train", window_tiles: Sequence[int] = (0,)) -> DataparserOutputs:
        """Cameras, image files and tile windows of a split.

        Args:
            split: "train", "val" or "test".
            window_tiles: tiles of the current window, whose pixel windows are computed.
        """
        image_filenames: List[str] = []
        image_windows: List[Dict[str, Any]] = []
        rpc_fields: Dict[str, List[Any]] = {
            name: []
            for name in (
                "row_num",
                "row_den",
                "col_num",
                "col_den",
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
        }
        heights, widths = [], []

        for index, json_path in enumerate(self._split_json_files(split)):
            view = self._load_view(json_path)
            image_filenames.append(view.image_path)
            image_windows.append(self._image_windows(view, index, window_tiles))
            for name in rpc_fields:
                rpc_fields[name].append(getattr(view.rpc, name))
            heights.append(view.height)
            widths.append(view.width)
            self._log_view(split, index, view, image_windows[-1])

        def coefficients(name):
            """(n, 20) float64 tensor of one RPC polynomial of every image."""
            return torch.tensor(np.array(rpc_fields[name], dtype=np.float64), dtype=torch.float64)

        def scalars(name):
            """(n, 1) float64 tensor of one RPC offset or scale of every image."""
            return torch.tensor(rpc_fields[name], dtype=torch.float64)[:, None]

        cameras = SatelliteCameras(
            rpc_coefrow_num=coefficients("row_num"),
            rpc_coefrow_den=coefficients("row_den"),
            rpc_coefcol_num=coefficients("col_num"),
            rpc_coefcol_den=coefficients("col_den"),
            row_offset=scalars("row_offset"),
            col_offset=scalars("col_offset"),
            lat_offset=scalars("lat_offset"),
            lon_offset=scalars("lon_offset"),
            alt_offset=scalars("alt_offset"),
            row_scale=scalars("row_scale"),
            col_scale=scalars("col_scale"),
            lat_scale=scalars("lat_scale"),
            lon_scale=scalars("lon_scale"),
            alt_scale=scalars("alt_scale"),
            width=torch.tensor(widths, dtype=torch.int32)[:, None],
            height=torch.tensor(heights, dtype=torch.int32)[:, None],
            utm_center=self.center,
            utm_range=self.range,
            metadata={"image_windows": image_windows},
        )
        return DataparserOutputs(
            image_filenames=image_filenames,
            cameras=cameras,
            scene_box=SceneBox(aabb=torch.tensor([[-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]], dtype=torch.float32)),
            metadata={
                "geoid_offset": float(self.config.geoid_offset),
                "utm_range": [float(v) for v in self.range.tolist()],
                "tiles": self.tiles,
                "image_windows": image_windows,
            },
        )

    @staticmethod
    def _log_view(split: str, index: int, view: View, image_window: Dict[str, Any]) -> None:
        """One line per image: size and extent of the tile windows."""
        windows = image_window["windows"]
        col_lo = min(c for c, _, _, _ in windows)
        row_lo = min(r for _, r, _, _ in windows)
        col_hi = max(c + w for c, _, w, _ in windows)
        row_hi = max(r + h for _, r, _, h in windows)
        alt_lo, alt_hi = image_window["alt_range"]
        CONSOLE.print(
            f"[sat] {split} #{index:02d} {os.path.basename(view.image_path)} | {view.width} x {view.height} | "
            f"{len(windows)} window(s) col {col_lo}..{col_hi} row {row_lo}..{row_hi} | alt {alt_lo}..{alt_hi}"
        )
