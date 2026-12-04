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

"""Snake-NeRF model: a grid of tile radiance fields trained through a sliding window.

The scene is split into a grid of tiles. Each tile has its own density field (a hash grid and a
small MLP, see :class:`~nerfstudio.fields.tile_field.TileField`), its own occupancy grid and its
own sampler; one color field (:class:`~nerfstudio.fields.color_field.ColorField`) is shared by all
the tiles. Only the tiles of the current window are in memory.

Rendering a ray:

1. the ray is intersected with the box of every tile of the window. A ray that also crosses a
   neighbouring tile absent from memory is discarded for the tile, since part of what it sees is
   not modelled;
2. every tile samples its own segment of the ray and evaluates its field on it;
3. the segments are sorted by entry distance (``nerfacc.get_sample_seg_order``) and the samples
   are merged ray by ray (:mod:`nerfstudio.model_components.tile_gather`);
4. one standard volume rendering is done over the merged samples.
"""

from __future__ import annotations

import gc
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Literal, NamedTuple, Optional, Tuple, Type, Union

import nerfacc
import numpy as np
import rasterio
import torch
from rasterio.windows import Window
from torch.nn import Parameter
from torchmetrics.image import PeakSignalNoiseRatio

from nerfstudio.cameras.rays import RayBundle
from nerfstudio.data.scene_box import SceneBox
from nerfstudio.engine.callbacks import TrainingCallback, TrainingCallbackAttributes, TrainingCallbackLocation
from nerfstudio.field_components.field_heads import FieldHeadNames
from nerfstudio.fields.color_field import ColorField
from nerfstudio.fields.tile_field import TileField
from nerfstudio.model_components.losses import MSELoss, packed_distortion_loss, padded_distortion_loss
from nerfstudio.model_components.ray_samplers import UniformSampler, VolumetricSampler
from nerfstudio.model_components.renderers import AccumulationRenderer, DepthRenderer, RGBRenderer
from nerfstudio.model_components.scene_colliders import AABBBoxCollider
from nerfstudio.model_components.tile_gather import gather_tile_samples, tile_samples_record
from nerfstudio.models.base_model import Model, ModelConfig
from nerfstudio.utils import colormaps, profiling, run_logs, virtual_cameras

# Ray metadata kept during rendering (non-tensor entries cannot be indexed ray by ray).
_KEPT_METADATA = ("utm_center", "utm_range")
# No-data value of the evaluation GeoTIFFs.
NODATA = -32768.0


@dataclass
class SnakeNeRFModelConfig(ModelConfig):
    """Configuration of the Snake-NeRF model."""

    _target: Type = field(default_factory=lambda: SnakeNeRFModel)
    """Target class to instantiate."""
    eval_num_rays_per_chunk: int = 2**14
    """Number of rays rendered per forward pass at evaluation."""

    # Tile density field.
    num_layers: int = 2
    """Hidden layers of the density MLP."""
    hidden_dim: int = 64
    """Width of the density MLP."""
    geo_feat_dim: int = 15
    """Size of the geometric feature passed from the tile fields to the color field."""
    num_levels: int = 8
    """Hash-grid levels."""
    base_res: int = 16
    """Resolution of the coarsest hash-grid level."""
    max_res: int = 2**14
    """Resolution of the finest hash-grid level."""
    log2_hashmap_size: int = 20
    """log2 of the size of each hash table."""
    features_per_level: int = 2
    """Features per hash-grid level."""

    # Shared color field.
    num_layers_color: int = 3
    """Hidden layers of the colour MLP."""
    hidden_dim_color: int = 64
    """Width of the colour MLP."""
    appearance_embedding_dim: int = 32
    """Size of the per-image appearance embedding."""
    use_average_appearance_embedding: bool = True
    """At evaluation, use the mean appearance embedding (True) or zeros (False)."""
    implementation: Literal["tcnn", "torch"] = "tcnn"
    """Implementation of the hash grids and MLPs."""

    # Sampling.
    grid_resolution: Union[int, List[int]] = field(default_factory=lambda: [32, 32, 32])
    """Resolution of the occupancy grid of each tile."""
    grid_levels: int = 1
    """Levels of the occupancy grids."""
    alpha_thre: float = 0.01
    """Opacity under which samples are skipped by the occupancy sampler during training."""
    cone_angle: float = 0.0
    """Growth of the marching step with distance (0: constant step, rays are nearly parallel)."""
    render_step_size: Optional[float] = None
    """Marching step in normalized coordinates. None: tile diagonal / 1000."""
    render_step_size_meters: Optional[float] = None
    """Marching step in metres (converted with the UTM range). Takes precedence over render_step_size."""
    near_plane: float = 0.0
    """Distance along the ray where sampling starts."""
    occupancy_warmup_steps: float = 0.0
    """Active steps of a tile during which its rays are sampled uniformly, before the occupancy
    grid of the tile is used."""
    warmup_num_samples: int = 64
    """Number of uniform samples per tile segment during the warm-up."""
    train_stratified: bool = False
    """Shifts the first sample of each ray by a random fraction of the step, drawn once per ray
    and shared by all the tiles it crosses. Without it, the samples of a view always fall on the
    same altitude layers."""
    discard_rays_leaving_grid: bool = False
    """Discards the rays that enter or leave the grid through an outer side face: part of their
    path is outside the modelled volume."""
    background_color: Literal["random", "black", "white"] = "random"
    """Background blended behind the rendered colour."""

    # Distortion loss.
    lambda_distortion_loss: float = 1.0
    """Weight of the distortion loss."""
    distortion_start_steps: float = 0.0
    """Active steps of the window tiles before the distortion loss is applied."""
    distortion_ramp_rate: float = 6e-4
    """The distortion weight is multiplied by 1 - exp(-rate * age) (age: active steps)."""
    distortion_ramp_age: Literal["mean", "youngest"] = "mean"
    """Age that drives the distortion ramp: mean age of the window tiles, or age of the youngest
    one (the ramp then restarts each time a new tile enters the window)."""
    distortion_impl: Literal["padded", "packed"] = "padded"
    """Distortion loss implementation, see :mod:`nerfstudio.model_components.losses`."""

    # Evaluation.
    profile_timing: bool = False
    """Measures the time and memory of each rendering phase (see ``TrainerConfig.profile_timing``)."""
    dsm_float64: bool = True
    """Computes and writes the UTM surface points in float64 (in float32 a UTM northing is
    quantised to 0.5 m)."""
    eval_ray_modes: Tuple[str, ...] = ("rpc",)
    """Rays of the evaluation image, one or more of "rpc" (rays of the evaluation image), "nadir"
    (vertical rays on a UTM grid) and "pinhole" (virtual perspective camera), see
    :mod:`nerfstudio.utils.virtual_cameras`."""
    eval_nadir_resolution_m: Tuple[float, ...] = (0.5,)
    """Pixel sizes (m) of the nadir DSM grids (density only)."""
    eval_nadir_supersample_m: Optional[float] = None
    """Sub-ray spacing (m) of the nadir grids: each pixel is the mean of round(res / spacing)^2 rays.
    None: one ray at the pixel centre."""
    eval_nadir_image_resolution_m: Tuple[float, ...] = ()
    """Pixel sizes (m) of the nadir grids rendered with images (full render)."""
    eval_pinhole_off_nadir_deg: Tuple[float, ...] = (30.0, 45.0)
    """Off-nadir angles of the pinhole cameras."""
    eval_pinhole_azimuth_deg: Tuple[float, ...] = (0.0,)
    """Azimuth of the pinhole cameras seen from the target, degrees from north, clockwise."""
    eval_pinhole_distance_m: float = 1500.0
    """Camera to target distance (m)."""
    eval_pinhole_width_px: int = 1024
    """Pinhole image width when no ground pixel size is given."""
    eval_pinhole_gsd_m: Tuple[float, ...] = ()
    """Ground pixel sizes (m) at the target of the pinhole views, one set of views each."""
    eval_virtual_outputs: Tuple[str, ...] = ()
    """Outputs written by the pinhole and nadir image grids; empty: all of them."""


class _TileMasks(NamedTuple):
    """Intersections of a batch of rays with the tiles of the window."""

    valid: Dict[int, torch.Tensor]
    """tile -> (N,) rays processed by the tile."""
    nears: Dict[int, torch.Tensor]
    """tile -> (N, 1) entry distance."""
    fars: Dict[int, torch.Tensor]
    """tile -> (N, 1) exit distance."""
    any_valid: torch.Tensor
    """(N,) rays processed by at least one tile."""
    ray_tile: torch.Tensor
    """(N, n_tiles) int32 tile id where the ray is processed, -1 elsewhere."""


def tile_module_names(tile: int) -> List[str]:
    """Names of the sub-modules owned by a tile (field, occupancy grid, sampler)."""
    return [f"tile_field_{tile}", f"occupancy_grid_{tile}", f"sampler_{tile}"]


def tile_param_group(tile: int) -> str:
    """Name of the optimizer parameter group of a tile."""
    return f"tile_{tile}"


class SnakeNeRFModel(Model):
    """Tile radiance fields rendered together through a sliding window.

    Keyword arguments (given by the pipeline):
        active_tiles: tiles of the current window.
        tile_neighbors: tile -> ids of its 8-neighbourhood in the grid.
    """

    config: SnakeNeRFModelConfig

    # ------------------------------------------------------------------ setup

    def populate_modules(self):
        """Creates the color field, the renderers and the fields of the window tiles."""
        cfg = self.config
        self.active_tiles: List[int] = list(self.kwargs.get("active_tiles") or [])
        self.tile_neighbors: Dict[int, List[int]] = self.kwargs.get("tile_neighbors") or {}
        self.trained_tiles: List[int] = []
        # Steps since the start of the current window, and active steps of every tile (saved and
        # reloaded with the tile, they drive the warm-ups and the distortion ramp).
        self.counter = 0
        self.tile_steps: Dict[int, int] = {}

        self.geoid_offset = float(self.metadata.get("geoid_offset", 0.0))
        utm_range = self.metadata.get("utm_range")
        self.utm_range_xy = float(utm_range[0]) if utm_range is not None else None

        # Normalized vertical bounds of the tiles, filled lazily once the normalization is known.
        self._utm_z: Optional[Tuple[float, float]] = None
        self._ceiling_z: Dict[int, float] = {}
        self._floor_z: Dict[int, float] = {}
        # Density-only rendering, set by nerfstudio.utils.virtual_cameras.geometry_only.
        self._geometry_only = False

        # xy extent of the whole grid, with a tolerance of 0.2 % of the smallest tile side: the
        # collider adds 1e-6 to the directions, so side-face intersections are not exact.
        self.grid_xy_bounds: Optional[Tuple[float, float, float, float, float]] = None
        tiles = self.metadata.get("tiles")
        if tiles:
            boxes = [[float(v) for v in t["aabb_norm"]] for t in tiles.values()]
            eps = 2e-3 * min(min(b[3] - b[0] for b in boxes), min(b[4] - b[1] for b in boxes))  # noqa: PLW3301
            self.grid_xy_bounds = (
                min(b[0] for b in boxes),
                min(b[1] for b in boxes),
                max(b[3] for b in boxes),
                max(b[4] for b in boxes),
                eps,
            )

        self.colliders: Dict[int, AABBBoxCollider] = {}
        self.scene_boxes: Dict[int, SceneBox] = {}
        self.tile_fields: Dict[int, TileField] = {}
        self.scene_aabbs: Dict[int, Parameter] = {}
        self.occupancy_grids: Dict[int, nerfacc.OccGridEstimator] = {}
        self.samplers: Dict[int, VolumetricSampler] = {}
        self.render_step_sizes: Dict[int, float] = {}
        self.instantiate_tiles(self.active_tiles)

        self.color_field = ColorField(
            num_images=self.num_train_data,
            geo_feat_dim=cfg.geo_feat_dim,
            num_layers_color=cfg.num_layers_color,
            hidden_dim_color=cfg.hidden_dim_color,
            appearance_embedding_dim=cfg.appearance_embedding_dim,
            use_average_appearance_embedding=cfg.use_average_appearance_embedding,
            implementation=cfg.implementation,
        )

        # Uniform sampler used while the occupancy grid of a tile warms up. Not stratified, so that
        # consecutive tile segments stay continuous.
        self.warmup_sampler = UniformSampler(num_samples=cfg.warmup_num_samples)

        self.renderer_rgb = RGBRenderer(background_color=cfg.background_color)
        self.renderer_accumulation = AccumulationRenderer()
        self.renderer_depth = DepthRenderer(method="expected")

        self.rgb_loss = MSELoss()
        self.psnr = PeakSignalNoiseRatio(data_range=1.0)

    def _scene_box(self, tile: int) -> SceneBox:
        """Box of a tile in normalized coordinates (cached)."""
        if tile not in self.scene_boxes:
            min_x, min_y, min_z, max_x, max_y, max_z = self.metadata["tiles"][tile]["aabb_norm"]
            aabb = torch.tensor([[min_x, min_y, min_z], [max_x, max_y, max_z]], dtype=torch.float32)
            self.scene_boxes[tile] = SceneBox(aabb)
        return self.scene_boxes[tile]

    def _ensure_collider(self, tile: int) -> None:
        """Ray / box intersection module of a tile (no parameters, kept for the whole run)."""
        if tile not in self.colliders:
            self.colliders[tile] = AABBBoxCollider(scene_box=self._scene_box(tile), near_plane=0.0)
            self.add_module(f"collider_{tile}", self.colliders[tile])

    def _build_tile(self, tile: int) -> None:
        """Creates the field, the occupancy grid and the sampler of a tile."""
        cfg = self.config
        aabb = self._scene_box(tile).aabb
        field_names = tile_module_names(tile)

        tile_field = TileField(
            aabb=aabb,
            num_layers=cfg.num_layers,
            hidden_dim=cfg.hidden_dim,
            geo_feat_dim=cfg.geo_feat_dim,
            features_per_level=cfg.features_per_level,
            num_levels=cfg.num_levels,
            base_res=cfg.base_res,
            max_res=cfg.max_res,
            log2_hashmap_size=cfg.log2_hashmap_size,
            implementation=cfg.implementation,
        )
        self.tile_fields[tile] = tile_field
        self.add_module(field_names[0], tile_field)

        self.scene_aabbs[tile] = Parameter(aabb.flatten(), requires_grad=False)
        grid = nerfacc.OccGridEstimator(
            roi_aabb=self.scene_aabbs[tile], resolution=cfg.grid_resolution, levels=cfg.grid_levels
        )
        self.occupancy_grids[tile] = grid
        self.add_module(field_names[1], grid)

        sampler = VolumetricSampler(occupancy_grid=grid, density_fn=tile_field.density_fn)
        self.samplers[tile] = sampler
        self.add_module(field_names[2], sampler)

    def instantiate_tiles(self, tiles: List[int]) -> None:
        """Creates freshly initialized tiles (weights are loaded afterwards if they exist).

        The colliders of the window tiles and of their neighbours are created too: a ray that
        touches a neighbour absent from memory must be detected.
        """
        cfg = self.config
        for window_tile in self.active_tiles:
            neighbors = self.tile_neighbors.get(window_tile, [])
            for tile in neighbors if len(neighbors) > 0 else [window_tile]:
                self._ensure_collider(tile)

        for tile in tiles:
            self._build_tile(tile)
            self.tile_steps.setdefault(tile, 0)
            aabb = self.scene_aabbs[tile]
            # Marching step: metres (converted with the UTM range) > normalized > tile diagonal / 1000.
            if cfg.render_step_size_meters is not None and self.utm_range_xy:
                step = float(cfg.render_step_size_meters) / self.utm_range_xy
            elif cfg.render_step_size is not None:
                step = float(cfg.render_step_size)
            else:
                step = ((aabb[3:] - aabb[:3]) ** 2).sum().sqrt().item() / 1000
            self.render_step_sizes[tile] = step

    def remove_tiles(self, tiles: List[int]) -> None:
        """Deletes the modules of the given tiles and releases their GPU memory.

        tiny-cuda-nn keeps internal C++ references to its parameters: emptying the storage of
        every parameter is required for the memory to be actually released.
        """
        for tile in tiles:
            for name in tile_module_names(tile):
                module = self._modules.pop(name, None)
                if module is None:
                    continue
                for sub in module.modules():
                    for attr in ("native_tcnn_module", "tcnn_module"):
                        if hasattr(sub, attr):
                            setattr(sub, attr, None)
                    for pname, param in list(sub._parameters.items()):
                        if isinstance(param, torch.Tensor):
                            param.data = torch.zeros(0, device=param.device)
                        sub._parameters[pname] = None
                    for bname in list(sub._buffers.keys()):
                        sub._buffers[bname] = None
            for registry in (
                self.tile_fields,
                self.scene_aabbs,
                self.occupancy_grids,
                self.samplers,
                self.render_step_sizes,
            ):
                registry.pop(tile, None)
        gc.collect()
        torch.cuda.empty_cache()

    @torch.no_grad()
    def set_active_tiles(self, tiles: List[int]) -> None:
        """Sets the tiles of the current window."""
        self.active_tiles = list(tiles)

    @torch.no_grad()
    def mark_tiles_trained(self, tiles: List[int]) -> None:
        """Records tiles whose training has started (they have a checkpoint once they leave memory)."""
        for tile in tiles:
            if tile not in self.trained_tiles:
                self.trained_tiles.append(tile)

    # -------------------------------------------------------------- optimizer

    def _update_occupancy_grid(self, tile: int, step: int):
        """Updates the occupancy grid of a tile.

        Indexed on the active steps of the tile: nerfacc samples every cell only during its first
        256 steps, a tile created later in the run would otherwise start from an empty grid.
        """
        tile_field = self.tile_fields[tile]
        render_step_size = self.render_step_sizes[tile]
        self.occupancy_grids[tile].update_every_n_steps(
            step=self.tile_steps.get(tile, 0),
            occ_eval_fn=lambda x: tile_field.density_fn(x) * render_step_size,
        )

    def get_training_callbacks(
        self, training_callback_attributes: TrainingCallbackAttributes
    ) -> List[TrainingCallback]:
        """Occupancy grid updates of the window tiles, before every training iteration."""
        return [
            TrainingCallback(
                where_to_run=[TrainingCallbackLocation.BEFORE_TRAIN_ITERATION],
                update_every_num_iters=1,
                func=self._update_occupancy_grid,
                args=[tile],
            )
            for tile in self.active_tiles
        ]

    def get_param_groups(self) -> Dict[str, List[Parameter]]:
        """One parameter group per window tile, plus the shared color field."""
        groups = {tile_param_group(tile): list(self.tile_fields[tile].parameters()) for tile in self.active_tiles}
        groups["color_field"] = list(self.color_field.parameters())
        return groups

    # --------------------------------------------------------- tile geometry

    def _tile_ceiling_z(self, tile: int) -> float:
        """Normalized z of the top of a tile: ceil(alt_max + geoid offset).

        Training rays start at the highest altitude of their window, so nothing above this level
        is ever supervised: samples are only drawn below it.
        """
        if tile not in self._ceiling_z:
            center_z, range_z = self._utm_z
            top = math.ceil(float(self.metadata["tiles"][tile]["alt_max"]) + self.geoid_offset - 1e-9)
            self._ceiling_z[tile] = (top - center_z) / range_z
        return self._ceiling_z[tile]

    def _tile_floor_z(self, tile: int) -> float:
        """Normalized z of the ground of a tile: floor(alt_min + geoid offset).

        The bottom of the tile box is computed without the geoid offset; without this bound the
        surface could be placed below the lowest altitude of the tile.
        """
        if tile not in self._floor_z:
            center_z, range_z = self._utm_z
            floor = math.floor(float(self.metadata["tiles"][tile]["alt_min"]) + self.geoid_offset + 1e-9)
            self._floor_z[tile] = (floor - center_z) / range_z
        return self._floor_z[tile]

    @staticmethod
    def _clip_segment(ray_bundle: RayBundle, z_bound: float, nears, fars, mask, keep_below: bool):
        """Restricts the segments of the rays to the part below (or above) a horizontal plane.

        Args:
            z_bound: normalized altitude of the plane.
            nears, fars: (N, 1) current segment bounds.
            mask: (N,) rays processed by the tile.
            keep_below: keep the part below the plane (ceiling) or above it (floor).

        Returns:
            Updated (nears, fars, mask); a ray left without any segment is invalidated.
        """
        oz = ray_bundle.origins[..., 2].reshape(-1, 1)
        dz = ray_bundle.directions[..., 2].reshape(-1, 1)
        down, up = dz < -1e-12, dz > 1e-12
        t_plane = (z_bound - oz) / torch.where(down | up, dz, torch.ones_like(dz))
        if keep_below:
            near = torch.where(down, torch.maximum(nears, t_plane), nears)
            far = torch.where(up, torch.minimum(fars, t_plane), fars)
            outside = ~(down | up) & (oz > z_bound)
        else:
            far = torch.where(down, torch.minimum(fars, t_plane), fars)
            near = torch.where(up, torch.maximum(nears, t_plane), nears)
            outside = ~(down | up) & (oz < z_bound)
        keep = mask & (near < far).reshape(-1) & ~outside.reshape(-1)
        return torch.minimum(near, far), far, keep

    def _compute_tile_masks(self, ray_bundle: RayBundle, tiles: List[int]) -> _TileMasks:
        """Intersects the rays with every tile of the window.

        Each collider is evaluated once per batch. A ray that also crosses a neighbouring tile
        absent from memory is discarded for the current tile.
        """
        in_memory = set(tiles)
        cache: Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

        def hit(tile: int):
            """Ray-box intersection of a tile, clipped at its floor (computed once per tile)."""
            if tile not in cache:
                nears, fars = self.colliders[tile](ray_bundle)
                # nears == fars - 1e-6: the ray misses the box (the collider sets fars = max(fars, nears + 1e-6)).
                mask = torch.ne(nears.reshape(-1), fars.reshape(-1) - 1e-6)
                # Nothing below the ground of the tile.
                cache[tile] = self._clip_segment(
                    ray_bundle,
                    self._tile_floor_z(tile),
                    nears.reshape(-1, 1),
                    fars.reshape(-1, 1),
                    mask,
                    keep_below=False,
                )
            return cache[tile]

        valid, nears_d, fars_d = {}, {}, {}
        for tile in tiles:
            nears, fars, mask = hit(tile)
            missing = [n for n in self.tile_neighbors[tile] if n not in in_memory]
            if missing:
                mask = mask & ~torch.stack([hit(n)[2] for n in missing]).any(dim=0)
            valid[tile] = mask
            nears_d[tile] = nears.reshape(-1, 1)
            fars_d[tile] = fars.reshape(-1, 1)

        if self.config.discard_rays_leaving_grid and self.grid_xy_bounds is not None:
            keep = self._rays_inside_grid(ray_bundle, valid, nears_d, fars_d, tiles)
            for tile in tiles:
                valid[tile] = valid[tile] & keep

        # Nothing above the top of the tile (applied after the grid border test, which is defined
        # on the whole tile box).
        for tile in tiles:
            nears_d[tile], fars_d[tile], valid[tile] = self._clip_segment(
                ray_bundle, self._tile_ceiling_z(tile), nears_d[tile], fars_d[tile], valid[tile], keep_below=True
            )

        ray_tile = torch.stack([valid[tile].to(torch.int32) * (tile + 1) - 1 for tile in tiles], dim=-1)
        any_valid = torch.stack(list(valid.values())).any(dim=0)
        return _TileMasks(valid, nears_d, fars_d, any_valid, ray_tile)

    @staticmethod
    def _first_last_t(valid, nears_d, fars_d, tiles) -> Tuple[torch.Tensor, torch.Tensor]:
        """Entry in the first valid tile and exit of the last one, per ray; (0, 0) without tile."""
        t_first, t_last, has = None, None, None
        for tile in tiles:
            mask, near, far = valid[tile], nears_d[tile].reshape(-1), fars_d[tile].reshape(-1)
            if t_first is None:
                t_first = torch.where(mask, near, torch.full_like(near, float("inf")))
                t_last = torch.where(mask, far, torch.full_like(far, float("-inf")))
                has = mask.clone()
            else:
                t_first = torch.where(mask, torch.minimum(t_first, near), t_first)
                t_last = torch.where(mask, torch.maximum(t_last, far), t_last)
                has = has | mask
        return torch.where(has, t_first, torch.zeros_like(t_first)), torch.where(has, t_last, torch.zeros_like(t_last))

    def _rays_inside_grid(self, ray_bundle: RayBundle, valid, nears_d, fars_d, tiles) -> torch.Tensor:
        """(N,) False for rays that enter or leave the grid through an outer side face."""
        x0, y0, x1, y1, eps = self.grid_xy_bounds
        t_first, t_last = self._first_last_t(valid, nears_d, fars_d, tiles)
        origins = ray_bundle.origins.reshape(-1, 3)
        directions = ray_bundle.directions.reshape(-1, 3)

        def on_outer_edge(t):
            """True where the point at distance t lies on an outer side face of the grid."""
            p = origins + directions * t[:, None]
            return (p[:, 0] <= x0 + eps) | (p[:, 0] >= x1 - eps) | (p[:, 1] <= y0 + eps) | (p[:, 1] >= y1 - eps)

        return ~(on_outer_edge(t_first) | on_outer_edge(t_last))

    # ---------------------------------------------------------------- forward

    def _query_tiles(
        self,
        ray_bundle: RayBundle,
        tiles: List[int],
        masks: _TileMasks,
        density_only: bool,
        device,
        jitter: Optional[torch.Tensor] = None,
    ):
        """Samples every tile on its valid rays and evaluates the fields.

        Args:
            jitter: (N, 1) in [0, 1) or None, fraction of a step added to the entry of every tile,
                identical for all the tiles crossed by a ray.

        Returns:
            (records, sorted sample-to-ray indices, samples per tile, rays per tile).
        """
        cfg = self.config
        records = {}
        ray_index_parts = []
        samples_per_tile: List[int] = []
        rays_per_tile: List[int] = []

        for tile in tiles:
            rays = torch.nonzero(masks.valid[tile], as_tuple=False).squeeze(-1)
            num_tile_rays = rays.numel()
            # nerfacc crashes on an empty batch; this happens at evaluation for windows whose
            # image region contains rays of tiles absent from memory only.
            if num_tile_rays == 0:
                samples_per_tile.append(0)
                rays_per_tile.append(0)
                continue

            nears = masks.nears[tile]
            if jitter is not None:
                nears = torch.minimum(nears + jitter * self.render_step_sizes[tile], masks.fars[tile])
            tile_bundle = RayBundle(
                origins=ray_bundle.origins,
                directions=ray_bundle.directions,
                nears=nears,
                fars=masks.fars[tile],
                pixel_area=ray_bundle.pixel_area,
                camera_indices=ray_bundle.camera_indices,
                times=ray_bundle.times,
                metadata=ray_bundle.metadata,
            )[rays]

            if (not self.training) or self.tile_steps.get(tile, 0) > cfg.occupancy_warmup_steps:
                with torch.no_grad():
                    samples, ray_indices = self.samplers[tile](
                        ray_bundle=tile_bundle,
                        near_plane=cfg.near_plane,
                        far_plane=None,  # the segment is bounded by the exit of the tile box only
                        render_step_size=self.render_step_sizes[tile],
                        alpha_thre=cfg.alpha_thre,
                        cone_angle=cfg.cone_angle,
                    )
            else:
                samples = self.warmup_sampler(tile_bundle)
                n_rays, n_samples = samples.shape
                ray_indices = torch.arange(n_rays, device=device).repeat_interleave(n_samples)
                samples = samples.flatten()

            num_samples = ray_indices.numel()
            packed_info = nerfacc.pack_info(ray_indices, num_tile_rays)

            density, geo_feat = self.tile_fields[tile].get_density(samples)
            outputs = {FieldHeadNames.DENSITY: density}
            if not density_only:
                outputs.update(self.color_field.get_outputs(ray_samples=samples, density_embedding=geo_feat))

            # Batch index of every sample, without GPU to CPU synchronization.
            ray_index_parts.append(torch.repeat_interleave(rays, packed_info[:, -1], output_size=num_samples))
            samples_per_tile.append(num_samples)
            rays_per_tile.append(num_tile_rays)
            records[tile] = tile_samples_record(packed_info, samples, outputs)

        if ray_index_parts:
            sorted_ray_index, _ = torch.cat(ray_index_parts).sort()
        else:
            sorted_ray_index = torch.empty(0, device=device, dtype=torch.long)
        return records, sorted_ray_index, samples_per_tile, rays_per_tile

    def get_outputs(self, ray_bundle: RayBundle) -> Dict[str, Any]:
        """Renders a batch of rays through the tiles of the window."""
        device = ray_bundle.origins.device
        tiles = list(self.active_tiles)

        if self.training:
            self.counter += 1
            for tile in tiles:
                self.tile_steps[tile] = self.tile_steps.get(tile, 0) + 1

        utm_center, utm_range = ray_bundle.metadata["utm_center"], ray_bundle.metadata["utm_range"]
        for key in [k for k in ray_bundle.metadata.keys() if k not in _KEPT_METADATA]:
            del ray_bundle.metadata[key]
        if self._utm_z is None:
            self._utm_z = (float(utm_center.reshape(-1, 3)[0, 2]), float(utm_range.reshape(-1, 3)[0, 2]))

        num_rays = len(ray_bundle)
        geometry_only = (not self.training) and self._geometry_only
        timings = {}
        profile = self.config.profile_timing

        with profiling.profile_block("step_masking", enabled=profile) as p:
            masks = self._compute_tile_masks(ray_bundle, tiles)
        timings["p_masking"] = p

        with profiling.profile_block("step_ordering", enabled=profile) as p:
            nears = torch.cat([masks.nears[t] for t in tiles], dim=-1)
            fars = torch.cat([masks.fars[t] for t in tiles], dim=-1)
            segment_order, _ = nerfacc.get_sample_seg_order(
                masks.ray_tile, nears, fars, torch.tensor(tiles, device=device, dtype=torch.int), num_rays, len(tiles)
            )
        timings["p_ordering"] = p

        jitter = None
        if self.training and self.config.train_stratified:
            jitter = torch.rand((num_rays, 1), device=device, dtype=ray_bundle.origins.dtype)

        with profiling.profile_block("step_mlpS", enabled=profile) as p:
            records, sorted_ray_index, samples_per_tile, rays_per_tile = self._query_tiles(
                ray_bundle, tiles, masks, geometry_only, device, jitter=jitter
            )
        timings["p_mlpS"] = p

        total_samples = sum(samples_per_tile)
        merged, packed_info = None, None
        if total_samples == 0:
            # Evaluation only: borders of the image outside the boxes of the tiles in memory.
            if self.training:
                raise RuntimeError("No sample in the training batch: empty window or rays outside the tile boxes.")
        else:
            packed_info = nerfacc.pack_info(sorted_ray_index, num_rays)
            with profiling.profile_block("step_gather", enabled=profile) as p:
                merged = gather_tile_samples(
                    records=records,
                    num_rays=num_rays,
                    segment_order=segment_order,
                    packed_info=packed_info,
                    valid_masks=masks.valid,
                    window_tiles=tiles,
                    samples_per_tile=torch.tensor(samples_per_tile, device=device, dtype=torch.long),
                    rays_per_tile=torch.tensor(rays_per_tile, device=device, dtype=torch.long),
                    total_samples=total_samples,
                    device=device,
                    density_only=geometry_only,
                )
            timings["p_gather"] = p

        with profiling.profile_block("step_render", enabled=profile) as p:
            trans = alphas = None
            if merged is not None:
                trans, alphas = nerfacc.render_transmittance_from_density(
                    t_starts=merged["starts"][..., 0],
                    t_ends=merged["ends"][..., 0],
                    sigmas=merged["density"][..., 0],
                    packed_info=packed_info,
                )
            if geometry_only:
                return self._geometry_outputs(
                    ray_bundle, merged, trans, alphas, packed_info, num_rays, utm_center, utm_range
                )
            rendered = (
                self._volume_render(merged, trans, alphas, num_rays)
                if merged is not None
                else self._empty_render(num_rays, device)
            )
            if self.training:
                outputs = self._train_outputs(rendered, merged, packed_info, masks, tiles)
            else:
                outputs = self._eval_outputs(ray_bundle, rendered, utm_center, utm_range)
        timings["p_render"] = p

        if self.training and profile:
            outputs["timings"] = {name: prof.result for name, prof in timings.items()}
        return outputs

    # -------------------------------------------------------------- rendering

    def _volume_render(self, merged, trans, alphas, num_rays: int) -> Dict[str, Any]:
        """Accumulation, expected depth and colour of the merged samples."""
        ray_indices = merged["ray_indices"]
        weights = (trans * alphas)[..., None]
        return {
            "weights": weights,
            "accumulation": self.renderer_accumulation(weights=weights, ray_indices=ray_indices, num_rays=num_rays),
            "depth": self.renderer_depth(
                weights=weights,
                starts=merged["starts"],
                ends=merged["ends"],
                ray_indices=ray_indices,
                num_rays=num_rays,
            ),
            "rgb": self.renderer_rgb(rgb=merged["rgb"], weights=weights, ray_indices=ray_indices, num_rays=num_rays),
        }

    @staticmethod
    def _empty_render(num_rays: int, device) -> Dict[str, Any]:
        """Render of a batch without any sample (evaluation, borders outside the tile boxes)."""
        return {
            "accumulation": torch.zeros((num_rays, 1), device=device),
            "depth": torch.zeros((num_rays, 1), device=device),
            "rgb": torch.zeros((num_rays, 3), device=device),
        }

    def _train_outputs(self, rendered, merged, packed_info, masks: _TileMasks, tiles) -> Dict[str, Any]:
        """Outputs needed by the training losses and metrics."""
        valid = masks.any_valid
        outputs = {
            "rgb": rendered["rgb"],
            "accumulation": rendered["accumulation"][valid],
            "depth": rendered["depth"][valid],
            "num_samples_per_ray": packed_info[:, 1][valid],
            "valid_rays": valid,
            "tiles": tiles,
            "tile_ray_masks": {tile: masks.valid[tile] for tile in tiles},
        }
        if self.config.lambda_distortion_loss > 0.0:
            # Only the samples of the valid rays, consistently with num_samples_per_ray.
            keep = torch.repeat_interleave(valid, packed_info[:, 1].long())
            outputs["weights"] = rendered["weights"][keep]
            outputs["starts"] = merged["starts"][keep]
            outputs["ends"] = merged["ends"][keep]
        return outputs

    def _to_utm(self, ray_bundle: RayBundle, depth, utm_center, utm_range) -> torch.Tensor:
        """UTM coordinates (east, north, altitude) of the rendered surface points.

        The altitude is given in the datum of the dataparser altitudes (geoid offset removed).
        """
        surface = ray_bundle.origins + ray_bundle.directions * depth
        if self.config.dsm_float64:
            # In float32 a UTM northing (~5.4e6 m) is quantised to 0.5 m.
            surface = surface.double() * utm_range[0].double() + utm_center[0].double()
        else:
            surface = surface * utm_range[0] + utm_center[0]
        surface[:, -1] -= self.geoid_offset
        return surface

    def _eval_outputs(self, ray_bundle: RayBundle, rendered, utm_center, utm_range) -> Dict[str, Any]:
        """Outputs of an evaluation render (colour, accumulation, depth, UTM surface)."""
        return {
            "rgb": rendered["rgb"],
            "accumulation": rendered["accumulation"],
            "depth": rendered["depth"],
            "easts_norths_alts": self._to_utm(ray_bundle, rendered["depth"], utm_center, utm_range),
        }

    def _geometry_outputs(
        self, ray_bundle: RayBundle, merged, trans, alphas, packed_info, num_rays: int, utm_center, utm_range
    ) -> Dict[str, Any]:
        """Density-only render (nadir DSM grids): same depth as a full render, without colours."""
        device = ray_bundle.origins.device
        if merged is None:
            accumulation = torch.zeros((num_rays, 1), device=device)
            depth = accumulation.clone()
        else:
            counts = packed_info[:, 1].long()
            ray_indices = torch.repeat_interleave(torch.arange(num_rays, device=device), counts)
            weights = (trans * alphas)[..., None]
            accumulation = self.renderer_accumulation(weights=weights, ray_indices=ray_indices, num_rays=num_rays)
            depth = self.renderer_depth(
                weights=weights,
                starts=merged["starts"],
                ends=merged["ends"],
                ray_indices=ray_indices,
                num_rays=num_rays,
            )
        return {
            "accumulation": accumulation,
            "depth": depth,
            "easts_norths_alts": self._to_utm(ray_bundle, depth, utm_center, utm_range),
        }

    # ----------------------------------------------------------- losses/metrics

    def window_age(self, how: str = "mean") -> float:
        """Active steps of the window tiles: their mean, or the youngest one."""
        steps = [self.tile_steps.get(t, 0) for t in self.active_tiles]
        if len(steps) == 0:
            return float(self.counter)
        if how == "youngest":
            return float(min(steps))
        return float(sum(steps)) / len(steps)

    def get_metrics_dict(self, outputs, batch):
        """PSNR of the batch, and per tile during training."""
        image = batch["image"].to(self.device)
        metrics = {}
        if self.training:
            valid = outputs["valid_rays"]
            rgb_full = outputs["rgb"]
            for tile in outputs["tiles"]:
                mask = outputs["tile_ray_masks"][tile]
                metrics[f"psnr_tile_{tile}"] = self.psnr(rgb_full[mask], image[mask])
                metrics[f"ray_fraction_tile_{tile}"] = mask.float().mean()
            rgb = rgb_full[valid]
            image = image[valid]
        else:
            rgb = outputs["rgb"]
        metrics["psnr"] = self.psnr(rgb, self.renderer_rgb.blend_background(image))
        if self.training:
            metrics["num_samples_per_batch"] = outputs["num_samples_per_ray"].sum()
        return metrics

    def get_loss_dict(self, outputs, batch, metrics_dict=None):
        """Photometric MSE and, during training, the distortion loss."""
        cfg = self.config
        image = batch["image"].to(self.device)
        if self.training:
            valid = outputs["valid_rays"]
            image = image[valid]
            rgb = outputs["rgb"][valid]
        else:
            rgb = outputs["rgb"]
        pred_rgb, image = self.renderer_rgb.blend_background_for_loss_computation(
            pred_image=rgb, pred_accumulation=outputs["accumulation"], gt_image=image
        )
        losses = {}

        # The distortion weight ramps up with the age of the tiles, not of the window.
        age = self.window_age(cfg.distortion_ramp_age)
        ramp = 1.0 - math.exp(-cfg.distortion_ramp_rate * age)
        if self.training and cfg.lambda_distortion_loss > 0.0 and age > cfg.distortion_start_steps:
            loss_fn = packed_distortion_loss if cfg.distortion_impl == "packed" else padded_distortion_loss
            distortion = loss_fn(outputs["weights"], outputs["starts"], outputs["ends"], outputs["num_samples_per_ray"])
            losses["distortion_loss"] = cfg.lambda_distortion_loss * distortion * ramp

        losses["rgb_loss"] = self.rgb_loss(image, pred_rgb)
        return losses

    def get_image_metrics_and_images(self, outputs: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor]):
        """PSNR and images of a rendered evaluation window."""
        image = self.renderer_rgb.blend_background(batch["image"].to(self.device))
        rgb = outputs["rgb"]
        images = {
            "img": rgb,
            "accumulation": colormaps.apply_colormap(outputs["accumulation"]),
            "depth": outputs["depth"],
            "true_img": image,
        }
        # (H, W, C) -> (1, C, H, W) for torchmetrics.
        psnr = self.psnr(torch.moveaxis(rgb, -1, 0)[None, ...], torch.moveaxis(image, -1, 0)[None, ...])
        return {"psnr": float(psnr.item())}, images

    # ------------------------------------------------------------- evaluation

    @torch.no_grad()
    def render_eval_image(self, camera, images_dir: Union[str, Path] = "", step: int = 0) -> Optional[Dict[str, Any]]:
        """Renders the evaluation image over the window tiles and writes the GeoTIFFs.

        With the "rpc" mode, the pixel window of each tile of the evaluation image is rendered with
        the RPC rays and written in place in ``images_dir/output_<name>.tif`` (full image size,
        no-data elsewhere; a later window overwrites the pixels it renders). The "nadir" and
        "pinhole" modes are rendered by :func:`nerfstudio.utils.virtual_cameras.render_virtual`.

        Returns:
            Outputs of the first window tile (for the image metrics), or None without "rpc".
        """
        modes = tuple(self.config.eval_ray_modes or ("rpc",))
        first = None
        written: Dict[int, Any] = {}
        image_meta: Dict[str, Any] = {}
        if "rpc" in modes:
            image_window = camera.metadata["image_windows"][0]
            for index, tile in enumerate(self.active_tiles):
                window = tuple(int(v) for v in image_window["windows"][index])
                ray_bundle = camera.generate_rays(camera_indices=0, window_index=index, keep_shape=True)
                outputs = self.get_outputs_for_camera_ray_bundle(ray_bundle)
                if first is None:
                    first = outputs
                if images_dir:
                    write_window_to_tifs(
                        outputs, window, image_window["height"], image_window["width"], Path(images_dir)
                    )
                written[int(tile)] = window
                del ray_bundle
            image_meta = {
                "height": image_window["height"],
                "width": image_window["width"],
                "image_index": image_window.get("image_index"),
            }
        if images_dir and written:
            run_logs.update_eval_windows(images_dir, step, written, image_meta)
        if images_dir and ("nadir" in modes or "pinhole" in modes):
            virtual_cameras.render_virtual(self, camera, Path(images_dir), step, modes)
        return first


def write_window_to_tifs(
    outputs: Dict[str, torch.Tensor],
    window,
    full_height: int,
    full_width: int,
    directory: Path,
    fill_value: float = NODATA,
) -> None:
    """Writes the outputs of one pixel window into full-size GeoTIFFs (one per output).

    The pixels where the colour is zero (no sample, e.g. rays discarded at a tile border) keep the
    value already stored in the file, so that a window never erases what another one rendered.

    Args:
        outputs: (h, w, C) outputs of the window.
        window: (col_off, row_off, width, height) of the window in the full image.
        full_height, full_width: size of the full image.
        directory: folder of the GeoTIFFs.
    """
    col_off, row_off, width, height = window
    rendered = (outputs["rgb"].cpu().numpy() > 0).any(axis=-1)
    for name, value in outputs.items():
        if name == "accumulation":
            continue
        array = value.cpu().numpy()
        if array.ndim == 2:
            array = array[..., None]
        num_channels = array.shape[2]
        path = directory / f"output_{name}.tif"
        if path.exists():
            rio_window = Window(col_off, row_off, width, height)
            with rasterio.open(path, "r+") as dst:
                for channel in range(num_channels):
                    existing = dst.read(channel + 1, window=rio_window)
                    dst.write(np.where(rendered, array[..., channel], existing), channel + 1, window=rio_window)
        else:
            full = np.full((full_height, full_width, num_channels), fill_value, dtype=array.dtype)
            full[row_off : row_off + height, col_off : col_off + width, :] = array
            with rasterio.open(
                path, "w", driver="GTiff", height=full_height, width=full_width, count=num_channels, dtype=full.dtype
            ) as dst:
                for channel in range(num_channels):
                    dst.write(full[:, :, channel], channel + 1)
