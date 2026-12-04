# Copyright 2022 the Regents of the University of California, Nerfstudio Team and contributors. All rights reserved.
# Modified by Camille Billouard, CNES, 2025.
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

"""Methods available with ``ns-train``: Snake-NeRF on DFC2019 Track 3 (Jacksonville, JAX_214).

All the methods train a 3 x 3 grid of tiles with a 2 x 2 sliding window on the full-size images:

* ``scalesat_dfc_jax214``: reference settings (3000 steps per window, coarse occupancy grid);
* ``scalesat_dfc_jax214_reco``: 2000 steps per window, finer hash grid and occupancy grid, lighter
  distortion loss;
* ``scalesat_dfc_jax214_reco2``: ``reco`` with a 0.3 m marching step, a per-ray jitter shared by
  the tiles, the packed distortion loss whose ramp restarts with every new tile, the rays that
  cross the outer side faces of the grid discarded, and a per-tile plateau learning-rate schedule.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import tyro

from nerfstudio.data.datamanagers.tile_datamanager import TileDataManagerConfig
from nerfstudio.data.dataparsers.satellite_dataparser import SatelliteDataParserConfig
from nerfstudio.engine.optimizers import AdamOptimizerConfig
from nerfstudio.engine.schedulers import ExponentialDecaySchedulerConfig, PlateauThenFinalDecaySchedulerConfig
from nerfstudio.engine.trainer import TrainerConfig
from nerfstudio.models.snake_nerf import SnakeNeRFModelConfig, tile_param_group
from nerfstudio.pipelines.grid_manager import GridManagerConfig, snake_windows
from nerfstudio.pipelines.pipeline import SnakePipelineConfig

DFC_ROOT = Path("data/satellite/dfc2019")


def num_visits_per_tile(windows: List[List[int]], num_tiles: int) -> Dict[int, int]:
    """Number of windows that contain each tile."""
    return {tile: sum(tile in window for window in windows) for tile in range(num_tiles)}


@dataclass
class TrainSchedule:
    """Training schedule derived from the grid and the number of steps per window."""

    grid_size: Tuple[int, int]
    """[rows, cols] of the tile grid."""
    steps_per_window: int = 3000
    """Training steps of every window."""
    window_size: int = field(init=False)
    windows: List[List[int]] = field(init=False)
    total_steps: int = field(init=False)
    visits: Dict[int, int] = field(init=False)

    def __post_init__(self):
        rows, cols = (int(v) for v in self.grid_size)
        self.window_size = 2 if rows * cols > 1 else 1
        self.windows = snake_windows(self.grid_size, self.window_size)
        # The run stops one step before the slide that would leave the last window.
        self.total_steps = self.steps_per_window * len(self.windows) - 1
        self.visits = num_visits_per_tile(self.windows, rows * cols)


def build_optimizers(
    schedule: TrainSchedule,
    lr: float = 1e-2,
    lr_final_tile: float = 1e-4,
    lr_final_color: float = 1e-3,
    tile_scheduler: str = "plateau",
    tile_decay_steps: int = 200_000,
) -> Dict:
    """One Adam optimizer per tile and one for the color field.

    Args:
        lr: initial learning rate of every group.
        lr_final_tile: final learning rate of the tiles.
        lr_final_color: final learning rate of the color field, reached at the end of the run.
        tile_scheduler: "plateau": constant, then a cosine decay at the end of the budget of the
            tile (see PlateauThenFinalDecayScheduler); "exponential": exponential decay towards
            lr_final_tile at tile_decay_steps active steps.
        tile_decay_steps: decay length of the "exponential" tile scheduler.
    """
    if tile_scheduler not in ("plateau", "exponential"):
        raise ValueError(f"unknown tile scheduler {tile_scheduler!r} (plateau, exponential)")
    adam = AdamOptimizerConfig(lr=lr, eps=1e-15)
    optimizers = {
        "color_field": {
            "optimizer": adam,
            "scheduler": ExponentialDecaySchedulerConfig(
                lr_final=lr_final_color, max_steps=max(schedule.total_steps, 1)
            ),
        }
    }
    for tile, visits in schedule.visits.items():
        if tile_scheduler == "plateau":
            scheduler = PlateauThenFinalDecaySchedulerConfig(
                lr_final=lr_final_tile, iters_per_window=schedule.steps_per_window, num_visits=visits
            )
        else:
            scheduler = ExponentialDecaySchedulerConfig(lr_final=lr_final_tile, max_steps=tile_decay_steps)
        optimizers[tile_param_group(tile)] = {"optimizer": adam, "scheduler": scheduler}
    return optimizers


def snake_dfc(
    method_name: str,
    scene: str = "JAX_214",
    grid_rc: Tuple[int, int] = (3, 3),
    steps_per_window: int = 3000,
    use_ba_rpc: bool = True,
    train_num_rays_per_batch: int = 4096,
    profile_timing: bool = False,
    model_kwargs: Optional[dict] = None,
    optimizer_kwargs: Optional[dict] = None,
) -> TrainerConfig:
    """Configuration of one DFC2019 Track 3 scene trained on full-size images.

    The area of interest is the area seen by every image, and the altitude range of the tiles is
    the range of the json altitudes (both computed by the dataparser at setup). The json altitudes
    are in the vertical datum of the RPC, hence a zero geoid offset.

    Args:
        scene: DFC2019 scene name.
        grid_rc: rows and columns of the tile grid.
        steps_per_window: training steps of every window.
        use_ba_rpc: read the bundle-adjusted RPC (``root_dir/full_rpcs_ba``, written by
            scripts/prepare_dfc.py) or the raw RPC of the GeoTIFFs (``root_dir/full_rpcs_raw``).
        model_kwargs: overrides of the model configuration.
        optimizer_kwargs: arguments of :func:`build_optimizers`.
    """
    json_dir = DFC_ROOT / "root_dir" / ("full_rpcs_ba" if use_ba_rpc else "full_rpcs_raw") / scene
    schedule = TrainSchedule(grid_size=tuple(grid_rc), steps_per_window=steps_per_window)

    model = SnakeNeRFModelConfig(
        occupancy_warmup_steps=0.05 * steps_per_window,
        distortion_start_steps=0.1 * steps_per_window,
        profile_timing=profile_timing,
    )
    for name, value in (model_kwargs or {}).items():
        if not hasattr(model, name):
            raise TypeError(f"unknown model option {name!r}")
        setattr(model, name, value)

    return TrainerConfig(
        method_name=method_name,
        steps_per_eval_image=steps_per_window,
        eval_image_offset=2,
        max_num_iterations=schedule.total_steps,
        mixed_precision=True,
        profile_timing=profile_timing,
        pipeline=SnakePipelineConfig(
            gridmanager=GridManagerConfig(
                grid_size=list(schedule.grid_size),
                window_size=schedule.window_size,
                steps_per_window=steps_per_window,
            ),
            datamanager=TileDataManagerConfig(
                dataparser=SatelliteDataParserConfig(
                    json_dir=json_dir,
                    image_dir=DFC_ROOT / "Track3-RGB-1",
                    grid_size=tuple(grid_rc),
                    geoid_offset=0.0,
                ),
                train_num_rays_per_batch=train_num_rays_per_batch,
            ),
            model=model,
        ),
        optimizers=build_optimizers(schedule, **(optimizer_kwargs or {})),
    )


# Finer hash grid (finest level close to the ground sampling distance) and occupancy grid, lighter
# distortion, and tiles kept at a high learning rate.
_RECO = dict(
    steps_per_window=2000,
    model_kwargs=dict(max_res=2048, grid_resolution=[128, 128, 128], alpha_thre=1e-3, lambda_distortion_loss=0.2),
    optimizer_kwargs=dict(tile_scheduler="exponential", lr_final_tile=1e-3, lr_final_color=1e-3),
)

_RECO2 = dict(
    steps_per_window=2000,
    model_kwargs=dict(
        _RECO["model_kwargs"],
        render_step_size_meters=0.3,
        train_stratified=True,
        distortion_impl="packed",
        distortion_ramp_age="youngest",
        discard_rays_leaving_grid=True,
    ),
    optimizer_kwargs=dict(tile_scheduler="plateau", lr_final_tile=1e-4, lr_final_color=1e-2),
)

method_configs: Dict[str, TrainerConfig] = {
    "scalesat_dfc_jax214": snake_dfc("scalesat_dfc_jax214", steps_per_window=3000, profile_timing=True),
    "scalesat_dfc_jax214_reco": snake_dfc("scalesat_dfc_jax214_reco", **_RECO),
    "scalesat_dfc_jax214_reco2": snake_dfc("scalesat_dfc_jax214_reco2", **_RECO2),
}

descriptions: Dict[str, str] = {
    "scalesat_dfc_jax214": "Snake-NeRF on DFC2019 JAX_214, reference settings.",
    "scalesat_dfc_jax214_reco": "Snake-NeRF on DFC2019 JAX_214, finer grids, lighter distortion.",
    "scalesat_dfc_jax214_reco2": "Snake-NeRF on DFC2019 JAX_214, reco + jitter, packed distortion, plateau LR (recommended).",
}

all_methods = OrderedDict(sorted(method_configs.items()))
all_descriptions = OrderedDict(sorted(descriptions.items()))

AnnotatedBaseConfigUnion = tyro.conf.SuppressFixed[  # Hide the fields that cannot be set from the command line.
    tyro.conf.FlagConversionOff[
        tyro.extras.subcommand_type_from_defaults(defaults=all_methods, descriptions=all_descriptions)
    ]
]
"""Union over the method configurations, used by tyro.cli to pick a method and override its fields."""
