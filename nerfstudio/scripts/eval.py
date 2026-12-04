#!/usr/bin/env python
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

"""Render the evaluation image of a trained run, window by window.

    ns-eval --load-config outputs/unnamed/scalesat_dfc_jax214_reco2/<run>/config.yml

The windows are replayed in the training order. Every window is rendered with the tiles saved
at the end of the run and with the color field saved at the end of that window, and writes the
pixels of its tiles in ``<run>/nerfstudio_tifs/Eval/output_<name>.tif``. The image metrics are
appended to ``<run>/logs/eval_scalars.jsonl``.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Literal, Optional, Tuple

import torch
import tyro
import yaml

from nerfstudio.engine.trainer import TrainerConfig, color_field_checkpoint_path, tile_checkpoint_path
from nerfstudio.pipelines.pipeline import SnakePipeline
from nerfstudio.utils import run_logs
from nerfstudio.utils.rich_utils import CONSOLE

# Command-line option -> field of the model configuration.
_MODEL_OVERRIDES = (
    ("eval_ray_modes", "eval_ray_modes"),
    ("nadir_resolution_m", "eval_nadir_resolution_m"),
    ("nadir_supersample_m", "eval_nadir_supersample_m"),
    ("nadir_image_resolution_m", "eval_nadir_image_resolution_m"),
    ("pinhole_off_nadir_deg", "eval_pinhole_off_nadir_deg"),
    ("pinhole_azimuth_deg", "eval_pinhole_azimuth_deg"),
    ("pinhole_distance_m", "eval_pinhole_distance_m"),
    ("pinhole_width_px", "eval_pinhole_width_px"),
    ("pinhole_gsd_m", "eval_pinhole_gsd_m"),
)


def window_color_steps(num_windows: int, steps_per_window: int) -> List[int]:
    """Step of the color field checkpoint written at the end of every window.

    Window k slides at step (k + 1) * steps_per_window - 1; the last window does not slide, its
    checkpoint is written at the end of the run (step num_windows * steps_per_window - 2).
    """
    steps = [(k + 1) * steps_per_window - 1 for k in range(num_windows)]
    steps[-1] = num_windows * steps_per_window - 2
    return steps


def load_eval_pipeline(config: TrainerConfig, test_mode: Literal["test", "val"] = "val") -> SnakePipeline:
    """Builds the pipeline of a run for rendering: no training image is read."""
    config.pipeline.datamanager.load_train_images = False
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    pipeline = config.pipeline.setup(device=device, test_mode=test_mode)
    pipeline.eval()
    return pipeline


def load_window(pipeline: SnakePipeline, checkpoint_dir: Path, tiles: List[int], color_step: Optional[int]) -> None:
    """Replaces the tiles in memory by the given window and loads their checkpoints.

    Args:
        color_step: step of the color field checkpoint to load (None: keep the current one).
    """
    model = pipeline.model
    device = model.device
    model.remove_tiles([t for t in model.active_tiles if t in model.tile_fields])
    model.set_active_tiles(tiles)
    model.instantiate_tiles(tiles)
    for tile in tiles:
        path = tile_checkpoint_path(checkpoint_dir, tile)
        if path.exists():
            state = torch.load(path, map_location="cpu", weights_only=False)
            model.load_state_dict(state["model"], strict=False)
            model.tile_steps[int(tile)] = int(state["tile_step"])
    if color_step is not None:
        state = torch.load(
            color_field_checkpoint_path(checkpoint_dir, color_step), map_location="cpu", weights_only=False
        )
        model.load_state_dict(state["model"], strict=False)
    model.to(device)
    pipeline.datamanager.load_window(tiles)


@dataclass
class EvalSnake:
    """Renders the evaluation image of a run, window by window."""

    load_config: Path
    """config.yml of the run."""
    output_dir: Path = Path("Eval")
    """Output folder, relative to the evaluation folder of the run (nerfstudio_tifs/)."""
    eval_id: Optional[str] = None
    """Evaluation image (e.g. JAX_214_009_RGB); None: the one of the run."""
    test_mode: Literal["test", "val"] = "val"
    """Split of the evaluation image."""
    eval_ray_modes: Optional[Tuple[str, ...]] = None
    """Rays rendered, among rpc, nadir and pinhole, e.g. --eval-ray-modes rpc nadir pinhole."""
    nadir_resolution_m: Optional[Tuple[float, ...]] = None
    """Pixel sizes (m) of the nadir DSM grids, e.g. --nadir-resolution-m 1 0.5 0.3."""
    nadir_supersample_m: Optional[float] = None
    """Sub-ray spacing (m) of the nadir grids, e.g. 0.25 (4 rays per 0.5 m pixel)."""
    nadir_image_resolution_m: Optional[Tuple[float, ...]] = None
    """Pixel sizes (m) of the nadir grids rendered with colours."""
    pinhole_off_nadir_deg: Optional[Tuple[float, ...]] = None
    """Off-nadir angles (degrees) of the pinhole cameras, e.g. --pinhole-off-nadir-deg 30 45 60."""
    pinhole_azimuth_deg: Optional[Tuple[float, ...]] = None
    """Azimuths (degrees from north, clockwise) of the pinhole cameras."""
    pinhole_distance_m: Optional[float] = None
    """Camera to target distance (m)."""
    pinhole_width_px: Optional[int] = None
    """Width (px) of the pinhole images when --pinhole-gsd-m is not given."""
    pinhole_gsd_m: Optional[Tuple[float, ...]] = None
    """Ground pixel sizes (m) of the pinhole views at the target."""

    def _apply_overrides(self, config: TrainerConfig) -> None:
        """Applies the command-line options to the configuration of the run."""
        model = config.pipeline.model
        for option, name in _MODEL_OVERRIDES:
            value = getattr(self, option)
            if value is not None:
                setattr(model, name, tuple(value) if isinstance(value, (list, tuple)) else value)
        if self.eval_id is not None:
            config.pipeline.datamanager.dataparser.eval_id = self.eval_id
        CONSOLE.print(f"Evaluation rays: {model.eval_ray_modes}")

    def main(self) -> None:
        """Renders every window and writes the report."""
        config = yaml.load(self.load_config.read_text(), Loader=yaml.Loader)
        assert isinstance(config, TrainerConfig)
        self._apply_overrides(config)
        run_dir = self.load_config.parent
        checkpoint_dir = run_dir / config.relative_model_dir
        images_dir = run_dir / config.relative_images_dir / self.output_dir
        images_dir.mkdir(parents=True, exist_ok=True)

        pipeline = load_eval_pipeline(config, self.test_mode)
        windows = pipeline.gridmanager.windows
        color_steps = window_color_steps(len(windows), int(pipeline.gridmanager.config.steps_per_window))
        run_logger = run_logs.RunLogger(run_dir)
        eval_pass = time.strftime("%Y-%m-%d_%H%M%S")
        untrained, skipped = set(), []

        for index, (tiles, color_step) in enumerate(zip(windows, color_steps)):
            # A tile without checkpoint was never trained: its window is not rendered (a random tile
            # would also corrupt the rays of its neighbours).
            missing = [int(t) for t in tiles if not tile_checkpoint_path(checkpoint_dir, t).exists()]
            color_path = color_field_checkpoint_path(checkpoint_dir, color_step)
            if missing or not color_path.exists():
                untrained.update(missing)
                skipped.append(
                    {
                        "window": index,
                        "tiles": [int(t) for t in tiles],
                        "untrained_tiles": missing,
                        "color_field_missing": None if color_path.exists() else color_step,
                    }
                )
                CONSOLE.print(
                    f"[yellow]Window {index} {list(tiles)} skipped (untrained tiles {missing}, "
                    f"color field {'found' if color_path.exists() else 'missing'})[/yellow]"
                )
                continue

            CONSOLE.print(f"Window {index}: tiles {list(tiles)}, color field of step {color_step}")
            load_window(pipeline, checkpoint_dir, list(tiles), color_step)
            start = time.time()
            metrics, _ = pipeline.get_eval_image_metrics_and_images(step=index, images_dir=images_dir)
            pipeline.eval()
            if metrics:
                run_logger.log_eval(
                    color_step,
                    "eval_image",
                    metrics,
                    extra={
                        "tiles": [int(t) for t in tiles],
                        "duration_s": time.time() - start,
                        "source": "ns-eval",
                        "eval_pass": eval_pass,
                        "window": index,
                    },
                )

        report = {"untrained_tiles": sorted(untrained), "skipped_windows": skipped}
        (images_dir / "eval_untrained_tiles.json").write_text(json.dumps(report, indent=1))
        if untrained:
            CONSOLE.print(f"[yellow]{len(untrained)} untrained tile(s): {sorted(untrained)}[/yellow]")
        CONSOLE.print(f"Saved results to {images_dir}")


def entrypoint() -> None:
    """Entry point of ``ns-eval``."""
    tyro.extras.set_accent_color("bright_yellow")
    tyro.cli(EvalSnake).main()


if __name__ == "__main__":
    entrypoint()
