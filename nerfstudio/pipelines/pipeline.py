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

"""Pipeline: binds the data manager, the model and the sliding window schedule."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple, Type, Union

import torch
from torch import nn
from torch.nn import Parameter

from nerfstudio.configs.base_config import InstantiateConfig
from nerfstudio.data.datamanagers.tile_datamanager import TileDataManager, TileDataManagerConfig
from nerfstudio.engine.callbacks import TrainingCallback, TrainingCallbackAttributes
from nerfstudio.models.snake_nerf import SnakeNeRFModel, SnakeNeRFModelConfig
from nerfstudio.pipelines.grid_manager import GridManager, GridManagerConfig, WindowSlide
from nerfstudio.utils import profiling, run_logs


@dataclass
class SnakePipelineConfig(InstantiateConfig):
    """Pipeline configuration."""

    _target: Type = field(default_factory=lambda: SnakePipeline)
    """Target class to instantiate."""
    datamanager: TileDataManagerConfig = field(default_factory=TileDataManagerConfig)
    """Data manager configuration."""
    model: SnakeNeRFModelConfig = field(default_factory=SnakeNeRFModelConfig)
    """Model configuration."""
    gridmanager: GridManagerConfig = field(default_factory=GridManagerConfig)
    """Sliding window configuration."""
    profile_timing: bool = False
    """Measures the time and memory of every training phase."""


class SnakePipeline(nn.Module):
    """Training and evaluation interface used by the trainer.

    Args:
        config: pipeline configuration.
        device: device of the model and of the rays.
        test_mode: split of the evaluation image ("val" or "test").
        start_window: position of the first window in the schedule.
    """

    def __init__(
        self,
        config: SnakePipelineConfig,
        device: Union[str, torch.device],
        test_mode: Literal["test", "val"] = "val",
        start_window: int = 0,
    ):
        super().__init__()
        self.config = config
        self.train_count = 0
        self.gridmanager = GridManager(config.gridmanager, start_window=start_window)
        self.datamanager = TileDataManager(
            config.datamanager, device=device, test_mode=test_mode, window_tiles=self.gridmanager.active_tiles
        )
        train_dataset = self.datamanager.train_dataset
        self.model: SnakeNeRFModel = config.model.setup(
            scene_box=train_dataset.scene_box,
            num_train_data=len(train_dataset),
            metadata=train_dataset.metadata,
            active_tiles=self.gridmanager.active_tiles,
            tile_neighbors=self.gridmanager.neighbors,
        )
        self.model.to(device)
        self.profile = profiling.ProfileAggregator() if config.profile_timing else None
        self.last_slide: Optional[WindowSlide] = None

    @property
    def device(self):
        """Device of the model."""
        return self.model.device

    @property
    def active_tiles(self) -> List[int]:
        """Tiles of the current window."""
        return self.model.active_tiles

    def forward(self):
        """Unused: the pipeline is driven through its methods."""
        raise NotImplementedError

    def get_train_loss_dict(self, step: int) -> Tuple[Dict[str, Any], Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        """Runs one training batch and advances the window schedule.

        Returns:
            Model outputs, loss terms and metrics. ``last_slide`` is set when the window moves
            after this step (the trainer then swaps the tiles).
        """
        self.train_count += 1
        profile = self.profile is not None
        with profiling.profile_block("step_datamanager", enabled=profile) as p_data:
            ray_bundle, batch = self.datamanager.next_train(step)
        with profiling.profile_block("step_model_global", enabled=profile) as p_model:
            outputs = self.model(ray_bundle)
        metrics = self.model.get_metrics_dict(outputs, batch)
        with profiling.profile_block("step_loss_compute", enabled=profile) as p_loss:
            losses = self.model.get_loss_dict(outputs, batch, metrics)

        if profile:
            self.profile.add("p_datamanager_next_batch", p_data.result)
            self.profile.add("p_model_output", p_model.result)
            self.profile.add("p_loss_compute", p_loss.result)
            for name, result in self.datamanager.timings.items():
                self.profile.add(name, result)
            for name, result in outputs.get("timings", {}).items():
                self.profile.add(name, result)
            self.profile.add_metrics(metrics)

        self.last_slide = self.gridmanager.step(self.train_count, self.model.trained_tiles)
        if self.last_slide is not None:
            self.model.mark_tiles_trained(self.last_slide.to_save)
            self.model.counter = 0
            self.model.set_active_tiles(self.last_slide.next_tiles)
            self.datamanager.train_count = 0
        return outputs, losses, metrics

    @torch.no_grad()
    def get_eval_image_metrics_and_images(self, step: int, images_dir: Union[str, Path] = ""):
        """Renders the evaluation image over the current window and computes its metrics.

        Returns:
            (metrics, images); empty without "rpc" rays (no reference image).
        """
        self.eval()
        camera, batch = self.datamanager.next_eval_image(step)
        outputs = self.model.render_eval_image(camera, images_dir=images_dir, step=step)
        if outputs is None:
            metrics, images = {}, {}
        else:
            metrics, images = self.model.get_image_metrics_and_images(outputs, batch)
        metrics["num_rays"] = (camera.height * camera.width * camera.size).item()
        if images_dir:
            image_path = str(self.datamanager.eval_dataset.image_filenames[batch["image_idx"]])
            run_logs.annotate_eval_image(images_dir, step, image_path, metrics)
        self.train()
        return metrics, images

    def get_training_callbacks(self, attributes: TrainingCallbackAttributes) -> List[TrainingCallback]:
        """Callbacks of the model (occupancy grid updates)."""
        return self.model.get_training_callbacks(attributes)

    def get_param_groups(self) -> Dict[str, List[Parameter]]:
        """Parameter groups of the model."""
        return self.model.get_param_groups()
