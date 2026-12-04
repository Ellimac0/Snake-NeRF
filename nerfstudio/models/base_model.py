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

"""Base model: the interface between the pipeline and a ray-based radiance field."""

from __future__ import annotations

from abc import abstractmethod
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple, Type

import torch
from torch import nn
from torch.nn import Parameter

from nerfstudio.cameras.rays import RayBundle
from nerfstudio.configs.base_config import InstantiateConfig
from nerfstudio.data.scene_box import SceneBox
from nerfstudio.engine.callbacks import TrainingCallback, TrainingCallbackAttributes


@dataclass
class ModelConfig(InstantiateConfig):
    """Configuration shared by all models."""

    _target: Type = field(default_factory=lambda: Model)
    """Target class to instantiate."""
    eval_num_rays_per_chunk: int = 4096
    """Number of rays rendered per forward pass at evaluation."""


class Model(nn.Module):
    """Links the fields, samplers and renderers of a radiance field.

    Args:
        config: model configuration.
        scene_box: bounding box of the scene.
        num_train_data: number of training images.
        metadata: metadata of the training dataparser outputs.
        **kwargs: model-specific arguments (window tiles, tile neighbours, ...).
    """

    config: ModelConfig

    def __init__(self, config: ModelConfig, scene_box: SceneBox, num_train_data: int, metadata: Dict, **kwargs) -> None:
        super().__init__()
        self.config = config
        self.scene_box = scene_box
        self.num_train_data = num_train_data
        self.metadata = metadata
        self.kwargs = kwargs
        self.populate_modules()
        # Empty parameter that tracks the device the module lives on.
        self.device_indicator_param = nn.Parameter(torch.empty(0))

    @property
    def device(self):
        """Device the model is on."""
        return self.device_indicator_param.device

    def get_training_callbacks(
        self, training_callback_attributes: TrainingCallbackAttributes
    ) -> List[TrainingCallback]:
        """Functions run by the trainer at given iterations."""
        return []

    def populate_modules(self):
        """Creates the fields, samplers and renderers."""

    @abstractmethod
    def get_param_groups(self) -> Dict[str, List[Parameter]]:
        """Parameter groups, one optimizer each."""

    @abstractmethod
    def get_outputs(self, ray_bundle: RayBundle) -> Dict[str, Any]:
        """Renders a bundle of rays."""

    def forward(self, ray_bundle: RayBundle) -> Dict[str, Any]:
        """Renders a bundle of rays."""
        return self.get_outputs(ray_bundle)

    def get_metrics_dict(self, outputs, batch) -> Dict[str, torch.Tensor]:
        """Metrics logged during training and evaluation."""
        return {}

    @abstractmethod
    def get_loss_dict(self, outputs, batch, metrics_dict=None) -> Dict[str, torch.Tensor]:
        """Loss terms; their sum is minimised."""

    @abstractmethod
    def get_image_metrics_and_images(
        self, outputs: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor]
    ) -> Tuple[Dict[str, float], Dict[str, torch.Tensor]]:
        """Metrics and images of a fully rendered evaluation image."""

    @torch.no_grad()
    def get_outputs_for_camera_ray_bundle(self, camera_ray_bundle: RayBundle) -> Dict[str, torch.Tensor]:
        """Renders an (H, W) bundle of rays chunk by chunk and returns (H, W, C) outputs.

        Args:
            camera_ray_bundle: rays to render, with an (H, W) batch shape.
        """
        input_device = camera_ray_bundle.directions.device
        num_rays_per_chunk = self.config.eval_num_rays_per_chunk
        image_height, image_width = camera_ray_bundle.origins.shape[:2]
        num_rays = len(camera_ray_bundle)
        outputs_lists = defaultdict(list)
        for start in range(0, num_rays, num_rays_per_chunk):
            ray_bundle = camera_ray_bundle.get_row_major_sliced_ray_bundle(start, start + num_rays_per_chunk)
            outputs = self.forward(ray_bundle=ray_bundle.to(self.device))
            for name, output in outputs.items():
                if isinstance(output, torch.Tensor):
                    outputs_lists[name].append(output.to(input_device))
        return {
            name: torch.cat(outputs_list).view(image_height, image_width, -1)
            for name, outputs_list in outputs_lists.items()
        }
