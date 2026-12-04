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

"""Interface between a dataset on disk and the data manager."""

from __future__ import annotations

from abc import abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Type

import torch

from nerfstudio.cameras.cameras import SatelliteCameras
from nerfstudio.configs.base_config import InstantiateConfig
from nerfstudio.data.scene_box import SceneBox


@dataclass
class DataparserOutputs:
    """What a dataparser returns for one split."""

    image_filenames: List[Path]
    """Image files, in the order of the cameras."""
    cameras: SatelliteCameras
    """Cameras of the images."""
    scene_box: SceneBox = field(default_factory=lambda: SceneBox(aabb=torch.tensor([[-1, -1, -1], [1, 1, 1]])))
    """Bounds of the whole normalized scene."""
    metadata: Dict[str, Any] = field(default_factory=dict)
    """Dataset-specific information passed to the model."""


@dataclass
class DataParserConfig(InstantiateConfig):
    """Base dataparser configuration."""

    _target: Type = field(default_factory=lambda: DataParser)
    """Target class to instantiate."""


class DataParser:
    """Reads a dataset and returns its :class:`DataparserOutputs` split by split."""

    config: DataParserConfig

    def __init__(self, config: DataParserConfig):
        self.config = config

    @abstractmethod
    def get_dataparser_outputs(self, split: str = "train", **kwargs) -> DataparserOutputs:
        """Returns the outputs of a split ("train", "val" or "test")."""
