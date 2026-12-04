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

"""Density field of one tile: a multi-resolution hash grid followed by a small MLP.

Every tile of the grid owns one instance of this field. It only predicts the density and a
geometric feature vector; the colour is decoded by the color field shared by all tiles
(:class:`nerfstudio.fields.color_field.ColorField`).
"""

from typing import Literal, Tuple

import torch
from torch import Tensor, nn

from nerfstudio.cameras.rays import RaySamples
from nerfstudio.data.scene_box import SceneBox
from nerfstudio.field_components.activations import trunc_exp
from nerfstudio.field_components.mlp import MLPWithHashEncoding
from nerfstudio.fields.base_field import Field


class TileField(Field):
    """Hash-grid density field restricted to the axis-aligned box of one tile.

    Args:
        aabb: (2, 3) bounds of the tile in normalized scene coordinates.
        num_layers: number of hidden layers of the density MLP.
        hidden_dim: width of the hidden layers.
        geo_feat_dim: size of the geometric feature passed to the color field.
        features_per_level: features stored per hash-grid level.
        num_levels: number of hash-grid levels.
        base_res: resolution of the coarsest level.
        max_res: resolution of the finest level.
        log2_hashmap_size: log2 of the number of entries of each hash table.
        average_init_density: multiplier applied to the activated density.
        implementation: "tcnn" (tiny-cuda-nn, default) or "torch" (pure PyTorch fallback).
    """

    aabb: Tensor

    def __init__(
        self,
        aabb: Tensor,
        num_layers: int = 2,
        hidden_dim: int = 64,
        geo_feat_dim: int = 15,
        features_per_level: int = 2,
        num_levels: int = 16,
        base_res: int = 16,
        max_res: int = 2048,
        log2_hashmap_size: int = 19,
        average_init_density: float = 1.0,
        implementation: Literal["tcnn", "torch"] = "tcnn",
    ) -> None:
        super().__init__()
        self.register_buffer("aabb", aabb)
        self.geo_feat_dim = geo_feat_dim
        self.average_init_density = average_init_density

        # One network outputs the pre-activation density (1 value) and the geometric feature.
        self.spatial_mlp = MLPWithHashEncoding(
            num_levels=num_levels,
            min_res=base_res,
            max_res=max_res,
            log2_hashmap_size=log2_hashmap_size,
            features_per_level=features_per_level,
            num_layers=num_layers,
            layer_width=hidden_dim,
            out_dim=1 + self.geo_feat_dim,
            activation=nn.ReLU(),
            out_activation=None,
            implementation=implementation,
        )

    def get_density(self, ray_samples: RaySamples) -> Tuple[Tensor, Tensor]:
        """Returns the density and the geometric feature of each sample.

        Samples outside the tile box get a zero density (and a zero input to the hash grid,
        which only accepts coordinates in [0, 1]).
        """
        positions = SceneBox.get_normalized_positions(ray_samples.frustums.get_positions(), self.aabb)
        inside = ((positions > 0.0) & (positions < 1.0)).all(dim=-1)
        positions = positions * inside[..., None]
        assert positions.numel() > 0, "no sample to evaluate"

        h = self.spatial_mlp(positions.view(-1, 3)).view(*ray_samples.frustums.shape, -1)
        density_before_activation, geo_feat = torch.split(h, [1, self.geo_feat_dim], dim=-1)

        # The truncated exponential is more stable than a ReLU or a softplus: it reaches high
        # float32 densities from small float16 network outputs.
        density = self.average_init_density * trunc_exp(density_before_activation.to(positions))
        density = density * inside[..., None]
        return density, geo_feat

    def get_outputs(self, ray_samples: RaySamples, density_embedding=None):
        """Colours are decoded by the shared color field, never by a tile."""
        raise NotImplementedError("TileField only predicts densities; use ColorField for colours.")
