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

"""Color field shared by all the tiles of the scene.

It maps the geometric feature predicted by a tile field, the viewing direction and a per-image
appearance embedding to an RGB colour. Being shared, it is kept in memory for the whole run while
the tile fields are loaded and unloaded by the sliding window.
"""

from typing import Dict, Literal, Optional

import torch
from torch import Tensor, nn

from nerfstudio.cameras.rays import RaySamples
from nerfstudio.field_components.embedding import Embedding
from nerfstudio.field_components.encodings import SHEncoding
from nerfstudio.field_components.field_heads import FieldHeadNames
from nerfstudio.field_components.mlp import MLP
from nerfstudio.fields.base_field import Field, get_normalized_directions


class ColorField(Field):
    """Appearance-conditioned colour decoder.

    Args:
        num_images: number of training images (one appearance embedding each).
        geo_feat_dim: size of the geometric feature produced by the tile fields.
        num_layers_color: number of hidden layers of the colour MLP.
        hidden_dim_color: width of the hidden layers.
        appearance_embedding_dim: size of the per-image appearance embedding (0 disables it).
        use_average_appearance_embedding: at evaluation, use the mean embedding (True) or zeros (False).
        implementation: "tcnn" (tiny-cuda-nn, default) or "torch" (pure PyTorch fallback).
    """

    def __init__(
        self,
        num_images: int,
        geo_feat_dim: int = 15,
        num_layers_color: int = 3,
        hidden_dim_color: int = 64,
        appearance_embedding_dim: int = 32,
        use_average_appearance_embedding: bool = False,
        implementation: Literal["tcnn", "torch"] = "tcnn",
    ) -> None:
        super().__init__()
        self.geo_feat_dim = geo_feat_dim
        self.appearance_embedding_dim = appearance_embedding_dim
        self.use_average_appearance_embedding = use_average_appearance_embedding

        self.embedding_appearance = (
            Embedding(num_images, appearance_embedding_dim) if appearance_embedding_dim > 0 else None
        )
        self.direction_encoding = SHEncoding(levels=4, implementation=implementation)
        self.mlp_head = MLP(
            in_dim=self.direction_encoding.get_out_dim() + geo_feat_dim + appearance_embedding_dim,
            num_layers=num_layers_color,
            layer_width=hidden_dim_color,
            out_dim=3,
            activation=nn.ReLU(),
            out_activation=nn.Sigmoid(),
            implementation=implementation,
        )

    def get_density(self, ray_samples: RaySamples):
        """Densities are predicted by the tile fields, never by the color field."""
        raise NotImplementedError("ColorField only decodes colours; densities come from the tile fields.")

    def _appearance(self, camera_indices: Tensor, batch_shape: torch.Size, device) -> Optional[Tensor]:
        """Appearance embedding of each sample, or None when embeddings are disabled."""
        if self.embedding_appearance is None:
            return None
        if self.training:
            return self.embedding_appearance(camera_indices)
        if self.use_average_appearance_embedding:
            return torch.ones((*batch_shape, self.appearance_embedding_dim), device=device) * (
                self.embedding_appearance.mean(dim=0)
            )
        return torch.zeros((*batch_shape, self.appearance_embedding_dim), device=device)

    def get_outputs(self, ray_samples: RaySamples, density_embedding: Optional[Tensor] = None) -> Dict:
        """Decodes the RGB colour of each sample from its geometric feature."""
        assert density_embedding is not None
        if ray_samples.camera_indices is None:
            raise AttributeError("Camera indices are not provided.")
        camera_indices = ray_samples.camera_indices.squeeze().int()
        directions = get_normalized_directions(ray_samples.frustums.directions)
        encoded_directions = self.direction_encoding(directions.view(-1, 3))
        appearance = self._appearance(camera_indices, directions.shape[:-1], directions.device)

        inputs = [encoded_directions, density_embedding.view(-1, self.geo_feat_dim)]
        if appearance is not None:
            inputs.append(appearance.view(-1, self.appearance_embedding_dim))
        rgb = self.mlp_head(torch.cat(inputs, dim=-1)).view(*ray_samples.frustums.directions.shape[:-1], -1)
        return {FieldHeadNames.RGB: rgb.to(directions)}
