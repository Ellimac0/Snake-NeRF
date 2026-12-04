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

"""Ray / axis-aligned box intersection."""

from __future__ import annotations

from typing import Tuple

import torch
from jaxtyping import Float
from torch import Tensor, nn

from nerfstudio.cameras.rays import RayBundle
from nerfstudio.data.scene_box import SceneBox


class AABBBoxCollider(nn.Module):
    """Computes where rays enter and leave an axis-aligned box.

    Args:
        scene_box: the box.
        near_plane: minimum entry distance during training.
    """

    def __init__(self, scene_box: SceneBox, near_plane: float = 0.0) -> None:
        super().__init__()
        self.scene_box = scene_box
        self.near_plane = near_plane

    def _intersect_with_aabb(
        self, rays_o: Float[Tensor, "num_rays 3"], rays_d: Float[Tensor, "num_rays 3"], aabb: Float[Tensor, "2 3"]
    ) -> Tuple[Tensor, Tensor]:
        """Slab test. A ray that misses the box gets fars = nears + 1e-6.

        Args:
            rays_o: (num_rays, 3) ray origins.
            rays_d: (num_rays, 3) ray directions.
            aabb: (2, 3) min and max corners of the box.
        """
        dir_fraction = 1.0 / (rays_d + 1e-6)  # avoids divisions by zero
        t1 = (aabb[0, 0] - rays_o[:, 0:1]) * dir_fraction[:, 0:1]
        t2 = (aabb[1, 0] - rays_o[:, 0:1]) * dir_fraction[:, 0:1]
        t3 = (aabb[0, 1] - rays_o[:, 1:2]) * dir_fraction[:, 1:2]
        t4 = (aabb[1, 1] - rays_o[:, 1:2]) * dir_fraction[:, 1:2]
        t5 = (aabb[0, 2] - rays_o[:, 2:3]) * dir_fraction[:, 2:3]
        t6 = (aabb[1, 2] - rays_o[:, 2:3]) * dir_fraction[:, 2:3]

        nears = torch.max(
            torch.cat([torch.minimum(t1, t2), torch.minimum(t3, t4), torch.minimum(t5, t6)], dim=1), dim=1
        ).values
        fars = torch.min(
            torch.cat([torch.maximum(t1, t2), torch.maximum(t3, t4), torch.maximum(t5, t6)], dim=1), dim=1
        ).values

        near_plane = self.near_plane if self.training else 0
        nears = torch.clamp(nears, min=near_plane)
        fars = torch.maximum(fars, nears + 1e-6)
        return nears, fars

    def forward(self, ray_bundle: RayBundle) -> Tuple[Tensor, Tensor]:
        """Returns the (N, 1) entry and exit distances of the rays."""
        nears, fars = self._intersect_with_aabb(ray_bundle.origins, ray_bundle.directions, self.scene_box.aabb)
        return nears[..., None], fars[..., None]
