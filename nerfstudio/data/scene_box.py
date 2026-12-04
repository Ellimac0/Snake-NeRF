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

"""Axis-aligned bounding box of a scene or of a tile."""

from dataclasses import dataclass

from jaxtyping import Float
from torch import Tensor


@dataclass
class SceneBox:
    """Axis-aligned bounding box."""

    aabb: Float[Tensor, "2 3"]
    """aabb[0] is the minimum (x, y, z) corner, aabb[1] the maximum one."""

    @staticmethod
    def get_normalized_positions(positions: Float[Tensor, "*batch 3"], aabb: Float[Tensor, "2 3"]):
        """Positions mapped to [0, 1]^3 inside the box.

        Args:
            positions: xyz positions.
            aabb: axis-aligned bounding box.
        """
        aabb_lengths = aabb[1] - aabb[0]
        return (positions - aabb[0]) / aabb_lengths
