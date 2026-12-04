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

"""Samplers placing points along the rays of a tile."""

from typing import Callable, Optional, Protocol, Tuple

import torch
from jaxtyping import Float
from nerfacc import OccGridEstimator
from torch import Tensor, nn

from nerfstudio.cameras.rays import Frustums, RayBundle, RaySamples


class UniformSampler(nn.Module):
    """Evenly spaced samples between the near and far bounds of each ray.

    Args:
        num_samples: number of samples per ray.
    """

    def __init__(self, num_samples: int) -> None:
        super().__init__()
        self.num_samples = num_samples

    def forward(self, ray_bundle: RayBundle) -> RaySamples:
        """Returns (num_rays, num_samples) samples covering [nears, fars]."""
        assert ray_bundle.nears is not None and ray_bundle.fars is not None
        bins = torch.linspace(0.0, 1.0, self.num_samples + 1).to(ray_bundle.origins.device)[None, ...]
        nears, fars = ray_bundle.nears, ray_bundle.fars

        def spacing_to_euclidean_fn(x):
            """Maps [0, 1] to [near, far] along each ray."""
            return x * fars + (1 - x) * nears

        euclidean_bins = spacing_to_euclidean_fn(bins)
        return ray_bundle.get_ray_samples(
            bin_starts=euclidean_bins[..., :-1, None],
            bin_ends=euclidean_bins[..., 1:, None],
            spacing_starts=bins[..., :-1, None],
            spacing_ends=bins[..., 1:, None],
            spacing_to_euclidean_fn=spacing_to_euclidean_fn,
        )


class DensityFn(Protocol):
    """Function returning the density at given points."""

    def __call__(self, positions: Float[Tensor, "*batch 3"]) -> Float[Tensor, "*batch 1"]: ...


class VolumetricSampler(nn.Module):
    """Instant-NGP style sampler: marches along the rays and keeps the samples in occupied cells.

    During training the samples whose opacity is under ``alpha_thre`` are also skipped (this needs
    a density evaluation, done with ``density_fn``).

    Args:
        occupancy_grid: occupancy grid of the tile.
        density_fn: density of the tile field, used to skip transparent samples during training.
    """

    def __init__(self, occupancy_grid: OccGridEstimator, density_fn: Optional[DensityFn] = None):
        super().__init__()
        assert occupancy_grid is not None
        self.density_fn = density_fn
        self.occupancy_grid = occupancy_grid

    def get_sigma_fn(self, origins, directions) -> Optional[Callable]:
        """Density at the sample midpoints, or None (no opacity filtering) outside training."""
        if self.density_fn is None or not self.training:
            return None
        density_fn = self.density_fn

        def sigma_fn(t_starts, t_ends, ray_indices):
            """Density at the midpoint of each sample."""
            positions = origins[ray_indices] + directions[ray_indices] * (t_starts + t_ends)[:, None] / 2.0
            return density_fn(positions).squeeze(-1)

        return sigma_fn

    def forward(
        self,
        ray_bundle: RayBundle,
        render_step_size: float,
        near_plane: float = 0.0,
        far_plane: Optional[float] = None,
        alpha_thre: float = 0.01,
        cone_angle: float = 0.0,
    ) -> Tuple[RaySamples, Float[Tensor, "total_samples "]]:
        """Generates the samples of the rays inside the occupied cells.

        Args:
            ray_bundle: rays, with their nears and fars set to the tile segment.
            render_step_size: marching step.
            near_plane: distance where marching starts.
            far_plane: distance where marching stops (None: only the ray fars bound the marching).
            alpha_thre: opacity under which samples are skipped (training only).
            cone_angle: step growth with distance (0: uniform marching).

        Returns:
            Packed samples and the index of the ray of each sample.
        """
        rays_o = ray_bundle.origins.contiguous()
        rays_d = ray_bundle.directions.contiguous()
        t_min = ray_bundle.nears.contiguous().reshape(-1) if ray_bundle.nears is not None else None
        t_max = ray_bundle.fars.contiguous().reshape(-1) if ray_bundle.fars is not None else None

        ray_indices, starts, ends = self.occupancy_grid.sampling(
            rays_o=rays_o,
            rays_d=rays_d,
            t_min=t_min,
            t_max=t_max,
            sigma_fn=self.get_sigma_fn(rays_o, rays_d),
            render_step_size=render_step_size,
            near_plane=near_plane,
            far_plane=1e10 if far_plane is None else far_plane,
            # Not stratified: the last sample of a tile segment and the first of the next one must
            # meet at the tile boundary.
            stratified=False,
            cone_angle=cone_angle,
            alpha_thre=alpha_thre,
        )
        if starts.shape[0] == 0:
            # A single fake sample, starting and ending at 1, in the first ray.
            ray_indices = torch.zeros((1,), dtype=torch.long, device=rays_o.device)
            starts = torch.ones((1,), dtype=starts.dtype, device=rays_o.device)
            ends = torch.ones((1,), dtype=ends.dtype, device=rays_o.device)

        camera_indices = ray_bundle.camera_indices
        if camera_indices is not None:
            camera_indices = camera_indices.contiguous()[ray_indices]

        ray_samples = RaySamples(
            frustums=Frustums(
                origins=rays_o[ray_indices],
                directions=rays_d[ray_indices],
                starts=starts[..., None],
                ends=ends[..., None],
                pixel_area=ray_bundle.pixel_area[ray_indices],
            ),
            camera_indices=camera_indices,
        )
        return ray_samples, ray_indices
