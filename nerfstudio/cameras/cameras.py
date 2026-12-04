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

"""Satellite pushbroom cameras described by Rational Polynomial Coefficients (RPC).

A ray is generated for an image pixel by localizing the pixel at the lowest and highest altitudes
of its scene window with the RPC model, then converting both points to UTM and normalizing them
with the scene center and range. This is done by the ``normalize_utm_rays_from_xyalt`` CUDA kernel
of the bundled nerfacc.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple, Union

import nerfacc
import torch
from jaxtyping import Float, Int, Shaped
from torch import Tensor

from nerfstudio.cameras.rays import RayBundle
from nerfstudio.utils.tensor_dataclass import TensorDataclass


@dataclass
class SatelliteCameras(TensorDataclass):
    """A batch of RPC cameras, one per image.

    The ``metadata["image_windows"]`` list gives, for every image, the pixel window covered by
    each tile of the current window of the grid (see the dataparser) and the altitude range of
    the rays.
    """

    rpc_coefrow_num: Float[Tensor, "*num_cameras 20"]
    """Row numerator coefficients."""
    rpc_coefrow_den: Float[Tensor, "*num_cameras 20"]
    """Row denominator coefficients."""
    rpc_coefcol_num: Float[Tensor, "*num_cameras 20"]
    """Column numerator coefficients."""
    rpc_coefcol_den: Float[Tensor, "*num_cameras 20"]
    """Column denominator coefficients."""
    row_offset: Float[Tensor, "*num_cameras 1"]
    col_offset: Float[Tensor, "*num_cameras 1"]
    lat_offset: Float[Tensor, "*num_cameras 1"]
    lon_offset: Float[Tensor, "*num_cameras 1"]
    alt_offset: Float[Tensor, "*num_cameras 1"]
    row_scale: Float[Tensor, "*num_cameras 1"]
    col_scale: Float[Tensor, "*num_cameras 1"]
    lat_scale: Float[Tensor, "*num_cameras 1"]
    lon_scale: Float[Tensor, "*num_cameras 1"]
    alt_scale: Float[Tensor, "*num_cameras 1"]
    width: Shaped[Tensor, "*num_cameras 1"]
    """Image width (pixels)."""
    height: Shaped[Tensor, "*num_cameras 1"]
    """Image height (pixels)."""
    utm_center: Float[Tensor, "*num_cameras 3"]
    """Center of the scene normalization (UTM metres)."""
    utm_range: Float[Tensor, "*num_cameras 3"]
    """Half-extent of the scene normalization (UTM metres)."""
    metadata: Optional[Dict] = None
    """Holds ``image_windows`` (see the dataparser)."""

    @property
    def device(self):
        """Device of the camera tensors."""
        return self.rpc_coefrow_num.device

    def _alt_range(self, camera_indices: Tensor) -> Tuple[int, int]:
        """Lowest and highest altitudes of the rays of the given images."""
        windows = self.metadata["image_windows"]
        ranges = [windows[int(i)]["alt_range"] for i in torch.unique(camera_indices).tolist()]
        return min(r[0] for r in ranges), max(r[1] for r in ranges)

    def generate_rays(
        self,
        camera_indices: Union[Int[Tensor, "*num_rays 1"], int],
        coords: Optional[Float[Tensor, "*num_rays 2"]] = None,
        window_indices: Optional[Int[Tensor, "*num_rays"]] = None,
        window_index: Optional[int] = None,
        keep_shape: bool = True,
    ) -> RayBundle:
        """Generates the rays of image pixels.

        Two uses:

        * training batches: ``camera_indices`` (N, 1), ``window_indices`` (N,) and ``coords`` (N, 2),
          the (row, col) of each pixel inside its tile window;
        * a full tile window of one image: ``camera_indices`` an int and ``window_index`` the index
          of the window; the rays come out with the (height, width) shape of the window.

        Args:
            camera_indices: image of each ray, or the image of the window.
            coords: (row, col) of the pixels, relative to the window origin.
            window_indices: window of each ray (training).
            window_index: window to render entirely.
            keep_shape: keep the (height, width) shape of a full window.
        """
        if coords is None:
            assert isinstance(camera_indices, int) and window_index is not None
            camera = int(camera_indices)
            col, row, width, height = self.metadata["image_windows"][camera]["windows"][window_index]
            grid = torch.meshgrid(torch.arange(row, row + height), torch.arange(col, col + width), indexing="ij")
            coords = torch.stack(grid, dim=-1).to(torch.float32)
            camera_indices = torch.full((*coords.shape[:-1], 1), camera, dtype=torch.long)
        else:
            assert window_indices is not None
            windows = torch.tensor([image["windows"] for image in self.metadata["image_windows"]], dtype=torch.float32)
            origins = windows[camera_indices[..., 0].cpu().long(), window_indices.cpu().long()]
            coords = coords.to(torch.float32).clone()
            coords[..., 0] += origins[..., 1]  # row offset of the window
            coords[..., 1] += origins[..., 0]  # column offset of the window

        bundle = self._generate_rays_from_coords(camera_indices, coords)
        if not keep_shape:
            bundle = bundle.flatten()
        return bundle

    def _generate_rays_from_coords(
        self, camera_indices: Int[Tensor, "*num_rays 1"], coords: Float[Tensor, "*num_rays 2"]
    ) -> RayBundle:
        """Rays of absolute image coordinates (row, col)."""
        camera_indices = camera_indices.to(self.device)
        coords = coords.to(self.device)
        num_rays_shape = camera_indices.shape[:-1]
        min_alt, max_alt = self._alt_range(camera_indices)

        origins, directions = nerfacc.normalize_utm_rays_from_xyalt(
            rpc_coefrow_num=self.rpc_coefrow_num,
            rpc_coefrow_den=self.rpc_coefrow_den,
            rpc_coefcol_num=self.rpc_coefcol_num,
            rpc_coefcol_den=self.rpc_coefcol_den,
            row_offset=self.row_offset.squeeze(-1),
            col_offset=self.col_offset.squeeze(-1),
            lat_offset=self.lat_offset.squeeze(-1),
            lon_offset=self.lon_offset.squeeze(-1),
            alt_offset=self.alt_offset.squeeze(-1),
            row_scale=self.row_scale.squeeze(-1),
            col_scale=self.col_scale.squeeze(-1),
            lat_scale=self.lat_scale.squeeze(-1),
            lon_scale=self.lon_scale.squeeze(-1),
            alt_scale=self.alt_scale.squeeze(-1),
            utm_center=self.utm_center[0],
            utm_range=self.utm_range[0],
            cols=coords[..., 1].flatten(),
            rows=coords[..., 0].flatten(),
            camera_ids=camera_indices[..., 0].reshape(-1).to(torch.int32),
            min_alt=min_alt,
            max_alt=max_alt,
        )
        origins = origins.reshape(*num_rays_shape, 3)
        directions = directions.reshape(*num_rays_shape, 3)

        # Rough pixel footprint from the spread of the directions (not used by the model, which
        # samples points along the rays only).
        dx = torch.sqrt(torch.sum((directions - directions[1]) ** 2, dim=-1))
        dy = torch.sqrt(torch.sum((directions - directions[2]) ** 2, dim=-1))
        pixel_area = (dx * dy)[..., None]

        return RayBundle(
            origins=origins,
            directions=directions,
            pixel_area=pixel_area,
            camera_indices=camera_indices,
            metadata={"utm_center": self.utm_center[0], "utm_range": self.utm_range[0]},
        )
